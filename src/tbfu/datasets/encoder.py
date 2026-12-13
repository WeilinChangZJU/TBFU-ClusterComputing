import fcntl
import os
from pathlib import Path
import time
import numpy as np
import torch
from .raw import CACHE, build, check, read, save, sha, signature

WEIGHTS = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
BATCH = 128


def _prepare(out, src, tv):
    weight = CACHE / "resnet18-f37072fd.pth"
    check(sha(weight) == WEIGHTS, "unexpected ImageNet-1K V1 weights")
    spec = tv.models.ResNet18_Weights.IMAGENET1K_V1
    check(spec.url.endswith(weight.name), "weight protocol")
    with open(CACHE / "encoder.lock", "a") as lock, torch.random.fork_rng(devices=[]):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "CUBLAS_WORKSPACE_CONFIG")
        check(torch.cuda.is_available(), "frozen encoder requires CUDA")
        tick = time.perf_counter()
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        model = tv.models.resnet18(weights=None)
        model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
        model.fc = torch.nn.Identity()
        model.eval().requires_grad_(False).to("cuda:0")
        transform = spec.transforms()
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            for side in ("x", "tx"):
                raw_x = read(src, side)
                features = np.empty((len(raw_x), 512), np.float32)
                for start in range(0, len(raw_x), BATCH):
                    batch = torch.from_numpy(raw_x[start : start + BATCH].copy()).to("cuda:0")
                    encoded = model(transform(batch))
                    check(encoded.is_cuda and encoded.dtype == torch.float32, "encoder output")
                    features[start : start + BATCH] = encoded.cpu().numpy()
                check(np.isfinite(features).all(), "nonfinite ResNet features")
                save(out, **{side: features})
        return {
            "source": src.name,
            "device": torch.cuda.get_device_name(),
            "seconds": time.perf_counter() - tick,
            "model": "ResNet18_IMAGENET1K_V1",
            "layer": "avgpool flatten before fc",
            "url": spec.url,
            "weights_sha256": WEIGHTS,
            "exposure": "unknown",
            "transform": str(transform),
            "code": sha(Path(__file__)),
            "batch": BATCH,
            "torchvision": tv.__version__,
            "torch": torch.__version__,
            "dtype": "float32",
        }


def encoded(src, *, verify=False):
    import torchvision as tv

    key = (
        "p2-resnet18-"
        + signature([src.name, WEIGHTS, sha(Path(__file__)), torch.__version__, tv.__version__])[:20]
    )
    return build(key, lambda out: _prepare(out, src, tv), verify)
