import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TBFU_RAW_DIR", str(Path(os.environ.get("TBFU_WORK", ROOT / "work")).resolve() / "raw"))
os.environ.setdefault(
    "TBFU_DATA_CACHE", str(Path(os.environ.get("TBFU_WORK", ROOT / "work")).resolve() / "cache")
)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
from fv4.inputs import FIT, TASKS, _public, _source
from tbfu.datasets import features, split
from tbfu.datasets.encoder import WEIGHTS
from tbfu.datasets.raw import BASE, CACHE, SOURCE, arr_sha, build, check, raw, read, save, sha, signature

URLS = {
    "adult.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
    "adult.test": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test",
    "cifar-10-python.tar.gz": "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz",
    "cifar-100-python.tar.gz": "https://cave.cs.toronto.edu/kriz/cifar-100-python.tar.gz",
    "femnist.tar.gz": "https://media.githubusercontent.com/media/GwenLegate/femnist-dataset-PyTorch/main/femnist.tar.gz",
    "resnet18-f37072fd.pth": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
}


def install(stream, target, digest):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as td:
        partial = Path(td) / target.name
        with partial.open("wb") as out:
            shutil.copyfileobj(stream, out, 1024 * 1024)
        check(sha(partial) == digest, "Incorrect SHA-256 for " + target.name)
        os.replace(partial, target)


def fetch(target, digest, download):
    if target.is_file():
        check(sha(target) == digest, f"Unexpected file {target}")
        return
    link = URLS[target.name]
    if not download:
        raise FileNotFoundError(f"Place {link} at {target} or use --download")
    print("Downloading", target.name, flush=True)
    with urlopen(link, timeout=120) as stream:
        install(stream, target, digest)


def sources(task, download):
    expected = {BASE / name: value for name, value in SOURCE[task].items()}
    for file, digest in expected.items():
        if file.suffix != ".pt":
            fetch(file, digest, download)
    if task == "FEMNIST":
        needed = {p.name: p for p in expected if p.suffix == ".pt" and not p.exists()}
        if needed:
            with tarfile.open(BASE / "raw/femnist/femnist.tar.gz", "r|gz") as archive:
                for entry in archive:
                    if entry.name in needed and entry.isfile():
                        path = needed.pop(entry.name)
                        with archive.extractfile(entry) as stream:
                            install(stream, path, expected[path])
            check(not needed, "Incomplete FEMNIST archive")
    if task.startswith("CIFAR"):
        fetch(CACHE / "resnet18-f37072fd.pth", WEIGHTS, download)


def hundred(src, fit):
    import torch
    import torchvision as tv

    def construct(out):
        images = read(src, "x")
        model = tv.models.resnet18(weights=None)
        model.load_state_dict(
            torch.load(CACHE / "resnet18-f37072fd.pth", map_location="cpu", weights_only=True)
        )
        model.fc = torch.nn.Identity()
        model.eval().requires_grad_(False).cuda()
        transform = tv.models.ResNet18_Weights.IMAGENET1K_V1.transforms()
        z = np.empty((len(images), 512), np.float32)
        with torch.inference_mode():
            for i in range(0, len(images), 128):
                x = torch.from_numpy(images[i : i + 128].copy()).cuda()
                z[i : i + 128] = model(transform(x)).cpu().numpy()
        mean, scale, axes, retained = features._pca(z[fit].astype("float64"), 128)
        x = (((z - mean) / scale) @ axes).astype("float32")
        check(x.shape == (50000, 128) and np.isfinite(x).all(), "CIFAR-100 features")
        save(out, fit=fit, x=x, mean=mean, scale=scale, axes=axes)
        return dict(
            raw=src.name,
            fit_hash=arr_sha(fit),
            fit_role="public_fit",
            pca=128,
            fit_rows=len(fit),
            variance_ratio=retained,
            weights=WEIGHTS,
            torch=torch.__version__,
            torchvision=tv.__version__,
        )

    key = signature(
        [
            src.name,
            WEIGHTS,
            arr_sha(fit),
            sha(Path(__file__)),
            sha(Path(features.__file__)),
            torch.__version__,
            tv.__version__,
        ]
    )
    return build("fit-CIFAR-100-" + key[:20], construct, verify=True)[0]


def prepare(task, download):
    sources(task, download)
    if task.startswith("CIFAR"):
        import torch

        check(torch.cuda.is_available(), "CIFAR preparation requires CUDA")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    src, _ = raw(task)
    fit = split.public_ids(src, task, read(src, "pool"))[0]
    check(arr_sha(fit) == FIT[task], "public fit identity mismatch")
    index = {"raw": src.name}
    if task == "CIFAR-100":
        index["128"] = hundred(src, fit).name
    else:
        network = {"Adult": "logistic", "CIFAR-10": "ridge128", "FEMNIST": "ridge32"}[task]
        folder, meta = features.features(src, task, fit, network, verify=True)
        index[str(meta["pca"])] = folder.name
        if task == "CIFAR-10":
            index["0"] = features.features(src, task, fit, "standard", verify=True)[0].name
    with tempfile.TemporaryDirectory(dir=CACHE) as td:
        path = Path(td) / (task + ".json")
        path.write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
        os.replace(path, CACHE / path.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for task in dict.fromkeys(args.tasks):
        if not args.check:
            prepare(task, args.download)
        src, feat, _, _, fit, val, _ = _source(task)
        if task.startswith("CIFAR"):
            check(sha(CACHE / "resnet18-f37072fd.pth") == WEIGHTS, "ResNet-18 weights")
        if task == "CIFAR-10":
            _public(task, "standard")
        print(task, "ready", src.name, feat.name, len(fit), len(val), flush=True)


if __name__ == "__main__":
    main()
