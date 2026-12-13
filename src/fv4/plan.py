from pathlib import Path
import json, hashlib

ROOT = Path(__file__).resolve().parents[2]
import os

PROJ = ROOT / "src"
PARAM = ROOT / "config" / "experiment.json"
OUT = Path(os.environ.get("TBFU_WORK", ROOT / "work")).resolve()
RUNS = OUT / "runs"
STAGES = ("fixed", "avg", "fats", "aux", "coop", "ablation", "sensitivity", "fault", "scale", "network")
TASKS = ("Adult", "CIFAR-10", "FEMNIST", "CIFAR-100")


def readcfg():
    c = json.loads(PARAM.read_bytes())
    assert c["seeds"]["primary"] == list(range(1001, 1011))
    assert c["seeds"]["secondary"] == list(range(1001, 1006))
    assert c["fixed"]["initial_rounds"] == c["network"]["rounds"] == 200
    assert [r["task"] for r in c["fixed"]["tasks"]] == list(TASKS)
    assert len(c["fixed"]["external_baselines"]) == 8
    return c


def jobs(smoke):
    cfg = readcfg()
    for st in STAGES:
        seeds = (
            [9911] if smoke else cfg["seeds"]["primary" if st in ("fixed", "avg", "fats") else "secondary"]
        )
        for seed in seeds:
            for spec in cfg["fixed"]["tasks"]:
                task = spec["task"]
                if st in ("network", "scale") and task != "CIFAR-10":
                    continue
                if st == "coop" and task == "Adult":
                    continue
                if st == "fats":
                    NK = [(250, 1)]
                elif st == "network":
                    NK = [(100, 20)]
                elif st == "scale":
                    NK = sorted({(n, k) for n in (100, 200, 400, 800) for k in (5, n // 20)})
                else:
                    NK = [(spec["clients"], 5)]
                for n, k in NK:
                    for mode in ("iid", "skew03"):
                        yield dict(
                            stage=st,
                            task=task,
                            seed=seed,
                            mode=mode,
                            N=n,
                            K=k,
                            rounds=(4 if st == "network" else 12) if smoke else 200,
                            smoke=smoke,
                        )


def key(j):
    return "{stage}_{seed}_{task}_{mode}_N{N}_K{K}".format(**j)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def setup():
    import os, torch

    if (
        not __debug__
        or not torch.cuda.is_available()
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise RuntimeError("CUDA, deterministic cuBLAS and Python assertions are required")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("select one visible GPU")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    q = torch.arange(16, device="cuda", dtype=torch.float64).reshape(4, 4)
    assert (q @ q).sum().item() == 3920
    return dict(cuda=torch.version.cuda, torch=str(torch.__version__), gpu=torch.cuda.get_device_name())


def execute(ctx):
    import torch, numpy as np, random, importlib

    seed = ctx.key("process", ctx.stage)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    target = (
        "network"
        if ctx.stage == "network"
        else "peers"
        if ctx.stage in ("avg", "aux", "coop", "fats")
        else "fixed"
    )
    mod = importlib.import_module("fv4." + target)
    mod.run(ctx)
    torch.cuda.synchronize()
