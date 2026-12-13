import json, hashlib

TASKS = {"Adult": 2, "FEMNIST": 62, "CIFAR-10": 10, "CIFAR-100": 100}


def canonical(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(x):
    return hashlib.sha256(x if isinstance(x, bytes) else canonical(x)).hexdigest()


def seed(*parts):
    return int(digest(parts)[:16], 16) & (1 << 63) - 1


def tensor_hash(t):
    return digest(t.detach().cpu().contiguous().numpy().tobytes())


def cuda(seed_value=9001):
    import os, torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA training is required")
    if os.getenv("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
    torch.manual_seed(seed_value)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.is_autocast_enabled("cuda") or torch.get_default_dtype() != torch.float32:
        raise RuntimeError("Unexpected arithmetic configuration")
    return torch.cuda.get_device_name()
