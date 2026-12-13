import math
import torch


def importance(x, y, w):
    if not (
        x.ndim == y.ndim == 3
        and x.shape[:2] == y.shape[:2]
        and (w.shape == (x.shape[2], y.shape[2]))
        and (x.dtype == y.dtype == w.dtype == torch.float64)
        and (x.device == y.device == w.device)
        and (x.size(1) > 0)
    ):
        raise ValueError("FP64 head tensors")
    score = x @ w
    p = score.sigmoid() if w.shape[1] == 1 else score.softmax(-1)
    values = x.square().transpose(1, 2) @ (p - y).square() / x.shape[1]
    if not torch.isfinite(values).all() or (values < 0).any():
        raise ArithmeticError("invalid importance")
    return values.contiguous()


def global_mean(values, sizes):
    if (
        len(values) != len(sizes)
        or min(sizes) <= 0
        or values.ndim != 3
        or any((not isinstance(n, int) for n in sizes))
    ):
        raise ValueError("positive client sizes")
    weights = values.new_tensor(sizes)
    return (values * weights[:, None, None]).sum(0) / sum(sizes)


def apply(w, local, total, params):
    if not (w.shape == local.shape == total.shape and w.dtype == local.dtype == total.dtype == torch.float64):
        raise ValueError("importance layout")
    if params is None:
        return (w.clone(), torch.zeros_like(w, dtype=torch.bool))
    alpha, lam = map(float, params)
    if not (0 <= alpha < math.inf and 0 <= lam < math.inf):
        raise ValueError("invalid SSD parameters")
    active = local > alpha * total
    denominator = torch.where(active, local, torch.ones_like(local))
    multiplier = (lam * total / denominator).clamp_max(1.0)
    return (torch.where(active, w * multiplier, w), active)
