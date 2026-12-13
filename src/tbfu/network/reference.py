import torch
from .core import root, nrm


def first_seen(rows, c):
    return next((j for j, r in enumerate(rows) if c in r))


def full_replay(loc, b, plan, c, robust, start=0, state=None):
    assert b.blocked == c
    w = loc.theta.clone() if state is None else state.clone()
    for t in range(start, len(plan)):
        ids = tuple((i for i in plan[t] if i != c))
        u = b(w, ids, t)
        w = root(w, u) if robust else w + u.mean(0)
    if not torch.isfinite(w).all():
        raise FloatingPointError("retained replay")
    return w


def measure_layers(loc, w):
    d = {}
    j = 0
    for name, shape, n in loc.sizes:
        d[name] = nrm((w - loc.theta)[j : j + n])
        j += n
    assert j == 268650 and min(d.values()) > 0
    return d
