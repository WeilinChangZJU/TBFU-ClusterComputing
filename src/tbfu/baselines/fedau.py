import hashlib
import numpy as np
import torch
from fv4.plan import readcfg

_cfg = readcfg()["fixed"]["baselines"]["FedAU"]
P = dict(arms={"FedAU": _cfg["main_weight"]}, gamma=_cfg["gamma"], aux_decay=_cfg["aux_decay"])


def ranks(t, s, plan, n, k):
    out = np.zeros((len(plan), len(plan[0]), n), dtype=np.uint8)
    if k > 1:
        for r, clients in enumerate(plan):
            for j, i in enumerate(clients):
                domain = f"H09-FedAU-v1|{t}|{s}|{r}|{i}".encode("ascii")
                seed = int.from_bytes(hashlib.sha256(domain).digest(), "big")
                out[r, j] = np.random.default_rng(seed).integers(k - 1, size=n, dtype=np.uint8)
    return out


def wrong_labels(labels, rank):
    if labels.shape[-1] == 1:
        return 1.0 - labels
    target = labels.argmax(2)
    wrong = rank + (rank >= target).long()
    return (wrong[:, :, None] == torch.arange(labels.shape[-1], device=labels.device)).to(labels.dtype)


def update_aux(broadcast, old, x, y, rank, eta):
    a = (1.0 - P["gamma"]) * broadcast + P["gamma"] * old
    wrong = wrong_labels(y, rank)
    z = x @ a
    pred = torch.sigmoid(z) if z.shape[-1] == 1 else z.softmax(dim=-1)
    grad = x.mT @ (pred - wrong) / x.size(1)
    return a - eta * (grad + P["aux_decay"] * a)


def mix(main, aux):
    alpha = P["arms"]["FedAU"]
    return {
        "FedAU": alpha * main + (1.0 - alpha) * aux,
        "FedAU-code": (1.0 - alpha) * main + alpha * aux,
        "Unchanged": main.clone(),
    }
