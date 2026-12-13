import numpy as np
import torch
from .datasets import split
from .datasets.features import materialize
from .datasets.raw import read, check


def _tensors(src, feat, ids, test=False):
    x = materialize(src, feat, "tx" if test else "x", ids)
    y = read(src, "ty" if test else "y")[ids]
    return (torch.from_numpy(x), torch.from_numpy(y.astype(np.int64, copy=False)))


def _hist_meta(parts, labels, k):
    hist = split.histogram(parts, labels, k)
    sizes = hist.sum(axis=1)
    check(sizes.min() > 0, "empty client")
    p = hist / sizes[:, None]
    pop = hist.sum(axis=0, keepdims=True) / sizes.sum()
    mid = (p + pop) * 0.5

    def kl(x):
        positive = np.where(x > 0, x, 1)
        return (x * np.log2(positive / np.where(mid > 0, mid, 1))).sum(axis=1)

    return (
        hist,
        {
            "label_counts": hist.tolist(),
            "client_sizes": sizes.tolist(),
            "covered_classes": (hist > 0).sum(axis=1).tolist(),
            "js_bits": ((kl(p) + kl(pop)) * 0.5).tolist(),
            "size_quantiles": np.quantile(sizes, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).tolist(),
        },
    )
