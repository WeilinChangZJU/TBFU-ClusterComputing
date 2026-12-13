from functools import lru_cache
import numpy as np
from . import inputs
from tbfu.config import seed
from tbfu.datasets import split
from tbfu.datasets.raw import arr_sha, check, read

DEV_SEEDS = tuple(range(9911, 9916))
FORMAL_SEEDS = tuple(range(1001, 1011))
VERSION = "FV1-H07-role-v1"
HISTORICAL_WRITERS = (*range(9801, 9807), *range(9881, 9886))
SOURCE = {
    "Adult": (
        "b8fdaf50989f456175baa50f4cd5f7ed39f61b07068ddbc43e68a04dfa5e5fab",
        "15cc69af02623a6d9f2663ff61e8633d89edda243b9875bc26ee6e047cffc290",
    ),
    "CIFAR-10": (
        "b54a39d6933e5af76f0fefc61c757dffff3d8539b1c4a2a2d91a65d9cfec3b9d",
        "efd88f2da8781b3c41c989cf17a16cb228379ade3ad99ef41a3f276fcdaae1f1",
    ),
    "CIFAR-100": (
        "caed1a0a9e247806d8349cf4b022d622c5eeecb501dd55bbde4a00a1e2dab379",
        "fb33bd7ae47aef66cb7c8c6b0cd5ed1f14a2af01cd942f86dbcafa616697a5e6",
    ),
    "FEMNIST": ("beb07d2539a782633d14b3431b622fc44a6b008d889760c3bd933e5861136e1d", None),
}


def _disjoint(blocks, group):
    ids = np.concatenate(blocks)
    check(len(np.unique(ids)) == len(ids), "duplicated sample identity")
    check(
        sum((len(np.unique(group[b])) for b in blocks)) == len(np.unique(group[ids])),
        "sample group crosses roles or owners",
    )


@lru_cache(maxsize=3)
def _pooled(task):
    _, _, group, y, fit, va, _ = inputs._source(task)
    train, pilot = inputs._c100_roles() if task == "CIFAR-100" else inputs._eval_source(task)[5:]
    check((arr_sha(train), arr_sha(pilot)) == SOURCE[task], "historical role fingerprints changed")
    totals = np.bincount(y[pilot])
    dev_counts = split.largest(len(pilot) // 2, totals)
    q = np.stack((dev_counts, totals - dev_counts), axis=1)
    dev, confirm = split.allocate(pilot, y, group, q, split.rng(task, VERSION, 0, 0, "held", "role"))
    check(
        np.array_equal(np.sort(np.concatenate((dev, confirm))), np.sort(pilot))
        and np.array_equal(split.histogram([dev, confirm], y, len(q)), q.T),
        "invalid role division",
    )
    _disjoint([fit, va, train, dev, confirm], group)
    return (train, dev, confirm)


@lru_cache(maxsize=1)
def _writer_pools():
    src, _, group, _, fit, va, eligible = inputs._source("FEMNIST")
    check(arr_sha(eligible) == SOURCE["FEMNIST"][0], "writer candidate pool changed")
    writers = inputs._writer_rows(src, group, eligible)
    candidates = [i for i, v in writers.items() if len(v) >= 112]
    seen = set()
    for old in HISTORICAL_WRITERS:
        gen = np.random.default_rng(seed("H03", "writers", old))
        seen.update(gen.choice(candidates, 200, replace=False).tolist())
    dev = sorted(seen)
    confirm = sorted(set(candidates) - seen)
    check(
        (len(candidates), len(dev), len(confirm)) == (3209, 1600, 1609)
        and (not set(dev).intersection(confirm)),
        "writer pools changed",
    )
    author = read(src, "author")
    check(
        not set(candidates).intersection(np.unique(author[np.concatenate((fit, va))]).tolist()),
        "public writer assigned to a client",
    )
    combined = [writers[i] for i in candidates]
    _disjoint([fit, va, *combined], group)
    check(all((bool((author[writers[i]] == i).all()) for i in candidates)), "sample ownership")
    return (writers, dev, confirm)
