import json
from functools import lru_cache

import numpy as np

from tbfu.datasets import split
from tbfu.datasets.raw import CACHE, SOURCE, arr_sha, check, read, sha

SPEC = {
    "Adult": (100, 256, 109, 1, 0.03),
    "CIFAR-10": (100, 400, 129, 10, 0.01),
    "FEMNIST": (200, 96, 33, 62, 0.01),
    "CIFAR-100": (100, 400, 129, 100, 0.01),
}
TASKS = tuple(SPEC)
FIT = {
    "Adult": "987684253d1de27045a848b09eae5865dd26c5ceed27c684b719559f9e515f2a",
    "CIFAR-10": "53e0fb9be3852930ea2ae96c9ee815c51620c78910e1d39f7cb3265828e4fc9c",
    "FEMNIST": "8f28db0b75a17b6c48c83e2ab3b48cfd00f26ae7cca08dd485541cb9c12fc5e1",
    "CIFAR-100": "f56896b01a241705514c21e112bcf55047983bd18c38a69d906d41679fe8d2a9",
}


def _manifest(directory):
    path = directory / "manifest.json"
    check(sha(path) == (directory / "manifest.sha256").read_text().strip(), "cache manifest")
    meta = json.loads(path.read_bytes())
    check(meta["version"] == directory.name, "cache version")
    return meta


def _verify(path, names):
    meta = _manifest(path)
    for name in names:
        f = name + ".npy"
        check(sha(path / f) == meta["files"][f]["sha256"], "cache mismatch " + f)
    return meta


def _locate(task, kind):
    index = CACHE / (task + ".json")
    if index.exists():
        name = json.loads(index.read_bytes())[kind]
        check((CACHE / name).parent == CACHE, "invalid cache path")
        return CACHE / name
    prefix = "raw" if kind == "raw" else "fit"
    hits = []
    for m in CACHE.glob(f"{prefix}-{task}-*/manifest.json"):
        meta = _manifest(m.parent)
        if kind == "raw":
            if {k: v["sha256"] for k, v in meta["sources"].items()} == SOURCE[task]:
                hits.append(m.parent)
        elif meta.get("fit_hash") == FIT[task] and meta["pca"] == int(kind):
            hits.append(m.parent)
    check(len(hits) == 1, f"Missing or ambiguous {task} cache. Run python prepare.py")
    return hits[0]


@lru_cache(maxsize=4)
def _public_roles(task):
    src = _locate(task, "raw")
    meta = _verify(src, ["group", "pool", "y"] + (["author"] if task == "FEMNIST" else []))
    check({k: v["sha256"] for k, v in meta["sources"].items()} == SOURCE[task], "source digest")
    fit, val, eligible = split.public_ids(src, task, read(src, "pool"))
    check(arr_sha(fit) == FIT[task], "public fit split mismatch")
    for field in ("group", "author") if task == "FEMNIST" else ("group",):
        data = read(src, field)
        sets = [np.unique(data[ids]) for ids in (fit, val, eligible)]
        check(sum(map(len, sets)) == len(np.unique(np.concatenate(sets))), "role overlap")
    return src, read(src, "group"), fit, val, eligible


@lru_cache(maxsize=5)
def _public(task, network):
    src, _, fit, _, _ = _public_roles(task)
    k = {"ridge32": 32, "ridge128": 128}.get(network, 0)
    feat = _locate(task, str(k))
    fields = ["fit", "mean", "scale"]
    if k:
        fields.extend(["axes", "x"])
    elif task == "Adult":
        fields.extend(["median", "x"])
    else:
        _verify(src, ["x"])
    meta = _verify(feat, fields)
    check(
        meta["raw"] == src.name
        and meta["pca"] == k
        and meta["fit_hash"] == FIT[task]
        and meta["fit_role"] == "public_fit"
        and np.array_equal(fit, read(feat, "fit")),
        "feature identity mismatch",
    )
    return feat, meta


@lru_cache(maxsize=4)
def _source(task):
    src, groups, fit, val, eligible = _public_roles(task)
    network = {"Adult": "logistic", "FEMNIST": "ridge32"}.get(task, "ridge128")
    feat, _ = _public(task, network)
    y = read(src, "y")
    check(read(feat, "x").shape == (len(y), SPEC[task][2] - 1), "feature shape")
    return src, feat, groups, y, fit, val, eligible


@lru_cache(maxsize=3)
def _eval_source(task):
    src, _, group, y, fit, val, eligible = _source(task)
    counts = np.bincount(y[eligible])
    quota = split.largest(25600 if task == "Adult" else 40000, counts)
    namespace = "H03" if task == "CIFAR-100" else "FV1-P20-01"
    train, held = split.allocate(
        eligible,
        y,
        group,
        np.stack([quota, counts - quota], 1),
        split.rng(task, namespace, 0, 9001, "partition", "holdout"),
    )
    check(np.array_equal(np.sort(np.concatenate([train, held])), np.sort(eligible)), "pool mismatch")
    return src, group, y, fit, val, train, held


def _c100_roles():
    return _eval_source("CIFAR-100")[5:]


def _writer_rows(src, groups, ids):
    writer = read(src, "author")
    rows = np.sort(ids[np.unique(groups[ids], return_index=True)[1]])
    rows = rows[np.argsort(writer[rows], kind="stable")]
    owners, first = np.unique(writer[rows], return_index=True)
    return dict(zip(map(int, owners), np.split(rows, first[1:]), strict=True))
