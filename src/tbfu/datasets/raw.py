import fcntl
import hashlib
import json
import os
import pickle
import pickletools
import tarfile
import tempfile
import zipfile
from pathlib import Path
import numpy as np

WORK = Path(os.environ.get("TBFU_WORK", Path(__file__).resolve().parents[3] / "work")).resolve()
BASE = Path(os.environ.get("TBFU_RAW_DIR", WORK / "raw"))
CACHE = Path(os.environ.get("TBFU_DATA_CACHE", WORK / "cache"))
SOURCE = {
    "Adult": {
        "raw/adult/adult.data": "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
        "raw/adult/adult.test": "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05",
    },
    "CIFAR-10": {
        "torchvision/cifar-10-python.tar.gz": "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
    },
    "CIFAR-100": {
        "torchvision/cifar-100-python.tar.gz": "85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7"
    },
    "FEMNIST": {
        "raw/femnist/femnist.tar.gz": "2203fdccd93b42d54738d934ec93bc20369e5fc95c4ebe10a43fa40936a2a36b",
        "raw/femnist/source/femnist_train.pt": "e76f8717d0170ce7c0a10516e0993b38c2ab2a9a43fe0506987ce97d84418956",
        "raw/femnist/source/femnist_test.pt": "9bfa8a88ad2feb8be9e574934d55f79a7a4fba09e7308924ecc5e4ebe825e7e1",
        "raw/femnist/source/femnist_user_keys.pt": "42780ef9cf04d3a366161c70c8fa077cd8d4e5dfe6c3a67fd2d709180a0aae9d",
    },
}
EXPECTED = {
    "Adult": (32561, 16281, 28, 2, 32531, 32509, 16255, 2),
    "CIFAR-10": (50000, 10000, 0, 0, 50000, 50000, 10000, 10),
    "CIFAR-100": (50000, 10000, 10, 18, 49972, 49967, 9990, 100),
    "FEMNIST": (654281, 163570, 1087, 2, 653192, 650814, 162483, 62),
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def signature(obj):
    return hashlib.sha256(
        json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def arr_sha(arr):
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256(signature([a.dtype.str, a.shape, "C"]).encode())
    h.update(a.view(np.uint8))
    return h.hexdigest()


def build(key, prepare, verify=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / key
    with (CACHE / (key + ".lock")).open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if not dest.exists():
            with tempfile.TemporaryDirectory(prefix=key + ".", dir=CACHE) as tmp:
                path = Path(tmp)
                meta = prepare(path)
                files = {
                    p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
                    for p in sorted(path.glob("*"))
                    if p.is_file()
                }
                doc = {"version": key, "files": files, **meta}
                (path / "manifest.json").write_text(json.dumps(doc, sort_keys=True, allow_nan=False))
                (path / "manifest.sha256").write_text(sha(path / "manifest.json"))
                for p in path.iterdir():
                    p.chmod(292)
                path.rename(dest)
        check(sha(dest / "manifest.json") == (dest / "manifest.sha256").read_text(), "cache manifest")
        manifest = json.loads((dest / "manifest.json").read_text())
        check(manifest["version"] == key, "cache version")
        for name, expected in manifest["files"].items():
            p = dest / name
            check(
                p.stat().st_size == expected["bytes"] and (not verify or sha(p) == expected["sha256"]),
                f"invalid cache {p}",
            )
    return (dest, manifest)


def save(path, **arrays):
    for k, v in arrays.items():
        np.save(path / (k + ".npy"), v, allow_pickle=False)


def read(path, key):
    return np.load(path / (key + ".npy"), mmap_mode="r", allow_pickle=False)


def _adult(file):
    x, y, fp, lines = ([], [], [], [])
    for num, line in enumerate(file.read_text("ascii").splitlines(), 1):
        if not line.strip() or line.startswith("|"):
            continue
        *row, label = [s.strip() for s in line.strip().rstrip(".").split(",")]
        check(len(row) == 14 and label in {"<=50K", ">50K"}, "Adult record")
        fp.append(bytes.fromhex(signature(row)))
        x.append(row)
        y.append(int(label == ">50K"))
        lines.append(num)
    return (np.asarray(x, dtype="S"), np.asarray(y), np.asarray(fp, "V32"), np.array(lines))


def _cifar(file, task):
    small = task == "CIFAR-10"
    prefix = "cifar-10-batches-py/" if small else "cifar-100-python/"
    train = [f"data_batch_{i}" for i in range(1, 6)] if small else ["train"]
    test = "test_batch" if small else "test"
    blocks = {}
    with tarfile.open(file, "r|gz") as archive:
        for entry in archive:
            if entry.name in [prefix + name for name in train + [test]]:
                with archive.extractfile(entry) as stream:
                    obj = pickle.load(stream, encoding="bytes")
                a = obj[b"data"]
                check(a.dtype == np.uint8 and a.shape[1:] == (3072,), "CIFAR pixels")
                blocks[entry.name] = (a, obj[b"labels" if small else b"fine_labels"])
    for items in (train, [test]):
        pixels, labels = zip(*(blocks[prefix + s] for s in items))
        yield (np.concatenate(pixels).reshape(-1, 3, 32, 32), np.concatenate(labels))


def _writer(path, n):
    out = np.empty((n, 784), dtype="<f4")
    with zipfile.ZipFile(path) as archive:
        (item,) = [p for p in archive.infolist() if p.filename.endswith("/data.pkl")]
        check(item.compress_type == zipfile.ZIP_STORED, "FEMNIST compression")
        with archive.open(item) as fd:
            check(fd.read(6) == b"\x80\x02]q\x00(", "FEMNIST header")
            for first in (0, 255, *range(1000, n, 1000)):
                stop = min(n, 255 if first == 0 else (first // 1000 + 1) * 1000)
                if first >= 1000:
                    check(fd.read(2) == b"e(", "FEMNIST block")
                prefix = 4 if first == 0 else 7
                stride = prefix + 784 * 9 + 1
                block = fd.read(stride * (stop - first))
                shape = (stop - first, 784)
                codes = np.ndarray(shape, "u1", block, prefix, (stride, 9))
                check((codes == ord("G")).all(), "FEMNIST pixel encoding")
                out[first:stop] = np.ndarray(shape, ">f8", block, prefix + 1, (stride, 9))
            check(fd.read(1) == b"e", "FEMNIST pixels")
            tail = fd.read(16 * 1024**2)
            check(not fd.read(1), "FEMNIST metadata length")
    vals, memo = ([], {})
    for op, arg, _ in pickletools.genops(tail):
        if op.name in ("BININT1", "BINUNICODE"):
            vals.append(arg)
        elif op.name == "LONG_BINPUT":
            if vals:
                memo[arg] = vals[-1]
        elif op.name == "LONG_BINGET":
            vals.append(memo[arg])
        elif op.name not in ("EMPTY_LIST", "MARK", "APPENDS", "TUPLE3", "STOP"):
            raise ValueError(op.name)
    check(len(vals) == 2 * n and out.min() >= 0 and (out.max() <= 1), "FEMNIST dimensions/range")
    return (out.reshape(-1, 1, 28, 28), np.array(vals[:n]), np.asarray(vals[n:], dtype="S"))


def _pixel_hash(x):
    return np.fromiter((hashlib.sha256(row).digest() for row in x), dtype="V32", count=len(x))


def isolation(train_digest, test_digest):
    both = np.concatenate((train_digest, test_digest))
    _, inverse, counts = np.unique(both, return_inverse=True, return_counts=True)
    a, b = np.split(inverse, [len(train_digest)])
    train_counts = np.bincount(a, minlength=len(counts))
    return (a, b, train_counts[a] != counts[a], train_counts[b] == 0, counts)


def _create(out, task, stats):
    for name, digest in SOURCE[task].items():
        check(sha(BASE / name) == digest, f"unrecognized source {name}")
    n, m, *_, classes = EXPECTED[task]
    src = [BASE / name for name in SOURCE[task]]
    author = None
    if task == "Adult":
        x, y, digest, lines = _adult(src[0])
        z, t, test_digest, test_lines = _adult(src[1])
        save(out, lines=lines, test_lines=test_lines)
    elif task == "FEMNIST":
        x, y, w = _writer(src[1], n)
        z, t, v = _writer(src[2], m)
        writers, author = np.unique(w, return_inverse=True)
        check(len(writers) == 3597 and np.array_equal(writers, np.unique(v)), "writer roster")
        save(out, author=author, test_author=np.searchsorted(writers, v), writers=writers)
    else:
        (x, y), (z, t) = _cifar(src[0], task)
    if task != "Adult":
        digest, test_digest = (_pixel_hash(x), _pixel_hash(z))
    a, b, cross, clean, counts = isolation(digest, test_digest)
    pool = np.flatnonzero(~cross)
    _, first, inverse = np.unique(a[pool], return_index=True, return_inverse=True)
    ref = pool[first[inverse]]
    bad = y[pool] != y[ref]
    if author is not None:
        bad |= author[pool] != author[ref]
    extra = np.isin(a, a[pool[bad]])
    keep = ~(cross | extra)
    retained = np.flatnonzero(keep)
    unique = np.sort(retained[np.unique(a[retained], return_index=True)[1]])
    actual = (
        len(x),
        len(z),
        int(cross.sum()),
        int(extra.sum()),
        len(retained),
        len(unique),
        int(clean.sum()),
        classes,
    )
    check(actual == EXPECTED[task], f"isolation mismatch {actual}")
    for labels in (y[retained], t):
        check(np.array_equal(np.unique(labels), np.arange(classes)), "label range")
    if author is not None:
        sizes = np.bincount(author[retained])
        check((sizes.min(), sizes.max()) == (16, 474), "writer sizes")
    save(
        out,
        x=x,
        y=y,
        tx=z,
        ty=t,
        group=a,
        test_group=b,
        fingerprint=digest,
        test_fingerprint=test_digest,
        pool=retained,
        unique_pool=unique,
        cross=np.flatnonzero(cross),
        extra=np.flatnonzero(extra),
        member=keep & (counts[a] == 1),
        clean=clean,
        nonmember=clean & (counts[b] == 1),
    )
    fields = (
        "train",
        "test",
        "train_test_match",
        "extra_excluded",
        "pool",
        "unique_pool",
        "clean_test",
        "classes",
    )
    return {"counts": dict(zip(fields, actual)), "sources": stats, "code": sha(Path(__file__))}


def raw(task, *, verify=False):
    stats = {
        key: {
            "sha256": val,
            "bytes": (BASE / key).stat().st_size,
            "mtime_ns": (BASE / key).stat().st_mtime_ns,
        }
        for key, val in SOURCE[task].items()
    }
    key = "raw-" + task + "-" + signature([sha(Path(__file__)), np.__version__, SOURCE[task]])[:20]
    path, manifest = build(key, lambda p: _create(p, task, stats), verify)
    if verify or manifest["sources"] != stats:
        for name, expected in SOURCE[task].items():
            check(sha(BASE / name) == expected, f"source changed {name}")
    return (path, manifest)
