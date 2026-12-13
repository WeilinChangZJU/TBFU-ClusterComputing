import numpy as np
from .raw import check, read, signature


def rng(task, part, n, seed, stream, *purpose):
    key = ["FV1-P01", task, part, n, seed, stream, *purpose]
    return np.random.default_rng(int(signature(key)[:16], 16) & (1 << 63) - 1)


def largest(total, weights):
    w = np.asarray(weights)
    check(np.all(w >= 0) and w.sum() > 0, "empty quota support")
    if w.dtype.kind in "iu":
        counts, fraction = np.divmod(w.astype(np.int64) * int(total), int(w.sum()))
    else:
        exact = total * w / w.sum()
        counts = np.floor(exact).astype(np.int64)
        fraction = exact - counts
    counts[np.argsort(-fraction, kind="stable")[: int(total - counts.sum())]] += 1
    return counts


def _repeats(ids, group):
    g = group[ids]
    _, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
    repeated = ids[counts[inv] > 1]
    if not len(repeated):
        return []
    ordered = repeated[np.argsort(group[repeated], kind="stable")]
    return np.split(ordered, np.flatnonzero(np.diff(group[ordered])) + 1)


def allocate(ids, labels, group, quotas, gen):
    ids = np.sort(np.asarray(ids, dtype=np.int64))
    q = np.array(quotas, dtype=np.int64, copy=True)
    num_labels, clients = q.shape
    classes = labels[ids]
    check(
        np.array_equal(np.bincount(classes, minlength=num_labels), q.sum(axis=1)) and (q >= 0).all(),
        "quota margins",
    )
    chunks = [[] for _ in range(clients)]
    for block in sorted(_repeats(ids, group), key=lambda b: (-len(b), int(b[0]))):
        need = np.bincount(labels[block], minlength=num_labels)
        valid = np.flatnonzero((q >= need[:, None]).all(axis=0))
        check(len(valid), f"whole group {block.tolist()} infeasible")
        dest = valid[(need @ q[:, valid]).argmax()]
        q[:, dest] -= need
        chunks[dest].extend(block)
    placed = [i for chunk in chunks for i in chunk]
    if placed:
        ids = ids[~np.isin(ids, placed)]
        classes = labels[ids]
    parts = [[] for _ in range(clients)]
    for cls in range(num_labels):
        order = gen.permutation(ids[classes == cls])
        ends = q[cls].cumsum()
        for j in np.flatnonzero(q[cls]):
            parts[j].append(order[ends[j] - q[cls, j] : ends[j]])
    return [
        gen.permutation(np.concatenate([np.array(chunk, dtype=np.int64), *blocks]))
        for chunk, blocks in zip(chunks, parts)
    ]


def public_ids(src, task, pool):
    gen = rng(task, "public", 0, 9001, "public", "roles")
    if task == "FEMNIST":
        w = read(src, "author")
        order = gen.permutation(np.unique(w[pool]))
        return [pool[np.isin(w[pool], people)] for people in np.split(order, [100, 150])]
    n = 1627 if task == "Adult" else 2500
    y = read(src, "y")
    sizes = np.bincount(y[pool])
    fit = largest(n, sizes)
    val = largest(n, sizes - fit)
    return allocate(pool, y, read(src, "group"), np.stack((fit, val, sizes - fit - val), 1), gen)


def ipf(rows, cols, prior):
    from scipy import sparse
    from scipy.optimize import linprog

    a = np.array(prior, dtype=np.float64, copy=True)
    r, c = a.shape
    for _ in range(5000):
        a *= (rows / a.sum(axis=1))[:, None]
        a *= cols / np.where(a.sum(axis=0) > 0, a.sum(axis=0), 1)
        if abs(a.sum(axis=1) - rows).max() < 1e-09:
            break
    else:
        raise ValueError("joint IPF did not converge")
    base = np.floor(a).astype(np.int64)
    rhs = np.r_[rows - base.sum(axis=1), cols - base.sum(axis=0)]
    incidence = sparse.vstack(
        [sparse.kron(sparse.eye(r), np.ones((1, c))), sparse.kron(np.ones((1, r)), sparse.eye(c))]
    )
    opt = linprog((base - a).ravel(), A_eq=incidence, b_eq=rhs, bounds=(0, 1), method="highs-ds")
    check(opt.success and np.max(abs(opt.x - opt.x.round())) < 1e-07, "integer balancing")
    q = base + opt.x.round().astype(int).reshape(r, c)
    check(np.array_equal(q.sum(axis=0), cols) and np.array_equal(q.sum(axis=1), rows), "IPF margins")
    return (q, float(abs(q - a).max()))


def repair(parts, group):
    moves = []
    for i, block in enumerate(parts):
        if len(block):
            continue
        for j in sorted(range(len(parts)), key=lambda k: (-len(parts[k]), k)):
            ids = parts[j]
            if len(ids) < 2:
                continue
            _, first, inv, size = np.unique(
                group[ids], return_counts=True, return_index=True, return_inverse=True
            )
            if len(size) == 1:
                continue
            target = np.lexsort((ids[first], size))[0]
            parts[j], parts[i] = (ids[inv != target], ids[inv == target])
            moves.append({"donor": j, "receiver": i, "ids": parts[i].tolist()})
            break
        check(len(parts[i]), "no donor with transferable group")
    return moves


def federated(src, task, partition, n, seed, variant, eligible):
    y, g = (read(src, "y"), read(src, "group"))
    counts = np.bincount(y[eligible])
    zero = np.zeros_like(y)
    meta = {"repairs": []}

    def stream(purpose, *suffix):
        return rng(task, partition, n, seed, "partition", purpose, *suffix)

    if task == "FEMNIST":
        check(partition in ("writer", "writer_quantity_1"), "writer partition")
        w = read(src, "author")
        writers = stream("writers").choice(np.unique(w[eligible]), n, replace=False)
        indices = eligible[np.argsort(w[eligible], kind="stable")]
        ptr = np.searchsorted(w[indices], np.arange(len(read(src, "writers")) + 1))
        parts = [indices[ptr[k] : ptr[k + 1]] for k in writers]
        meta["writers"] = read(src, "writers")[writers].astype(str).tolist()
        meta["writer_numbers"] = writers.tolist()
        meta["original_sizes"] = [len(block) for block in parts]
        if partition == "writer_quantity_1" or variant == "writer_quantity_availability":
            for j, block in enumerate(parts):
                gen = stream("thinning", j)
                count = max(1, int(len(block) * np.exp(min(0, gen.normal()))))
                if count < len(block):
                    parts[j] = allocate(block, zero, g, [[count, len(block) - count]], gen)[0]
        return (parts, meta)
    if partition == "iid" or partition.startswith("balanced_"):
        if partition == "iid":
            sizes = largest(len(eligible), np.ones(n, dtype=int))
        else:
            size = {"Adult": 256, "CIFAR-10": 400}[task]
            check(n == 100 and partition == f"balanced_{size}", "P2 client quota")
            sizes = np.r_[np.full(n, size), len(eligible) - n * size]
        parts = allocate(eligible, zero, g, sizes[None], stream("shuffle"))
        return (parts[:n], meta)
    check(partition in ("label_0.1", "label_0.3"), "label partition")
    if variant in ("quantity_1", "quantity_2", "joint_label_quantity_availability"):
        sigma = 2 if variant == "quantity_2" else 1
        quota = largest(len(eligible), np.exp(sigma * stream("quantity").normal(size=n)))
        meta["quantity_target"] = quota.tolist()
        if variant.startswith("quantity_"):
            parts = allocate(eligible, zero, g, quota[None], stream("shuffle"))
        else:
            prior = stream("labels").dirichlet(np.full(n, 0.3), size=len(counts))
            q, meta["ipf_max_cell_error"] = ipf(counts, quota, prior)
            parts = allocate(eligible, y, g, q, stream("shuffle"))
    else:
        prior = stream("labels").dirichlet(np.full(n, float(partition.split("_")[1])), size=len(counts))
        q = np.stack([largest(c, p) for c, p in zip(counts, prior)])
        parts = allocate(eligible, y, g, q, stream("shuffle"))
    meta["original_sizes"] = [len(block) for block in parts]
    meta["repairs"] = repair(parts, g)
    return (parts, meta)


def histogram(parts, labels, k):
    return np.stack([np.bincount(labels[block], minlength=k) for block in parts])


def test_parts(src, task, partition, n, seed, hist, info):
    if task == "FEMNIST":
        w = read(src, "test_author")
        return [np.flatnonzero(w == k) for k in info["writer_numbers"]]
    gen = rng(task, partition, n, seed, "client_test")
    ty = read(src, "ty")
    q = np.stack([largest(num, row) for num, row in zip(np.bincount(ty), hist.T)])
    return allocate(np.arange(len(ty)), ty, read(src, "test_group"), q, gen)
