from functools import lru_cache
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from scipy.special import gammaincinv
from tbfu.datasets.raw import arr_sha, build, CACHE, check, read, sha, save, signature
from tbfu.datasets import split
from fv4 import inputs
from fv4 import populations


def role(ctx):
    check(ctx.task in inputs.SPEC and ctx.mode in ("iid", "skew03"), "unknown task or layout")
    if ctx.smoke:
        check(ctx.seed in populations.DEV_SEEDS, "development seeds only for smoke")
        return "development"
    check(ctx.seed in populations.FORMAL_SEEDS and ctx.rounds == 200, "formal role or history invalid")
    return "official"


def _clients(ctx):
    N, task = (ctx.N, ctx.task)
    src, feat, group, y, fit, va, _ = inputs._source(task)
    if task == "FEMNIST":
        writers, dev, new = populations._writer_pools()
        own = ctx.rng("writers", N).choice(dev if ctx.smoke else new, N, replace=False)
        parts, held = ([], [])
        for writer in own.tolist():
            fixed = np.random.default_rng(
                populations.seed(populations.VERSION, "writer-hold", writer)
            ).permutation(writers[writer])
            held.append(fixed[:16])
            g = ctx.rng("writer-rows", writer)
            cand = g.permutation(fixed[16:])
            if ctx.mode == "skew03":
                weight = gammaincinv(0.3, g.random(62))
                p = np.log(np.maximum(weight, np.finfo(float).tiny))[y[cand]] + g.gumbel(size=len(cand))
                cand = cand[np.argsort(-p, kind="stable")]
            parts.append(cand[:96])
        author = read(src, "author")
        check(
            all(
                (
                    (author[p] == a).all() and (author[v] == a).all()
                    for p, v, a in zip(parts, held, own, strict=True)
                )
            ),
            "mixed writers",
        )
        n = 96
    else:
        pool, dev, _ = populations._pooled(task)
        own = None
        zeros = np.zeros_like(y)
        if task == "Adult" and N == 250:
            pool = split.allocate(
                pool, zeros, group, [[24000, len(pool) - 24000]], ctx.rng("fats-train-pool")
            )[0]
        n = len(pool) // N
        check(n * N == len(pool), "inexact client quota")
        if ctx.mode == "iid":
            parts = split.allocate(pool, zeros, group, np.full((1, N), n), ctx.rng("iid", N))
        else:
            counts = np.bincount(y[pool])
            prior = ctx.rng("label-prior", N).dirichlet(np.full(N, 0.3), size=len(counts))
            q, _ = split.ipf(counts, np.full(N, n), prior)
            parts = split.allocate(pool, y, group, q, ctx.rng("skew-assign", N))
            check(np.array_equal(q.T, split.histogram(parts, y, len(counts))), "class quotas")
        check(np.array_equal(np.sort(np.concatenate(parts)), np.sort(pool)), "client pool changed")
        held = _owners(ctx, dev, group) if ctx.smoke else []
    check(len(parts) == N and all((len(p) == n for p in parts)), "client sizes")
    populations._disjoint([fit, va, *parts, *held], group)
    return (src, feat, y, fit, va, parts, held, own)


def _owners(ctx, indices, group):
    sizes = split.largest(len(indices), np.ones(ctx.N, dtype=int))
    return split.allocate(
        indices, np.zeros(len(group), dtype=int), group, sizes[None], ctx.rng("evaluation-owners", ctx.N)
    )


def _controls(ctx):
    g = ctx.rng("training-plan", ctx.N, ctx.K)
    if ctx.stage == "fats":
        ids = ctx.rng("fats-independent").choice(ctx.N, 16, replace=False)
        rows = g.integers(ctx.N, size=(ctx.rounds, 1), dtype=np.int64)
    else:
        rows = np.stack([g.choice(ctx.N, ctx.K, replace=False) for _ in range(ctx.rounds)])
        if ctx.stage == "network":
            ids = ctx.rng("early-departures").choice(np.unique(rows[:20]), 4, replace=False)
        else:
            ids = ctx.rng("departures", ctx.N, ctx.K).choice(np.unique(rows), 16, replace=False)
        check(np.isin(ids, rows).all(), "noncontributor request")
    check(rows.shape == (ctx.rounds, ctx.K) and all((len(set(r)) == ctx.K for r in rows)), "bad roster")
    return (rows.astype(np.int64), ids.astype(np.int64))


def _project_100(images, feat):
    from tbfu.datasets.encoder import WEIGHTS
    import torchvision as tv

    weight = CACHE / "resnet18-f37072fd.pth"
    check(sha(weight) == WEIGHTS and inputs._manifest(feat)["weights"] == WEIGHTS, "frozen weights")
    with torch.random.fork_rng(devices=[]):
        model = tv.models.resnet18(weights=None)
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval().requires_grad_(False).cuda()
    transform = tv.models.ResNet18_Weights.IMAGENET1K_V1.transforms()
    z = np.empty((len(images), 512), dtype=np.float32)
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        for start in range(0, len(z), 128):
            a = torch.from_numpy(images[start : start + 128].copy()).cuda()
            z[start : start + 128] = model(transform(a)).cpu().numpy()
    mu, sd, axes = [read(feat, k) for k in ("mean", "scale", "axes")]
    x = ((z - mu) / sd @ axes).astype("float32")
    check(x.shape == (len(images), 128) and np.isfinite(x).all(), "invalid CIFAR-100 transform")
    return x


def _encode_100(out, src, feat):
    from tbfu.datasets.encoder import WEIGHTS

    x = _project_100(read(src, "tx"), feat)
    check(x.shape == (10000, 128), "unexpected CIFAR-100 test size")
    save(out, tx=x)
    return dict(source=src.name, frozen=feat.name, weights=WEIGHTS, fit_hash=arr_sha(read(feat, "fit")))


@lru_cache(maxsize=12)
def _verified(path, key):
    doc = inputs._manifest(path)
    check(sha(path / (key + ".npy")) == doc["files"][key + ".npy"]["sha256"], "changed array " + key)
    return read(path, key)


def _eval_indices(ctx, src, train, fit, va, held, own):
    if ctx.smoke:
        check(role(ctx) == "development" and len(held) == ctx.N, "holdout role")
    else:
        check(role(ctx) == "official", "test access denied")
        group = _verified(src, "test_group")
        earlier = read(src, "group")[np.concatenate((train, fit, va))]
        check(not np.intersect1d(group, earlier).size, "test overlap")
        if ctx.task == "FEMNIST":
            authors = _verified(src, "test_author")
            held = [np.flatnonzero(authors == w) for w in own]
        else:
            held = _owners(ctx, np.arange(len(group)), group)
            populations._disjoint(held, group)
    test = np.concatenate(held)
    owner = np.repeat(np.arange(ctx.N, dtype=np.int64), list(map(len, held)))
    check(
        len(test) == len(np.unique(test)) and len(held) == ctx.N and (min(map(len, held)) > 0),
        "empty test clients",
    )
    return (test, owner)


def _eval_arrays(ctx, src, feat, test, pixels):
    if role(ctx) == "development":
        return (read(src, "y")[test], "x", feat)
    rec = feat
    if ctx.task == "CIFAR-100":
        _verified(src, "tx")
        import torchvision as tv

        tag = signature(
            [
                sha(Path(__file__)),
                sha(src / "manifest.json"),
                sha(feat / "manifest.json"),
                torch.__version__,
                tv.__version__,
            ]
        )[:20]
        rec, meta = build("fv2-cifar100-eval-" + tag, lambda out: _encode_100(out, src, feat), verify=True)
        check(
            meta["source"] == src.name
            and meta["frozen"] == feat.name
            and (meta["fit_hash"] == arr_sha(read(feat, "fit"))),
            "test cache source",
        )
    _verified(src if pixels else rec, "tx")
    return (_verified(src, "ty")[test], "tx", rec)


class _Inputs(SimpleNamespace):
    def __getattr__(self, name):
        if name not in {"Xtest", "ytest", "owner"}:
            raise AttributeError(name)
        a, b, c = self._evaluation()
        self.Xtest, self.ytest, self.owner = (a, b, c)
        del self._evaluation
        return self.__dict__[name]


def _feature(task, arr):
    a = arr.astype(np.float64)
    if task == "CIFAR-100":
        a *= 0.8
    if task == "FEMNIST":
        norms = np.linalg.norm(a, axis=1)
        mask = norms > 9.9
        a[mask] *= (9.9 / norms[mask])[:, None]
    return np.column_stack((a, np.ones(len(a))))


def load(ctx, *, pixels=False):
    check(torch.cuda.is_available(), "TBFU requires CUDA")
    tag = role(ctx)
    ctx.tick(f"preparing {tag} partition")
    src, feat, y, fit, va, parts, held, own = _clients(ctx)
    if ctx.smoke and ctx.stage == "fixed" and (ctx.mode == "iid") and (ctx.task == "CIFAR-100"):
        ctx.tick("frozen encoder check on 128 public training images")
        end = 128 * 32
        probe = np.sort(fit[fit < end])[:128]
        check(len(probe) == 128, "insufficient public rows in reference blocks")
        z = _project_100(read(src, "x")[:end], feat)[probe]
        cached = read(feat, "x")[probe]
        err = float(np.max(np.abs(z - cached)))
        check(np.allclose(z, cached, rtol=2e-05, atol=2e-05), "CIFAR-100 encoder or PCA drift")
        ctx.emit(
            "check",
            method="public_encoder",
            scope="public_fit",
            n_images=len(probe),
            training_rows_encoded=end,
            fit_subset_sha=arr_sha(probe),
            max_abs_error=err,
            projection_sha=arr_sha(z),
            cache_sha=arr_sha(cached),
        )
    train = np.concatenate(parts)
    N, n = (ctx.N, len(parts[0]))
    rows, ids = _controls(ctx)
    if pixels:
        from tbfu.network.data import _inputs

        check(ctx.task == "CIFAR-10" and ctx.stage == "network", "raw network task")
        raw, feat, _, f, v, _, _ = _inputs()
        check(raw == src and np.array_equal(f, fit) and np.array_equal(v, va), "raw role mismatch")
    test, owner = _eval_indices(ctx, src, train, fit, va, held, own)

    def tensor(a, integer=False):
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64 if integer else None)).cuda()

    def features(index, side="x", rec=feat):
        if pixels:
            from tbfu.datasets.features import materialize

            x = materialize(src, feat, side, index)
        else:
            x = _feature(ctx.task, read(rec, side)[index])
        check(np.isfinite(x).all(), "nonfinite features")
        return tensor(x)

    d, C, eta = inputs.SPEC[ctx.task][2:]

    def evaluate():
        check(tag == role(ctx), "evaluation role changed after allocation")
        labels, key, rec = _eval_arrays(ctx, src, feat, test, pixels)
        check(
            labels.shape == (len(test),) and labels.min() >= 0 and (labels.max() < max(2, C)),
            "evaluation labels",
        )
        xeval = features(test, key, rec)
        check(xeval.shape == (len(test), *x.shape[1:]), "evaluation shape mismatch")
        return (xeval, tensor(labels, True), tensor(owner, True))

    x = features(train)
    check(x.shape[1:] == ((3, 32, 32) if pixels else (d,)), "input dimensions")
    info = dict(
        role=tag,
        source=src.name,
        transform=feat.name,
        per_client=n,
        eval_rows=len(test),
        assignment=arr_sha(train),
        fit_hash=arr_sha(fit),
        validation_hash=arr_sha(va),
        eval_hash=arr_sha(test),
        owners_hash=arr_sha(owner),
        plan_hash=arr_sha(rows),
        requests_hash=arr_sha(ids),
        contributors=len(np.unique(rows)),
        pixels=pixels,
    )
    ctx.emit("check", method="partition", **info)
    ctx.tick("partition verified")
    return _Inputs(
        X=x.reshape(N, n, *x.shape[1:]),
        y=tensor(y[train].reshape(N, n), True),
        X0=features(fit),
        y0=tensor(y[fit], True),
        Xval=features(va),
        yval=tensor(y[va], True),
        _evaluation=evaluate,
        rows=rows,
        ids=ids,
        C=C,
        eta=0.03 if pixels else eta,
        meta=info,
        indices=train.reshape(N, n),
    )
