from functools import lru_cache
import numpy as np
import torch
from fv4.inputs import _public, _public_roles, _manifest
from tbfu.config import digest, seed
from tbfu.data import _hist_meta, _tensors
from tbfu.datasets import split
from tbfu.datasets.raw import arr_sha, check, read

TASK = "CIFAR-10"
N, PER, WINDOW = (100, 20, 20)


@lru_cache(maxsize=1)
def _inputs():
    src, groups, fit, va, _ = _public_roles(TASK)
    feat, _ = _public(TASK, "standard")
    check(len(fit) == len(va) == 2500 and _manifest(feat)["pca"] == 0, "invalid image roles")
    u = read(src, "x")[fit].astype(np.float64) / 255.0
    mu, sd = (read(feat, "mean"), read(feat, "scale"))
    check(
        u.shape == (2500, 3, 32, 32)
        and (sd > 0).all()
        and np.allclose(u.mean((0, 2, 3)), mu, rtol=0, atol=1e-12)
        and np.allclose(u.std((0, 2, 3)), sd, rtol=0, atol=1e-12),
        "public image normalization changed",
    )
    return (src, feat, groups, fit, va, mu, sd)


def _controls(s, rounds, proxy):
    check(isinstance(rounds, int) and rounds > 0, "positive round count required")
    assert proxy
    gen = np.random.default_rng(seed(s, TASK, "public-calibration"))
    plan = [tuple(map(int, gen.choice(N, PER, replace=False))) for _ in range(rounds)]
    check(
        all((len(set(r)) == len(r) == PER and min(r) >= 0 and (max(r) < N) for r in plan)), "invalid history"
    )
    early = sorted(set().union(*plan[:WINDOW]))
    check(len(early) >= 4, "fewer than four distinct early contributors")
    gen = np.random.default_rng(seed("FV1-H04", TASK, s, "public" if proxy else "pilot", "early-requests"))
    qs = list(map(int, gen.choice(early, 4, replace=False)))
    first = [next((t for t, row in enumerate(plan, 1) if i in row)) for i in qs]
    check(len(set(qs)) == 4 and max(first) <= min(WINDOW, rounds), "invalid request identities")
    return (
        plan,
        qs,
        dict(
            history=digest(plan),
            queries=digest(qs),
            ids=qs,
            first_round_1based=first,
            early_contributors=len(early),
            early_window=min(WINDOW, rounds),
            target_contacts=[sum((i in row for row in plan)) for i in qs],
        ),
    )


def _build(s, mode, rounds, cpu):
    src, feat, groups, fit, va, mu, sd = _inputs()
    proxy = mode == "public"
    assert proxy
    parts, _ = split.federated(src, TASK, "iid", N, s, "", fit)
    views = [va]
    n = 25
    expected_train, expected_held = (fit, va)
    other = dict(allocation="public_iid")
    check(
        len(parts) == N
        and set(map(len, parts)) == {n}
        and (len(views) == (1 if proxy else N))
        and (min(map(len, views)) > 0),
        "invalid client counts",
    )
    train, held = (np.concatenate(parts), np.concatenate(views))
    for actual, expected in ((train, expected_train), (held, expected_held)):
        check(
            len(actual) == len(np.unique(actual)) and np.array_equal(np.sort(actual), np.sort(expected)),
            "row mismatch",
        )
    blocks = [*parts, *views] if proxy else [fit, va, *parts, *views]
    check(
        sum((len(np.unique(groups[q])) for q in blocks)) == len(np.unique(groups[np.concatenate(blocks)])),
        "sample group crosses clients or roles",
    )
    plan, qs, hist = _controls(s, rounds, proxy)
    _, labels = _hist_meta(parts, read(src, "y"), 10)
    x, y = _tensors(src, feat, train, test=False)
    vx, vy = _tensors(src, feat, held, test=False)
    check(
        all(
            (
                a.dtype == torch.float32
                and a.shape == (len(b), 3, 32, 32)
                and torch.isfinite(a).all()
                and (b.dtype == torch.long)
                and (0 <= int(b.min()) <= int(b.max()) < 10)
                for a, b in ((x, y), (vx, vy))
            )
        ),
        "invalid image tensor",
    )
    owner = (
        torch.full_like(vy, -1)
        if proxy
        else torch.from_numpy(np.repeat(np.arange(N, dtype=np.int64), list(map(len, views))))
    )
    info = dict(
        task=TASK,
        seed=s,
        mode=mode,
        clients=N,
        n=n,
        rounds=rounds,
        per_round=PER,
        data_role="public_validation" if proxy else "pilot_held",
        feature=feat.name,
        raw_version=src.name,
        raw_x_sha=_manifest(src)["files"]["x.npy"]["sha256"],
        fit_sha=arr_sha(fit),
        public_val_sha=arr_sha(va),
        channel_mean=mu.tolist(),
        channel_std=sd.tolist(),
        train_hash=digest(list(map(arr_sha, parts))),
        hold_hash=digest(list(map(arr_sha, views))),
        held=len(held),
        view_sizes=list(map(len, views)),
        mean_js_bits=float(np.mean(labels["js_bits"])),
        alpha=0.3 if mode == "skew03" else None,
        **hist,
        **labels,
        **other,
    )
    dev = "cpu" if cpu else "cuda"
    valid = (vx.contiguous().to(dev), vy.to(dev), owner.to(dev))
    return (x.reshape(N, n, 3, 32, 32).contiguous().to(dev), y.reshape(N, n).to(dev), valid, plan, qs, info)


def cal(s=9850, rounds=200, *, cpu=False):
    return _build(s, "public", rounds, cpu)
