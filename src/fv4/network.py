from .timer import stamp, measured
import itertools
import json
import math
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from torch.nn import functional as F
from tbfu.network.core import Batches, net, nrm, predict, quality, root, train, P
from tbfu.network.data import cal
from tbfu.network.reference import full_replay, first_seen, measure_layers
from tbfu.network.peers import eraser, sifu, prepare_eraser, prepare_sifu
from tbfu.network.transport import ratio_update, select, retained, FULL, PACK, SIZE
from tbfu.network.wire import low, exact
from tbfu.network.verify_codec import encode_exact, decode_exact, encode_low, decode_low
from tbfu.network.sampling import order
from tbfu.config import digest, tensor_hash
from tbfu.datasets.raw import check, sha
from .data import load, role

_METHODS = (
    "adaptive",
    "width6",
    "width10",
    "all4bit",
    "lossless",
    "matched_average",
    "SIFU_single",
    "FedEraser",
)


def _save(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=1))
    tmp.replace(path)


def _calibrate(ctx, cfg):
    s = int(P["public"])
    g = cfg["sifu_public_grid"]
    scenarios = (g["factors"], g["noise"], g["recovery"])
    count = g["public_queries"]
    if ctx.smoke:
        scenarios = ([1.0, 1.05], [0.001, 0.01], [0, 2])
        count = 1
    T = ctx.rounds
    meta = dict(
        smoke=bool(ctx.smoke),
        T=T,
        seed=s,
        queries=count,
        config_sha=digest(cfg),
        implementation=sha(Path(__file__)),
        grid=list(scenarios),
        role="public_only",
    )
    folder = ctx.root / "shared"
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / ("network-public-" + digest(meta)[:20] + ".json")
    if file.exists():
        doc = json.loads(file.read_text())
        check(
            doc["meta"] == meta and doc["sha256"] == digest(doc["payload"]),
            "network calibration key or checksum",
        )
        chosen = doc["payload"]["selected"]
        ctx.emit(
            "calibration",
            method="SIFU_single",
            public_only=True,
            reused=True,
            record_hash=doc["sha256"],
            **chosen,
        )
        return chosen
    ctx.tick("network public calibration")
    X, Y, val, plan, qs, info = cal(s, T)
    loc = net(s)
    b = Batches(loc, s, X, Y, T)
    _, path, U = train(loc, b, plan, False, save=True)
    archives = {v: prepare_sifu(path, U, plan, 100, v) for v in scenarios[0]}
    del U
    all_scores = []
    unique = 0
    for c in qs[:count]:
        b.blocked = c
        ref = full_replay(loc, b, plan, c, False)
        pred = predict(loc, ref, val[0])
        base = quality(pred, val)
        seen = {}
        for factor, noise, rec in itertools.product(*scenarios):
            arch = archives[factor]
            threshold = g["eps"] * noise / math.sqrt(2 * (math.log(1.25) - math.log(g["zeta"])))
            ancestor = int(np.flatnonzero(arch.data[:, c] <= threshold)[-1])
            key = (noise, rec, ancestor)
            if key not in seen:
                n = b.count
                w, meta_s = sifu(path, arch, plan, 100, c, s, noise, rec, b, factor, g["eps"], g["zeta"])
                check(
                    meta_s["contacts"] == b.count - n == 20 * rec and meta_s["ancestor"] == ancestor,
                    "public calibration stream changed",
                )
                outcome = quality(predict(loc, w, val[0]), val, ref=pred)
                seen[key] = dict(
                    client=c,
                    ancestor=ancestor,
                    pp=100 * (outcome["acc"] - base["acc"]),
                    ref_loss=base["loss"],
                    contacts=20 * rec,
                    hash=tensor_hash(w),
                    **outcome,
                )
                unique += 1
                if unique % 5 == 0:
                    ctx.tick(f"network public calibration {unique} paths")
            all_scores.append(dict(B=factor, sigma=noise, recover=rec, **seen[key]))
    grid = []
    for factor, noise, rec in itertools.product(*scenarios):
        pool = [z for z in all_scores if (z["B"], z["sigma"], z["recover"]) == (factor, noise, rec)]
        check(
            {a["client"] for a in pool} == set(qs[:count]) and len(pool) == count,
            "incomplete network calibration",
        )
        avg = lambda name: mean((row[name] for row in pool))
        ratio = avg("loss") / avg("ref_loss")
        grid.append(
            dict(
                B=factor,
                sigma=noise,
                recover=rec,
                gap=avg("gap"),
                pp=avg("pp"),
                loss_ratio=ratio,
                contacts=avg("contacts"),
                eligible=avg("pp") >= -1 and ratio <= 1.05,
            )
        )
    selected = min(grid, key=lambda x: (not x["eligible"], x["gap"], x["contacts"], x["sigma"], x["B"]))
    payload = dict(
        grid=grid,
        selected=selected,
        requests=all_scores,
        unique=unique,
        actual_calls=b.count,
        batch=b.fingerprint,
        fit=info["fit_sha"],
        validation=info["public_val_sha"],
    )
    _save(file, dict(meta=meta, sha256=digest(payload), payload=payload))
    ctx.emit(
        "calibration",
        method="SIFU_single",
        public_only=True,
        reused=False,
        record_hash=digest(payload),
        **selected,
    )
    return selected


def _codec_check(w, old):
    x, y = (w.cpu().numpy(), old.cpu().numpy())
    packet = encode_exact(x, y)
    check(np.array_equal(decode_exact(packet, y).view("u4"), x.view("u4")), "XOR codec")
    check(len(packet) == int(exact(w, old)[1]) <= FULL, "XOR byte count")
    packet = encode_low(x, y, 4)
    check(len(packet) == PACK == 151121, "four-bit byte count")
    decoded = decode_low(packet, y)
    check(np.isfinite(decoded).all(), "compressed payload")
    a = np.pad(abs(x - y), (0, -len(x) % 64)).reshape(-1, 64)
    step = np.repeat(a.max(1) / 7, 64)[: len(x)]
    for vector in (decoded, low(w, old, 4).cpu().numpy()):
        check(
            (np.abs(vector - x) <= 0.501 * step + 3e-07 * np.maximum(1.0, abs(x))).all(),
            "four-bit distortion",
        )


def _candidate(method, path, H, plan, priority, b, c, delta, widths=None):
    T = len(plan)
    start = first_seen(plan, c)
    w = path[start].clone()
    before = b.count
    visits = []
    frames = []
    drifts = []
    sparse = method in {"adaptive", "width6", "width10", "matched_average"}
    keep = (7 if method == "width6" else 11) if sparse else 20
    local = np.bincount([i for perm in priority for i in perm[:keep]], minlength=100)
    check(b.blocked == c and H.dtype == torch.float16, "prediction history mismatch")
    for t in range(start, T):
        ids = retained(plan, t, c)
        old = select(H, t, plan[t], ids).float()
        center = path[t].half().float()
        if method == "lossless":
            clients = ids
            y, dn = exact(w, center)
            u = b(y, clients, t)
            fresh, up = exact(u, old)
            frames.append(torch.stack((dn * len(ids), up.sum())))
            w = root(w, fresh)
        elif method == "all4bit":
            clients = ids
            y = low(w, center, 4)
            u = low(b(y, clients, t), old, 4)
            w = root(w, u)
        else:
            if method == "adaptive":
                drift = nrm(w.double() - path[t].double()) / delta
                k = 10 if drift > 0.75 else 6
                drifts.append(drift)
            elif method == "matched_average":
                k = widths[t - start]
            else:
                k = int(method[5:])
            clients = tuple((i for i in priority[t][:keep] if i != c))[:k]
            check(len(clients) == k and k in (6, 10), "insufficient prepared participants")
            ix = [ids.index(i) for i in clients]
            y = low(w, center, 4)
            new = low(b(y, clients, t), old[ix], 4)
            if method == "matched_average":
                w = w + (old.mean(0) + (new - old[ix]).mean(0))
            else:
                w = ratio_update(w, old, new, ix)
        visits.append(clients)
    calls = b.count - before
    check(
        all((c not in clients for clients in visits))
        and calls == sum(map(len, visits))
        and bool(torch.isfinite(w).all()),
        "network candidate validity",
    )
    down, up = torch.stack(frames).sum(0).tolist() if frames else (PACK * calls, PACK * calls)
    check(0 < down <= FULL * calls and 0 < up <= FULL * calls, "invalid frame length")
    info = dict(
        contacts=calls,
        server_bytes=T * 11 * SIZE,
        client_bytes=int(local.sum()) * SIZE,
        peak_client_bytes=int(local.max()) * SIZE,
        down_bytes=down,
        up_bytes=up,
        first_affected=start + 1,
        request_rounds=T - start,
        contacts_hash=digest(visits),
    )
    return (w, info, list(map(len, visits)), drifts)


def _metrics(logits, ref, avg, labels, mask):
    y = labels[mask]
    z = logits[mask]
    out = z.argmax(1)
    predprobs = z.softmax(1)
    acc = float((out == y).double().mean())
    loss = float(F.cross_entropy(z, y))

    def compare(target):
        other = target[mask]
        p = (predprobs - other.softmax(1)).abs().amax(1)
        return dict(
            acc=float((other.argmax(1) == y).double().mean()),
            loss=float(F.cross_entropy(other, y)),
            gap=float(p.mean()),
            max=float(p.max()),
            flip=float((out != other.argmax(1)).double().mean()),
        )

    a, v = (compare(ref), compare(avg))
    return dict(
        n_eval=len(y),
        acc=acc,
        loss=loss,
        ref_acc=a["acc"],
        ref_loss=a["loss"],
        acc_gap=acc - a["acc"],
        loss_gap=loss - a["loss"],
        prob_gap=a["gap"],
        prob_max=a["max"],
        flips=a["flip"],
        avg_prob_gap=v["gap"],
        avg_prob_max=v["max"],
        avg_flips=v["flip"],
        avg_acc_gap=acc - v["acc"],
        avg_loss_gap=loss - v["loss"],
    )


def _net_track(ctx, loc, b, plan, priority, clients, robust, choice, stored, traces):
    track = "anchored" if robust else "averaging"
    b.blocked = -1
    n = b.count
    ctx.tick("network original " + track)
    pre, path, U = train(loc, b, plan, robust, save=True)
    T = len(plan)
    check(b.count - n == 20 * T and torch.isfinite(pre).all(), "training contacts")
    movement = measure_layers(loc, pre)
    if not robust:
        ps = prepare_sifu(path, U, plan, 100, choice["B"])
        pe = prepare_eraser(path, U, plan, 100)
    H = U.half()
    del U
    check(
        bool(torch.isfinite(path.half()).all()) and all((bool(torch.isfinite(x).all()) for x in H.split(10))),
        "predictor overflow",
    )
    _codec_check(path[1], path[1].half().float())
    norm = nrm(pre)
    ctx.emit(
        "training",
        method=track,
        contacts=20 * T,
        initial_bytes=2 * T * 20 * FULL,
        initial_norm=norm,
        output_hash=tensor_hash(pre),
        min_layer_change=min(movement.values()),
    )
    for c in clients:
        b.blocked = c
        for method in _METHODS[:5] if robust else _METHODS[5:]:
            ctx.tick(f"network {c} {method}")
            begin = stamp()
            if method in _METHODS[:6]:
                w, cost, width, drift = _candidate(
                    method, path, H, plan, priority, b, c, norm * 0.001, traces.get((c, "adaptive"))
                )
                cost["latency_ns"] = stamp() - begin
                traces[c, method] = width
                if method == "adaptive":
                    for i, (k, dist) in enumerate(zip(width, drift, strict=True)):
                        ctx.emit(
                            "diagnostic",
                            method=method,
                            client=c,
                            t=cost["first_affected"] - 1 + i,
                            width=k,
                            drift=dist,
                        )
                if method == "matched_average":
                    check(
                        cost["contacts_hash"] == stored[c, "adaptive"][1]["contacts_hash"],
                        "network histories did not use matched contacts",
                    )
            else:
                before = b.count
                if method == "SIFU_single":
                    w, meta = sifu(
                        path, ps, plan, 100, c, ctx.seed, choice["sigma"], choice["recover"], b, choice["B"]
                    )
                else:
                    w, meta = eraser(path, pe, plan, 100, c, ctx.seed, b)
                elapsed = stamp() - begin
                calls = b.count - before
                check(meta["contacts"] == calls and meta["retired_contacts"] == 0, "withdrawal contacts")
                cost = dict(
                    latency_ns=elapsed,
                    contacts=calls,
                    server_bytes=meta["storage"],
                    client_bytes=0,
                    peak_client_bytes=0,
                    up_bytes=calls * FULL,
                    down_bytes=calls * FULL,
                    request_rounds=meta["rounds"],
                    ancestor=meta["ancestor"],
                    contacts_hash=meta["request_plan_sha256"],
                )
                if method == "SIFU_single":
                    cost["calibration_eligible"] = choice["eligible"]
            check(
                (c, method) not in stored and bool(torch.isfinite(w).all()), "candidate duplicate or invalid"
            )
            stored[c, method] = (w.cpu(), cost, norm)
    return path.cpu()


@torch.no_grad()
def run(ctx):
    role(ctx)
    cfg = ctx.config["network"]
    check(
        ctx.stage == "network" and ctx.task == cfg["task"] == "CIFAR-10" and (ctx.N == 100) and (ctx.K == 20),
        "network execution fields",
    )
    check(
        tuple(cfg["comparisons"]) == _METHODS
        and P["nu"] == cfg["nu"] == 0.2
        and (P["lr"] == cfg["eta"] == 0.03)
        and (cfg["batch"] == P["batch"] == 32)
        and (cfg["tau"] == 0.001)
        and (cfg["widths"] == [6, 10])
        and (cfg["cohort_threshold_delta"] == 0.75)
        and (cfg["residual_bits"] == 4)
        and (cfg["block"] == 64)
        and (cfg["header"] == 4)
        and (cfg["params"] == 268650)
        and (not cfg["sequence"])
        and (cfg["sifu_public_grid"]["eps"] == 10)
        and (cfg["sifu_public_grid"]["zeta"] == 0.01),
        "network configuration changed",
    )
    check(
        torch.cuda.is_available() and torch.are_deterministic_algorithms_enabled(),
        "deterministic CUDA required",
    )
    choice = _calibrate(ctx, cfg)
    torch.cuda.empty_cache()
    d = load(ctx, pixels=True)
    plan = tuple((tuple(map(int, r)) for r in d.rows))
    priority = order(plan, ctx.seed)
    clients = d.ids[: 1 if ctx.smoke else 4].tolist()
    T = len(plan)
    check(
        all((sorted(a) == sorted(p) for a, p in zip(priority, plan, strict=True)))
        and all((first_seen(plan, c) < min(T, 20) for c in clients)),
        "early contributors",
    )
    loc = net(ctx.seed)
    b = Batches(loc, ctx.seed, d.X, d.y, T)
    ctx.emit(
        "check",
        method="network_controls",
        initial_hash=tensor_hash(loc.theta),
        batches=b.fingerprint,
        priority=digest(priority),
        params=loc.d,
        initial_contacts=T * 20,
        frame_bytes=FULL,
        packed_bytes=PACK,
    )
    stored = {}
    traces = {}
    paths = {}
    for robust in [True, False]:
        paths[robust] = _net_track(ctx, loc, b, plan, priority, clients, robust, choice, stored, traces)
        torch.cuda.empty_cache()
    check(len(stored) == len(clients) * len(_METHODS), "missing candidate")
    manifest = [
        dict(client=c, method=m, sha256=tensor_hash(w), norm=scale, **cost)
        for (c, m), (w, cost, scale) in stored.items()
    ]
    _save(ctx.out / "network-candidates.json", manifest)
    ctx.emit("check", method="network_sealed", manifest=digest(manifest), count=len(manifest))
    actual = b.count
    done = set()
    for j, c in enumerate(clients):
        ctx.tick(f"network reference {c}")
        b.blocked = c
        before = b.count
        refs = {}
        ref_ns = {}
        for r in (True, False):
            refs[r], ref_ns[r] = measured(full_replay, loc, b, plan, c, r)
        check(b.count - before == 2 * sum((len(a) - (c in a) for a in plan)), "reference visits")
        check(
            torch.equal(refs[True].cpu().view(torch.int32), stored[c, "lossless"][0].view(torch.int32)),
            "lossless route differs from replay",
        )
        pred = {r: predict(loc, w, d.Xtest) for r, w in refs.items()}
        mask = d.owner != c
        for method in _METHODS:
            robust = method in _METHODS[:5]
            w, cost, norm = stored[c, method]
            scores = predict(loc, w.cuda(), d.Xtest)
            metrics = _metrics(scores, pred[robust], pred[False], d.ytest, mask)
            dist = nrm(w.double() - refs[robust].cpu().double())
            scale = 0.001 * norm
            traffic = cost["up_bytes"] + cost["down_bytes"]
            metadata = len(plan) * (ctx.K * 4 + ctx.K * 32 * 4)
            if method in _METHODS[:6]:
                metadata += len(plan) * ctx.K * 4
            ctx.emit(
                "request",
                method=method,
                branch="single",
                chain=j,
                step=1,
                client=c,
                status="replay" if method == "lossless" else "candidate",
                request_bytes=traffic,
                total_bytes=2 * T * 20 * FULL + traffic,
                retired_contacts=0,
                initial_bytes=2 * T * 20 * FULL,
                reference="anchored" if robust else "averaging",
                distance=dist,
                ratio=dist / scale,
                inside=int(dist <= scale),
                delta=scale,
                metadata_bytes=metadata,
                reference_latency_ns=ref_ns[robust],
                reference_hash=tensor_hash(refs[robust]),
                candidate_hash=tensor_hash(w),
                **cost,
                **metrics,
            )
            done.add((c, method))
    check(done == set(stored), "incomplete network evaluation")
    val = (d.Xval, d.yval, torch.full_like(d.yval, -1))
    for r, path in paths.items():
        for t, w in enumerate(path[1:], 1):
            if t % 40 == 0:
                ctx.tick(f"network validation curve {r} {t}")
            z = predict(loc, w.cuda(), d.Xval)
            outcome = quality(z, val)
            ctx.emit(
                "curve",
                method="anchored" if r else "averaging",
                t=t,
                scope="public_validation",
                acc=outcome["acc"],
                loss=outcome["loss"],
                model_norm=nrm(w),
            )
    ctx.emit(
        "check",
        method="network_complete",
        n_requests=len(done),
        training_and_query_contacts=actual,
        offline_contacts=b.count - actual,
        lossless_exact=len(clients),
        retired_contacts=0,
    )
