import pandas as pd
import numpy as np


def save(f, path):
    f.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.16g")


FIXED = ["fixed", "scale", "binary_control"]
KEY = ["stage", "task", "mode", "N", "K", "seed"]
POLICY = "TBFU-Policy"
ENV = "TBFU-Envelope"
DIRECT = "DirectMatched"


def lifecycle(x, out):
    assert len(x) and x.latency_ns.gt(0).all()
    assert (x.initial_ns + x.prep_ns + x.live_cumulative_ns + x.request_cumulative_ns == x.lifecycle_ns).all()
    policy = x[x.method.isin([POLICY, ENV, DIRECT])]
    assert (policy.latency_ns == policy.reconstruct_ns + policy.guard_ns + policy.fallback_ns).all()
    assert (policy.status.eq("direct") == policy.fallback_ns.eq(0)).all()
    chain = x[x.branch.eq("chain")].copy()
    index = KEY + ["chain"]
    end = chain[chain.step.eq(8)].copy()
    parts = ["initial", "prep", "live_cumulative", "request_cumulative", "lifecycle"]
    for c in parts:
        end[c + "_s"] = end[c + "_ns"] / 1000000000.0
    fields = [
        "total_bytes",
        "request_cumulative_bytes",
        "initial_bytes",
        "prep_bytes",
        "live_bytes",
        "client_bytes",
        "server_bytes",
    ] + [c + "_s" for c in parts]
    save(end[index + ["method"] + fields], out / "T2_lifecycle.csv")
    g = chain.groupby(KEY + ["method"], dropna=False, observed=True)
    detail = g[
        ["latency_ns", "guard_ns", "reconstruct_ns", "fallback_ns", "contacts", "request_bytes"]
    ].mean()
    detail["n_timed"] = g.size()
    detail["n_direct"] = g.status.apply(lambda z: z.eq("direct").sum())
    save(detail.reset_index(), out / "T2_breakdown_by_seed.csv")
    pooled = chain.groupby(["stage", "task", "mode", "N", "K", "method"], dropna=False, observed=True)
    summary = pooled.latency_ns.quantile([0.5, 0.9, 0.95]).unstack() / 1000000.0
    summary.columns = ["p50_ms", "p90_ms", "p95_ms"]
    summary["n_timed"] = pooled.size()
    terminal = end.groupby(["stage", "task", "mode", "N", "K", "method"], dropna=False, observed=True)
    for field in parts:
        summary[field + "_s"] = terminal[field + "_s"].mean()
    summary["chains"] = terminal.size()
    save(summary.reset_index(), out / "T2_wall_clock.csv")
    q = end[end.method.isin([POLICY, "PrefixReplay", ENV, DIRECT, "Replay"])]
    own = q[q.method.eq(POLICY)][index + fields]
    controls = q[q.method.ne(POLICY)]
    p = controls.merge(own, on=index, how="left", validate="m:1", suffixes=("", "_own"))
    assert p.total_bytes_own.notna().all() and len(p) == len(controls)
    for col in fields:
        p["delta_" + col] = p[col + "_own"] - p[col]
    p["traffic_saved_fraction"] = -p.delta_total_bytes / p.total_bytes
    p["request_time_saved_fraction"] = -p.delta_request_cumulative_s / p.request_cumulative_s
    p["lifecycle_time_saved_fraction"] = -p.delta_lifecycle_s / p.lifecycle_s
    p = p.rename(columns={"method": "comparator"})
    save(p, out / "T2_lifecycle_pairs.csv")
    grouped = p.groupby(KEY + ["comparator"], dropna=False, observed=True)
    pair = grouped[[c for c in p if c.startswith("delta_") or c.endswith("_fraction")]].mean()
    pair["n_chains"] = grouped.size()
    save(pair.reset_index(), out / "T2_lifecycle_seed_pairs.csv")
    best = []
    for metric in ("total_bytes", "request_cumulative_s", "lifecycle_s"):
        z = p.sort_values([metric, "comparator"]).drop_duplicates(index)
        best.append(
            z[index + ["comparator"]].assign(
                metric=metric,
                best_observed=z[metric],
                policy=z[metric + "_own"],
                policy_minus_best=z["delta_" + metric],
                scope="descriptive_only",
            )
        )
    save(pd.concat(best, ignore_index=True), out / "T2_observed_minima.csv")
    counts = (
        x[x.method.isin([POLICY, ENV, DIRECT])]
        .groupby(KEY + ["method", "branch", "status", "reason"], dropna=False, observed=True)
        .size()
        .reset_index(name="n_scheduled")
    )
    save(counts, out / "T2_all_outcomes.csv")


def envelopes(req, out):
    env = req[req.stage.isin(["fixed", "scale", "sensitivity"]) & req.method.eq(ENV)].copy()
    needed = [f"{a}_{b}" for a in ("legacy", "offset", "weighted") for b in ("radius", "status")]
    for col in needed + ["offset_visits", "offset_tightened", "guard_ns", "fallback_ns"]:
        if col not in env:
            env[col] = np.nan
    mask = env.offset_radius.notna() & env.legacy_radius.notna()
    assert (env.loc[mask, "offset_radius"] <= env.loc[mask, "legacy_radius"] * (1 + 1e-12) + 1e-14).all()
    for name in ["offset", "legacy", "weighted"]:
        col = name + "_radius"
        env[name + "_available"] = env[col].notna()
        env[name + "_below"] = env[col].le(env.delta - 1e-12) & env.delta.gt(1e-12)
    env["eligible_pre"] = env.pre_inside.eq(True)
    env["missed_eligible"] = env.eligible_pre & env.status.ne("direct")
    assert not (env.eligible_pre.eq(False) & env.status.eq("direct")).any()
    save(
        env[
            KEY
            + [
                "chain",
                "method",
                "branch",
                "step",
                "client",
                "tau",
                "status",
                "reason",
                "verified",
                "delta",
                "pre_distance",
                "eligible_pre",
                "missed_eligible",
                "cache_error_max",
                "distance",
            ]
            + needed
            + [
                "offset_visits",
                "offset_tightened",
                "broadcast_bytes",
                "quant_bound_bytes",
                "guard_ns",
                "fallback_ns",
            ]
            + [f"{a}_{b}" for a in ("legacy", "offset", "weighted") for b in ("available", "below")]
        ],
        out / "F4_envelopes.csv",
    )
    group = env.groupby(KEY + ["branch", "tau"], observed=True, dropna=False)
    freq = group[["eligible_pre", "missed_eligible", "offset_below", "weighted_below", "legacy_below"]].sum()
    freq["n_scheduled"] = group.size()
    freq["n_scored"] = group.pre_distance.count()
    freq["n_released"] = group.status.apply(lambda a: a.eq("direct").sum())
    save(freq.reset_index(), out / "F4_envelope_counts.csv")
    z = req[(req.stage == "fixed") & (req.method == "TBFU-Candidate")].copy()
    z["inside_absolute_005"] = z.distance.le(0.05)
    z["equivalent_tau"] = 0.05 / z.scale.where(z.scale.gt(0))
    save(
        z[
            [
                "task",
                "mode",
                "seed",
                "branch",
                "chain",
                "step",
                "client",
                "distance",
                "scale",
                "delta",
                "inside",
                "inside_absolute_005",
                "equivalent_tau",
                "flips",
                "model_norm",
                "prob_max",
                "loss_gap",
            ]
        ],
        out / "F3_absolute_005.csv",
    )


def fault_summary(old, strict, out):
    assert len(old) and len(strict)
    x = strict.copy()
    x["root"] = x.step.eq(x.root_failure)
    x["released"] = x.bit_equal.eq(True)
    x["blocked"] = x.status.eq("blocked")
    x["open"] = x.status.eq("open")
    x["error"] = x.bit_equal.eq(False)
    x["verification_visits"] = x.restore_visits.where(x.root, 0)
    assert not x.error.any() and (x.released | x.blocked | x.open).all()
    assert (x[x.root].request_latency_ns > 0).all()
    x["root_ms"] = x.request_latency_ns.where(x.root) / 1000000.0
    x["root_bytes"] = x.request_bytes.where(x.root)
    x["root_total"] = x.total_bytes.where(x.root)
    group = x.groupby(
        ["task", "mode", "seed", "method", "root_failure", "status"], dropna=False, observed=True
    )
    a = group[["root", "released", "blocked", "open", "error", "verification_visits"]].sum()
    a["n_positions"] = group.size()
    a["mean_contacts"] = group.contacts.mean()
    a["mean_request_bytes"] = group.root_bytes.mean()
    a["mean_total_bytes"] = group.root_total.mean()
    a["p50_request_ms"] = group.root_ms.median()
    a["p95_request_ms"] = group.root_ms.quantile(0.95)
    a["max_backup_bytes"] = group.backup_bytes.max()
    save(a.reset_index(), out / "F4_strict_fault_summary.csv")
    v = old[old.method.isin(x.method.unique()) & old.status.ne("blocked")]
    idx = ["task", "mode", "seed", "chain", "step", "client", "method"]
    cols = ["status", "request_bytes", "contacts", "loss_client", "unresolved"]
    joined = x[x.root][idx + cols].merge(
        v[idx + cols], on=idx, how="outer", validate="1:1", suffixes=("_strict", "_envelope"), indicator=True
    )
    assert joined["_merge"].eq("both").all()
    save(joined.drop(columns="_merge"), out / "F4_failure_scenarios.csv")


def service(req, direct, out, smoke):
    within = req.stage.isin(FIXED)
    x = req[within & req.latency_ns.notna()].copy()
    lifecycle(x, out)
    envelopes(req, out)
    assert len(direct) == (216 if smoke else 3840)
    direct = direct.copy()
    direct["stage"] = "statistics"
    t = pd.concat(
        [req[req.latency_ns.notna()], direct[direct.status.eq("candidate")]], ignore_index=True
    ).copy()
    t["latency_ms"] = t.latency_ns / 1000000.0
    keys = ["stage", "task", "mode", "N", "K", "method", "branch", "recovery"]
    t["scope"] = np.select(
        [t.stage.isin(FIXED), t.stage.eq("statistics"), t.stage.eq("network")],
        ["fixed service", "statistics candidate", "network computation"],
        default="peer computation",
    )
    assert t.latency_ms.gt(0).all()

    def latency(group):
        a = t.groupby(group, dropna=False, sort=True, observed=True).latency_ms
        z = a.quantile([0.5, 0.9, 0.95], interpolation="linear").unstack()
        z.columns = ["p50_ms", "p90_ms", "p95_ms"]
        z["n_timed"] = a.size()
        return z.reset_index()

    save(latency(["scope"] + keys + ["seed"]), out / "latency_by_seed.csv")
    save(latency(["scope"] + keys), out / "latency_descriptive.csv")
    names = ["task", "mode", "seed", "method", "branch", "offset_mode"]
    group = direct.groupby(names, dropna=False, observed=True)
    cols = [
        "ratio",
        "acc",
        "loss",
        "flips",
        "cache_error_max",
        "prep_bytes",
        "prep_seconds",
        "request_seconds",
        "server_bytes",
        "client_bytes",
    ]
    valid = direct[direct.status.eq("candidate")].reindex(columns=names + cols + ["step", "total_bytes"])
    report = valid.groupby(names, dropna=False, observed=True)[cols].mean().reindex(group.size().index)
    report["n_scheduled"] = group.size()
    report["n_failed"] = group.status.apply(lambda s: s.eq("failed").sum())
    report["n_completed"] = report.n_scheduled - report.n_failed
    report["max_ratio"] = valid.groupby(names, dropna=False, observed=True).ratio.max()
    report["terminal_bytes"] = (
        valid[valid.step.eq(8) | valid.branch.eq("single")]
        .groupby(names, dropna=False, observed=True)
        .total_bytes.mean()
    )
    save(report.reset_index(), out / "T4_statistics.csv")
