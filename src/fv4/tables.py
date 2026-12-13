import json, collections, itertools
import numpy as np
import pandas as pd
from scipy.stats import t as student
from .plan import key, sha, jobs
from .audit import rows, verify
from .common import atomic

dimensions = ["stage", "task", "mode", "N", "K", "branch", "method", "tau", "recovery"]
outcomes = [
    "acc",
    "loss",
    "acc_gap",
    "ref_acc",
    "loss_gap",
    "ratio",
    "inside",
    "flips",
    "prob_gap",
    "prob_max",
    "stable_margin",
    "contacts",
    "request_bytes",
    "total_bytes",
    "client_bytes",
    "server_bytes",
    "member_auc",
    "ref_member_auc",
    "gradient_calls",
    "prep_bytes",
    "distance",
    "score_max",
    "margin_at_delta",
    "abs_loss_gap",
    "response_evals",
    "avg_acc_gap",
    "avg_loss_gap",
    "avg_flips",
    "avg_prob_gap",
    "direct_indicator",
    "open_indicator",
]


def csv(frame, p):
    frame.to_csv(p, index=False, encoding="utf-8-sig", float_format="%.16g")


def interval(d):
    a = np.asarray(d, dtype=float)
    n = len(a)
    if n <= 1:
        return (None, None, None)
    h = student.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n)
    signs = np.asarray(list(itertools.product([-1, 1], repeat=n)), float)
    assert np.isfinite(a).all()
    p = np.mean(np.abs((signs * a).sum(1)) >= abs(a.sum()) - 16 * np.finfo(float).eps * np.abs(a).sum())
    return (a.mean() - h, a.mean() + h, float(p))


def primary(req, folder, smoke):
    main = req[req.stage == "fixed"].copy()
    single = main[main.branch == "single"]
    chain = main[main.branch == "chain"]
    keys = ["task", "mode", "seed", "chain"]
    base = chain[chain.method.isin(["PrefixReplay", "TBFU-Policy"])]
    by = []
    for who, block in base.groupby(keys, sort=True):
        sub = {m: g.sort_values("step") for m, g in block.groupby("method")}
        a = sub["TBFU-Policy"]
        b = sub["PrefixReplay"]
        assert a.step.tolist() == b.step.tolist() == list(range(1, 9))
        assert a.client.tolist() == b.client.tolist()
        assert a.total_bytes.is_monotonic_increasing and b.total_bytes.is_monotonic_increasing
        by.append(
            dict(
                zip(keys, who),
                traffic_MiB=(a.total_bytes.iloc[-1] - b.total_bytes.iloc[-1]) / 2**20,
                accuracy_pp=100 * (a.acc.mean() - b.acc.mean()),
                complete=not block.status.isin(["open", "blocked"]).any(),
                directly_served=(a.status == "direct").sum(),
                recovered=(a.status == "replay").sum(),
                unresolved=a.status.isin(["open", "blocked"]).sum(),
                maximum_ratio=a.ratio.max(),
            )
        )
    by = pd.DataFrame(by)
    csv(by, folder / "T2_chain_pairs.csv")
    design = by.groupby(["task", "seed"])
    assert design.size().eq(2 if smoke else 4).all()
    assert design["mode"].nunique().eq(2).all()
    assert design["chain"].nunique().eq(1 if smoke else 2).all()
    assert by.groupby("task").seed.nunique().eq(1 if smoke else 10).all()
    complete = by.groupby(["task", "seed"])["complete"].transform("all")
    paired = by[complete].groupby(["task", "seed"], as_index=False)[["traffic_MiB", "accuracy_pp"]].mean()
    csv(paired, folder / "T2_paired_seeds.csv")
    tests = []
    for task in sorted(main.task.unique()):
        for metric in ("traffic_MiB", "accuracy_pp"):
            x = paired.loc[paired.task == task, metric]
            low, high, p = interval(x)
            tests.append(
                dict(
                    task=task,
                    endpoint=metric,
                    n=len(x),
                    n_scheduled=1 if smoke else 10,
                    n_excluded=(1 if smoke else 10) - len(x),
                    estimate=x.mean(),
                    lower=low,
                    upper=high,
                    raw_p=p if not smoke else None,
                    holm_p=None,
                    clears_minus_1pp=low > -1.0 if low is not None and metric == "accuracy_pp" else None,
                )
            )
    if not smoke:
        mx = 0.0
        valid = sorted([a for a in tests if a["raw_p"] is not None], key=lambda a: a["raw_p"])
        for i, d in enumerate(valid):
            mx = max(mx, d["raw_p"] * (len(tests) - i))
            d["holm_p"] = min(mx, 1.0)
    csv(pd.DataFrame(tests), folder / "T2_inference.csv")
    metrics = []
    for (task, mode), g in chain.groupby(["task", "mode"]):
        q = g[g.method == "TBFU-Candidate"]
        a = g[g.method == "TBFU-Policy"]
        env = g[g.method == "TBFU-Envelope"]
        b = single[(single.task == task) & (single["mode"] == mode) & (single.method == "TBFU-Candidate")]
        ns = len(single[(single.task == task) & (single["mode"] == mode) & (single.method == "TBFU-Policy")])
        metrics.append(
            dict(
                task=task,
                mode=mode,
                n_single_scheduled=ns,
                n_single=len(b),
                single_unavailable=ns - len(b),
                single_pass=int(b.inside.sum()),
                n_candidate=len(q),
                candidate_unavailable=len(a) - len(q),
                candidate_pass=int(q.inside.sum()),
                candidate_worst=q.ratio.max(),
                flip_pct=q.flips.mean() * 100,
                n_scheduled=len(a),
                direct=(a.status == "direct").sum(),
                replay=(a.status == "replay").sum(),
                open_count=a.status.isin(["open", "blocked"]).sum(),
                acc_pct=100 * a.acc.mean(),
                gap_pp=100 * a.acc_gap.mean(),
                post_reset=a.post_reset.sum(),
                absent_since_reset=a.absent_since_reset.sum(),
                n_verified=a.verified.eq(True).sum(),
                n_bit_equal=a.bit_equal.eq(True).sum(),
                integrity_failures=a.integrity.eq(False).sum(),
                support_replay=a.reason.eq("support_replay").sum(),
                dense_recovery=a.reason.eq("dense_recovery").sum(),
                envelope_n=len(env),
                envelope_finite=env.radius.notna().sum(),
                envelope_direct=env.status.eq("direct").sum(),
                violations=env.covered.eq(False).sum(),
            )
        )
    csv(pd.DataFrame(metrics), folder / "T2_primary.csv")
    assert by.shape[0] == (8 if smoke else 160)
    assert sum((d["post_reset"] for d in metrics)) == (24 if smoke else 480)
    assert not sum((d["violations"] for d in metrics))
    assert all((t["n"] == 1 for t in tests)) if smoke else all((t["n"] <= 10 for t in tests))
    group = main[main.method.eq("TBFU-Policy")].copy()
    group["direct"] = group.status.eq("direct")
    group["resolved"] = group.status.isin(["direct", "replay"])
    group["exact"] = group.bit_equal.eq(True)
    group["dense"] = group.reason.eq("dense_recovery")
    group["assisted"] = group.reason.eq("support_replay")
    group["post"] = group.post_reset.eq(True)
    names = ["resolved", "direct", "exact", "dense", "assisted", "post"]
    summaries = []
    for keys in (["branch", "task", "mode", "seed"], ["branch", "task", "mode"], ["branch"]):
        g = group.groupby(keys, observed=True)
        a = g[names].sum()
        a["scheduled"] = g.size()
        a["direct_fraction"] = a.direct / a.scheduled
        a["complete_fraction"] = a.resolved / a.scheduled
        a["unresolved"] = a.scheduled - a.resolved
        summaries.append(a.reset_index().assign(scope="_".join(keys)))
    csv(pd.concat(summaries, ignore_index=True), folder / "T2_completeness.csv")
    cash = (
        by.groupby("task")
        .agg(
            n_chains=("complete", "size"),
            n_completed=("complete", "sum"),
            direct=("directly_served", "sum"),
            recovered=("recovered", "sum"),
            unresolved=("unresolved", "sum"),
            traffic_MiB=("traffic_MiB", "mean"),
        )
        .reset_index()
    )
    cash["scheduled"] = 8 * cash.n_chains
    csv(cash, folder / "T2_task_coverage.csv")


def mechanism(req, out, smoke):
    secondary = req[req.stage.eq("binary_control")].copy()
    assert secondary.task.eq("Adult").all()
    controls = ["TBFU-Policy", "DirectMatched", "PrefixReplay", "TBFU-Envelope", "Replay"]
    a = secondary[secondary.method.isin(controls)]
    keys = ["task", "mode", "seed", "branch", "chain", "step", "client"]
    z = a.pivot(
        index=keys, columns="method", values=["total_bytes", "acc", "latency_ns", "lifecycle_ns", "contacts"]
    )
    assert z.notna().all().all() and len(z) == (18 if smoke else 640)
    g = a.groupby(["mode", "seed", "method", "branch"], dropna=False, observed=True)
    f = g[["acc", "loss", "flips", "ratio", "contacts", "prep_bytes", "request_bytes"]].mean()
    f["n_scheduled"] = g.size()
    f["n_direct"] = g.status.apply(lambda z: z.eq("direct").sum())
    f["n_replay"] = g.status.apply(lambda z: z.eq("replay").sum())
    f["n_bit_equal"] = g.bit_equal.apply(lambda z: z.eq(True).sum() if z.notna().any() else np.nan)
    terminal = a[a.branch.eq("single") | a.step.eq(8)].groupby(
        ["mode", "seed", "method", "branch"], dropna=False, observed=True
    )
    f["terminal_bytes"] = terminal.total_bytes.mean()
    f["terminal_lifecycle_s"] = terminal.lifecycle_ns.mean() / 1000000000.0
    csv(f.reset_index(), out / "T4_Adult_squared_control.csv")
    prefix = req[req.stage.eq("fixed") & req.task.eq("Adult") & req.method.eq("TBFU-Policy")]
    assert set(map(tuple, prefix[keys].to_numpy())) == set(z.index)
    assert len(prefix) == len(z)


def network_report(req, s, out):
    x = req.loc[req.stage.eq("network")].copy()
    eligible = x.loc[x.method.eq("SIFU_single"), "calibration_eligible"]
    assert eligible.notna().all() and eligible.nunique() == 1
    tab = s[s.stage.eq("network")].copy()
    tab["calibration_eligible"] = tab.method.eq("SIFU_single").map(
        {False: None, True: bool(eligible.iloc[0])}
    )
    tab["diagnostic_only"] = tab.method.eq("SIFU_single") & (not bool(eligible.iloc[0]))
    tab["reference"] = tab.method.map(x.groupby("method").reference.first())
    tab["n_inside"] = tab.set_index(["mode", "method"]).index.map(
        x.groupby(["mode", "method"]).inside.sum().to_dict()
    )
    csv(tab, out / "T5_network.csv")
    keys = ["mode", "seed", "client", "chain", "step"]
    cols = ["acc", "loss", "avg_flips", "avg_prob_gap", "total_bytes", "contacts"]
    a = x[x.method.eq("adaptive")][keys + cols]
    b = x[x.method.ne("adaptive")].merge(a, on=keys, how="left", validate="m:1", suffixes=("", "_adaptive"))
    assert b.acc_adaptive.notna().all()
    for c in cols:
        b["diff_" + c] = b[c + "_adaptive"] - b[c]
    g = b.groupby(["mode", "seed", "method"], observed=True)
    z = g[["diff_" + c for c in cols]].mean()
    z["n_requests"] = g.size()
    z = z.reset_index()
    z["diagnostic_only"] = z.method.eq("SIFU_single") & (not bool(eligible.iloc[0]))
    csv(z, out / "T5_network_pairs.csv")


def summarize(req, out, denominators):
    keys = [x for x in dimensions if x in req]
    cols = [x for x in outcomes if x in req]
    a = req.sort_values("step")
    g = a.groupby(keys + ["seed"], dropna=False, sort=True, observed=True)
    seed = g[cols].mean()
    seed["n_positions"] = g.size()
    seed["max_ratio"] = g.ratio.max()
    seed = seed.reset_index()
    last = (
        a[a.step.eq(8) | a.branch.ne("chain")]
        .groupby(keys + ["seed"], dropna=False, observed=True)["total_bytes"]
        .mean()
        .rename("terminal_total_bytes")
    )
    seed = seed.merge(last.reset_index(), on=keys + ["seed"], how="left", validate="1:1")
    csv(seed, out / "paired_method_seed_means.csv")
    overall = seed.groupby(keys, dropna=False, observed=True)
    s = overall[[c for c in cols if c != "total_bytes"] + ["terminal_total_bytes"]].mean()
    s["n_seeds"] = overall.size()
    s["positions"] = overall["n_positions"].sum()
    s["max_ratio"] = overall.max_ratio.max()
    s = s.reset_index()
    for label, tracks in [
        ("T3_peers", ["avg", "aux", "coop", "fats"]),
        ("T4_components", ["ablation", "sensitivity"]),
        ("F5_scale", ["scale"]),
    ]:
        table = s[s.stage.isin(tracks)].copy()
        if label == "T4_components":
            match = ["stage", "task", "mode", "method", "branch", "tau"]
            table = denominators.reset_index().merge(
                table.rename(columns={"n_seeds": "n_observed_seeds"}), on=match, how="left", validate="1:1"
            )
            assert table.positions.fillna(0).eq(table.n_completed).all()
            table["positions"] = table.positions.fillna(0).astype(int)
            table["n_observed_seeds"] = table.n_observed_seeds.fillna(0).astype(int)
        csv(table, out / (label + ".csv"))
    network_report(req, s, out)
    stages = ["fixed", "scale", "sensitivity", "avg"]
    wanted = req[req.stage.isin(stages)]
    csv(
        wanted.groupby(keys + ["seed", "step"], dropna=False, observed=True)[cols].mean().reset_index(),
        out / "F3_F4_F5_steps.csv",
    )
    m = req[(req.stage == "fixed") & (req.method == "TBFU-Candidate")]
    z = []
    for _, r in m.iterrows():
        if not isinstance(r.get("margin_hist"), list):
            continue
        for i, (size, changed) in enumerate(zip(r.margin_hist, r.flip_hist)):
            z.append(
                dict(
                    task=r.task,
                    mode=r["mode"],
                    seed=r.seed,
                    branch=r.branch,
                    chain=r.chain,
                    step=r.step,
                    bin=i,
                    n=size,
                    flips=changed,
                )
            )
    csv(pd.DataFrame(z), out / "F3_margin_bins.csv")
    ext = req[req.stage.isin(["avg", "aux", "coop", "fats"])]
    on = ["stage", "task", "mode", "seed", "N", "K", "branch", "chain", "step", "client", "reference_hash"]
    own = ext[ext.method.eq("TBFU")].copy()
    assert own[["contacts", "missing_map_visits", "release_path", "verification_failed"]].notna().all().all()
    own["own_replay"] = own.contacts.gt(0)
    own["own_missing"] = own.missing_map_visits.gt(0)
    own["own_mixed"] = own.own_missing & own.map_visits.gt(0)
    own["own_path"] = own.release_path
    own["own_failure"] = own.verification_failed.eq(True)
    paths = ["own_path", "own_replay", "own_missing", "own_mixed", "own_failure"]
    metrics = [
        "acc",
        "ratio",
        "flips",
        "total_bytes",
        "abs_loss_gap",
        "request_bytes",
        "contacts",
        "latency_ns",
    ]
    cmp = own[on + metrics + paths]
    other = ext[ext.method != "TBFU"]
    p = other.merge(cmp, on=on, how="inner", validate="m:1", suffixes=("", "_own"))
    assert len(p) == len(other)
    diff = []
    for name in metrics:
        diff.append("paired_" + name)
        p[diff[-1]] = p[name + "_own"] - p[name]
    p.loc[p.stage.eq("fats") & p.method.eq("Fresh"), "paired_ratio"] = np.nan
    p.loc[p.branch.eq("chain") & p.step.ne(8), "paired_total_bytes"] = np.nan
    for specific, name in [(False, "T3_pair_differences"), (True, "T3_pair_by_actual_path")]:
        groupkeys = keys + ["seed"] + (paths if specific else [])
        groups = p.groupby(groupkeys, dropna=False, observed=True)
        paired = groups[diff].mean()
        paired["positions"] = groups.size()
        paired["endpoints"] = groups.paired_total_bytes.count()
        if not specific:
            assert (paired["endpoints"] > 0).all()
            paired["n_with_contacts"] = groups.own_replay.sum()
            paired["n_with_missing_visits"] = groups.own_missing.sum()
        assert paired.positions.sum() == len(other)
        csv(paired.reset_index(), out / (name + ".csv"))
    f = ext.loc[ext.stage.eq("fats")]
    assert f.hit.notna().all()
    hits = f.groupby(["task", "mode", "seed", "method", "hit"], dropna=False, observed=True)
    split = hits[["suffix_length", "acc", "loss", "abs_loss_gap", "total_bytes", "contacts"]].mean()
    split["n"] = hits.size()
    assert split.n.sum() == len(f)
    csv(split.reset_index(), out / "T3_FATS_by_hit.csv")
    group = own.groupby(keys + ["seed", "status"] + paths, dropna=False, observed=True)
    detail = group[
        ["acc", "loss", "ratio", "flips", "request_bytes", "contacts", "map_visits", "missing_map_visits"]
    ].mean()
    detail["positions"] = group.size()
    assert detail.positions.sum() == len(own)
    csv(detail.reset_index(), out / "T3_candidate_and_replay.csv")
    scale = req[
        req.stage.isin(["scale", "fixed"])
        & req.branch.eq("chain")
        & req.method.isin(["TBFU-Policy", "PrefixReplay"])
    ]
    index = ["stage", "task", "mode", "N", "K", "seed", "chain"]
    z = scale.pivot(index=index + ["step"], columns="method", values="total_bytes")
    assert z.notna().all().all()
    delta = (z["TBFU-Policy"] - z["PrefixReplay"]).unstack("step").sort_index(axis=1)
    assert delta.columns.tolist() == list(range(1, 9)) and (not delta.isna().any().any())
    crossing = delta.lt(0)
    outrows = pd.DataFrame(
        dict(
            first_lower=crossing.idxmax(axis=1).where(crossing.any(axis=1)),
            crossed=crossing.any(axis=1),
            gap_eight_bytes=delta[8],
            policy_per_withdrawal=z["TBFU-Policy"].xs(8, level="step") / 8,
            prefix_per_withdrawal=z["PrefixReplay"].xs(8, level="step") / 8,
        )
    )
    csv(outrows.reset_index(), out / "F5_crossover.csv")


def collect(plan, attempts, out, smoke):
    assert list(plan) == list(jobs(smoke)), "incomplete declared plan"
    kinds = collections.defaultdict(list)
    audit = []
    times = []
    scheduled = []
    sources = set()
    for j, a in zip(plan, attempts, strict=True):
        meta = json.loads((a / "done.json").read_bytes())
        assert meta["job"] == j and meta["artifacts"]["rows.jsonl"] == sha(a / "rows.jsonl")
        sources.add(meta["id"])
        checked = verify(a, j)
        assert checked == meta["audit"], ("audit drift", key(j))
        part = checked["partition"]
        audit.append(part)
        scheduled.extend(checked["scheduled"])
        times.append(
            dict(
                j,
                job=key(j),
                seconds=meta["seconds"],
                peak_cuda_bytes=meta["peak_cuda_bytes"],
                failures=len(checked["failures"]),
                **checked["kinds"],
            )
        )
        for row in rows(a):
            if row["kind"] in ("diagnostic", "training", "binary_diagnostic", "binary_training") and row.get(
                "status"
            ) in ("map_failure", "diverged", "failed"):
                kinds["exceptions"].append(row)
            kinds[row["kind"]].append(row)
    assert len(sources) == 1
    parts = pd.DataFrame(audit)
    assert len(parts) == len(plan) and parts["role"].nunique() == 1
    paired = ["task", "seed", "N", "K", "rounds"]
    for c in ("eval_hash", "owners_hash", "plan_hash", "requests_hash", "fit_hash", "validation_hash"):
        assert parts.groupby(paired)[c].nunique().eq(1).all(), ("pairing mismatch", c)
    assert parts.groupby(["task", "seed", "N", "mode"])["assignment"].nunique().eq(1).all()
    csv(parts, out / "T1_inputs.csv")
    csv(pd.DataFrame(times), out / "operational_timing.csv")
    coverage = pd.DataFrame(scheduled)
    csv(coverage, out / "T4_planned_cells.csv")
    groups = coverage.groupby(
        ["stage", "task", "mode", "method", "branch", "tau"], observed=True, dropna=False
    )
    denominators = groups[["n_scheduled", "n_completed", "n_unavailable"]].sum()
    denominators["n_seeds"] = groups.size()
    denominators["n_failed_seeds"] = groups.failure.count()
    csv(denominators.reset_index(), out / "T4_coverage.csv")
    curves = pd.DataFrame(kinds["curve"])
    assert pd.DataFrame(kinds["calibration"]).record_hash.nunique() == 1
    ablation = curves[curves.stage.eq("ablation")]
    train = ablation.groupby(["task", "mode", "seed", "method"], observed=True).status
    d = train.size().rename("scheduled_rounds").to_frame()
    d["valid_rounds"] = train.apply(lambda a: a.eq("ok").sum())
    d["complete"] = d.valid_rounds.eq(d.scheduled_rounds)
    csv(d.reset_index(), out / "T4_training_coverage.csv")
    for kind, group in kinds.items():
        if kind == "request":
            continue
        table = pd.DataFrame(group)
        csv(
            table,
            out
            / ("F4_faults.csv" if kind == "fault" else "F5_curves.csv" if kind == "curve" else kind + ".csv"),
        )
    req = pd.DataFrame(kinds["request"])
    binary = pd.DataFrame(kinds["binary_request"])
    assert binary.task.eq("Adult").all() and binary.stage.eq("fixed").all()
    binary["stage"] = "binary_control"
    req = pd.concat([req, binary], ignore_index=True)
    req["abs_loss_gap"] = req.loss_gap.abs()
    req["direct_indicator"] = (req.status == "direct").astype(int)
    req["open_indicator"] = req.status.isin(["open", "blocked"]).astype(int)
    csv(req[req.stage.ne("binary_control")], out / "all_requests.csv")
    from .service_summary import service, fault_summary

    service(req, pd.DataFrame(kinds["direct"]), out, smoke)
    fault_summary(pd.DataFrame(kinds["fault"]), pd.DataFrame(kinds["strict_fault"]), out)
    primary(req, out, smoke)
    mechanism(req, out, smoke)
    summarize(req, out, denominators)
    atomic(
        out / "coverage.json",
        dict(
            role="SMOKE_ONLY" if smoke else "FORMAL",
            work_items=len(plan),
            source_id=next(iter(sources)),
            n_by_stage=collections.Counter((j["stage"] for j in plan)),
            records={k: len(v) for k, v in kinds.items()},
            diagnostic_unavailable=int(coverage.n_unavailable.sum()),
            unique_methods={
                st: sorted(req.loc[req.stage == st, "method"].unique()) for st in sorted(req.stage.unique())
            },
            unit="seed",
            note="Job duration excluded from inference. Binary Adult is a separate mechanism control.",
        ),
    )
