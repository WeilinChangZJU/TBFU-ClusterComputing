import hashlib
import json

import numpy as np
import pandas as pd


def run(src, out, receipt):
    used = {}
    tables = {}

    def load(name, **kw):
        file = src / (name + ".csv")
        m = hashlib.sha256()
        with file.open("rb") as stream:
            for buf in iter(lambda: stream.read(1 << 20), b""):
                m.update(buf)
        assert m.hexdigest() == receipt["tables"][file.name], file
        used[file.name] = m.hexdigest()
        return pd.read_csv(file, low_memory=False, **kw)

    def save(name, x):
        x.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.15g")
        tables[name] = len(x)

    def truth(col):
        values = col.astype(str)
        assert values.isin(["1", "True", "0", "False"]).all(), values.unique()
        return values.isin(["1", "True"])

    def same(x, y):
        np.testing.assert_allclose(x, y, atol=2e-14, rtol=3e-12)

    def check_pairs(x, y, keys, cols):
        assert not x.duplicated(keys).any() and not y.duplicated(keys).any()
        x = x.set_index(keys).sort_index()
        y = y.set_index(keys).sort_index()
        assert x.index.equals(y.index)
        for c in cols:
            if x[c].dtype.kind in "fiu":
                same(x[c], y[c])
            else:
                assert x[c].equals(y[c]), c
        return len(x)

    key = ["task", "mode", "seed"]
    base = key + ["branch", "chain", "step", "client"]
    seeds = list(range(1001, 1006))
    tasks = ["Adult", "CIFAR-10", "FEMNIST", "CIFAR-100"]

    def secondary(x):
        return x.seed.isin(seeds)

    cols = (
        base
        + (
            "stage method tau ratio inside acc acc_gap loss loss_gap flips prep_bytes offset_bytes "
            "server_bytes client_bytes total_bytes initial_bytes live_bytes request_cumulative_bytes delta distance "
            "pre_distance pre_inside radius status reason ref_acc ref_loss n_eval retired_contacts prob_gap prob_max "
            "cache_error_max offset_max_error pair_algebra_error model_sha reference_sha verified"
        ).split()
    )
    raw = load("all_requests", usecols=cols)
    raw = raw[raw.stage.isin(["ablation", "sensitivity", "fixed"]) & secondary(raw)].copy()
    raw["inside"] = truth(raw.inside)
    abl = raw[raw.stage.eq("ablation")].copy()
    sens = raw[raw.stage.eq("sensitivity")].copy()
    fix = raw[raw.stage.eq("fixed")].copy()
    direct = load("direct")
    assert len(abl) == 5120 and len(sens) == 12640 and len(direct) == 3840
    assert set(direct.task) == set(tasks[1:]) and set(direct.method) == {
        "Direct64",
        "Direct8",
        "Schur64",
        "Schur8",
    }
    assert direct.equal_replay.eq(direct.method.eq("Direct64")).all()
    assert direct.status.eq("candidate").all() and direct.contacts.eq(0).all()
    assert (direct.total_bytes == direct.initial_bytes + direct.prep_bytes + direct.live_bytes).all()
    assert (
        direct.lifecycle_ns
        == direct.initial_ns + direct.prep_ns + direct.request_cumulative_ns + direct.live_cumulative_ns
    ).all()
    assert direct["seed"].isin(seeds).all()
    direct["stage"] = "statistics"
    for x in [abl, sens, direct]:
        assert not x.duplicated(base + ["method", "tau"]).any()
        assert x.groupby(key + ["method", "tau", "branch"]).size().eq(16).all()
        assert x.retired_contacts.eq(0).all()
        assert x["inside"].eq(x.distance <= x.delta).all()
        same(x.ratio, x.distance / x.delta)
        assert x.groupby(base)[["n_eval", "ref_acc", "ref_loss"]].nunique().eq(1).all().all()
        same(x.acc - x.ref_acc, x.acc_gap)
        same(x.loss - x.ref_loss, x.loss_gap)
        matched = x.merge(
            fix[fix.method.eq("Replay")][base + ["n_eval", "acc", "loss"]],
            how="left",
            on=base,
            suffixes=("", "_ref"),
            validate="m:1",
        )
        same(matched.acc_ref, matched.ref_acc)
        same(matched.loss_ref, matched.ref_loss)
        same(matched.n_eval_ref, matched.n_eval)
    planned = load("T4_planned_cells")
    plan_key = key + ["stage", "method", "tau", "branch"]
    counts = (
        pd.concat([abl, sens], ignore_index=True).groupby(plan_key).size().rename("n_scheduled").reset_index()
    )
    assert planned.n_unavailable.eq(0).all() and planned.n_completed.eq(planned.n_scheduled).all()
    check_pairs(counts, planned, plan_key, ["n_scheduled"])
    checks = load("check")
    g = checks.loc[
        checks.stage.isin(["fixed", "ablation", "sensitivity"])
        & checks.method.eq("partition")
        & secondary(checks)
    ]
    assert len(g) == 120 and g.groupby(key).stage.nunique().eq(3).all()
    assert (
        g.groupby(key)[["assignment", "plan_hash", "requests_hash", "eval_hash", "owners_hash"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    assert g.role.eq("official").all()
    identity = checks.loc[checks.method.eq("ContinuationIdentity"), key + ["max_discrepancy"]]
    assert len(identity) == 40 and identity.max_discrepancy.max() < 1e-8
    save("continuation_identity", identity)
    comparison = ["acc", "distance", "flips", "ratio", "loss", "offset_bytes"]
    denominators = {}
    branch = abl[abl.method.eq("TBFU-Candidate")]
    candidate = fix[fix.method.eq("TBFU-Candidate")]
    denominators["candidate_abl_vs_fixed"] = check_pairs(branch, candidate, base, comparison)
    denominators["candidate_schur8_vs_fixed"] = check_pairs(
        direct[direct.method.eq("Schur8")],
        candidate[candidate.task.ne("Adult")],
        base,
        comparison + ["model_sha"],
    )
    denominators["direct64_vs_replay"] = check_pairs(
        direct[direct.method.eq("Direct64")],
        fix[fix.method.eq("Replay") & fix.task.ne("Adult")],
        base,
        ["acc", "loss", "model_sha"],
    )
    sing = branch[branch.branch.eq("single")]
    denominators["candidate_bits8_vs_abl"] = check_pairs(
        sens[sens.method.eq("Bits8")], sing, base, comparison + ["prep_bytes"]
    )
    denominators["candidate_locations3_vs_abl"] = check_pairs(
        sens[sens.method.eq("Locations3")], sing[sing.task.eq("Adult")], base, comparison + ["prep_bytes"]
    )
    denominators["candidate_rank1e10_vs_abl"] = check_pairs(
        sens[sens.method.eq("Rank1e-10")], sing[sing.task.ne("Adult")], base, comparison + ["prep_bytes"]
    )
    chain = branch[branch.branch.eq("chain")]
    for tau, t in sens[sens.method.eq("TBFU-Candidate")].groupby("tau"):
        denominators["candidate_trajectory_at_" + str(tau)] = check_pairs(
            t, chain, base, ["acc", "distance", "flips", "loss", "offset_bytes"]
        )
    assert len(direct[direct.branch.eq("chain")]) == 1920
    combined = pd.concat([abl, sens, direct], ignore_index=True)
    combined["abs_loss"] = combined.loss_gap.abs()
    combined["abs_acc_pp"] = 100 * combined.acc_gap.abs()
    combined["terminal"] = combined.step.eq(8) | combined.branch.eq("single")
    combined["terminal_MiB"] = combined.total_bytes.where(combined.terminal) / 2**20
    combined["server_MiB"] = combined.server_bytes.where(combined.terminal) / 2**20
    combined["records_KiB"] = combined.offset_bytes.where(combined.terminal) / 1024
    combined["prep_KiB"] = combined.prep_bytes / 1024
    combined["latency_ms"] = combined.latency_ns / 1e6
    combined["terminal_s"] = combined.lifecycle_ns.where(combined.terminal) / 1e9
    combined["flip_pct"] = 100 * combined.flips
    combined["accuracy_pp"] = 100 * combined.acc_gap

    def summarize(frame, idx):
        g = frame.groupby(idx, dropna=False)
        tab = g.agg(
            n=("step", "size"),
            terminals=("terminal", "sum"),
            inside=("inside", "sum"),
            mean_r=("ratio", "mean"),
            median_r=("ratio", "median"),
            max_r=("ratio", "max"),
            mean_flip_pct=("flip_pct", "mean"),
            worst_flip_pct=("flip_pct", "max"),
            mean_absolute_loss_gap=("abs_loss", "mean"),
            accuracy_pp=("accuracy_pp", "mean"),
            max_abs_acc_pp=("abs_acc_pp", "max"),
            mean_probability_gap=("prob_gap", "mean"),
            prep_KiB=("prep_KiB", "mean"),
            terminal_MiB=("terminal_MiB", "mean"),
            server_MiB=("server_MiB", "mean"),
            offset_KiB=("records_KiB", "mean"),
            p50_ms=("latency_ms", "median"),
            lifecycle_s=("terminal_s", "mean"),
            max_cache_gap=("cache_error_max", "max"),
        )
        tab["p95_r"] = g.ratio.quantile(0.95)
        return tab.reset_index()

    spec = ["stage", "branch", "method", "tau"]
    for name, extra in [("seeds", key), ("layouts", key[:2]), ("tasks", key[:1]), ("pooled", [])]:
        save("responses_" + name, summarize(combined, spec + extra))
    save("chain_steps", summarize(combined[combined.branch.eq("chain")], spec + ["task", "step"]))
    a = combined.loc[(combined.stage.eq("statistics") | combined.stage.eq("ablation"))].copy()
    a["scope"] = np.where(a.task.eq("Adult"), "logistic", "images")
    save("table4", summarize(a, ["scope"] + spec))
    env = sens[sens.method.eq("TBFU-Envelope")].copy()
    env["eligible"] = truth(env.pre_inside)
    assert env.eligible.eq(env.pre_distance <= env.delta).all()
    env["pre_r"] = env.pre_distance / env.delta
    env["bound_ratio"] = env.radius / env.delta
    env["valid"] = truth(env.verified)
    env["direct"] = env.status.eq("direct")
    env["finite"] = env.radius.notna()
    env["can_release"] = env.valid & env.radius.le(env.delta - 1.0e-12)
    assert env.direct.eq(env.can_release).all() and (~env.direct).all()
    assert env.distance.eq(0.0).all() and env.cache_error_max.eq(0.0).all()
    for tau, t in env.groupby("tau"):
        denominators["guard_vs_replay_" + str(tau)] = check_pairs(
            t, fix[fix.method.eq("Replay") & fix.branch.eq("chain")], base, ["model_sha"]
        )
    assert env.groupby(base).pre_distance.nunique().eq(1).all()
    for name, extra in [("seeds", key), ("tasks", ["task"]), ("pooled", [])]:
        out_tau = env.groupby(extra + ["tau"]).agg(
            n=("step", "size"),
            eligible=("eligible", "sum"),
            max_pre_r=("pre_r", "max"),
            mean_pre_r=("pre_r", "mean"),
            finite=("finite", "sum"),
            valid=("valid", "sum"),
            direct=("direct", "sum"),
            min_finite_bound_over_delta=("bound_ratio", "min"),
            max_finite_bound_over_delta=("bound_ratio", "max"),
            max_release_error=("distance", "max"),
        )
        save("tolerance_" + name, out_tau.reset_index())
    save("guard_reasons", env.groupby(key + ["tau", "reason"]).size().rename("n").reset_index())

    cost = load("cost")
    cost = cost[cost.stage.isin(["ablation", "sensitivity"])].copy()
    assert (cost.prep_bytes == cost.upload_bytes + cost.download_bytes).all()
    assert not cost.duplicated(key + ["stage", "method"]).any()

    def summarize_cost(r):
        q = np.asarray(json.loads(r.rank_deficits), int)
        c = np.asarray(json.loads(r.retained_condition.replace("None", "null")), float)
        h = int(r.contributors)
        if len(q):
            assert len(q) == len(c) == h
            if str(r.method).startswith(("Bits", "Rank")):
                width = 8 if r.bits == 64 else 2 if r.bits == 16 else 1
                scale = 0 if r.bits == 64 else 4
                assert sum(74 + scale + width * k * (k + 1) // 2 for k in q if k > 0) == r.prep_bytes
            return pd.Series(
                dict(
                    n_factorized=len(q),
                    full_rank=int((q == 0).sum()),
                    mean_q=q.mean(),
                    max_q=q.max(),
                    condition_max=np.nanmax(c),
                    zero_rank=np.isnan(c).sum(),
                )
            )
        return pd.Series(
            dict(
                n_factorized=0,
                full_rank=np.nan,
                mean_q=np.nan,
                max_q=np.nan,
                condition_max=np.nan,
                zero_rank=np.nan,
            )
        )

    cost = pd.concat([cost, cost.apply(summarize_cost, axis=1)], axis=1)
    keep = key + [
        "stage",
        "method",
        "variant",
        "contributors",
        "n_factorized",
        "full_rank",
        "zero_rank",
        "mean_q",
        "max_q",
        "condition_max",
        "bits",
        "rank_cutoff",
        "basis_messages",
        "locations",
        "anchors",
        "bound_bytes",
        "upload_bytes",
        "download_bytes",
        "prep_bytes",
        "server_bytes",
        "client_bytes",
        "client_preparation_peak",
    ]
    save("map_cost_seeds", cost[keep])
    group = cost.groupby(["stage", "task", "method"])
    cost_summary = group.agg(
        n=("method", "size"),
        contributors=("contributors", "sum"),
        factorized=("n_factorized", "sum"),
        full_rank=("full_rank", lambda x: x.sum(min_count=1)),
        zero_rank=("zero_rank", lambda x: x.sum(min_count=1)),
        max_q=("max_q", "max"),
        max_condition=("condition_max", "max"),
        mean_anchors=("anchors", "mean"),
        mean_prep_B=("prep_bytes", "mean"),
        mean_server_B=("server_bytes", "mean"),
        mean_bound_B=("bound_bytes", "mean"),
    )
    cost_summary["mean_q"] = (cost.mean_q * cost.n_factorized).groupby(
        [cost.stage, cost.task, cost.method]
    ).sum() / cost_summary.factorized.replace(0, np.nan)
    save("map_cost_tasks", cost_summary.reset_index())
    for label in ["Bits6", "Bits7"]:
        q = sens[sens.method.eq(label) & sens.task.ne("Adult")]
        check_pairs(q, sing[sing.task.ne("Adult")], base, ["prep_bytes"])

    contrasts = []

    def contrast(y, test, control, what):
        keep = [
            "ratio",
            "flips",
            "prep_bytes",
            "offset_bytes",
            "inside",
            "acc",
            "loss_gap",
            "total_bytes",
            "server_bytes",
        ]
        c = y[y.method.eq(control)][base + keep]
        z = y[y.method.eq(test)][base + keep].merge(c, on=base, suffixes=("", "_base"), validate="1:1")
        assert len(z) == (y.method == test).sum() and len(z) > 0
        z["pair"] = what
        z["test"] = test
        z["control"] = control
        terminal = z.step.eq(8) | z.branch.eq("single")
        z["delta_r"] = z.ratio - z.ratio_base
        z["delta_acc_pp"] = 100 * (z.acc - z.acc_base)
        z["delta_flips_pp"] = 100 * (z.flips - z.flips_base)
        z["delta_abs_loss"] = z.loss_gap.abs() - z.loss_gap_base.abs()
        z["delta_prep_B"] = z.prep_bytes - z.prep_bytes_base
        z["delta_offset_B"] = (z.offset_bytes - z.offset_bytes_base).where(terminal)
        z["delta_server_B"] = (z.server_bytes - z.server_bytes_base).where(terminal)
        z["delta_total_B"] = (z.total_bytes - z.total_bytes_base).where(terminal)
        z["new_failures"] = (~z.inside & z.inside_base).astype(int)
        z["recovered"] = (z.inside & ~z.inside_base).astype(int)
        contrasts.append(z)

    for m in ["NoComplement", "NoIntercept", "FirstOrder", "PublicOnly", "PrivateSlope"]:
        contrast(abl[abl.branch.eq("single")], m, "TBFU-Candidate", "ablation")
    for m in ["Frozen", "FullResidual", "FullPair"]:
        contrast(abl[abl.branch.eq("chain")], m, "TBFU-Candidate", "continuation")
    for m in ["Direct8", "Direct64"]:
        contrast(direct, m, m.replace("Direct", "Schur"), "statistics")
    for m in sorted(set(sens[sens.branch.eq("single")].method) - {"Bits8"}):
        contrast(sens, m, "Bits8", "sensitivity")
    delta = pd.concat(contrasts, ignore_index=True)
    keys = ["pair", "test", "control", "task", "branch"]
    measures = [i for i in delta if i.startswith("delta_")]
    g = delta.groupby(keys + ["seed"])
    paired = g[measures].mean()
    paired["positions"] = g.size()
    paired["new_failures"] = g.new_failures.sum()
    paired["recovered"] = g.recovered.sum()
    paired = paired.reset_index()
    assert paired.positions.eq(32).all()
    save("paired_effects_seeds", paired)
    g = paired.groupby(keys)
    effect = g[measures].mean()
    effect["seeds"] = g.size()
    effect["sd_delta_r"] = g.delta_r.std()
    effect["min_delta_r"] = g.delta_r.min()
    effect["max_delta_r"] = g.delta_r.max()
    effect["seeds_larger_r"] = g.delta_r.agg(lambda x: (x > 0).sum())
    effect["new_failures"] = g.new_failures.sum()
    effect["recovered"] = g.recovered.sum()
    save("paired_effects_tasks", effect.reset_index())

    curves = load("F5_curves")
    f = curves[curves.stage.eq("ablation")].copy()
    assert len(f) == 128000 and f.status.eq("ok").all()
    assert f.groupby(key + ["method"])["round"].nunique().eq(200).all()
    assert f.groupby(key).method.nunique().eq(16).all()
    assert set(f.method) == {
        x + "_" + y
        for x in ["One", "Four", "Adaptive", "Matched"]
        for y in ["MeanPub", "MeanRaw", "ZeroFill", "Average"]
    }
    denominators["curve_vs_fixed"] = check_pairs(
        f[f.method.eq("Adaptive_MeanPub")],
        curves[curves.stage.eq("fixed") & secondary(curves)],
        key + ["round"],
        [
            "validation_acc",
            "validation_loss",
            "norm",
            "direction_mse",
            "alignment_lhs",
            "alignment_rhs",
            "corrected_variance",
        ],
    )
    assert (
        f[
            [
                "validation_acc",
                "validation_loss",
                "norm",
                "direction_mse",
                "alignment_lhs",
                "alignment_rhs",
                "corrected_variance",
            ]
        ]
        .notna()
        .all()
        .all()
    )
    f["raw_variance"] = f.corrected_variance + (f.alignment_lhs - f.alignment_rhs) / (f.N - 1)
    assert f.raw_variance.gt(0).all()
    f["strict_decrease"] = f.alignment_lhs.gt(f.alignment_rhs)
    f["tie"] = f.alignment_lhs.eq(f.alignment_rhs)
    f["increase"] = f.alignment_lhs.lt(f.alignment_rhs)
    assert f[f["round"] == 1].tie.all()
    f["same_input_ratio"] = f.corrected_variance / f.raw_variance
    factor = 1 / f.K - 1 / f.N
    f["expected_mse"] = factor * f.corrected_variance
    f["raw_mse"] = factor * f.raw_variance
    f["validation_pct"] = 100 * f.validation_acc

    def train_summary(tab, idx):
        g = tab.groupby(idx)
        df = g.agg(
            rounds=("round", "size"),
            strict_decrease=("strict_decrease", "sum"),
            tie=("tie", "sum"),
            increase=("increase", "sum"),
            direction_mse=("direction_mse", "mean"),
            mean_conditional_mse=("expected_mse", "mean"),
            mean_uncorrected_mse=("raw_mse", "mean"),
            peak_norm=("norm", "max"),
            peak_loss=("validation_loss", "max"),
        )
        df["reduction_pct"] = 100 * (1 - df.mean_conditional_mse / df.mean_uncorrected_mse)
        y = tab[tab["round"].eq(200)].groupby(idx)
        df["endpoints"] = y.size()
        df["accuracy_pct"] = y.validation_pct.mean()
        df["accuracy_min_pct"] = y.validation_pct.min()
        df["accuracy_max_pct"] = y.validation_pct.max()
        df["loss"] = y.validation_loss.mean()
        df["loss_min"] = y.validation_loss.min()
        df["loss_max"] = y.validation_loss.max()
        df["norm"] = y.norm.mean()
        return df.reset_index()

    for name, extra in [("seeds", key), ("layouts", key[:2]), ("tasks", key[:1])]:
        save("training_" + name, train_summary(f, extra + ["method"]))
    fig = f[f.method.eq("Adaptive_MeanPub")].copy()
    save(
        "training_exception_rounds",
        fig[fig.increase][
            key
            + [
                "round",
                "alignment_lhs",
                "alignment_rhs",
                "raw_variance",
                "corrected_variance",
                "same_input_ratio",
            ]
        ],
    )
    g = f.groupby(["task", "method", "round", "seed"])
    trajectory = (
        g[["validation_pct", "validation_loss", "direction_mse", "expected_mse", "raw_mse"]]
        .mean()
        .reset_index()
    )
    t = trajectory.groupby(["task", "method", "round"])
    view = t.agg(
        n=("seed", "size"),
        accuracy_pct=("validation_pct", "mean"),
        accuracy_sd_pp=("validation_pct", "std"),
        loss=("validation_loss", "mean"),
        loss_sd=("validation_loss", "std"),
        direction_mse=("direction_mse", "mean"),
        same_input_corrected=("expected_mse", "mean"),
        same_input_raw=("raw_mse", "mean"),
    )
    view["same_input_ratio"] = view.same_input_corrected / view.same_input_raw
    save("round_summary", view.reset_index())
    summary = train_summary(f, key + ["method"])
    baseline = summary[summary.method.eq("Adaptive_MeanPub")]
    compare = summary.merge(baseline, on=key, validate="m:1", suffixes=("", "_base"))
    compare["delta_pp"] = compare.accuracy_pct - compare.accuracy_pct_base
    compare["delta_loss"] = compare.loss - compare.loss_base
    compare["relative_realized_mse"] = compare.direction_mse / compare.direction_mse_base
    u = compare.groupby(["task", "method", "seed"])[
        ["delta_pp", "delta_loss", "direction_mse", "direction_mse_base"]
    ].mean()
    u["relative_realized_mse"] = u.direction_mse / u.direction_mse_base
    save("training_contrasts_seeds", u.reset_index())
    v = u.reset_index().groupby(["task", "method"])
    z = v.agg(
        n=("seed", "size"),
        delta_pp=("delta_pp", "mean"),
        delta_sd=("delta_pp", "std"),
        delta_min=("delta_pp", "min"),
        delta_max=("delta_pp", "max"),
        delta_loss=("delta_loss", "mean"),
        delta_loss_sd=("delta_loss", "std"),
        sd_relative_mse=("relative_realized_mse", "std"),
        seeds_with_larger_mse=("relative_realized_mse", lambda v: (v > 1).sum()),
    )
    z["relative_realized_mse"] = v.direction_mse.sum() / v.direction_mse_base.sum()
    save("training_contrasts_tasks", z.reset_index())
    manifest = dict(
        id=receipt["id"],
        sources_sha256=used,
        output_rows=tables,
        cross_checks=denominators,
        formal_seeds=seeds,
        scope="secondary",
        observations=dict(
            ablation=len(abl), sensitivity=len(sens), statistics=len(direct), training_rounds=len(f)
        ),
        max_fullresidual_fullpair_abs_diff=float(identity.max_discrepancy.max()),
    )
    (out / "components.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Verified", manifest["observations"], "tables", len(tables))
