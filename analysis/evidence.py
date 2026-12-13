import ast

import numpy as np
import pandas as pd

P = "TBFU-Policy"
E = "TBFU-Envelope"
C = "TBFU-Candidate"
R = "PrefixReplay"
D = "DirectMatched"
TASKS = ["Adult", "CIFAR-10", "FEMNIST", "CIFAR-100"]
M = 2**20


def run(DATA, OUT, receipt):
    def read(file, **kw):
        return pd.read_csv(DATA / (file + ".csv"), low_memory=False, **kw)

    def save(x, name):
        x.to_csv(OUT / (name + ".csv"), encoding="utf-8-sig", index=False, float_format="%.14g")

    def yes(a):
        y = a.astype(str).str.lower()
        assert set(y[a.notna()]).issubset({"true", "false", "0", "1", "0.0", "1.0"}), a.unique()
        return y.isin(["1", "true", "1.0"])

    def load(name="all_requests"):
        x = read(name)
        x["pass_tau"] = yes(x.inside)
        assert (x.pass_tau == (x.ratio <= 1)).all()
        x["flip_count"] = (x.n_eval * x.flips).round()
        x["abs_acc_pp"] = 100 * x.acc_gap.abs()
        x["loss_error"] = x.loss_gap.abs()
        x["total_MiB"] = x.total_bytes / M
        x["server_MiB"] = x.server_bytes / M
        x["request_MiB"] = x.request_bytes / M
        x["prep_MiB"] = x.prep_bytes / M
        x["ms"] = x.latency_ns / 1e6
        if "lifecycle_ns" in x:
            x["seconds"] = x.lifecycle_ns / 1e9
        return x

    def rows(x, by):
        a = x.groupby(by, sort=False, dropna=False).agg(
            n=("ratio", "size"),
            passed=("pass_tau", "sum"),
            mean_r=("ratio", "mean"),
            median_r=("ratio", "median"),
            worst_r=("ratio", "max"),
            distance=("distance", "mean"),
            max_distance=("distance", "max"),
            accuracy=("acc", "mean"),
            replay_acc=("ref_acc", "mean"),
            max_abs_pp=("abs_acc_pp", "max"),
            loss=("loss", "mean"),
            abs_loss=("loss_error", "mean"),
            max_abs_loss=("loss_error", "max"),
            flip_fraction=("flips", "mean"),
            changes=("flip_count", "sum"),
            example_uses=("n_eval", "sum"),
            mean_prob=("prob_gap", "mean"),
            worst_prob=("prob_max", "max"),
            margin_delta=("margin_at_delta", "mean"),
            margin_actual=("stable_margin", "mean"),
            direct=("status", lambda x: (x == "direct").sum()),
            replayed=("status", lambda x: (x == "replay").sum()),
            contacts=("contacts", "sum"),
            mean_contacts=("contacts", "mean"),
            evaluations=("response_evals", "mean"),
            mean_ms=("ms", "mean"),
            median_ms=("ms", "median"),
            p90_ms=("ms", lambda x: x.quantile(0.9)),
            p95_ms=("ms", lambda x: x.quantile(0.95)),
            mean_request_MiB=("request_MiB", "mean"),
            mean_prep_MiB=("prep_MiB", "mean"),
            max_cache_error=("cache_error_max", "max"),
            mean_delta=("delta", "mean"),
            max_delta=("delta", "max"),
            min_delta=("delta", "min"),
            scale=("scale", "mean"),
            max_r_at_005=("distance", lambda x: x.max() / 0.05),
            pass_005=("distance", lambda x: (x <= 0.05).sum()),
            retired=("retired_contacts", "sum"),
        )
        b = (
            x[x.branch.eq("single") | x.step.eq(8)]
            .groupby(by, dropna=False)
            .agg(
                endpoints=("total_MiB", "size"),
                mean_total_MiB=("total_MiB", "mean"),
                mean_end_server_MiB=("server_MiB", "mean"),
                mean_end_clients_MiB=("client_bytes", lambda x: x.mean() / M),
                mean_end_s=("seconds", "mean"),
                mean_gradients=("gradient_calls", "mean"),
                mean_initial_MiB=("initial_bytes", lambda x: x.mean() / M),
                mean_live_MiB=("live_bytes", lambda x: x.mean() / M),
                mean_cumulative_MiB=("request_cumulative_bytes", lambda x: x.mean() / M),
                mean_initial_s=("initial_ns", lambda x: x.mean() / 1e9),
                mean_prep_s=("prep_ns", lambda x: x.mean() / 1e9),
                mean_live_s=("live_cumulative_ns", lambda x: x.mean() / 1e9),
                mean_request_s=("request_cumulative_ns", lambda x: x.mean() / 1e9),
            )
        )
        return a.join(b).reset_index()

    def compare(x):
        idx = ["task", "mode", "N", "K", "seed", "chain", "step", "client"]
        v = x[x.method.eq(P)].set_index(idx)
        names = ["total_MiB", "seconds", "prep_MiB", "ms", "server_MiB", "request_MiB", "contacts"]
        assert v.index.is_unique
        a = (
            x[x.method.isin([D, E, R, "Replay"])]
            .set_index(idx)[["method"] + names]
            .join(v[names], rsuffix="_policy", validate="m:1")
        )
        a["saving_pct"] = 100 * (1 - a.total_MiB_policy / a.total_MiB)
        a["saved_MiB"] = a.total_MiB - a.total_MiB_policy
        a["extra_s"] = a.seconds_policy - a.seconds
        return a.reset_index()

    def costs(a, index):
        g = a.groupby(index, dropna=False)
        b = g.agg(
            n=("saving_pct", "size"),
            baseline_MiB=("total_MiB", "mean"),
            policy_MiB=("total_MiB_policy", "mean"),
            delta_MiB=("saved_MiB", lambda x: -x.mean()),
            min_save_pct=("saving_pct", "min"),
            wins=("saving_pct", lambda x: (x > 0).sum()),
            median_save_pct=("saving_pct", "median"),
            baseline_s=("seconds", "mean"),
            policy_s=("seconds_policy", "mean"),
            mean_extra_s=("extra_s", "mean"),
            faster=("extra_s", lambda x: (x < 0).sum()),
            baseline_server=("server_MiB", "mean"),
            policy_server=("server_MiB_policy", "mean"),
            baseline_prep=("prep_MiB", "mean"),
            policy_prep=("prep_MiB_policy", "mean"),
        )
        b["save_pct"] = 100 * (1 - b.policy_MiB / b.baseline_MiB)
        b["extra_pct"] = 100 * (b.policy_s / b.baseline_s - 1)
        b["prep_save_pct"] = 100 * (1 - b.policy_prep / b.baseline_prep.where(b.baseline_prep > 0))
        return b.reset_index()

    def fixed(x):
        f = x[x.stage.eq("fixed")].copy()
        a = f[f.branch.eq("chain")].copy()
        s = f[f.branch.eq("single")].copy()
        p = f[f.method.eq(P)]
        assert len(p) == 2560 and (p.reference_sha == p.model_sha).all() and (p.distance == 0).all()
        assert (p.cache_error_max == 0).all() and (p.retired_contacts == 0).all()
        assert (p.status.eq("direct") == p.task.ne("Adult")).all()
        assert (p.acc_gap == 0).all() and (p.flips == 0).all()
        assert (p.member_auc.fillna(-1) == p.ref_member_auc.fillna(-1)).all()
        assert (
            p.total_bytes == p.initial_bytes + p.prep_bytes + p.live_bytes + p.request_cumulative_bytes
        ).all()
        for by, name in [
            (["task", "branch", "method"], "fixed"),
            (["task", "mode", "branch", "method"], "fixed_layout"),
            (["task", "mode", "seed", "branch", "method"], "fixed_seed"),
            (["branch", "method"], "fixed_all"),
        ]:
            save(rows(f, by), name)
        save(rows(a[a.task.ne("Adult")], ["method"]), "image_chains")
        save(
            s.groupby(["task", "mode", "method"])
            .agg(
                n=("step", "size"),
                estimable=("member_auc", "count"),
                pairs=("member_pairs", "sum"),
                mean_pairs=("member_pairs", "mean"),
                auc=("member_auc", "mean"),
                replay_auc=("ref_member_auc", "mean"),
                min_pairs=("member_pairs", "min"),
                max_pairs=("member_pairs", "max"),
            )
            .reset_index(),
            "membership",
        )
        save(
            a.groupby(["method", "task", "step", "mode"])
            .agg(
                n=("step", "size"),
                median_r=("ratio", "median"),
                max_r=("ratio", "max"),
                accuracy=("acc", "mean"),
                loss=("loss", "mean"),
                flips=("flips", "mean"),
                absent=("absent_since_reset", "sum"),
                median_ms=("ms", "median"),
                cumulative_MiB=("total_MiB", "mean"),
                seconds=("seconds", "mean"),
                contacts=("contacts", "sum"),
                cache_max=("cache_error_max", "max"),
            )
            .reset_index(),
            "chain_positions",
        )
        b = compare(a)
        save(b, "cost_positions")
        for dims, label in [
            (["method", "task"], "paired_task"),
            (["method", "task", "mode"], "paired_layout"),
            (["method"], "paired_total"),
        ]:
            save(costs(b[b.step.eq(8)], dims), label)
        save(costs(b[b.step.eq(8) & b.task.ne("Adult")], ["method"]), "paired_images")
        save(costs(compare(s), ["task", "method"]), "paired_single")
        for branch in ["chain", "single"]:
            u = f[f.branch.eq(branch) & f.method.eq(C)]
            h = read("F3_margin_bins")
            g = h[h.branch.eq(branch)]
            assert g.flips.sum() == u.flip_count.sum() and g.n.sum() == u.n_eval.sum()
            save(g.groupby(["task", "mode", "bin"])[["n", "flips"]].sum().reset_index(), "margin_" + branch)
        v = read("F4_envelopes")
        v = v[(v.stage == "fixed") & (v.branch == "chain")].copy()
        for k in ("pre_distance", "legacy_radius", "offset_radius", "weighted_radius"):
            v[k + "_ratio"] = v[k] / v.delta
        save(
            v.groupby(["task", "reason"])
            .agg(
                n=("step", "size"),
                pre_in=("eligible_pre", "sum"),
                direct=("status", lambda x: (x == "direct").sum()),
                max_pre=("pre_distance_ratio", "max"),
                median_legacy=("legacy_radius_ratio", "median"),
                median_new=("offset_radius_ratio", "median"),
                median_weighted=("weighted_radius_ratio", "median"),
                min_weighted=("weighted_radius_ratio", "min"),
                tighter=("offset_tightened", "sum"),
                visits=("offset_visits", "sum"),
                weighted_low=("weighted_below", "sum"),
            )
            .reset_index(),
            "bounds",
        )
        save(
            v[["task", "seed", "mode", "chain", "step", "reason"] + [k for k in v if k.endswith("_ratio")]],
            "bound_detail",
        )
        z = a[a.method.isin([P, D, E])].copy()
        save(
            z.groupby(["task", "method"])
            .agg(
                n=("step", "size"),
                guard_ms=("guard_ns", lambda x: x.mean() / 1e6),
                recompute_ms=("fallback_ns", lambda x: x.mean() / 1e6),
                local_ms=("reconstruct_ns", lambda x: x.mean() / 1e6),
                request_ms=("ms", "mean"),
            )
            .reset_index(),
            "timing_components",
        )
        bc = load("binary_request")
        save(rows(bc, ["branch", "method"]), "adult_square")
        save(rows(bc, ["branch", "mode", "method"]), "adult_square_layout")
        assert bc[bc.method.eq(P)].shape[0] == 640 and bc[bc.method.eq(P)].status.eq("direct").all()
        fields = ["mode", "seed", "branch", "chain", "step", "client"]
        assert set(map(tuple, bc[bc.method.eq(P)][fields].values)) == set(
            map(tuple, p[p.task.eq("Adult")][fields].values)
        )
        code = read("codec")
        code = code[(code.stage == "fixed") & code.method.eq(P)].copy()
        code["rank_entries"] = code.ranks.map(lambda v: ast.literal_eval(v) if pd.notna(v) else [])
        code["full_rank"] = [
            sum(j == (33 if t == "FEMNIST" else 129) for j in ranks)
            for t, ranks in zip(code.task, code.rank_entries)
        ]
        code["active_mean"] = code.sparse_active.map(
            lambda v: np.mean(ast.literal_eval(v)) if pd.notna(v) else np.nan
        )
        save(
            code.groupby(["task", "mode"])
            .agg(
                jobs=("seed", "size"),
                n=("contributors", lambda s: s.sum(min_count=1)),
                chosen=("history_clients", lambda s: s.sum(min_count=1)),
                full_rank=("full_rank", "sum"),
                rank_mean=("rank_mean", "mean"),
                active_mean=("active_mean", "mean"),
                prep_MiB=("prep_bytes", lambda x: x.mean() / M),
                history_MiB=("client_history_peak", lambda x: x.mean() / M),
                peak_per_client_MiB=("single_client_history_peak", lambda x: x.max() / M),
                deploy_MiB=("server_bytes", lambda x: x.mean() / M),
            )
            .reset_index(),
            "codec",
        )
        return f

    def resets():
        x = read("F4_faults")
        x = x[x.status.eq("control") & yes(x.post_reset)].copy()
        x["fail"] = x.ratio > 1
        for idx, name in [
            (["method", "absent_since_reset"], "reset"),
            (["task", "mode", "method", "absent_since_reset"], "reset_layout"),
        ]:
            save(
                x.groupby(idx)
                .agg(
                    n=("step", "size"),
                    miss=("fail", "sum"),
                    min_r=("ratio", "min"),
                    median_r=("ratio", "median"),
                    worst_r=("ratio", "max"),
                    flips=("flips", "mean"),
                    max_prob=("prob_max", "max"),
                    acc_gap=("acc_gap", "mean"),
                )
                .reset_index(),
                name,
            )
        x = read("strict_fault")
        assert len(x) == 1120 and (x.retired_contacts == 0).all() and yes(x.verify_after_restore).all()
        assert yes(x.bit_equal).sum() == 640
        for keys, name in [
            (["method", "status"], "fault"),
            (["task", "mode", "method", "status", "root_failure"], "fault_layout"),
        ]:
            y = (
                x.groupby(keys)
                .agg(
                    n=("client", "size"),
                    wire=("request_bytes", lambda x: x.mean() / M),
                    visits=("contacts", "mean"),
                    median_ms=("request_latency_ns", lambda x: x.median() / 1e6),
                    p95_ms=("request_latency_ns", lambda x: x.quantile(0.95) / 1e6),
                    distance=("distance", "max"),
                )
                .reset_index()
            )
            y.loc[y.status.eq("blocked"), ["median_ms", "p95_ms"]] = np.nan
            save(y, name)
        legacy = read("F4_faults")
        save(
            legacy[legacy.status.ne("control")]
            .groupby(["task", "method", "status"])
            .agg(
                n=("step", "size"),
                mean_MiB=("request_bytes", lambda x: x.mean() / M),
                visits=("contacts", "mean"),
                distance=("distance", "max"),
            )
            .reset_index(),
            "approximate_faults",
        )

    def scaling(x):
        a = x[(x.stage == "scale") & (x.branch == "chain")].copy()
        b = compare(a)
        v = b[(b.method == R) & b.step.eq(8)]
        g = read("F5_crossover")
        g = g[g.stage.eq("scale")]
        assert len(g) == len(v) == 140 and g.crossed.all()
        z = read("codec")
        z = z[(z.stage == "scale") & (z.method == P)].copy()
        for dims, out in [(["N", "K"], "scale"), (["N", "K", "mode"], "scale_layout")]:
            w = costs(v, dims)
            w = w.merge(
                g.groupby(dims)
                .agg(
                    first_mean=("first_lower", "mean"),
                    first_min=("first_lower", "min"),
                    first_max=("first_lower", "max"),
                    first_at_one=("first_lower", lambda x: (x == 1).sum()),
                )
                .reset_index(),
                on=dims,
            )
            z["coverage"] = z.contributors / z.N
            w = w.merge(
                z.groupby(dims)
                .agg(
                    coverage=("coverage", "mean"),
                    rank=("rank_mean", "mean"),
                    prepared=("contributors", "mean"),
                    history=("history_clients", "mean"),
                    max_buffer=("client_history_peak", lambda x: x.max() / M),
                )
                .reset_index(),
                on=dims,
            )
            save(w, out)
        save(
            b[b.method == R]
            .groupby(["N", "K", "mode", "seed", "step"])
            .agg(
                policy_MiB=("total_MiB_policy", "mean"),
                baseline_MiB=("total_MiB", "mean"),
                n=("chain", "size"),
            )
            .reset_index(),
            "scale_steps",
        )
        save(rows(x[x.stage == "scale"], ["N", "K", "method", "branch"]), "scale_methods")

    r = load()
    fixed(r)
    scaling(r)
    resets()
