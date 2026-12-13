from ast import literal_eval
from hashlib import sha256
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import t as student


def run(S, OUT, receipt):
    def read(fname):
        return json.loads((S / fname).read_bytes())

    def csv(fname):
        return pd.read_csv(S / fname, low_memory=False, encoding="utf-8-sig")

    def write(df, fname):
        df.to_csv(OUT / (fname + ".csv"), encoding="utf-8-sig", index=False, float_format="%.14g")

    def close(a, b):
        np.testing.assert_allclose(a, b, rtol=1.0e-10, atol=1.0e-11, equal_nan=True)

    def flag(values):
        mapping = {"True": True, "False": False, "0": False, "1": True, "0.0": False, "1.0": True}
        assert values.notna().all()
        z = values.astype(str).map(mapping)
        assert z.notna().all()
        return z.astype(bool)

    def match_one(df, keys, columns):
        assert df.groupby(keys, observed=True)[columns].nunique(dropna=False).eq(1).all().all()

    def rect(df, keys, expected):
        assert not df.duplicated(keys + ["arm"]).any()
        assert set(df.arm) == set(expected)
        assert df.groupby(keys, observed=True).size().eq(len(expected)).all()

    def weighted_granularity(df, columns):

        group = df.groupby(columns + ["seed"], observed=True)
        return group[
            [
                "acc_pct",
                "gap_pp",
                "flip_pct",
                "loss",
                "prob_gap",
                "req_MiB",
                "cost_MiB",
                "contacts",
                "n_hit",
                "client_MiB",
                "server_MiB",
                "req_ms",
                "ratio",
                "exact",
            ]
        ].mean()

    cov = read("coverage.json")
    assert cov["role"] == "FORMAL" and cov["diagnostic_unavailable"] == 0
    P = csv("T1_inputs.csv")
    assert len(P) == 510 and set(P.role) == {"official"}
    ST = {"avg": 80, "fats": 80, "aux": 40, "coop": 30, "network": 10}
    P = P[P.stage.isin(ST)]
    assert P.stage.value_counts().to_dict() == ST
    SCOPE = ["stage", "task", "mode", "seed"]
    POS = SCOPE + ["branch", "chain", "step", "client"]
    assert not P.duplicated(SCOPE).any()
    for stage, n in ST.items():
        part = P[P.stage == stage]
        assert set(part.seed) == set(range(1001, 1011 if stage in ("avg", "fats") else 1006))
        assert set(part["mode"]) == {"iid", "skew03"}
        assert set(part.task) == (
            {"CIFAR-10"}
            if stage == "network"
            else {"CIFAR-10", "CIFAR-100", "FEMNIST"} | (set() if stage == "coop" else {"Adult"})
        )
        match_one(part, ["task", "seed"], ["plan_hash", "requests_hash", "eval_hash", "owners_hash"])
        assert part.groupby(["task", "seed"]).assignment.nunique().eq(2).all()
    pool = P[P.stage.isin(["avg", "aux", "coop"])]
    match_one(pool, SCOPE[1:], ["assignment", "eval_hash", "owners_hash", "plan_hash", "requests_hash"])
    x = csv("all_requests.csv")
    assert len(x) == cov["records"]["request"] == 82560
    x = x[x.stage.isin(ST)].copy()
    assert x.groupby("stage").size().to_dict() == {
        "avg": 21760,
        "fats": 5120,
        "aux": 3200,
        "coop": 1440,
        "network": 320,
    }
    assert len(x) == 31840 and not flag(x.smoke).any() and x.retired_contacts.eq(0).all()
    assert x.rounds.eq(200).all()
    x["arm"] = x.method.mask(x.method.eq("SIFU"), "SIFU" + x.recovery.fillna(-1).astype(int).astype(str))
    x["n_hit"] = flag(x.inside).astype(int)
    assert x.n_hit.eq(x.distance.le(x.delta)).all()
    close(x.ratio, x.distance / x.delta)
    close(x.acc_gap, x.acc - x.ref_acc)
    close(x.loss_gap, x.loss - x.ref_loss)
    assert x["latency_ns"].gt(0).all()
    for k in ["acc", "flips", "ref_acc"]:
        assert x[k].between(0, 1).all()
        close(x[k] * x.n_eval, np.rint(x[k] * x.n_eval))
    x["acc_pct"] = 100 * x.acc
    x["gap_pp"] = 100 * x.acc_gap
    x["flip_pct"] = 100 * x.flips
    x["req_MiB"] = x.request_bytes / 2**20
    x["prep_MiB"] = x.prep_bytes / 2**20
    x["initial_MiB"] = x.initial_bytes / 2**20
    x["cost_MiB"] = x.total_bytes.where(x.branch.eq("single") | x.step.eq(8)) / 2**20
    x["server_MiB"] = x.server_bytes / 2**20
    x["client_MiB"] = x.client_bytes / 2**20
    x["req_ms"] = x.latency_ns / 1e6
    x["auc_delta"] = x.member_auc - x.ref_member_auc
    x["exact"] = x.model_hash.fillna(x.candidate_hash).eq(x.reference_hash).astype(int)
    x["final"] = x.cost_MiB.notna()
    v = x[x.stage.ne("network")].copy()
    net = x[x.stage.eq("network")].copy()
    a = v[v.stage.eq("avg")]
    fixed = ["TBFU", "compatible_prefix_replay", "unchanged", "SIFU0", "SIFU5", "SIFU25", "SIFU50", "SIFU100"]
    rect(a[a.branch.eq("single")], POS, fixed + ["FedEraser"])
    rect(a[a.branch.eq("chain")], POS, fixed)
    rect(v[v.stage.eq("fats")], POS, ["TBFU", "FATS-CU", "Fresh", "CoupledReplay"])
    rect(v[v.stage.eq("aux")], POS, ["TBFU", "FedAU", "NoT", "selective_synaptic_dampening", "fine_tune"])
    rect(v[v.stage.eq("coop")], POS, ["TBFU", "FedOSD", "FedCARE"])
    rect(
        net,
        POS,
        [
            "adaptive",
            "lossless",
            "all4bit",
            "width6",
            "width10",
            "matched_average",
            "FedEraser",
            "SIFU_single",
        ],
    )
    match_one(
        v,
        POS,
        [
            "reference_hash",
            "path_hash",
            "n_eval",
            "ref_acc",
            "ref_loss",
            "removed",
            "initial_bytes",
            "member_pairs",
            "ref_member_auc",
        ],
    )
    match_one(
        v[v.stage.isin(["avg", "aux", "coop"]) & v.branch.eq("single")],
        POS[1:],
        [
            "reference_hash",
            "path_hash",
            "n_eval",
            "ref_acc",
            "ref_loss",
            "removed",
            "initial_bytes",
            "member_pairs",
            "ref_member_auc",
        ],
    )
    assert (
        v.loc[v.arm.isin(["TBFU", "compatible_prefix_replay", "FATS-CU", "CoupledReplay"]), "exact"]
        .eq(1)
        .all()
    )
    same = v[v.arm.eq("TBFU")]
    assert not flag(same.verification_failed).any()
    close(same.contacts, same.missing_map_visits + same.map_visits * same.task.eq("Adult"))
    assert same.request_bytes.eq(0).equals(same.contacts.eq(0))
    assert v.total_bytes.eq(v.initial_bytes + v.prep_bytes + v.cumulative_request_bytes).all()
    assert v.total_contacts.eq(v.K * v["rounds"] + v.prep_contacts + v.cumulative_contacts).all()
    assert v[v.branch.eq("single")].groupby(SCOPE + ["arm"]).client.nunique().eq(16).all()
    seq = a[a.branch.eq("chain")].sort_values(POS)
    assert (
        seq.groupby(SCOPE + ["arm", "chain"])
        .step.apply(lambda z: sorted(z.tolist()) == list(range(1, 9)))
        .all()
    )
    assert seq.groupby(SCOPE + ["arm"]).client.nunique().eq(16).all()
    for name in ["contacts", "request_bytes"]:
        close(seq.groupby(SCOPE + ["chain", "arm"])[name].cumsum(), seq["cumulative_" + name])
    q = a[a.method.eq("SIFU")]
    assert flag(q.primary).eq(np.where(q.task.eq("Adult"), q.recovery.eq(0), q.recovery.eq(100))).all()
    assert q.sensitivity.le(q.sensitivity_limit).all()
    assert (q.next_sensitivity.isna() | q.next_sensitivity.gt(q.sensitivity_limit)).all()
    match_one(q, POS, ["noise_seed", "noise_hash"])
    assert q.contacts.eq(5 * q.recovery).all()
    assert v.cooperative_contacts.eq(v.method.map({"FedCARE": 1, "FedOSD": 100}).fillna(0)).all()
    match_one(v[v.method.isin(["FedCARE", "FedOSD"])], POS, ["repair_hash"])
    match_one(v[v.method.isin(["fine_tune", "NoT"])], POS, ["plan_hash"])
    assert (
        v.loc[v.branch.eq("single"), "member_auc"].notna()
        == v.loc[v.branch.eq("single"), "member_pairs"].gt(0)
    ).all()
    match_one(net, POS, ["n_eval", "initial_bytes"])
    match_one(net, POS + ["reference"], ["reference_hash", "ref_acc", "ref_loss", "delta"])
    assert net.loc[net.method.eq("lossless"), "exact"].eq(1).all()
    assert net.total_bytes.eq(net.initial_bytes + net.request_bytes).all()
    assert net.request_bytes.eq(net.down_bytes + net.up_bytes).all()
    assert net.groupby(SCOPE + ["arm"]).client.nunique().eq(4).all()
    match_one(
        net[net.method.isin(["adaptive", "matched_average"])],
        POS,
        ["contacts_hash", "contacts", "request_bytes"],
    )
    z = net[net.method.isin(["width6", "width10", "adaptive", "all4bit", "matched_average"])]
    assert (z.request_bytes == 2 * 151121 * z.contacts).all()

    def stats(df, keys):

        team = df.groupby(keys, observed=True)
        z = team.agg(
            seeds=("seed", "nunique"),
            n=("n_hit", "size"),
            n_terminal=("final", "sum"),
            within=("n_hit", "sum"),
            equal_hash=("exact", "sum"),
            mean_r=("ratio", "mean"),
            max_r=("ratio", "max"),
            acc_pct=("acc_pct", "mean"),
            delta_pp=("gap_pp", "mean"),
            flips_pct=("flip_pct", "mean"),
            loss=("loss", "mean"),
            delta_loss=("loss_gap", "mean"),
            abs_delta_loss=("abs_loss_gap", "mean"),
            mean_prob=("prob_gap", "mean"),
            max_prob=("prob_max", "max"),
            prep_contacts=("prep_contacts", "mean"),
            visits=("contacts", "mean"),
            exit_contacts=("cooperative_contacts", "mean"),
            init_MiB=("initial_MiB", "mean"),
            prep_MiB=("prep_MiB", "mean"),
            mean_request_MiB=("req_MiB", "mean"),
            total_MiB=("cost_MiB", "mean"),
            p50_ms=("req_ms", "median"),
            p95_ms=("req_ms", lambda s: s.quantile(0.95)),
            server_MiB=("server_MiB", "mean"),
            client_MiB=("client_MiB", "mean"),
            max_aggregate_client_MiB=("client_MiB", "max"),
            n_auc=("member_auc", "count"),
            total_matched_pairs=("member_pairs", lambda s: s.sum(min_count=1)),
            auc=("member_auc", "mean"),
            auc_ref=("ref_member_auc", "mean"),
            auc_delta=("auc_delta", "mean"),
        )
        z["mean_removed_MiB"] = z.total_MiB - z.init_MiB - z.prep_MiB.fillna(0)
        z["visits_at_end"] = team["cumulative_contacts"].apply(lambda s: s[df.loc[s.index, "final"]].mean())
        if set(df["stage"]) == {"network"}:
            z["visits_at_end"] = z["visits"]
        return z.reset_index()

    def defaults(v):
        p = v[~v.method.eq("SIFU") | v.primary.eq(True)].copy()
        p.loc[p.method.eq("SIFU"), "arm"] = "SIFU_default"
        return p

    def augmented(v):
        a = v[v.method.eq("SIFU") & v.primary.eq(True)].copy()
        a["arm"] = "SIFU_default"
        return pd.concat([v, a], ignore_index=True)

    network = stats(net, ["reference", "arm"])
    extra = net.groupby("arm", observed=True).agg(
        ref_p50_ms=("reference_latency_ns", "median"),
        common_avg_gap=("avg_acc_gap", "mean"),
        common_avg_prob=("avg_prob_gap", "mean"),
        common_avg_flip=("avg_flips", "mean"),
        mean_peak_client_bytes=("peak_client_bytes", "mean"),
        max_peak_client_bytes=("peak_client_bytes", "max"),
        control_storage_bytes=("metadata_bytes", "mean"),
    )
    extra.ref_p50_ms /= 1e6
    extra.common_avg_gap *= 100
    extra.common_avg_flip *= 100
    write(network.join(extra, on="arm"), "T5_network_all")
    write(stats(net, ["reference", "mode", "arm"]), "T5_network_layouts")
    write(stats(net, ["reference", "mode", "seed", "arm"]), "T5_network_layout_seeds")
    write(
        net[
            POS
            + [
                "reference",
                "arm",
                "first_affected",
                "request_rounds",
                "contacts",
                "n_eval",
                "n_hit",
                "ratio",
                "distance",
                "delta",
                "acc_pct",
                "gap_pp",
                "flip_pct",
                "loss",
                "ref_loss",
                "prob_gap",
                "prob_max",
                "avg_acc_gap",
                "avg_flips",
                "avg_prob_gap",
                "req_MiB",
                "cost_MiB",
                "server_MiB",
                "client_MiB",
                "peak_client_bytes",
                "metadata_bytes",
                "req_ms",
                "reference_latency_ns",
                "reference_hash",
                "candidate_hash",
            ]
        ],
        "T5_network_requests",
    )

    def peer_out(v):
        u = augmented(v)
        write(stats(u, ["stage", "branch", "arm"]), "T3_compact")
        write(stats(u, ["stage", "task", "branch", "arm"]), "T3_tasks")
        write(stats(v, ["stage", "task", "mode", "branch", "arm"]), "T3_layouts")
        write(stats(v, SCOPE + ["branch", "arm"]), "T3_layout_seeds")
        write(stats(u[u.branch.eq("chain")], ["task", "mode", "step", "arm"]), "T3_chain_steps")
        keys = ["stage", "task", "mode", "branch", "seed", "arm"]
        c = weighted_granularity(v, keys[:-2] + ["arm"])
        assert len(c) == len(csv("T3_pair_differences.csv")) + len(
            c[c.index.get_level_values("arm") == "TBFU"]
        )
        write(stats(defaults(u[u.arm.ne("SIFU_default")]), ["stage", "branch", "arm"]), "T3_selected")
        return u

    external = peer_out(v)
    fats = v[v.stage.eq("fats")].copy()
    fats["hit"] = flag(fats.hit)
    assert flag(fats.smoke_forced).sum() == 0
    match_one(fats, POS, ["hit", "suffix_length", "fresh_hash", "coupled_hash"])
    f = fats[fats.arm.eq("TBFU")].copy()
    assert f.suffix_length.eq(f.map_visits + f.missing_map_visits).all()
    assert f.hit.eq(f.suffix_length.gt(0)).all()
    assert f.contacts.le(f.suffix_length).all()
    write(stats(fats, ["hit", "arm"]), "FATS_all_by_hit")
    write(stats(fats, ["task", "mode", "hit", "arm"]), "FATS_layouts_by_hit")
    f = f.merge(
        fats[fats.arm.eq("FATS-CU")][POS + ["request_bytes", "total_bytes"]],
        on=POS,
        validate="1:1",
        suffixes=("", "_fats"),
    )
    f["cheaper"] = f.total_bytes.lt(f.total_bytes_fats)
    f["saved_req_MiB"] = (f.request_bytes_fats - f.request_bytes) / 2**20
    f["saved_total_MiB"] = (f.total_bytes_fats - f.total_bytes) / 2**20
    f["mixed"] = f.map_visits.gt(0) & f.missing_map_visits.gt(0)
    f["missing"] = f.missing_map_visits.gt(0)
    f["all_missing_hit"] = f.missing_map_visits.eq(f.suffix_length) & f.hit
    f["contacts_nonzero"] = f.contacts.gt(0)

    def route_table(df, keys):
        tab = df.groupby(keys, observed=True).agg(
            requests=("hit", "size"),
            hits=("hit", "sum"),
            mixed=("mixed", "sum"),
            all_missing_on_hit=("all_missing_hit", "sum"),
            suffix_visits=("suffix_length", "sum"),
            prepared_visits=("map_visits", "sum"),
            unprepared_visits=("missing_map_visits", "sum"),
            n_with_unprepared=("missing", "sum"),
            n_with_contacts=("contacts_nonzero", "sum"),
            own_contacts=("contacts", "sum"),
            n_total_cheaper=("cheaper", "sum"),
            mean_prep_MiB=("prep_MiB", "mean"),
            savings_per_request_MiB=("saved_req_MiB", "mean"),
            net_savings_MiB=("saved_total_MiB", "mean"),
            own_total_MiB=("cost_MiB", "mean"),
            fats_total_bytes=("total_bytes_fats", "mean"),
        )
        tab["fats_total_MiB"] = tab.pop("fats_total_bytes") / 2**20
        return tab.reset_index()

    write(route_table(f, ["task"]), "FATS_tasks")
    write(route_table(f, ["task", "mode", "hit"]), "FATS_missing_visits")
    write(route_table(f, ["task", "mode", "seed"]), "FATS_seed_routes")
    print("FATS requests", f.hit.sum(), len(f), "inside target and cheaper", f.cheaper.sum())

    def contrast(frame, anchor, keys):

        cols = [
            "n_hit",
            "exact",
            "acc_pct",
            "gap_pp",
            "flip_pct",
            "loss",
            "ratio",
            "req_MiB",
            "cost_MiB",
            "contacts",
            "req_ms",
            "server_MiB",
            "client_MiB",
            "auc_delta",
            "avg_prob_gap",
            "avg_flips",
        ]
        join = frame[frame.arm.ne(anchor)].merge(
            frame.loc[frame.arm.eq(anchor), POS + cols + ["reference_hash"]],
            on=POS,
            validate="m:1",
            suffixes=("", "_anchor"),
            how="left",
        )
        assert join.acc_pct_anchor.notna().all()
        same = join.reference_hash.eq(join.reference_hash_anchor)
        if anchor == "TBFU":
            assert same.all()
        for c in cols:
            join[c] = join[c + "_anchor"] - join[c]
            if c in ["gap_pp", "ratio", "n_hit", "flip_pct", "exact", "auc_delta"]:
                join.loc[~same | join.arm.eq("Fresh"), c] = np.nan
        ag = join.groupby(keys + ["seed"], observed=True)[cols].mean().reset_index()
        y = []
        for ids, t in ag.groupby(keys, observed=True):
            for c in cols:
                vals = t[c].dropna()
                if vals.empty:
                    continue
                n = len(vals)
                m = vals.mean()
                sd = vals.std(ddof=1)
                h = student.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
                y.append(
                    dict(
                        zip(keys, ids),
                        anchor=anchor,
                        metric=c,
                        n_seeds=n,
                        estimate=m,
                        lower=m - h,
                        upper=m + h,
                        sd=sd,
                        min_seed=vals.min(),
                        max_seed=vals.max(),
                        positive=(vals > 0).sum(),
                        negative=(vals < 0).sum(),
                        zero=(vals == 0).sum(),
                    )
                )
        return ag, pd.DataFrame(y)

    for prefix, table, base in [("T3", external, "TBFU"), ("T5", net, "adaptive")]:
        s, intervals = contrast(table, base, ["stage", "task", "branch", "arm"])
        write(s, prefix + "_paired_seed_deltas")
        write(intervals, prefix + "_paired_descriptive")

    def cross_check(orig, pairsets, anchor, metrics, prefix, extras):
        key = [*SCOPE, "branch", "arm"] if anchor == "TBFU" else ["mode", "seed", "arm"]
        d = pairsets.loc[pairsets.arm.ne(anchor)].merge(
            pairsets.loc[pairsets.arm.eq(anchor), POS + metrics],
            on=POS,
            validate="m:1",
            suffixes=("", "_anchor"),
        )
        columns = []
        for m in metrics:
            name = prefix + m
            d[name] = d[m + "_anchor"] - d[m]
            columns.append(name)
        if anchor == "TBFU":
            d.loc[~d.final, "paired_total_bytes"] = np.nan
            d.loc[d.arm.eq("Fresh"), "paired_ratio"] = np.nan
            orig["arm"] = orig.method.mask(
                orig.method.eq("SIFU"), "SIFU" + orig.recovery.fillna(-1).astype(int).astype(str)
            )
        else:
            orig["arm"] = orig.method
        tab = d.groupby(key, observed=True)[columns].mean()
        tab[extras] = d.groupby(key, observed=True).size()
        both = tab.reset_index().merge(orig, on=key, validate="1:1", suffixes=("_audit", "_orig"))
        assert len(both) == len(orig) == len(tab)
        for c in columns + [extras]:
            close(both[c + "_audit"], both[c + "_orig"])
        return len(both)

    n3 = cross_check(
        csv("T3_pair_differences.csv"),
        v,
        "TBFU",
        ["acc", "ratio", "flips", "total_bytes", "abs_loss_gap", "request_bytes", "contacts", "latency_ns"],
        "paired_",
        "positions",
    )
    n5 = cross_check(
        csv("T5_network_pairs.csv"),
        net,
        "adaptive",
        ["acc", "loss", "avg_flips", "avg_prob_gap", "total_bytes", "contacts"],
        "diff_",
        "n_requests",
    )
    main = csv("T5_network.csv")
    for _, row in main.iterrows():
        vv = net[net["mode"].eq(row["mode"]) & net.method.eq(row.method)]
        assert len(vv) == row.positions and vv.n_hit.sum() == row.n_inside
        close(
            [vv.acc.mean(), vv.ratio.max(), vv.contacts.mean(), vv.total_bytes.mean()],
            [row.acc, row.max_ratio, row.contacts, row.terminal_total_bytes],
        )
    d = csv("diagnostic.csv")
    d = d[d.stage.eq("network") & d.method.eq("adaptive")].copy()
    assert d.width.eq(np.where(d.drift > 0.75, 10, 6)).all()
    assert (
        d.groupby(["mode", "seed", "client"])
        .apply(lambda z: (np.sort(z.t.values) == np.arange(200 - len(z), 200)).all())
        .all()
    )
    z = (
        d.groupby(["mode", "seed", "client"], observed=True)
        .agg(
            width_sum=("width", "sum"),
            rounds=("t", "size"),
            wide=("width", lambda z: z.eq(10).sum()),
            drift_peak=("drift", "max"),
            drift_mean=("drift", "mean"),
        )
        .reset_index()
    )
    z["wide_fraction"] = z.wide / z["rounds"]
    netcols = [
        "mode",
        "seed",
        "client",
        "request_rounds",
        "first_affected",
        "contacts",
        "req_MiB",
        "ratio",
        "gap_pp",
        "flip_pct",
    ]
    z = z.merge(net[net.arm.eq("adaptive")][netcols], on=["mode", "seed", "client"], validate="1:1")
    assert z.width_sum.eq(z.contacts).all() and z["rounds"].eq(z.request_rounds).all() and len(z) == 40
    write(z, "T5_width_selection")
    pre = read("network-public.json")
    assert pre["meta"]["role"] == "public_only" and pre["meta"]["smoke"] is False
    assert csv("calibration.csv").record_hash.eq(pre["sha256"]).all()
    p = pre["payload"]
    combos = pd.DataFrame(p["grid"])
    assert len(combos) == 60 and len(p["requests"]) == 240
    for row in p["grid"]:
        sample = [v for v in p["requests"] if all(row[key] == v[key] for key in ("B", "sigma", "recover"))]
        assert len(sample) == len(set(v["client"] for v in sample)) == 4
        pp, gap, loss, ref, vis = np.mean(
            [[v[k] for k in ["pp", "gap", "loss", "ref_loss", "contacts"]] for v in sample], axis=0
        )
        close([pp, gap, loss / ref, vis], [row[k] for k in ["pp", "gap", "loss_ratio", "contacts"]])
        assert row["eligible"] == (pp >= -1 and loss / ref <= 1.05)
    assert p["selected"] == min(
        p["grid"], key=lambda row: (not row["eligible"], row["gap"], row["contacts"], row["sigma"], row["B"])
    )
    assert p["selected"]["eligible"] and p["selected"]["recover"] == 200
    assert len({(r["client"], r["sigma"], r["recover"], r["ancestor"]) for r in p["requests"]}) == p["unique"]
    combos["selected"] = [v == p["selected"] for v in p["grid"]]
    write(combos, "T5_public_calibration")

    tr = csv("F5_curves.csv")
    tr = tr.loc[tr.stage.eq("network")].copy()
    assert set(tr.scope) == {"public_validation"} and len(tr) == 4000
    assert tr.groupby(["method", "seed", "mode"]).t.apply(lambda s: sorted(s) == list(range(1, 201))).all()
    ctr = (
        tr.groupby(["method", "mode", "t"])
        .agg(
            acc=("acc", "mean"),
            ce=("loss", "mean"),
            norm=("model_norm", "mean"),
            seeds=("seed", "nunique"),
            acc_seed_sd=("acc", "std"),
            ce_seed_sd=("loss", "std"),
        )
        .reset_index()
    )
    assert (ctr.seeds == 5).all()
    write(ctr, "T5_public_curves")
    train = csv("training.csv")
    train = train.loc[train.stage.eq("network")]
    assert len(train) == 20 and train.min_layer_change.gt(0).all()
    write(
        train[
            [
                "method",
                "mode",
                "seed",
                "initial_norm",
                "min_layer_change",
                "output_hash",
                "contacts",
                "initial_bytes",
            ]
        ],
        "T5_layer_changes",
    )
    ca = csv("check.csv")
    ac = ca[ca.stage.eq("avg") & ca.method.eq("SIFU")]
    assert len(ac) == 80 and ac.eta_lipschitz_max.le(2).all()
    ss = q.copy()
    ss["ancestor_depth"] = ss.live_before - 1 - ss.ancestor
    ss["latest_ok"] = ss.ancestor_depth.eq(0)
    ss["rollback_zero"] = ss.ancestor.eq(0)
    grid = (
        ss.groupby(["task", "mode", "branch", "recovery"])
        .agg(
            n=("client", "size"),
            seeds=("seed", "nunique"),
            mean_skipped_nodes=("ancestor_depth", "mean"),
            n_latest=("latest_ok", "sum"),
            n_from_zero=("rollback_zero", "sum"),
            mean_ratio=("ratio", "mean"),
            within=("n_hit", "sum"),
            delta_pp=("gap_pp", "mean"),
            accuracy_pct=("acc_pct", "mean"),
            flips_pct=("flip_pct", "mean"),
            total_MiB=("cost_MiB", "mean"),
            req_ms=("req_ms", "median"),
        )
        .reset_index()
    )
    write(grid, "T3_SIFU_depths")
    coop = v[v.stage.eq("coop")]
    assert coop[coop.method.eq("FedOSD")].projection_residual.max() < 1e-7
    assert coop[coop.method.eq("FedCARE")].projection_residual.max() <= 5e-12
    coop_report = (
        coop.groupby(["task", "mode", "arm"])
        .agg(
            n=("n_hit", "size"),
            acc_pct=("acc_pct", "mean"),
            min_acc_pct=("acc_pct", "min"),
            max_acc_pct=("acc_pct", "max"),
            flips_pct=("flip_pct", "mean"),
            mean_delta_loss=("loss_gap", "mean"),
            median_delta_loss=("loss_gap", "median"),
            max_delta_loss=("loss_gap", "max"),
            mean_distance=("distance", "mean"),
            mean_ratio=("ratio", "mean"),
            avg_cooperator_calls=("cooperative_contacts", "mean"),
            mean_calls=("contacts", "mean"),
            max_projection_residual=("projection_residual", "max"),
            median_request_ms=("req_ms", "median"),
        )
        .reset_index()
    )
    write(coop_report, "T3_cooperative_diagnostics")
    assert a[a.arm.eq("TBFU") & a.branch.eq("single")].auc_delta.eq(0).all()
    record = dict(
        id=receipt["id"],
        sha_checked=len(receipt["tables"]),
        work_items=ST,
        request_rows=int(len(x)),
        T3_paired_cells=n3,
        T5_paired_cells=n5,
        T3_hash_match_TBFU=int(same.exact.sum()),
        T3_retired_contacts=int(v.retired_contacts.sum()),
        FATS_requests=int(len(f)),
        FATS_affected=int(f.hit.sum()),
        FATS_mixed=int(f.mixed.sum()),
        FATS_unprepared=int(f.missing_map_visits.sum()),
        FATS_visits=int(f.suffix_length.sum()),
        T5_lossless=int(net[net.arm.eq("lossless")].exact.sum()),
        T5_adaptive_suffix=len(d),
        T5_adaptive_ten=int(d.width.eq(10).sum()),
        calibration_combinations=int(len(combos)),
        calibration_unique=p["unique"],
        calibration_eligible=int(combos.eligible.sum()),
        calibration_result=p["selected"],
        eta_lipschitz_max=float(ac.eta_lipschitz_max.max()),
        train_min_layer_change=float(train.min_layer_change.min()),
    )

    def random_key(task, seed, *components):
        buf = json.dumps(["FV2-v1", task, int(seed), *components], separators=(",", ":")).encode()
        return np.random.default_rng(1 + int.from_bytes(sha256(buf).digest()[:8], "little") % (2**31 - 2))

    def int_hash(x):
        return sha256(np.ascontiguousarray(x, dtype=np.int64).tobytes()).hexdigest()

    arith = []
    summary = csv("training.csv")
    summary = summary[summary.stage.isin(ST) & summary.stage.ne("network")]
    assert len(summary) == 230
    bills = same.groupby(SCOPE)
    for job in summary.itertuples(index=False):
        st, t, m, s, N, K = job.stage, job.task, job.mode, job.seed, job.N, job.K
        params = (st, t, m, s)
        visits = bills.get_group(params)
        r = random_key(t, s, "training-plan", N, K)
        grid = (
            np.asarray([r.choice(N, K, replace=False) for _ in range(200)], dtype=np.int64)
            if K > 1
            else r.integers(N, size=(200, 1), dtype=np.int64)
        )
        assert int_hash(grid) == job.schedule_hash
        contributors = np.unique(grid)
        assert len(contributors) == job.contributors
        reqs = (
            random_key(t, s, "departures", N, K).choice(contributors, 16, replace=False)
            if K > 1
            else random_key(t, s, "fats-independent").choice(N, 16, replace=False)
        )
        assert int_hash(reqs) == job.request_plan_hash
        stats_map = literal_eval(job.map_stats)
        pair_bytes = 2 * (20 + 8 * {"CIFAR-10": 1290, "Adult": 109, "CIFAR-100": 12900, "FEMNIST": 2046}[t])
        assert pair_bytes * 200 * K == job.initial_bytes
        prices = np.full(N, pair_bytes, dtype=np.int64)
        registered = np.zeros(N, dtype=bool)
        registered[contributors] = True
        rates = dict(
            stage=st,
            task=t,
            mode=m,
            seed=s,
            n_clients=N,
            contributors=len(contributors),
            training_slots=200 * K,
            mean_visits=200 * K / len(contributors),
            setup_MiB=job.map_prep_bytes / 2**20,
            setup_ms=job.map_prep_ns / 1e6,
            server_record_MiB=job.map_server_bytes / 2**20,
        )
        if t == "Adult":
            assert np.array_equal(contributors, stats_map["sparse_contributors"])
            count = np.asarray(stats_map["sparse_active"])
            assert job.map_prep_bytes == len(contributors) * (40 + math.ceil(109 / 8))
            prices[contributors] = 2 * (20 + 8 * count + (109 - count + 7) // 8)
            assert prices[contributors].tolist() == stats_map["sparse_pair_bytes"]
            rates.update(active_columns=count.mean(), mean_pair_bytes=prices[contributors].mean())
        else:
            assert job.map_prep_bytes == stats_map["adaptive_bytes"] <= stats_map["compressed_direct64_bytes"]
            prices[contributors] = 0
            rates.update(
                mean_rank=stats_map["rank_mean"],
                history_clients=stats_map["history_clients"],
                direct_clients=stats_map["direct_clients"],
                direct_MiB=stats_map["compressed_direct64_bytes"] / 2**20,
                setup_fraction_saved=1 - job.map_prep_bytes / stats_map["compressed_direct64_bytes"],
            )
        arith.append(rates)
        for u in visits.itertuples(index=False):
            dead = (
                reqs[u.chain : u.chain + 1]
                if u.branch == "single"
                else reqs[8 * u.chain : 8 * u.chain + u.step]
            )
            assert u.client == dead[-1] and u.removed == ",".join(map(str, dead))
            idx = np.flatnonzero((grid == u.client).any(axis=1))
            start = int(idx[0]) if len(idx) else 200
            assert start == u.own_prefix_length and u.prep_bytes == job.map_prep_bytes
            if st == "fats":
                pool = np.setdiff1d(np.arange(N), dead)
                rng = random_key(t, s, "peers", "coupled_suffix", int(u.client))
                suffix = np.asarray(
                    [rng.choice(pool, 1, replace=False) for _ in range(200 - start)], dtype=np.int64
                ).reshape(-1, 1)
                assert int_hash(np.concatenate([grid[:start], suffix])) == u.coupled_hash
                suffix = suffix.ravel()
            else:
                suffix = grid[start:].ravel()
                suffix = suffix[~np.isin(suffix, dead)]
            assert not np.isin(suffix, dead).any()
            assert int(registered[suffix].sum()) == u.map_visits
            assert int((~registered[suffix]).sum()) == u.missing_map_visits
            assert int(np.count_nonzero(prices[suffix])) == u.contacts
            assert int(prices[suffix].sum()) == u.request_bytes
            assert len(suffix) * pair_bytes == u.dense_suffix_bytes
    for t in v.itertuples(index=False):
        if t.arm == "TBFU":
            continue
        dense = int(t.initial_bytes / (200 * t.K))
        if t.arm == "FATS-CU":
            assert t.contacts == t.suffix_length
        if t.arm == "FedEraser":
            assert t.contacts == t.reference_contacts
        if t.arm == "FedOSD":
            assert t.contacts == 1000 and t.cooperative_contacts == 100
        if t.arm == "FedCARE":
            assert t.contacts == 501 and t.cooperative_contacts == 1
        if t.arm in ("NoT", "fine_tune"):
            assert t.contacts == 1000
        assert t.request_bytes == t.contacts * dense + (20 + t.generator_bytes if t.arm == "FedCARE" else 0)
        assert t.prep_bytes == (
            {"FedAU": t.N * dense / 2, "selective_synaptic_dampening": t.N * dense}.get(t.arm, 0)
        )
    write(pd.DataFrame(arith), "T3_preparation_by_history")
    record.update(
        reconstructed_external_rosters=len(arith),
        reconstructed_TBFU_requests=len(same),
        verified_other_peer_charges=int(len(v) - len(same)),
    )
    (OUT / "checks.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(json.dumps(record, indent=2, ensure_ascii=False))
    print("Verified preparation and suffix exchanges for", len(arith), "jobs")
