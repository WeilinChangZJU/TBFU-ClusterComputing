import json, math
from collections import Counter, defaultdict
from .plan import readcfg

POLICY = "TBFU-Policy"
ENV = "TBFU-Envelope"
CAND = "TBFU-Candidate"
DIRECT = "DirectMatched"


def rows(a):
    with (a / "rows.jsonl").open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def position(r):
    return tuple((r[k] for k in ("branch", "chain", "step", "client")))


def check_rows(req):
    ids = set()
    for r in req:
        idx = (r["method"], *position(r), r.get("tau"), r.get("recovery"))
        assert idx not in ids, ("duplicate observation", idx)
        ids.add(idx)
        assert r["retired_contacts"] == 0 and r["contacts"] >= 0
        assert r["status"] not in ("open", "blocked"), ("non-fault job lacks outcome", idx)
        assert 0 <= r["acc"] <= 1 and 0 <= r["flips"] <= 1 and (r["n_eval"] > 0)
        assert r["loss"] >= 0 and r["request_bytes"] >= 0 and (r["total_bytes"] >= r["request_bytes"])
        assert r["client_bytes"] >= 0 and r["server_bytes"] >= 0
        if r.get("delta", 0) > 0:
            assert math.isclose(r["distance"] / r["delta"], r["ratio"], rel_tol=1e-10)
            assert r["inside"] == (r["distance"] <= r["delta"])
        if "margin_hist" in r:
            assert sum(r["margin_hist"]) == r["n_eval"]
            assert abs(sum(r["flip_hist"]) - r["flips"] * r["n_eval"]) < 1e-06
        if r["status"] == "direct":
            assert r["verified"] and r["radius"] <= r["delta"] - 1e-12 and r["inside"] and r["covered"]
        if r["method"] in (
            "Replay",
            "PrefixReplay",
            "lossless",
            "CoupledReplay",
            "FATS-CU",
            "compatible_prefix_replay",
        ):
            assert r["distance"] == 0, ("exact comparator error", idx, r["distance"])


def by_kind(items, k):
    return [r for r in items if r["kind"] == k]


def check_fixed(items, j, single, nchains, binary=False):
    affine = binary or j["task"] != "Adult"
    (training,) = [r for r in by_kind(items, "training") if r["method"] == "Adaptive_MeanPub"]
    ids = training["ids"]
    assert len(ids) == len(set(ids)) == 16
    targets = {("single", i, 1, c) for i, c in enumerate(ids[:single])}
    targets.update((("chain", i // 8, i % 8 + 1, c) for i, c in enumerate(ids[: nchains * 8])))
    missing = any((r.get("status") == "map_failure" for r in by_kind(items, "diagnostic")))
    methods = {POLICY, ENV, "Replay", "PrefixReplay", "Unchanged"}
    if affine:
        methods.add(DIRECT)
    if not missing:
        methods.add(CAND)
    req = by_kind(items, "request")
    check_rows(req)
    assert len(req) == len(methods) * len(targets)
    assert {(r["method"], position(r)) for r in req} == {(m, t) for m in methods for t in targets}
    curves = by_kind(items, "curve")
    assert len(curves) == j["rounds"] and {r["round"] for r in curves} == set(range(1, j["rounds"] + 1))
    assert all((r["status"] == "ok" for r in curves))
    codec = by_kind(items, "codec")
    banks = {r["method"]: r for r in codec}
    assert len(banks) == len(codec) and set(banks) == ({POLICY, DIRECT} if affine else {POLICY})
    own = banks[POLICY]
    if affine:
        assert own["prep_bytes"] <= own["compressed_direct64_bytes"] == banks[DIRECT]["prep_bytes"]
        for c in codec:
            assert c["prep_verified"] and c["upload_bytes"] + c["download_bytes"] == c["prep_bytes"]
            assert c["history_clients"] + c["direct_clients"] == c["contributors"] == training["contributors"]
    else:
        n = len(own["sparse_contributors"])
        d = own["sparse_width"]
        assert n == training["contributors"] and own["prep_bytes"] == n * (40 + (d + 7) // 8)
        assert own["sparse_pair_bytes"] == [2 * (20 + 8 * h + (d - h + 7) // 8) for h in own["sparse_active"]]
    decisions = by_kind(items, "decision")
    choice = {(r["method"], position(r)): r for r in decisions}
    assert len(choice) == len(decisions)
    assert set(choice) == {(m, t) for m in {*banks, ENV} for t in targets}
    prefix = {position(r): r for r in req if r["method"] == "PrefixReplay"}
    replay = {position(r): r for r in req if r["method"] == "Replay"}
    ledger = defaultdict(Counter)
    for r in sorted(req, key=lambda x: x["step"]):
        m = r["method"]
        pos = position(r)
        b, i, s, c = pos
        assert r["removed_ids"] == ([c] if b == "single" else ids[i * 8 : i * 8 + s])
        assert r["post_reset"] == (s > 5) and r["tau"] == 0.001
        assert r["reference_sha"] == replay[pos]["model_sha"]
        assert r["initial_bytes"] == training["initial_bytes"]
        count = ledger[m, b, i]
        count["wire"] += r["request_bytes"]
        assert count["wire"] == r["request_cumulative_bytes"]
        assert r["initial_bytes"] + r["prep_bytes"] + r["live_bytes"] + count["wire"] == r["total_bytes"]
        assert r["live_bytes"] == prefix[pos]["live_bytes"]
        if m != "Unchanged":
            count["ns"] += r["latency_ns"]
            count["live"] += r["live_ns"]
            assert r["latency_ns"] > 0 and count["ns"] == r["request_cumulative_ns"]
            assert count["live"] == r["live_cumulative_ns"]
            assert r["lifecycle_ns"] == r["initial_ns"] + r["prep_ns"] + count["live"] + count["ns"]
        if m in banks or m == "PrefixReplay":
            assert r["model_sha"] == r["reference_sha"] and r["distance"] == r["cache_error_max"] == 0
            assert r["prefix_rounds"] == prefix[pos]["prefix_rounds"]
        if m in banks:
            assert (
                r["bit_equal"]
                and r["prep_bytes"] == banks[m]["prep_bytes"]
                and (r["prep_ns"] == banks[m]["prep_ns"])
            )
            assert r["reason"] == (
                ("exact_local" if affine else "support_replay") if r["integrity"] else "dense_recovery"
            )
            if r["reason"] == "exact_local":
                assert r["status"] == "direct" and r["request_bytes"] == r["contacts"] == 0
                assert r["response_evals"] == prefix[pos]["contacts"]
            else:
                assert r["status"] == "replay" and r["contacts"] == prefix[pos]["contacts"]
                assert r["request_bytes"] <= prefix[pos]["request_bytes"]
                if r["reason"] == "dense_recovery":
                    assert r["request_bytes"] == prefix[pos]["request_bytes"]
        if m in banks or m == ENV:
            d = choice[m, pos]
            assert (
                d["model_sha"] == r["model_sha"]
                and d["action"] == r["status"]
                and (d["removed_ids"] == r["removed_ids"])
            )
            assert (
                d["verified"] == r["verified"] and d["radius"] == r["radius"] and (d["reason"] == r["reason"])
            )
            assert r["latency_ns"] == r["reconstruct_ns"] + r["guard_ns"] + r["fallback_ns"]
            assert (r["status"] == "direct") == (r["fallback_ns"] == 0)
            if r["status"] == "direct":
                assert d["candidate_sha"] == r["model_sha"]
            else:
                assert r["model_sha"] == r["reference_sha"]
            if m == ENV and r["verified"]:
                assert r["covered"] and r["pre_distance"] <= r["radius"]
    return (targets, ids, training["continuation_schedule_sha"])


def schedule(items, j, cfg, single, nchains):
    st = j["stage"]
    req = by_kind(items, "request")
    failed = {
        r["method"]: r.get("reason", "failed")
        for r in by_kind(items, "diagnostic")
        if r.get("status") == "failed"
    }
    absent = next(
        (
            r.get("reason", "map_failure")
            for r in by_kind(items, "diagnostic")
            if r.get("status") == "map_failure"
        ),
        None,
    )
    secondary = cfg["fixed"]["secondary"]
    adult = j["task"] == "Adult"
    spec = []
    if st == "ablation":
        variants = ["FirstOrder"] + (
            ["PublicOnly", "PrivateSlope"] if adult else ["NoComplement", "NoIntercept"]
        )
        spec.extend(((m, "single", 0.001) for m in variants + [CAND]))
        spec.extend(((m, "chain", 0.001) for m in [CAND, "Frozen", "FullResidual", "FullPair"]))
        labels = {
            s + "_" + r
            for s in ("One", "Four", "Adaptive", "Matched")
            for r in ("Average", "ZeroFill", "MeanRaw", "MeanPub")
        }
        curves = by_kind(items, "curve")
        assert len(curves) == 16 * j["rounds"] and {(r["method"], r["round"]) for r in curves} == {
            (m, t) for m in labels for t in range(1, j["rounds"] + 1)
        }
        assert Counter((r["method"] for r in by_kind(items, "training"))) == Counter(labels)
    elif st == "sensitivity":
        variants = (
            [f"Locations{n}" for n in secondary["locations"]]
            if adult
            else [f"Rank{x:g}" for x in secondary["rank_cutoff"]]
        )
        variants.extend((f"Bits{b}" for b in secondary["precision"]))
        spec.extend(((m, "single", 0.001) for m in variants))
        spec.extend(((m, "chain", tau) for m in (ENV, CAND) for tau in secondary["tau"]))
        decisions = by_kind(items, "decision")
        assert len(decisions) == len(secondary["tau"]) * nchains * 8
        assert {(position(r), r["tau"], r["action"], r["model_sha"]) for r in decisions} == {
            (position(r), r["tau"], r["status"], r["model_sha"]) for r in req if r["method"] == ENV
        }
    else:
        return []
    (orig,) = [r for r in by_kind(items, "training") if r["method"] == "Adaptive_MeanPub"]
    ids = orig["ids"]
    assert set(failed) <= set(variants)
    assert {(r["method"], r["branch"], r["tau"]) for r in req} <= set(spec)
    report = []
    for m, b, tau in spec:
        available = [r for r in req if (r["method"], r["branch"], r["tau"]) == (m, b, tau)]
        positions = (
            [("single", i, 1, c) for i, c in enumerate(ids[:single])]
            if b == "single"
            else [("chain", i // 8, i % 8 + 1, c) for i, c in enumerate(ids[: 8 * nchains])]
        )
        reason = failed.get(m) if m in variants else None if m == ENV else absent
        assert [position(r) for r in available] == positions[: len(available)], (m, b, tau)
        assert not reason or not j["smoke"]
        assert len(available) == len(positions) or reason, (m, b, tau, len(available), len(positions))
        report.append(
            dict(
                j,
                method=m,
                branch=b,
                tau=tau,
                n_scheduled=len(positions),
                n_completed=len(available),
                n_unavailable=len(positions) - len(available),
                failure=reason,
            )
        )
    return report


def check_peers(req, j, cfg, single, nchains):
    st = j["stage"]
    count = 2 if st == "fats" and j["smoke"] else single
    own = {position(r): r for r in req if r["method"] == "TBFU"}
    assert len(own) == count + (8 * nchains if st == "avg" else 0)
    assert {(b, i, t) for b, i, t, c in own} == {("single", i, 1) for i in range(count)} | (
        {("chain", i, t) for i in range(nchains) for t in range(1, 9)} if st == "avg" else set()
    )
    arms = {
        "coop": ["TBFU", "FedOSD", "FedCARE"],
        "aux": ["TBFU", "NoT", "fine_tune", "FedAU", "selective_synaptic_dampening"],
        "fats": ["TBFU", "FATS-CU", "Fresh", "CoupledReplay"],
        "avg": ["TBFU", "unchanged", "compatible_prefix_replay"],
    }[st]
    expected = {(pos, m, None) for pos in own for m in arms}
    if st == "avg":
        expected.update(((pos, "FedEraser", None) for pos in own if pos[0] == "single"))
        expected.update(
            ((pos, "SIFU", k) for pos in own for k in cfg["fixed"]["baselines"]["SIFU"]["recovery_sweep"])
        )
    assert len(expected) == len(req) and expected == {
        (position(r), r["method"], r.get("recovery")) for r in req
    }
    if st == "fats" and j["smoke"]:
        assert {r["hit"] for r in req} == {True, False}
    for r in req:
        a = own[position(r)]
        for key in ("reference_hash", "path_hash", "removed", "initial_bytes", "n_eval"):
            assert r[key] == a[key]
        assert r["total_bytes"] == r["initial_bytes"] + r["prep_bytes"] + r["cumulative_request_bytes"]
        if r["method"] != "TBFU":
            continue
        assert r["model_hash"] == r["reference_hash"] and r["distance"] == r["flips"] == 0
        assert r["release_path"] in (
            "unchanged_prefix",
            "charged_replay",
            "unprepared_suffix",
            "exact_affine",
            "sparse_logistic",
        )
        assert r["contacts"] == r["missing_map_visits"] + (r["map_visits"] if j["task"] == "Adult" else 0)
        assert r["verification_failed"] == (r["release_path"] == "charged_replay")
        assert r["request_bytes"] <= r["dense_suffix_bytes"]
        if st == "fats":
            assert (r["release_path"] == "unchanged_prefix") == (not r["hit"])


def check_network(items, req, j, cfg):
    n = 1 if j["smoke"] else cfg["network"]["requests_per_setting"]
    assert Counter((r["method"] for r in req)) == Counter({k: n for k in cfg["network"]["comparisons"]})
    curves = by_kind(items, "curve")
    assert len(curves) == 2 * j["rounds"] and all((r["scope"] == "public_validation" for r in curves))
    (cal,) = by_kind(items, "calibration")
    assert cal["public_only"] and cal["eligible"] == (cal["pp"] >= -1 and cal["loss_ratio"] <= 1.05)
    ref = {position(r): r for r in req if r["method"] == "adaptive"}
    assert len(ref) == n and len({r["client"] for r in req}) == n
    refs = defaultdict(set)
    for r in req:
        assert r["request_bytes"] == r["down_bytes"] + r["up_bytes"]
        assert r["total_bytes"] == r["initial_bytes"] + r["request_bytes"]
        assert position(r) in ref
        refs[position(r), r["reference"]].add(r["reference_hash"])
        if r["method"] == "SIFU_single":
            assert r["calibration_eligible"] == cal["eligible"] and r["contacts"] == cal["contacts"]
        if r["method"] == "matched_average":
            assert r["contacts_hash"] == ref[position(r)]["contacts_hash"]
        if r["method"] == "lossless":
            assert r["candidate_hash"] == r["reference_hash"]
    assert len(refs) == 2 * n and all((len(v) == 1 for v in refs.values()))


def check_fault(items, j, cfg, nchains):
    cases = cfg["fixed"]["secondary"]["fault"]
    previous = by_kind(items, "fault")
    actual = by_kind(items, "strict_fault")
    expected = {(i, t, m) for i in range(nchains) for t in (4, 8) for m in cases}
    for rows in (previous, actual):
        assert all((r.get("retired_contacts", 0) == 0 for r in rows))
        issued = [r for r in rows if r["method"] in cases and r["status"] != "blocked"]
        assert (
            len(issued) == len(expected)
            and {(r["chain"], r["step"], r["method"]) for r in issued} == expected
        )
        assert all((r["verify_after_restore"] and r["restore_visits"] > 0 for r in issued))
        blocked = [r for r in rows if r["status"] == "blocked"]
        assert len(blocked) == 4 * nchains and {
            (r["chain"], r["step"], r["root_failure"], r["method"]) for r in blocked
        } == {(i, t, 4, "lost_schedule") for i in range(nchains) for t in range(5, 9)}
        assert all((r["contacts"] == r["request_bytes"] == 0 for r in blocked))
    (initial,) = [r["initial_bytes"] for r in by_kind(items, "training") if r["method"] == "Adaptive_MeanPub"]
    frame = initial // (j["rounds"] * j["K"])
    routes = {
        "missing_summary": "prefix_recovery",
        "corrupt_record": "prefix_recovery",
        "both_missing": "full_recovery",
        "missing_checkpoint": "support_replay" if j["task"] == "Adult" else "direct",
    }
    for r in actual:
        assert r["initial_bytes"] == initial
        assert (r["request_latency_ns"] > 0) == (r["status"] != "blocked")
        if r["method"] == "lost_schedule":
            assert r["unresolved"] and r["status"] == (
                "open" if r["step"] == r["root_failure"] else "blocked"
            )
            assert r["contacts"] == r["request_bytes"] == 0 and r["bit_equal"] is None
        else:
            assert (
                r["status"] == routes[r["method"]]
                and r["bit_equal"]
                and (r["distance"] == 0)
                and (not r["unresolved"])
            )
            assert (
                r["total_bytes"]
                == initial + r["prep_bytes"] + r["live_bytes"] + r["prior_request_bytes"] + r["request_bytes"]
            )
            assert r["request_bytes"] <= frame * r["contacts"]
            if r["status"] != "support_replay":
                assert r["request_bytes"] == frame * r["contacts"]
            if r["status"] == "direct":
                assert not r["contacts"]
            if r["status"] == "full_recovery":
                assert r["contacts"] == r["restore_visits"]


def verify(a, j):
    cfg = readcfg()
    st = j["stage"]
    sm = j["smoke"]
    assert j["rounds"] == ((4 if st == "network" else 12) if sm else 200)
    assert j["seed"] in (
        [9911] if sm else cfg["seeds"]["primary" if st in ("fixed", "avg", "fats") else "secondary"]
    )
    allr = list(rows(a))
    assert all((all((r[k] == v for k, v in j.items())) for r in allr))
    kinds = Counter((r["kind"] for r in allr))
    req = by_kind(allr, "request")
    counts = Counter((r["method"] for r in req))
    (partition,) = [r for r in by_kind(allr, "check") if r["method"] == "partition"]
    assert partition["role"] == ("development" if sm else "official")
    single = 1 if sm else 16
    nchains = 1 if sm else 2
    binary = [dict(r, kind=r["kind"][7:]) for r in allr if r["kind"].startswith("binary_")]
    assert bool(binary) == (st == "fixed" and j["task"] == "Adult")
    if st in ("fixed", "scale"):
        targets, ids, schedule_hash = check_fixed(allr, j, single, nchains)
        if binary:
            assert check_fixed(binary, j, single, nchains, True) == (targets, ids, schedule_hash)
    else:
        check_rows(req)
    direct = by_kind(allr, "direct")
    if st == "fixed" and j["task"] != "Adult" and (sm or j["seed"] in cfg["seeds"]["secondary"]):
        methods = cfg["fixed"]["paired_stats"]["methods"]
        assert len(direct) == len(targets) * len(methods)
        assert {(r["method"], position(r)) for r in direct} == {(m, t) for m in methods for t in targets}
        for r in direct:
            assert r["status"] in ("candidate", "failed") and r["retired_contacts"] == 0
            assert r["total_bytes"] == r["initial_bytes"] + r["prep_bytes"] + r["live_bytes"]
            if r["status"] == "candidate":
                assert r["request_seconds"] > 0 and r["prep_seconds"] > 0
            else:
                assert not sm and r["reason"]
    else:
        assert not direct
    if st in ("avg", "aux", "coop", "fats", "network"):
        assert all((r["latency_ns"] > 0 for r in req))
        if st == "network":
            check_network(allr, req, j, cfg)
        else:
            check_peers(req, j, cfg, single, nchains)
    elif st == "fault":
        assert not req and kinds["check"] >= 2
        check_fault(allr, j, cfg, nchains)
    else:
        assert st in ("fixed", "scale", "ablation", "sensitivity")
    plan = schedule(allr, j, cfg, single, nchains)
    return dict(
        kinds=kinds,
        methods=counts,
        partition=partition,
        scheduled=plan,
        failures=[
            r
            for r in allr
            if r.get("status") in ("map_failure", "failed", "diverged") and (not r["kind"].endswith("curve"))
        ],
    )
