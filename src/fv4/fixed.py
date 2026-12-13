from __future__ import annotations
from collections import Counter
import hashlib
import math
import time
import numpy as np
import torch
from .data import load
from .core import Maps, RecoveryRequired
from .fix_train import Training, Stored, InvalidRun, replay, advance
from .fix_bound import Propagation
from .latency import Timers, stamp


def state_hash(s):
    h = hashlib.sha256()
    h.update(s.W.detach().cpu().numpy().tobytes())
    h.update(s.cache.detach().cpu().numpy().tobytes())
    h.update(np.asarray(sorted(s.seen), dtype="<i4").tobytes())
    return h.hexdigest()


def compare(s, ref):
    assert s.seen == ref.seen
    if not torch.equal(s.W, ref.W) or not torch.equal(s.cache, ref.cache):
        raise InvalidRun("checkpoint and from-zero replay disagree")


def state_diagnostics(s, ref):
    if s.seen != ref.seen:
        raise InvalidRun("release and replay have different seen sets")
    delta = (s.cache - ref.cache).flatten(1).norm(dim=1)
    return dict(cache_error_max=float(delta.max()), model_norm=float(s.W.norm()))


class Experiment:
    def __init__(self, ctx, data):
        self.ctx, self.data = (ctx, data)
        self.model = m = Training(ctx, data)
        self.T = ctx.rounds
        self.gap = 1 if ctx.rounds == 12 else 10
        self.reset = self.T + 4 * self.gap
        self.rows = np.asarray(data.rows).tolist()
        self.ids = list(map(int, data.ids))
        assert len(self.ids) == len(set(self.ids)) == 16
        pool = np.unique(data.rows)
        assert set(self.ids) <= set(pool)
        g = ctx.rng("live-cohorts", ctx.N, ctx.K)
        self.rows += [list(map(int, g.choice(pool, ctx.K, replace=False))) for _ in range(7 * self.gap)]
        self.nchains = 1 if ctx.rounds == 12 or getattr(ctx, "dev_mode", "") == "trial" else 2
        self.nsingle = 1 if ctx.rounds == 12 else 16
        self.setup_times = {}
        self.exact_banks = {}
        self.timed = ctx.stage in ("fixed", "scale")
        if self.timed:
            warm_s, warm_history, warm_path, warm_u = m.original(ctx, True)
            del warm_history
            self.warmup(warm_path, warm_u)
            warm_model = m
            begin = stamp(m)
            self.model = m = Training(ctx, data)
            self.s0, self.hist, self.path, self.u = m.original(ctx, False)
            self.initial_ns = stamp(m) - begin
            compare(self.s0, warm_s)
            if not torch.equal(self.path, warm_path) or not torch.equal(self.u, warm_u):
                raise InvalidRun("training diagnostics altered the initial trajectory")
            del warm_s, warm_path, warm_u, warm_model
            self.initial_indices = m.indices.copy()
        else:
            self.s0, self.hist, self.path, self.u = m.original(ctx, ctx.stage == "ablation")
        self.scale = float(self.path[-1].norm())
        assert math.isfinite(self.scale)
        self.first = {i: next((j for j, r in enumerate(self.rows[: self.T]) if i in r)) for i in self.ids}
        self.original_hash = state_hash(self.s0)
        self.run_counts = Counter()
        self.bank = None
        self.prop = None
        self.failed_map = None
        if self.timed:
            begin = stamp(m)
        try:
            self.bank = Maps.__new__(Maps)
            self.bank.__init__(data, self.path, self.u, coefficients=m.coef, guard=True)
            self.prop = Propagation(m, self.bank)
        except RecoveryRequired as exc:
            self.failed_map = str(exc)
            self.failed_bytes = self.bank.upload_bytes + self.bank.download_bytes
            self.bank = self.prop = None
        if self.timed:
            self.prep_ns = stamp(m) - begin
            ctx.emit(
                "latency_setup",
                method="TBFU-Envelope",
                initial_ns=self.initial_ns,
                prep_ns=self.prep_ns,
                warmup="discarded_initial_and_short_replay",
                clock="perf_counter_ns",
                synchronized=m.device.type == "cuda",
                training_diagnostics_included=False,
            )
            from .strict import prepare

            prepare(self)
        if self.failed_map is not None:
            ctx.emit("diagnostic", method="TBFU", status="map_failure", reason=self.failed_map)
            if ctx.smoke:
                raise RecoveryRequired(self.failed_map)
        if self.bank is not None:
            self.map_cost("TBFU", self.bank)
        ctx.emit(
            "training",
            method="Adaptive_MeanPub",
            initial_bytes=m.base_cost,
            contributors=len(pool),
            scale=self.scale,
            model_sha=self.original_hash,
            ids=self.ids,
            request_rounds=[self.T + j * self.gap for j in range(8)],
            reset_t=self.reset,
            continuation_schedule_sha=hashlib.sha256(
                np.asarray(self.rows[self.T :], dtype="<i4").tobytes()
            ).hexdigest(),
        )

    def warmup(self, path, u):
        m = self.model
        try:
            b = Maps(self.data, path, u, coefficients=m.coef, guard=True)
            p = Propagation(m, b)
        except RecoveryRequired:
            return
        rows = self.rows[: min(3, self.T)]
        _, h, _ = replay(m, rows, [], bank=b)
        p.evaluate(h, diagnostics=False)
        _, a, _ = replay(m, rows, [])
        s, _, _ = replay(m, rows, [], prefix=a, start=1)
        storage = Stored("Offset8", b)
        advance(m, s, None, self.rows, self.T, self.T + 1, [], self.reset, storage)
        storage.compute(self.T, self.rows[self.T], s.W)

    def prepare(self, label, **opts):
        b = Maps(self.data, self.path, self.u, coefficients=self.model.coef, **opts)
        return self.map_cost(label, b, **opts)

    def map_cost(self, label, b, **opts):
        ctx = self.ctx
        ctx.emit(
            "cost",
            method=label,
            prep_bytes=b.prep_bytes,
            bound_bytes=b.bound_bytes,
            server_bytes=b.server_bytes,
            upload_bytes=b.upload_bytes,
            download_bytes=b.download_bytes,
            client_bytes=b.client_bytes,
            client_preparation_peak=b.client_peak,
            rank_deficits=b.missing,
            retained_condition=list(getattr(b, "condition_number", {}).values()),
            contributors=len(b.seen),
            basis_messages=b.basis_messages,
            anchors=b.anchor_count,
            rank_cutoff=opts.get("cutoff", 1e-10),
            bits=b.bits,
            locations=opts.get("locations", 3),
            variant=b.variant,
        )
        return b

    def branches(self, single=True, chain=True):
        if single:
            for j, c in enumerate(self.ids[: self.nsingle]):
                yield ("single", j, [c])
        if chain:
            for j in range(self.nchains):
                yield ("chain", j, self.ids[j * 8 : j * 8 + 8])

    def emit(
        self,
        method,
        s,
        ref,
        removed,
        branch,
        chain,
        step,
        tau,
        cost,
        ncontact,
        *,
        bank=None,
        history=None,
        stored=None,
        status="candidate",
        **more,
    ):
        m = self.model
        score = self.ctx.score(
            s.W, ref.W, self.data, removed, self.scale, members=branch == "single", tau=tau
        )
        extra = 0 if bank is None else bank.prep_bytes
        if self.failed_map and method == "TBFU-Envelope":
            extra = self.failed_bytes
        changes = 0 if stored is None else stored.bytes
        persisted = m.public_storage + m.roster_size + m.tensor_bytes * (1 + len(s.seen))
        if history is not None:
            persisted += history.size(m)
        if bank is not None:
            persisted += bank.server_bytes
        n_live = (step - 1) * self.gap
        persisted += changes + n_live * (4 * self.ctx.K + 5) + len(removed) * 4
        cumulative = cost.get("wire", cost["requests"] * m.frame_bytes)
        live = cost["live"] * m.frame_bytes
        self.ctx.emit(
            "request",
            method=method,
            branch=branch,
            chain=chain,
            step=step,
            client=int(removed[-1]),
            status=status,
            tau=tau,
            post_reset=step > 5,
            absent_since_reset=step > 5
            and all((removed[-1] not in r for r in self.rows[self.reset : self.T + n_live])),
            retired_contacts=0,
            contacts=ncontact,
            request_bytes=cost.get("current_wire", ncontact * m.frame_bytes),
            request_cumulative_bytes=cumulative,
            total_bytes=m.base_cost + extra + live + cumulative,
            gradient_calls=self.T * self.ctx.K + cost["requests"] + cost["live"],
            initial_bytes=m.base_cost,
            prep_bytes=extra,
            live_bytes=live,
            server_bytes=persisted,
            client_bytes=0 if bank is None else bank.client_bytes,
            offset_bytes=changes,
            offset_max_error=stored.quantization if stored else None,
            history_slots=n_live * self.ctx.K,
            removed_ids=list(removed),
            **more,
            **score,
        )
        self.run_counts[method] += 1

    def envelope(self, branch, chain, drops, tau, controls=True, reset=True):
        m = self.model
        reset_t = self.reset if reset else None
        bank = self.bank
        timers = Timers(self, branch, chain)
        timers.arms = ("TBFU-Candidate", "TBFU-Envelope", "Replay", "PrefixReplay")
        candidates = Stored("Offset8", bank, retain_bounds=False)
        served = Stored("Offset8", bank)
        old = self.s0.clone()
        prefix = self.hist
        costs = {k: Counter() for k in (*Timers.arms, "Unchanged")}
        for j, c in enumerate(drops, 1):
            stop = self.T + (j - 1) * self.gap
            dead = drops[:j]
            radius = None
            arithmetic = False
            why = self.failed_map
            raw = chosen = pre = trajectory = prior = ref = None
            n_eval = n_raw = 0
            if controls:
                assert all((c not in x[0] for x in prefix.events[: self.first[c]]))
            for order, name in enumerate(timers.order(j)):
                timers.select(name)
                if name == "TBFU-Candidate":
                    if bank is None:
                        continue
                    begin = timers.read()
                    raw, cand_history, n_raw = replay(
                        m, self.rows[:stop], dead, bank=bank, stored=candidates, reset_at=reset_t
                    )
                    elapsed = timers.read() - begin
                    timers.record(name, order, elapsed, reconstruct=elapsed)
                    del cand_history
                elif name == "TBFU-Envelope":
                    begin = timers.read()
                    if bank is not None:
                        pre, trajectory, n_eval = replay(
                            m, self.rows[:stop], dead, bank=bank, stored=served, reset_at=reset_t
                        )
                        reconstructed = timers.read()
                        radius, arithmetic, why = self.prop.evaluate(trajectory, diagnostics=False)
                    else:
                        reconstructed = begin
                    cutoff = self.scale * tau - 1e-12
                    direct = arithmetic and radius is not None and (cutoff > 0) and (radius <= cutoff)
                    if direct:
                        chosen = pre
                        paid = 0
                        end = checked = timers.read()
                    else:
                        checked = timers.read()
                        chosen, paid_history, paid = replay(m, self.rows[:stop], dead, reset_at=reset_t)
                        end = timers.read()
                        del paid_history
                    timers.record(
                        name,
                        order,
                        end - begin,
                        reconstruct=reconstructed - begin,
                        guard=checked - reconstructed,
                        fallback=end - checked,
                    )
                    costs[name]["requests"] += paid
                elif name == "PrefixReplay":
                    if not controls:
                        continue
                    begin = timers.read()
                    start = self.first[c]
                    prior, next_prefix, prefix_calls = replay(
                        m, self.rows[:stop], dead, prefix=prefix, start=start, reset_at=reset_t
                    )
                    elapsed = timers.read() - begin
                    prefix = next_prefix
                    timers.record(name, order, elapsed)
                    costs[name]["requests"] += prefix_calls
                else:
                    assert name == "Replay"
                    if not controls:
                        continue
                    begin = timers.read()
                    ref, full_history, oracle_calls = replay(m, self.rows[:stop], dead, reset_at=reset_t)
                    elapsed = timers.read() - begin
                    timers.record(name, order, elapsed)
                    del full_history
                    costs[name]["requests"] += oracle_calls
            selected_hash = state_hash(chosen)
            decision = dict(
                method="TBFU-Envelope",
                branch=branch,
                chain=chain,
                step=j,
                client=int(c),
                tau=tau,
                action="direct" if direct else "replay",
                radius=radius,
                verified=arithmetic,
                reason=why,
                cutoff=cutoff,
                model_sha=selected_hash,
                candidate_sha=state_hash(pre) if pre else None,
            )
            diag = {}
            if trajectory is not None:
                original_cache = self.prop.cache
                self.prop.cache = original_cache.copy()
                try:
                    audited = self.prop.evaluate(trajectory, diagnostics=True)
                    diag = dict(self.prop.diagnostics)
                finally:
                    self.prop.cache = original_cache
                if audited != (radius, arithmetic, why):
                    raise InvalidRun("diagnostic propagation altered the decision")
                del trajectory

            def record_stats(rec):
                return dict(
                    raw_offset_bytes=rec.offset_bytes,
                    broadcast_bytes=rec.broadcast_bytes,
                    quant_bound_bytes=rec.quant_bound_bytes,
                    max_quant_bound=rec.max_quant_bound,
                )

            self.ctx.emit("decision", **decision, removed_ids=list(dead), **diag, **record_stats(served))
            if not controls:
                ref, _, _ = replay(m, self.rows[:stop], dead, reset_at=reset_t)
            if not direct:
                compare(chosen, ref)
            if controls:
                compare(prior, ref)
            if pre is not None:
                err = float((pre.W - ref.W).norm())
                if arithmetic and err > radius:
                    raise InvalidRun("claimed arithmetic bound violated")
                if direct and err > self.scale * tau:
                    raise InvalidRun("false direct release")
            else:
                err = None

            def report(name, state, visits=0, **kw):
                if name != "Unchanged":
                    kw.update(state_diagnostics(state, ref))
                self.emit(
                    name,
                    state,
                    ref,
                    dead,
                    branch,
                    chain,
                    j,
                    tau,
                    costs[name],
                    visits,
                    **timers.fields.get(name, {}),
                    **kw,
                )

            if raw is not None:
                report(
                    "TBFU-Candidate",
                    raw,
                    bank=bank,
                    stored=candidates,
                    response_evals=n_raw,
                    **record_stats(candidates),
                )
            report(
                "TBFU-Envelope",
                chosen,
                paid,
                bank=bank,
                stored=served,
                status="direct" if direct else "replay",
                reason=why,
                verified=arithmetic,
                response_evals=n_eval,
                radius=radius,
                pre_distance=err,
                pre_inside=err <= self.scale * tau if err is not None else None,
                covered=err <= radius if arithmetic else None,
                model_sha=selected_hash,
                **diag,
                **record_stats(served),
            )
            if controls:
                report("Replay", ref, oracle_calls, status="replay")
                report(
                    "PrefixReplay", prior, prefix_calls, history=prefix, status="replay", prefix_rounds=start
                )
                report("Unchanged", old, status="ok")
            if j < len(drops):
                continuation = {
                    "TBFU-Candidate": (raw, None, candidates),
                    "TBFU-Envelope": (chosen, None, served if bank else None),
                    "PrefixReplay": (prior if controls else None, prefix, None),
                    "Replay": (ref if controls else None, None, None),
                    "Unchanged": (old if controls else None, None, None),
                }
                for name in (*timers.order(j), "Unchanged"):
                    s, hist, record = continuation[name]
                    if s is None:
                        continue
                    timers.select(name)
                    begin = timers.read()
                    visits = advance(m, s, hist, self.rows, stop, stop + self.gap, dead, reset_t, record)
                    timers.continuation(name, timers.read() - begin)
                    costs[name]["live"] += visits
        if self.timed:
            m.indices = self.initial_indices.copy()
            if bank is not None:
                bank._tensor_keys = {}

    def main(self):
        self.ctx.tick("paired withdrawals")
        from .strict import serve

        do_single = not hasattr(self.ctx, "dev_mode")
        for branch, j, drops in self.branches(single=do_single):
            serve(self, branch, j, drops, 0.001)
        count = self.nchains * 8 + self.nsingle * do_single
        for name in ("TBFU-Policy", "PrefixReplay", "Replay", "Unchanged"):
            assert self.run_counts[name] == count
        if self.bank is not None:
            assert self.run_counts["TBFU-Candidate"] == count
        if (
            do_single
            and self.ctx.stage == "fixed"
            and (self.data.C > 1)
            and (not getattr(self.ctx, "binary", False))
            and (self.ctx.smoke or self.ctx.seed in self.ctx.config["seeds"]["secondary"])
        ):
            from .direct import benchmark

            benchmark(self)

    def candidate(self, label, bank, mode="Offset8", *, single=True, chain=False):
        m = self.model
        output = []
        for branch, i, drops in self.branches(single, chain):
            stored = Stored(mode, bank, retain_bounds=False)
            cost = Counter()
            for j, c in enumerate(drops, 1):
                stop = self.T + (j - 1) * self.gap
                dead = drops[:j]
                rows = self.rows[:stop]
                raw, _, count = replay(m, rows, dead, bank=bank, stored=stored, reset_at=self.reset)
                ref, _, _ = replay(m, rows, dead, reset_at=self.reset)
                self.emit(
                    label,
                    raw,
                    ref,
                    dead,
                    branch,
                    i,
                    j,
                    0.001,
                    cost,
                    0,
                    bank=bank,
                    stored=stored,
                    response_evals=count,
                    record_type=mode,
                    pair_algebra_error=stored.worst,
                )
                output.append(raw.W.detach().clone())
                if j < len(drops):
                    cost["live"] += advance(
                        m, raw, None, self.rows, stop, stop + self.gap, dead, self.reset, stored
                    )
            if mode == "FullPair":
                assert stored.worst < 1e-09
        return torch.stack(output)

    def variant(self, label, **kw):
        try:
            self.candidate(label, self.prepare(label, **kw))
        except (RecoveryRequired, InvalidRun) as exc:
            self.ctx.emit("diagnostic", method=label, status="failed", reason=str(exc))
            if self.ctx.smoke:
                raise

    def ablation(self):
        for step in ("One", "Four", "Adaptive", "Matched"):
            for rule in ("Average", "ZeroFill", "MeanRaw", "MeanPub"):
                if (step, rule) == ("Adaptive", "MeanPub"):
                    continue
                try:
                    tr = Training(self.ctx, self.data, rule, step, coef=self.model.coef)
                    _, _, path, _ = tr.original(self.ctx, True)
                    self.ctx.emit(
                        "training",
                        method=step + "_" + rule,
                        status="ok",
                        initial_bytes=tr.base_cost,
                        scale=float(path[-1].norm()),
                    )
                except InvalidRun as exc:
                    self.ctx.emit("training", method=step + "_" + rule, status="diverged", reason=str(exc))
        self.variant("FirstOrder", variant="FirstOrder", bits=64)
        for arm in ("PublicOnly", "PrivateSlope") if self.data.C == 1 else ("NoComplement", "NoIntercept"):
            self.variant(arm, variant=arm)
        if self.bank is None:
            return
        b = self.prepare("Full", guard=False)
        self.candidate("TBFU-Candidate", b, chain=True)
        self.candidate("Frozen", b, "Frozen", single=False, chain=True)
        first = self.candidate("FullResidual", b, "FullResidual", single=False, chain=True)
        second = self.candidate("FullPair", b, "FullPair", single=False, chain=True)
        gap = float((first - second).abs().max())
        self.ctx.emit("check", method="ContinuationIdentity", max_discrepancy=gap)
        assert gap < 1e-08

    def sensitivity(self):
        cfg = self.ctx.config["fixed"]["secondary"]
        for tau in cfg["tau"]:
            self.ctx.tick("tolerance " + str(tau))
            for branch, i, drops in self.branches(single=False):
                self.envelope(branch, i, drops, tau, controls=False)
        if self.data.C == 1:
            for count in cfg["locations"]:
                self.variant(f"Locations{count}", locations=count)
        else:
            for tol in cfg["rank_cutoff"]:
                self.variant(f"Rank{tol:g}", cutoff=tol)
        for bits in cfg["precision"]:
            self.variant(f"Bits{bits}", bits=bits)
        assert self.run_counts["TBFU-Envelope"] == len(cfg["tau"]) * self.nchains * 8

    def check(self):
        assert self.original_hash == state_hash(self.s0)
        self.ctx.emit(
            "check",
            method="FixedAudit",
            row_counts=dict(self.run_counts),
            status="ok",
            initial_hash=self.original_hash,
        )


@torch.no_grad()
def run(ctx):
    from threadpoolctl import threadpool_limits

    start = time.monotonic()
    with threadpool_limits(limits=1):
        data = load(ctx)
        exp = Experiment(ctx, data)
        if ctx.stage in ("fixed", "scale"):
            exp.main()
        elif ctx.stage == "ablation":
            exp.ablation()
        elif ctx.stage == "sensitivity":
            exp.sensitivity()
        elif ctx.stage == "fault":
            from .fix_fault import fault

            fault(exp)
            from .strict_fault import check_failures

            check_failures(exp)
        else:
            raise ValueError(ctx.stage)
        exp.check()
        if ctx.stage == "fixed" and ctx.task == "Adult":
            from .strict import binary_matched

            binary_matched(ctx, data)
        ctx.emit(
            "diagnostic",
            method="FixedRuntime",
            elapsed_seconds=time.monotonic() - start,
            peak_device_bytes=torch.cuda.max_memory_allocated(),
        )
