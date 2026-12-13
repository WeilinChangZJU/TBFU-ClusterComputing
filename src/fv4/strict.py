from collections import Counter
import copy
from .codec import ExactBank
from .sparse import SparseBank
from .fix_train import Stored, replay, advance, InvalidRun
from .fixed import state_hash, compare, state_diagnostics
from .latency import Timers, stamp

POLICY = "TBFU-Policy"
CONTROL = "DirectMatched"
OLD = "TBFU-Envelope"


def make(exp, method):
    m = exp.model
    if m.k == 1:
        return SparseBank(m)
    return ExactBank(exp.data, exp.path, exp.u, m.coef, history=method == POLICY)


def prepare(exp):
    m = exp.model
    methods = [POLICY, CONTROL] if m.k > 1 else [POLICY]
    tmp = make(exp, methods[0])
    replay(m, exp.rows[:3], [], exact=tmp)
    del tmp
    for method in methods[:: -1 if exp.ctx.seed % 2 else 1]:
        start = stamp(m)
        b = make(exp, method)
        elapsed = stamp(m) - start
        exp.exact_banks[method] = b
        exp.setup_times[method] = elapsed
        exp.ctx.emit(
            "codec",
            method=method,
            prep_ns=elapsed,
            prep_bytes=b.prep_bytes,
            source="affine" if m.k > 1 else "logistic",
            **b.stats,
        )
    if m.k > 1:
        assert (
            exp.exact_banks[POLICY].stats["compressed_direct64_bytes"] == exp.exact_banks[CONTROL].prep_bytes
        )
    m.indices = exp.initial_indices.copy()


def exact_request(exp, bank, prefix, stop, dead, reset_t, clock, *, force_recovery=False):
    m = exp.model
    begin = clock()
    start = exp.first[dead[-1]]
    gone = set(dead)
    needed = {i for row in exp.rows[start:stop] for i in row if i not in gone}
    ok = not force_recovery and bank is not None and bank.verify(needed)
    checked = clock()
    s, h, n = replay(
        m, exp.rows[:stop], dead, prefix=prefix, start=start, reset_at=reset_t, exact=bank if ok else None
    )
    if ok and m.k > 1:
        contacts = wire = 0
        route = "exact_local"
    elif ok:
        contacts = n
        wire = sum((bank.charge(row) for row, _, _ in h.events[start:]))
        route = "support_replay"
    else:
        contacts = n
        wire = n * m.frame_bytes
        route = "dense_recovery"
    end = clock()
    local = route == "exact_local"
    return (
        s,
        h,
        dict(
            route=route,
            local=local,
            contacts=contacts,
            wire=wire,
            prefix_rounds=start,
            response_evals=n if local else 0,
            integrity=ok,
            total=end - begin,
            guard=checked - begin,
            reconstruct=end - checked if local else 0,
            fallback=0 if local else end - checked,
        ),
    )


class Binary:
    binary = True

    def __init__(self, ctx):
        self.ctx = ctx

    def __getattr__(self, key):
        return getattr(self.ctx, key)

    def emit(self, kind, **fields):
        self.ctx.emit("binary_" + kind, **fields)


def binary_matched(ctx, data):
    from .fixed import Experiment

    _ = data.owner
    x = copy.copy(data)
    x.C = 2
    x.eta = 0.01
    e = Experiment(Binary(ctx), x)
    e.main()
    e.check()


def serve(self, branch, chain, drops, tau):
    m = self.model
    bank = self.bank
    timers = Timers(self, branch, chain)
    costs = {k: Counter() for k in (*timers.arms, "Unchanged")}
    histories = {k: self.hist for k in (*self.exact_banks, "PrefixReplay")}
    cand = Stored("Offset8", bank, retain_bounds=False)
    env = Stored("Offset8", bank)
    old = self.s0.clone()
    for j, c in enumerate(drops, 1):
        stop = self.T + (j - 1) * self.gap
        dead = drops[:j]
        states = {"Unchanged": old}
        records = {}
        trajectory = raw = pre = None
        radius = None
        reason = self.failed_map
        arithmetic = False
        cutoff = self.scale * tau - 1e-12
        for order, name in enumerate(timers.order(j)):
            timers.select(name)
            book = costs[name]
            if name in self.exact_banks:
                b = self.exact_banks[name]
                s, h, info = exact_request(self, b, histories[name], stop, dead, self.reset, timers.read)
                timers.record(
                    name,
                    order,
                    info["total"],
                    reconstruct=info["reconstruct"],
                    guard=info["guard"],
                    fallback=info["fallback"],
                )
                histories[name] = h
                states[name] = s
                records[name] = info
                book["requests"] += info["contacts"]
                book["wire"] += info["wire"]
                book["current_wire"] = info["wire"]
            elif name == "TBFU-Candidate":
                if bank is None:
                    continue
                begin = timers.read()
                raw, ch, nraw = replay(m, self.rows[:stop], dead, bank=bank, stored=cand, reset_at=self.reset)
                elapsed = timers.read() - begin
                timers.record(name, order, elapsed, reconstruct=elapsed)
                del ch
                states[name] = raw
            elif name == OLD:
                begin = timers.read()
                if bank is not None:
                    pre, trajectory, neval = replay(
                        m, self.rows[:stop], dead, bank=bank, stored=env, reset_at=self.reset
                    )
                    built = timers.read()
                    radius, arithmetic, reason = self.prop.evaluate(trajectory, diagnostics=False)
                else:
                    built = begin
                    neval = 0
                direct = arithmetic and radius is not None and (0 < cutoff) and (radius <= cutoff)
                if direct:
                    chosen = pre
                    paid = 0
                    end = checked = timers.read()
                else:
                    checked = timers.read()
                    chosen, hh, paid = replay(m, self.rows[:stop], dead, reset_at=self.reset)
                    end = timers.read()
                    del hh
                states[name] = chosen
                timers.record(
                    name,
                    order,
                    end - begin,
                    reconstruct=built - begin,
                    guard=checked - built,
                    fallback=end - checked,
                )
                book["requests"] += paid
            elif name == "PrefixReplay":
                begin = timers.read()
                start = self.first[c]
                prior, h, npre = replay(
                    m, self.rows[:stop], dead, prefix=histories[name], start=start, reset_at=self.reset
                )
                elapsed = timers.read() - begin
                timers.record(name, order, elapsed)
                states[name] = prior
                histories[name] = h
                book["requests"] += npre
            else:
                assert name == "Replay"
                begin = timers.read()
                ref, hh, nfull = replay(m, self.rows[:stop], dead, reset_at=self.reset)
                elapsed = timers.read() - begin
                timers.record(name, order, elapsed)
                del hh
                states[name] = ref
                book["requests"] += nfull
        hashes = {k: state_hash(v) for k, v in states.items()}

        def decision(name, action, value, verified, why, **kw):
            self.ctx.emit(
                "decision",
                method=name,
                branch=branch,
                chain=chain,
                step=j,
                client=int(c),
                tau=tau,
                action=action,
                radius=value,
                verified=verified,
                reason=why,
                cutoff=cutoff,
                model_sha=hashes[name],
                removed_ids=list(dead),
                **kw,
            )

        for name, info in records.items():
            local = info["local"]
            if local and cutoff <= 0:
                raise InvalidRun("nonpositive cutoff in exact mode")
            decision(
                name,
                "direct" if local else "replay",
                0.0 if local else None,
                local,
                info["route"],
                candidate_sha=hashes[name] if local else None,
                integrity=info["integrity"],
            )
        diag = {}
        if trajectory is not None:
            original = self.prop.cache
            self.prop.cache = original.copy()
            try:
                audited = self.prop.evaluate(trajectory, diagnostics=True)
                diag = dict(self.prop.diagnostics)
            finally:
                self.prop.cache = original
            if audited != (radius, arithmetic, reason):
                raise InvalidRun("guard audit drift")
            del trajectory

        def rec(x):
            return dict(
                raw_offset_bytes=x.offset_bytes,
                broadcast_bytes=x.broadcast_bytes,
                quant_bound_bytes=x.quant_bound_bytes,
                max_quant_bound=x.max_quant_bound,
            )

        decision(
            OLD,
            "direct" if direct else "replay",
            radius,
            arithmetic,
            reason,
            candidate_sha=state_hash(pre) if pre else None,
            **diag,
            **rec(env),
        )
        for name in [*records, "PrefixReplay"]:
            if hashes[name] != hashes["Replay"]:
                raise InvalidRun(f"{name} bit mismatch")
            compare(states[name], ref)
            if name in records and records[name]["prefix_rounds"] != start:
                raise InvalidRun("incompatible prefix")
        if not direct:
            compare(chosen, ref)
        err = None if pre is None else float((pre.W - ref.W).norm())
        if arithmetic and err > radius:
            raise InvalidRun("envelope breach")
        if direct and err > self.scale * tau:
            raise InvalidRun("false release")

        def emit(name, n=0, **kw):
            s = states[name]
            if name != "Unchanged":
                kw.update(state_diagnostics(s, ref))
            self.emit(
                name,
                s,
                ref,
                dead,
                branch,
                chain,
                j,
                tau,
                costs[name],
                n,
                **timers.fields.get(name, {}),
                model_sha=hashes[name],
                reference_sha=hashes["Replay"],
                **kw,
            )

        for name, info in records.items():
            local = info["local"]
            emit(
                name,
                info["contacts"],
                bank=self.exact_banks[name],
                history=histories[name],
                status="direct" if local else "replay",
                reason=info["route"],
                verified=local,
                response_evals=info["response_evals"],
                prefix_rounds=info["prefix_rounds"],
                radius=0.0 if local else None,
                covered=True if local else None,
                integrity=info["integrity"],
                bit_equal=True,
            )
        if raw is not None:
            emit("TBFU-Candidate", bank=bank, stored=cand, response_evals=nraw, **rec(cand))
        emit(
            OLD,
            paid,
            bank=bank,
            stored=env,
            status="direct" if direct else "replay",
            reason=reason,
            verified=arithmetic,
            response_evals=neval,
            radius=radius,
            pre_distance=err,
            pre_inside=err <= self.scale * tau if err is not None else None,
            covered=err <= radius if arithmetic else None,
            **diag,
            **rec(env),
        )
        emit("Replay", nfull, status="replay")
        emit("PrefixReplay", npre, status="replay", history=histories["PrefixReplay"], prefix_rounds=start)
        emit("Unchanged", status="ok")
        if j < len(drops):
            for name in (*timers.order(j), "Unchanged"):
                if name not in states:
                    continue
                timers.select(name)
                store = {"TBFU-Candidate": cand, OLD: env if bank else None}.get(name)
                begin = timers.read()
                visits = advance(
                    m,
                    states[name],
                    histories.get(name),
                    self.rows,
                    stop,
                    stop + self.gap,
                    dead,
                    self.reset,
                    store,
                )
                timers.continuation(name, timers.read() - begin)
                costs[name]["live"] += visits
    m.indices = self.initial_indices.copy()
    for b in [bank, *self.exact_banks.values()]:
        if b is not None:
            b._tensor_keys = {}
