from __future__ import annotations
import struct
import numpy as np
import torch
from .core import Maps, RecoveryRequired, _wire
from .fix_train import InvalidRun, Stored, advance, replay
from .latency import stamp as _stamp

METHODS = (
    ("Direct64", 64, "Frozen"),
    ("Schur64", 64, "Frozen"),
    ("Direct8", 8, "Offset8"),
    ("Schur8", 8, "Offset8"),
)


def _encode(a, bits):
    if bits == 64:
        return a.astype("<f8", copy=False).tobytes()
    assert bits == 8
    peak = np.abs(a).max()
    scale = np.float32(peak / 127) if peak else np.float32(1.0)
    if not (np.isfinite(scale) and scale > 0):
        raise RecoveryRequired("invalid direct coefficient scale")
    codes = np.clip(np.rint(a / float(scale)), -127, 127).astype("i1")
    return struct.pack("<f", scale) + codes.tobytes()


def _decode(packet, pos, count, bits):
    if bits == 64:
        return (np.frombuffer(packet, "<f8", count, pos), pos + 8 * count)
    (scale,) = struct.unpack_from("<f", packet, pos)
    words = np.frombuffer(packet, "i1", count, pos + 4)
    assert (words != -128).all() and np.isfinite(scale) and (scale > 0)
    return (words.astype(np.float64) * scale, pos + 4 + count)


class Direct:
    response = Maps.response
    guard = False

    def __init__(self, m, bits):
        self.bits, self.C = (bits, m.k)
        self._tensor_keys = {}
        self.upload_bytes = self.download_bytes = self.client_bytes = 0
        self.client_peak = self.basis_messages = 0
        self.seen = set(map(int, np.unique(m.data.rows)))
        assert m.k > 1 and m.x.dtype == torch.float64
        d, c = (m.d, m.k)
        t = np.triu_indices(d)
        h = len(t[0])
        self.server_bytes = 0
        G = np.zeros((m.N, d, d), dtype=np.float64)
        F = np.zeros((m.N, d, c), dtype=np.float64)
        for i in sorted(self.seen):
            _, price = _wire(b"", i, bits)
            self.download_bytes += price
            a, b = (x[i].detach().cpu().numpy() for x in m.coef)
            payload = _encode(a[t], bits) + _encode(b.ravel(), bits)
            packet, price = _wire(payload, i, bits)
            self.upload_bytes += price
            vals, p = _decode(packet, 0, h, bits)
            right, p = _decode(packet, p, d * c, bits)
            assert p == len(packet) and np.isfinite(vals).all() and np.isfinite(right).all()
            G[i][t] = vals
            G[i][t[1], t[0]] = vals
            F[i] = right.reshape(d, c)
            self.server_bytes += 8 * (h + d * c)
        self.G, self.F = (torch.as_tensor(x, device=m.device) for x in (G, F))
        self.prep_bytes = self.upload_bytes + self.download_bytes
        assert self.prep_bytes == len(self.seen) * (40 + (8 if bits == 8 else 0) + bits // 8 * (h + d * c))


def _coefficient_errors(m, bank):
    idx = m.idx(sorted(bank.seen))
    result = []
    for orig, decoded in zip(m.coef, (bank.G, bank.F), strict=True):
        a, b = (x.index_select(0, idx) for x in (orig, decoded))
        diff = (b - a).norm()
        denom = a.norm()
        result.append(float(diff / denom) if float(denom) else None)
    return result


def _prepare(exp, method, bits):
    m = exp.model
    direct = method.startswith("Direct")
    typ = Direct if direct else Maps
    bank = typ.__new__(typ)
    failure = None
    start = _stamp(m)
    try:
        if direct:
            typ.__init__(bank, m, bits)
        else:
            typ.__init__(bank, exp.data, exp.path, exp.u, bits=bits, guard=False, coefficients=m.coef)
    except RecoveryRequired as exc:
        failure = str(exc)
    elapsed = _stamp(m) - start
    staged = 0 if direct else (exp.T + exp.T * exp.ctx.K) * m.tensor_bytes
    base = m.public_storage + m.roster_size + (1 + len(exp.s0.seen)) * m.tensor_bytes
    assert bank.seen == exp.s0.seen
    n = len(bank.seen)
    visits = np.bincount(np.asarray(m.data.rows).ravel(), minlength=m.N)
    single_peak = 0 if direct else int(visits.max()) * m.tensor_bytes
    assert bank.client_peak == (0 if direct else int(visits.sum()) * m.tensor_bytes)
    g = b = server_peak = decoded_size = None
    if not failure:
        assert bank.prep_bytes == bank.upload_bytes + bank.download_bytes
        if not direct:
            positive = [q for q in bank.missing if q]
            assert len(positive) == bank.basis_messages
            assert bank.download_bytes == 54 * len(positive)
            assert bank.upload_bytes == sum(
                (20 + 4 * (bits == 8) + bits // 8 * (q * (q + 1) // 2) for q in positive)
            )
        g, b = _coefficient_errors(m, bank)
        server_peak = base + staged + bank.server_bytes
        decoded_size = (bank.G.numel() + bank.F.numel()) * 8
    meta = dict(
        method=method,
        bits=bits,
        contributors=n,
        coef_g_rel=g,
        coef_b_rel=b,
        prep_bytes=bank.upload_bytes + bank.download_bytes,
        upload_bytes=bank.upload_bytes,
        download_bytes=bank.download_bytes,
        initial_bytes=m.base_cost,
        client_bytes=bank.client_bytes,
        client_preparation_peak=bank.client_peak,
        server_preparation_peak=server_peak,
        client_history_max_bytes=single_peak,
        training_map_cache_bytes=n * 8 * (m.d * m.d + m.d * m.k),
        simulated_training_map_bytes=m.N * 8 * (m.d * m.d + m.d * m.k),
        expanded_map_bytes=decoded_size,
        history_preparation_bytes=staged,
        packed_map_bytes=bank.server_bytes if not failure else None,
        basis_messages=bank.basis_messages,
        prep_seconds=elapsed * 1e-09,
        initial_seconds=exp.initial_ns * 1e-09,
        initial_ns=exp.initial_ns,
        prep_ns=elapsed,
    )
    return (None if failure else bank, meta, failure)


def _state_equal(a, b):
    return a.seen == b.seen and torch.equal(a.W, b.W) and torch.equal(a.cache, b.cache)


@torch.no_grad()
def benchmark(exp):
    from .fixed import state_hash, state_diagnostics

    ctx, m = (exp.ctx, exp.model)
    assert ctx.stage == "fixed" and exp.data.C > 1
    assert ctx.smoke or ctx.seed in ctx.config["seeds"]["secondary"]
    ctx.tick("paired sufficient statistics and Schur reconstructions")
    start_at = ctx.seed % len(METHODS)
    prepared = {
        name: _prepare(exp, name, bits) for name, bits, mode in METHODS[start_at:] + METHODS[:start_at]
    }
    emitted = 0
    failures = 0
    old_indices = m.indices
    for branch, chain, drops in exp.branches():
        indices = {name: exp.initial_indices.copy() for name in prepared}
        for bank, _, _ in prepared.values():
            if bank is not None:
                bank._tensor_keys.clear()
        stored = {name: Stored(mode, prepared[name][0], retain_bounds=False) for name, bits, mode in METHODS}
        failed = {name: error for name, (_, _, error) in prepared.items()}
        live_ns = dict.fromkeys(prepared, 0)
        prior_ns = dict.fromkeys(prepared, 0)
        replay_ns = dict.fromkeys(prepared, 0)
        for j, client in enumerate(drops, 1):
            stop = exp.T + (j - 1) * exp.gap
            dead = drops[:j]
            states, visits, times = ({}, {}, {})
            offset = (ctx.seed + chain + j - 1) % len(METHODS)
            order = [row[0] for row in METHODS[offset:] + METHODS[:offset]]
            for name in order:
                bank = prepared[name][0]
                if failed[name] is not None:
                    continue
                m.indices = indices[name]
                start = _stamp(m)
                try:
                    state, history, count = replay(
                        m, exp.rows[:stop], dead, bank=bank, stored=stored[name], reset_at=exp.reset
                    )
                except InvalidRun as exc:
                    if str(exc) != "nonfinite replay":
                        raise
                    failed[name] = str(exc)
                times[name] = _stamp(m) - start
                replay_ns[name] += times[name]
                if failed[name] is None:
                    states[name], visits[name] = (state, count)
                    del history
            hashes = {k: state_hash(s) for k, s in states.items()}
            m.indices = old_indices
            ref, hist, nref = replay(m, exp.rows[:stop], dead, reset_at=exp.reset)
            del hist
            for name, (bank, meta, _) in prepared.items():
                rec, state = (stored[name], states.get(name))
                score, equal, server = ({}, None, None)
                if state is not None:
                    assert visits[name] == nref and (not state.seen.intersection(dead))
                    equal = _state_equal(state, ref)
                    score = ctx.score(
                        state.W, ref.W, exp.data, dead, exp.scale, members=branch == "single", tau=0.001
                    )
                    score.update(state_diagnostics(state, ref))
                    server = (
                        m.public_storage
                        + m.roster_size
                        + (1 + len(state.seen)) * m.tensor_bytes
                        + bank.server_bytes
                        + rec.bytes
                        + (stop - exp.T) * (4 * ctx.K + 5)
                        + len(dead) * 4
                    )
                else:
                    failures += 1
                live = rec.contacts * m.frame_bytes
                ctx.emit(
                    "direct",
                    **meta,
                    branch=branch,
                    chain=chain,
                    step=j,
                    removed_ids=dead,
                    client=int(client),
                    status="candidate" if state is not None else "failed",
                    reason=failed[name],
                    offset_mode=rec.mode,
                    tau=0.001,
                    model_sha=hashes.get(name),
                    equal_replay=equal,
                    post_reset=stop > exp.reset,
                    contacts=0,
                    retired_contacts=0,
                    request_bytes=0,
                    request_cumulative_bytes=0,
                    live_bytes=live,
                    total_bytes=m.base_cost + meta["prep_bytes"] + live,
                    server_bytes=server,
                    offset_bytes=rec.bytes,
                    offset_max_error=rec.quantization,
                    live_contacts=rec.contacts,
                    response_evals=visits.get(name),
                    request_seconds=times[name] * 1e-09 if name in times else None,
                    live_seconds=live_ns[name] * 1e-09,
                    cumulative_seconds=meta["prep_seconds"] + (live_ns[name] + replay_ns[name]) * 1e-09,
                    latency_ns=times.get(name),
                    timing_order=order.index(name),
                    reconstruct_ns=times.get(name),
                    guard_ns=0,
                    fallback_ns=0,
                    live_ns=prior_ns[name],
                    live_cumulative_ns=live_ns[name],
                    request_cumulative_ns=replay_ns[name],
                    lifecycle_ns=exp.initial_ns + meta["prep_ns"] + live_ns[name] + replay_ns[name],
                    **score,
                )
                emitted += 1
            if j < len(drops):
                for name, s in states.items():
                    rec = stored[name]
                    m.indices = indices[name]
                    before = rec.contacts
                    start = _stamp(m)
                    nlive = advance(m, s, None, exp.rows, stop, stop + exp.gap, dead, exp.reset, rec)
                    prior_ns[name] = _stamp(m) - start
                    live_ns[name] += prior_ns[name]
                    assert nlive == rec.contacts - before
                    if not torch.isfinite(s.W).all():
                        failed[name] = "nonfinite continuation"
    assert emitted == len(METHODS) * (exp.nsingle + 8 * exp.nchains)
    m.indices = old_indices
    if ctx.smoke and failures:
        raise InvalidRun("sufficient-statistic control failed during smoke")
