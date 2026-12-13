import hashlib
import torch
from .fix_train import Stored, replay, advance
from .fixed import compare


def material(bank, i):
    if bank.C > 1:
        values = (bank.G[i], bank.F[i])
    else:
        idx = [bank.lookup[int(t), i] for t in bank.visits[i]]
        values = (bank.A[idx], bank.U[idx], bank.W[idx])
    return b"".join((v.detach().cpu().contiguous().numpy().tobytes() for v in values))


def availability(bank, rows, dead, drop_at, loss):
    catalog = {c: True for c in bank.seen}
    if loss in ("missing_summary", "both_missing"):
        del catalog[drop_at]
    elif loss == "corrupt_record":
        packet = bytearray(material(bank, drop_at))
        expected = hashlib.sha256(packet).digest()
        packet[len(packet) // 2] ^= 1
        catalog[drop_at] = hashlib.sha256(packet).digest() == expected
    required = {c for row in rows for c in row if c not in dead}
    return all((catalog.get(c, False) for c in required))


def inject(exp, chain, j, dead, rows, stored, snapshot, target):
    cfg = exp.ctx.config["fixed"]["secondary"]
    m, b = (exp.model, exp.bank)
    preserved = exp.first[dead[-1]]
    eligible = sorted({i for row in rows[: exp.T] for i in row if i not in dead})
    drop = int(exp.ctx.rng("missing-summary", chain, j).choice(eligible))
    for loss in cfg["fault"]:
        records = list(rows)
        backup = snapshot if loss not in ("missing_checkpoint", "both_missing") else None
        if loss == "lost_schedule":
            records[preserved] = None
        available = all((r is not None for r in records))
        valid = available and availability(b, records, dead, drop, loss)
        calls = 0
        where = None
        released = None
        radius = None
        if valid:
            candidate, path, _ = replay(m, records, dead, bank=b, stored=stored, reset_at=exp.reset)
            radius, ok, _ = exp.prop.evaluate(path)
            if ok and radius is not None and (radius <= exp.scale * 0.001 - 1e-12):
                released = candidate
                where = "direct"
        if not available:
            where = "open"
        elif released is None:
            first = preserved if backup is not None else 0
            released, _, calls = replay(m, records, dead, reset_at=exp.reset, prefix=backup, start=first)
            where = "prefix_recovery" if backup is not None else "full_recovery"
            compare(released, target)
        if loss in ("missing_summary", "corrupt_record"):
            assert not valid and where == "prefix_recovery"
        if loss == "both_missing":
            assert where == "full_recovery"
        if loss == "lost_schedule":
            assert where == "open"
        restored, _, verify_calls = replay(m, rows, dead, reset_at=exp.reset)
        compare(restored, target)
        err = None if released is None else float((released.W - target.W).norm())
        if where == "direct":
            assert err <= radius <= exp.scale * 0.001
        exp.ctx.emit(
            "fault",
            method=loss,
            branch="chain",
            chain=chain,
            step=j,
            client=dead[-1],
            loss_client=drop,
            status=where,
            summary_available=valid,
            checkpoint_available=backup is not None,
            usable_prefix=preserved if backup is not None else 0,
            radius=radius,
            distance=err,
            unresolved=int(where == "open"),
            verify_after_restore=True,
            restore_visits=verify_calls,
            contacts=calls,
            request_bytes=calls * m.frame_bytes,
            blocked_successors=8 - j if where == "open" else 0,
            reference_backup_bytes=snapshot.size(m),
            retired_contacts=0,
        )
        if where == "open":
            for k in range(j + 1, 9):
                exp.ctx.emit(
                    "fault",
                    method=loss,
                    branch="chain",
                    chain=chain,
                    step=k,
                    client=exp.ids[8 * chain + k - 1],
                    status="blocked",
                    root_failure=j,
                    unresolved=1,
                    contacts=0,
                    request_bytes=0,
                    retired_contacts=0,
                )


def boundary(exp):
    m = exp.model
    first = exp.rows[0]
    s = m.zero()
    m.step_once(s, 0, first, m.client(first, s.W))
    w = s.W.clone()
    m.step_once(s, 1, [], m.client([], s.W), reset=True)
    assert torch.equal(w, s.W) and (not s.seen) and (torch.count_nonzero(s.cache) == 0)
    row = first[:1]
    u = m.client(row, s.W)
    expected = w + m.alpha(2) * (m.P @ u[0])
    m.step_once(s, 2, row, u)
    torch.testing.assert_close(s.W, expected, rtol=0, atol=1e-12)
    assert s.seen == set(row)
    empty = set(range(m.N)) - exp.bank.seen
    absent = min(empty) if empty else m.N
    raw, _, _ = replay(m, exp.rows[: exp.T], [absent])
    compare(raw, exp.s0)
    exp.ctx.emit(
        "check",
        method="Boundary",
        status="ok",
        empty_reset=True,
        singleton=True,
        absent_id=absent,
        synthetic_absence=not bool(empty),
    )


def fault(exp):
    if exp.bank is None:
        raise RuntimeError("cannot inject against a missing initial map")
    boundary(exp)
    m = exp.model
    points = exp.ctx.config["fixed"]["secondary"]["fault_after_request_index"]
    for _, chain, drops in exp.branches(single=False):
        stored = Stored("Offset8", exp.bank)
        backup = exp.hist
        reset_hist = None
        for j, c in enumerate(drops, 1):
            dead = drops[:j]
            stop = exp.T + (j - 1) * exp.gap
            rows = exp.rows[:stop]
            raw, trace, _ = replay(m, rows, dead, bank=exp.bank, stored=stored, reset_at=exp.reset)
            radius, ok, _ = exp.prop.evaluate(trace)
            direct = ok and radius is not None and (radius <= exp.scale * 0.001 - 1e-12)
            if direct:
                chosen = raw
                calls = 0
            else:
                chosen, _, calls = replay(m, rows, dead, reset_at=exp.reset)
            ref, h, charged = replay(m, rows, dead, reset_at=exp.reset)
            if direct:
                assert float((chosen.W - ref.W).norm()) <= radius
            else:
                compare(chosen, ref)
            if j in points:
                inject(exp, chain, j, dead, rows, stored, backup, ref)
            if j == 5:
                reset_hist = h.prefix(exp.reset)
            baseline, _, _ = replay(m, rows, dead, reset_at=None)
            controls = {"NoResetReference": baseline, "CompleteHistory": chosen}
            unseen_after_reset = j > 5 and all((c not in r for r in rows[exp.reset :]))
            if j > 5:
                controls["IgnoreLatest"] = backup.restore(m, stop)
                controls["CurrentSegment"], _, _ = replay(
                    m, rows, dead, prefix=reset_hist, start=exp.reset, reset_at=exp.reset
                )
                controls["OmitReset"], _, _ = replay(
                    m, rows, dead, bank=exp.bank, stored=stored, reset_at=exp.reset, omit_reset=True
                )
            for label, s in controls.items():
                score = exp.ctx.score(s.W, ref.W, exp.data, dead, exp.scale)
                exp.ctx.emit(
                    "fault",
                    method=label,
                    branch="chain",
                    chain=chain,
                    step=j,
                    client=c,
                    status="control",
                    post_reset=j > 5,
                    absent_since_reset=unseen_after_reset,
                    miss_at_tolerance=not score["inside"] and label in ("IgnoreLatest", "CurrentSegment"),
                    policy_contacts=calls,
                    backup_contacts=charged,
                    **score,
                )
            backup = h
            if j < 8:
                advance(m, chosen, None, exp.rows, stop, stop + exp.gap, dead, exp.reset, stored)
                visits = advance(m, ref, backup, exp.rows, stop, stop + exp.gap, dead, exp.reset)
                exp.ctx.emit(
                    "cost",
                    method="FaultBackup",
                    chain=chain,
                    step=j,
                    contacts=charged + visits,
                    total_bytes=(charged + visits) * m.frame_bytes,
                    server_bytes=backup.size(m),
                )
