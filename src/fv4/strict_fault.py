import copy
import torch
from .strict import POLICY, make, exact_request
from .fixed import state_hash, compare
from .fix_train import advance, replay
from .latency import stamp


def broken(b, i, case):
    c = copy.copy(b)
    if case in ("missing_summary", "both_missing"):
        c.seen = b.seen - {i}
    if case == "corrupt_record":
        if b.C == 1:
            c._words = b._words.clone()
            c._words[i, 0, 0] ^= 1
        else:
            c.G = b.G.clone()
            c.G.view(torch.int64)[i, 0, 0] ^= 1
    return c


def check_failures(e):
    m, cfg = (e.model, e.ctx.config["fixed"]["secondary"])
    bank = make(e, POLICY)
    clk = lambda: stamp(m)
    for _, chain, drops in e.branches(single=False):
        hist = e.hist
        live = billed = 0
        for j, removed in enumerate(drops, 1):
            stop = e.T + (j - 1) * e.gap
            dead = drops[:j]
            prefix = e.first[removed]
            state, latest, meta = exact_request(e, bank, hist, stop, dead, e.reset, clk)
            assert meta["integrity"]
            ref, _, calls = replay(m, e.rows[:stop], dead, reset_at=e.reset)
            compare(state, ref)
            assert state_hash(state) == state_hash(ref)
            if j in cfg["fault_after_request_index"]:
                candidates = sorted({i for row in e.rows[prefix:stop] for i in row if i not in dead})
                i = int(e.ctx.rng("strict-missing", chain, j).choice(candidates))
                for case in cfg["fault"]:
                    archive = (
                        hist if case not in ("missing_checkpoint", "both_missing", "lost_schedule") else None
                    )
                    start = prefix if archive is not None else 0
                    rows = e.rows[:stop]
                    if case == "lost_schedule":
                        rows[prefix] = None
                    begin = clk()
                    if any((r is None for r in rows)):
                        elapsed = clk() - begin
                        rows[prefix] = e.rows[prefix]
                        restored, _, restored_calls = replay(m, rows, dead, reset_at=e.reset)
                        assert restored_calls == calls and state_hash(restored) == state_hash(ref)
                        for step in range(j, 9):
                            e.ctx.emit(
                                "strict_fault",
                                method=case,
                                branch="chain",
                                chain=chain,
                                step=step,
                                root_failure=j,
                                client=drops[step - 1],
                                loss_client=i,
                                status="open" if step == j else "blocked",
                                unresolved=1,
                                contacts=0,
                                request_bytes=0,
                                retired_contacts=0,
                                bit_equal=None,
                                initial_bytes=m.base_cost,
                                request_latency_ns=elapsed if step == j else 0,
                                total_bytes=m.base_cost + bank.prep_bytes + live + billed,
                                verify_after_restore=True,
                                restore_visits=calls,
                            )
                        continue
                    corrupt = broken(bank, i, case)
                    required = {a for row in rows[start:] for a in row if a not in dead}
                    assert i in required
                    intact = corrupt.verify(required)
                    assert intact == (case == "missing_checkpoint")
                    result, h, n = replay(
                        m,
                        rows,
                        dead,
                        reset_at=e.reset,
                        prefix=archive,
                        start=start,
                        exact=corrupt if intact else None,
                    )
                    no_contact = intact and m.k > 1
                    contacts = 0 if no_contact else n
                    wire = (
                        0
                        if no_contact
                        else sum((corrupt.charge(r) for r, _, _ in h.events[start:]))
                        if intact
                        else contacts * m.frame_bytes
                    )
                    elapsed = clk() - begin
                    status = (
                        "direct"
                        if no_contact
                        else "support_replay"
                        if intact
                        else "prefix_recovery"
                        if archive is not None
                        else "full_recovery"
                    )
                    assert state_hash(result) == state_hash(ref)
                    restored, _, restored_calls = replay(m, e.rows[:stop], dead, reset_at=e.reset)
                    assert restored_calls == calls and state_hash(restored) == state_hash(result)
                    e.ctx.emit(
                        "strict_fault",
                        method=case,
                        branch="chain",
                        chain=chain,
                        step=j,
                        root_failure=j,
                        client=removed,
                        loss_client=i,
                        status=status,
                        unresolved=0,
                        bit_equal=True,
                        summary_available=intact,
                        checkpoint_available=archive is not None,
                        usable_prefix=start,
                        request_bytes=wire,
                        contacts=contacts,
                        retired_contacts=0,
                        verify_after_restore=True,
                        total_bytes=m.base_cost + bank.prep_bytes + live + billed + wire,
                        restore_visits=calls,
                        initial_bytes=m.base_cost,
                        request_latency_ns=elapsed,
                        distance=0.0,
                        prep_bytes=bank.prep_bytes,
                        live_bytes=live,
                        prior_request_bytes=billed,
                        backup_bytes=0 if archive is None else hist.size(m),
                    )
                assert bank.verify(candidates)
            billed += meta["wire"]
            if j < len(drops):
                live += m.frame_bytes * advance(m, state, latest, e.rows, stop, stop + e.gap, dead, e.reset)
                hist = latest
