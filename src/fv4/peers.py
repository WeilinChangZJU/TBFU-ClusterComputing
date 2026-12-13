from __future__ import annotations
import hashlib
import math
from collections import Counter
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F


def digest(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def require(cond, msg):
    if not cond:
        raise RuntimeError("TBFU peers: " + msg)


from .timer import stamp, measured, arm as timed_arm


class Peer:
    def __init__(self, ctx, data):
        self.ctx, self.data = (ctx, data)
        self.n, self.k, self.r = (ctx.N, ctx.K, ctx.rounds)
        self.rows, self.ids = (np.asarray(data.rows), np.asarray(data.ids))
        self.x, self.eta = (data.X, data.eta)
        self.device = self.x.device
        self.p = self.x.shape[-1] * data.C
        self.model = self.p * 8
        self.cfg = ctx.config["fixed"]
        self.header = self.cfg["frame_header_bytes"]
        self.frame = self.model + self.header
        self.wire = 2 * self.frame
        self.schedule = self.rows.size * 4 + self.r * 5
        self.initial = self.r * self.k * self.wire
        self.y = (data.y[..., None] if data.C == 1 else F.one_hot(data.y, data.C)).to(self.x)
        require(self.x.dtype == torch.float64 and self.rows.shape == (self.r, self.k), "head or roster")
        require(len(self.ids) == len(set(self.ids)) == 16, "withdrawal identities")
        require(all((len(set(r)) == self.k for r in self.rows)), "duplicate client")
        require(self.k == (1 if ctx.stage == "fats" else 5), "unsupported sampling")
        if ctx.stage != "fats":
            require(np.isin(self.ids, self.rows).all(), "non-contributor selected")
        self.base = self.x.new_zeros(self.x.shape[-1], data.C)
        self.client_cache = 0
        if data.C > 1:
            from .core import affine

            self.g, self.f = affine(data)
            self.client_cache = (self.g.numel() + self.f.numel()) * 8
        self.stamps = Counter()
        self.pairs = set()
        path = [self.base]
        u = []
        for row in self.index(self.rows).unbind(0):
            u.append(self.delta(row, path[-1]))
            path.append(path[-1] + u[-1].mean(0))
        self.path = torch.stack(path)
        self.u = torch.stack(u)
        self.scale = float(self.path[-1].norm())
        require(math.isfinite(self.scale) and self.scale > 0, "initial model scale")
        require(
            torch.allclose(self.path.diff(dim=0), self.u.mean(1), atol=2e-13, rtol=1e-12),
            "mean training path",
        )
        if data.C == 1:
            from .sparse import SparseBank

            self.logistic = SimpleNamespace(
                data=data,
                N=self.n,
                x=self.x,
                eta=self.eta,
                y=self.y,
                idx=self.index,
                n=self.x.size(1),
                d=self.x.size(-1),
                frame_bytes=self.wire,
            )
            self.maps, self.prep_ns = measured(SparseBank, self.logistic)
        else:
            from .codec import ExactBank

            self.maps, self.prep_ns = measured(
                ExactBank, data, self.path, self.u, coefficients=(self.g, self.f)
            )
        self.prep_contacts = len(self.maps.seen)
        self.public_storage = 0
        self.training_hash = digest(self.path)
        self.live = set(map(int, np.unique(self.rows)))
        require(self.maps.seen == self.live, "preparation roster differs from contributors")
        require(
            self.maps.prep_bytes == self.maps.download_bytes + self.maps.upload_bytes,
            "preparation accounting",
        )
        self.ctx.emit(
            "training",
            method="FedAvg",
            path_hash=self.training_hash,
            schedule_hash=digest(self.rows),
            request_plan_hash=digest(self.ids),
            updates_hash=digest(self.u),
            contributors=len(self.live),
            initial_bytes=self.initial,
            scale=self.scale,
            map_count=len(self.maps.seen),
            map_prep_bytes=self.maps.prep_bytes,
            map_prep_ns=self.prep_ns,
            map_stats=self.maps.stats,
            map_server_bytes=self.maps.server_bytes,
            map_client_bytes=self.maps.client_bytes,
            gauge="own_filtered_avg" if ctx.stage != "fats" else "redrawn_suffix",
        )

    def index(self, v):
        return torch.as_tensor(v, dtype=torch.long, device=self.device)

    def delta(self, idx, w):
        if self.data.C > 1:
            return self.g.index_select(0, idx) @ w + self.f.index_select(0, idx)
        x = self.x.index_select(0, idx)
        wb = w.unsqueeze(0).expand(len(idx), -1, -1).contiguous()
        return self.eta / x.shape[1] * (x.mT @ (self.y.index_select(0, idx) - (x @ wb).sigmoid()))

    def sample(self, removed, count, family, k=None):
        rng = self.ctx.rng("peers", family, int(removed[-1]))
        pool = np.asarray([i for i in range(self.n) if i not in removed])
        width = self.k if k is None else k
        plan = np.asarray(
            [rng.choice(pool, width, replace=False) for _ in range(count)], dtype=np.int64
        ).reshape(count, width)
        require(not np.isin(plan, removed).any(), "retired client contacted in recovery")
        return plan

    def filtered(self, removed):
        return [r[keep] for r, keep in zip(self.rows, ~np.isin(self.rows, removed), strict=True)]

    def prefix(self, who):
        hits = np.flatnonzero(np.any(self.rows == who, axis=1))
        return int(hits[0]) if len(hits) else self.r

    def replay(self, rows, start=0, prior=None):
        states = [self.base] if prior is None else list(prior[: start + 1])
        require(len(states) == start + 1, "missing prefix")
        contacts = 0
        for row in rows[start:]:
            v = states[-1]
            if len(row):
                v = v + self.delta(self.index(row), v).mean(0)
                contacts += len(row)
            states.append(v)
        return (states, contacts)

    def propose(self, rows, removed, *, prior=None, redraw=False):
        require(len(rows) == self.r and len(removed) > 0, "missing request or schedule")
        require(
            not set(map(int, removed)) & {int(i) for r in rows for i in r},
            "retired participant in TBFU schedule",
        )
        start = self.prefix(removed[-1])
        require(prior is not None or len(removed) == 1, "missing own cumulative prefix")
        previous = self.path if prior is None else prior
        require(len(previous) == self.r + 1, "incomplete own cumulative prefix")
        states = list(previous[: start + 1])
        active = {int(i) for row in rows[start:] for i in row}
        known = sorted(active.intersection(self.maps.seen))
        self.maps._tensor_keys.clear()
        require(redraw or active.issubset(self.maps.seen), "unprepared original contributor")
        verified = not known or bool(self.maps.verify(known))
        request = contacts = hits = missing = 0
        for t in range(start, self.r):
            row = rows[t]
            v = states[-1]
            if not len(row):
                states.append(v)
                continue
            have = verified and all((int(i) in self.maps.seen for i in row))
            if not have:
                values = self.delta(self.index(row), v)
                request += len(row) * self.wire
                contacts += len(row)
                missing += len(row)
            elif self.data.C == 1:
                values = self.maps.client(self.logistic, row, v)
                request += int(self.maps.charge(row))
                contacts += len(row)
                hits += len(row)
            else:
                values = self.maps.response(None if redraw else t, list(map(int, row)), v)
                hits += len(row)
            states.append(v + values.mean(0))
        require(
            hits + missing == sum(map(len, rows[start:])) and len(states) == self.r + 1,
            "incomplete exact suffix",
        )
        require(contacts == missing + (hits if self.data.C == 1 else 0), "unbilled client contact")
        release = (
            "unchanged_prefix"
            if start == self.r
            else "charged_replay"
            if not verified
            else "unprepared_suffix"
            if missing and (not hits)
            else "sparse_logistic"
            if self.data.C == 1
            else "exact_affine"
        )
        checkpoints = self.r * self.model
        obj = self.item(
            "TBFU",
            states[-1],
            contacts,
            prep=self.maps.prep_bytes,
            status="replay" if release in ("charged_replay", "unprepared_suffix") else "candidate",
            wire_bytes=request,
            dense_suffix_bytes=(hits + missing) * self.wire,
            release_path=release,
            verification_failed=not verified,
            own_prefix_length=start,
            own_checkpoint_bytes=checkpoints,
            prep_contacts=self.prep_contacts,
            store=self.maps.server_bytes + checkpoints + self.public_storage,
            prep_upload_bytes=self.maps.upload_bytes,
            prep_download_bytes=self.maps.download_bytes,
            client_history_peak=self.maps.client_peak,
            public_storage=self.public_storage,
            preparation_failed=False,
            fallback_reason=None if verified else "record verification",
            cache=self.maps.client_bytes,
            map_visits=hits,
            missing_map_visits=missing,
            redrawn=redraw,
        )
        obj.history = states
        return obj

    def item(
        self,
        method,
        w,
        contacts=0,
        *,
        prep=0,
        prep_contacts=0,
        store=0,
        cache=0,
        status="ok",
        overhead=0,
        wire_bytes=None,
        **meta,
    ):
        bill = self.wire * contacts if wire_bytes is None else wire_bytes
        return SimpleNamespace(
            method=method,
            w=w,
            contacts=contacts,
            status=status,
            prep=prep,
            prep_contacts=prep_contacts,
            store=store,
            cache=cache,
            request_bytes=bill + overhead,
            meta=meta,
        )

    def record(self, endpoint, ref, removed, branch, chain, step, ledger, **details):
        who = int(removed[-1])
        arm = endpoint.method
        depth = endpoint.meta.get("recovery")
        key = (branch, chain, step, who, arm, depth)
        require(key not in self.pairs, "duplicate method request")
        self.pairs.add(key)
        self.stamps[branch, arm, depth] += 1
        acc = ledger.setdefault((arm, depth), [0, 0])
        acc[0] += endpoint.request_bytes
        acc[1] += endpoint.contacts
        total = self.initial + endpoint.prep + acc[0]
        require(endpoint.w.shape == ref.shape and torch.isfinite(endpoint.w).all(), "invalid endpoint")
        require(total >= self.initial and endpoint.request_bytes >= 0, "negative traffic")
        w_hash = digest(endpoint.w)
        reference_hash = digest(ref)
        if arm == "TBFU":
            require(
                w_hash == reference_hash and torch.equal(endpoint.w, ref),
                "TBFU endpoint differs bitwise from independent replay",
            )
        metrics = self.ctx.score(endpoint.w, ref, self.data, removed, self.scale, members=branch == "single")
        self.ctx.emit(
            "request",
            method=arm,
            branch=branch,
            chain=chain,
            step=step,
            client=who,
            removed=",".join(map(str, removed)),
            status=endpoint.status,
            model_hash=w_hash,
            reference_hash=reference_hash,
            path_hash=self.training_hash,
            initial_bytes=self.initial,
            prep_bytes=endpoint.prep,
            prep_contacts=endpoint.prep_contacts,
            request_bytes=endpoint.request_bytes,
            total_bytes=total,
            cumulative_request_bytes=acc[0],
            contacts=endpoint.contacts,
            cumulative_contacts=acc[1],
            total_contacts=self.r * self.k + endpoint.prep_contacts + acc[1],
            server_bytes=self.model + self.schedule + endpoint.store,
            client_bytes=self.client_cache + endpoint.cache,
            retired_contacts=0,
            cooperative_contacts=endpoint.meta.get("requester_contacts", 0),
            **details,
            **endpoint.meta,
            **metrics,
        )

    def eraser(self, rows):
        w = self.base
        lengths = self.u.flatten(2).norm(dim=2)
        failures = []
        for t, row in enumerate(rows):
            if not len(row):
                continue
            slots = self.index(np.flatnonzero(np.isin(self.rows[t], row)))
            update = self.delta(self.index(row), w)
            current = update.flatten(1).norm(dim=1)
            old = lengths[t].index_select(0, slots)
            failures.append(((current == 0) & (old > 0)).any())
            factor = old / current.masked_fill(current == 0, 1.0)
            w = w + (update * factor[:, None, None]).mean(0)
        require(not torch.stack(failures).any(), "undefined FedEraser direction")
        return self.item(
            "FedEraser", w, sum(map(len, rows)), store=lengths.numel() * 8, calibration_interval=1
        )

    def static(self):
        cfg = self.cfg["baselines"]["SIFU"]
        depths = cfg["recovery_sweep"]
        require(depths == [0, 5, 25, 50, 100], "recovery grid")
        self.check_nonexpansive()
        psi = np.zeros((self.r + 1, self.n))
        increments = (self.u - self.u.mean(1, keepdim=True)).flatten(2).norm(dim=2) / (self.k - 1)
        psi[np.arange(1, self.r + 1)[:, None], self.rows] = increments.cpu().numpy()
        psi = psi.cumsum(0)
        count = 1 if self.ctx.smoke else 16
        chains = 1 if self.ctx.smoke else 2
        groups = [("single", j, [int(i)]) for j, i in enumerate(self.ids[:count])]
        groups.extend((("chain", j, list(map(int, self.ids[8 * j : 8 * j + 8]))) for j in range(chains)))
        first = {}
        for branch, idx, sequence in groups:
            self.ctx.tick(f"averaging controls {branch} {idx + 1}")
            book = {}
            live = {int(depth): (self.path, psi) for depth in depths}
            previous = self.path
            own_history = None
            for j, c in enumerate(sequence, 1):
                removed = sequence[:j]
                rows = self.filtered(removed)
                own = timed_arm(self.propose, rows, removed, prior=own_history)
                own_history = own.history
                result = [own, timed_arm(self.item, "unchanged", self.path[-1])]
                if branch == "single":
                    result.append(timed_arm(self.eraser, rows))
                for depth in depths:
                    (obj, live[depth]), duration = measured(self.sifu, live[depth], removed, depth)
                    obj.meta["latency_ns"] = duration
                    result.append(obj)
                clock = stamp()
                start = self.prefix(c)
                replay, cost = self.replay(rows, start, previous)
                result.append(
                    self.item(
                        "compatible_prefix_replay",
                        replay[-1],
                        cost,
                        status="replay",
                        latency_ns=stamp() - clock,
                        store=self.r * self.model,
                        prefix_length=start,
                    )
                )
                previous = replay
                truth, exact_cost = self.replay(rows)
                require(torch.equal(truth[-1], replay[-1]), "wrong cumulative prefix")
                for obj in result:
                    if branch == "single":
                        first[c, obj.method, obj.meta.get("recovery")] = digest(obj.w)
                    elif j == 1:
                        require(
                            first[c, obj.method, obj.meta.get("recovery")] == digest(obj.w),
                            "single and chain start disagree",
                        )
                    self.record(obj, truth[-1], removed, branch, idx, j, book, reference_contacts=exact_cost)
        for branch, n in (("single", count), ("chain", chains * 8)):
            for depth in depths:
                require(self.stamps[branch, "SIFU", depth] == n, "SIFU grid gap")
            for arm in ("TBFU", "unchanged", "compatible_prefix_replay"):
                require(self.stamps[branch, arm, None] == n, "missing averaging control")
        require(self.stamps["single", "FedEraser", None] == count, "missing FedEraser")

    def check_nonexpansive(self):
        h = -self.g if self.data.C > 1 else self.x.mT @ self.x * (self.eta / (4 * self.x.size(1)))
        eig = np.linalg.eigvalsh(h.cpu().numpy())
        maximum = float(eig[:, -1].max())
        require(eig.min() >= -1e-10 and maximum <= 2.0, "SIFU nonexpansive condition violated")
        self.ctx.emit("check", method="SIFU", eta_lipschitz_max=maximum, propagation_factor=1.0)

    def sifu(self, history, removed, depth):
        path, psi = history
        cfg = self.cfg["baselines"]["SIFU"]
        key = "Adult" if self.data.C == 1 else "image"
        sigma = cfg["sigma"][key]
        bound = sigma * cfg["eps"] / math.sqrt(2 * math.log(1.25 / cfg["zeta"]))
        c = removed[-1]
        eligible = psi[:, c] <= bound
        parent = int(np.flatnonzero(eligible)[-1])
        require(eligible[: parent + 1].all(), "non-monotone sensitivity")
        random_seed = self.ctx.key("SIFU", "noise", int(c))
        noise = torch.randn(
            self.base.shape,
            dtype=self.base.dtype,
            device=self.device,
            generator=torch.Generator(device=self.device).manual_seed(random_seed),
        )
        w = path[parent] + sigma * noise
        plan = self.sample(removed, depth, "SIFU")
        states = [w]
        adds = []
        for row in self.index(plan).unbind(0):
            u = self.delta(row, w)
            move = u.mean(0)
            adds.append((u - move).flatten(1).norm(dim=1) / (self.k - 1))
            w = w + move
            states.append(w)
        extra = np.zeros((depth + 1, self.n))
        extra[0] = psi[parent]
        if depth:
            extra[np.arange(1, depth + 1)[:, None], plan] = torch.stack(adds).cpu().numpy()
        extra = extra.cumsum(0)
        require((extra[:, removed] == extra[0, removed][None]).all(), "recontact during repair")
        new_psi = np.concatenate((psi[: parent + 1], extra))
        new_path = torch.cat((path[: parent + 1], torch.stack(states)))
        require(len(new_path) == len(new_psi) == parent + depth + 2, "SIFU ancestry length")
        storage = (len(new_path) - 1) * self.model + new_psi.nbytes + 16 * len(new_path) + 8 * len(removed)
        endpoint = self.item(
            "SIFU",
            w,
            depth * self.k,
            store=storage,
            recovery=depth,
            primary=depth == cfg["recovery_default"][key],
            sigma=sigma,
            noise_seed=random_seed,
            plan_hash=digest(plan),
            noise_hash=digest(noise),
            ancestor=parent,
            live_before=len(psi),
            live_after=len(new_path),
            sensitivity=float(psi[parent, c]),
            sensitivity_limit=bound,
            next_sensitivity=float(psi[parent + 1, c]) if parent + 1 < len(psi) else None,
        )
        return (endpoint, (new_path, new_psi))

    def fats(self):
        require(self.k == 1 and self.n == 250, "FATS-CU sampling design")
        if self.ctx.smoke:
            ids = [int(self.rows[0, 0]), next((i for i in range(self.n) if i not in self.live))]
        else:
            ids = self.ids.tolist()
        for j, c in enumerate(ids):
            self.ctx.tick(f"uniform sampling {j + 1}/{len(ids)}")
            start = self.prefix(c)
            tail = self.sample([c], self.r - start, "coupled_suffix")
            retained = np.concatenate((self.rows[:start], tail), axis=0)
            independent = self.sample([c], self.r, "fresh")
            require(retained.shape == self.rows.shape and (not (retained == c).any()), "bad FATS suffix")
            require(np.array_equal(retained[:start], self.rows[:start]), "prefix changed")
            sampled = timed_arm(self.propose, retained, [c], redraw=True)
            clock = stamp()
            native, cost = self.replay(retained, self.prefix(c), self.path)
            nt = stamp() - clock
            (fresh, fresh_cost), ft = measured(self.replay, independent)
            (reference, exact_cost), rt = measured(self.replay, retained)
            require(torch.equal(native[-1], reference[-1]), "FATS coupling mismatch")
            require(cost == self.r - start and exact_cost == fresh_cost == self.r, "FATS contacts")
            if start == self.r:
                require(
                    torch.equal(native[-1], self.path[-1]) and sampled.contacts == 0,
                    "FATS nonparticipant branch",
                )
            answers = [
                self.item(
                    "FATS-CU", native[-1], cost, latency_ns=nt, store=self.r * self.model, status="replay"
                ),
                sampled,
                self.item("Fresh", fresh[-1], fresh_cost, latency_ns=ft),
                self.item("CoupledReplay", reference[-1], exact_cost, latency_ns=rt, status="replay"),
            ]
            for obj in answers:
                self.record(
                    obj,
                    reference[-1],
                    [c],
                    "single",
                    j,
                    1,
                    {},
                    hit=start < self.r,
                    prefix_length=start,
                    suffix_length=self.r - start,
                    coupled_hash=digest(retained),
                    fresh_hash=digest(independent),
                    smoke_forced=bool(self.ctx.smoke),
                    reference_contacts=exact_cost,
                )
        require(len(self.pairs) == len(ids) * 4, "FATS-CU missing arm")

    def prepare_aux(self):
        from tbfu.baselines import fedau, ssd

        settings = self.cfg["baselines"]["FedAU"]
        require(fedau.P["arms"]["FedAU"] == settings["main_weight"], "FedAU mix")
        ranks = fedau.ranks(self.ctx.task, self.ctx.seed, self.rows, self.x.shape[1], self.data.C)
        ranks = self.index(ranks.astype(np.int64))
        self.aux = self.base.new_zeros(self.n, *self.base.shape)
        for t, row in enumerate(self.index(self.rows).unbind(0)):
            x = self.x.index_select(0, row)
            y = self.y.index_select(0, row)
            old = self.aux.index_select(0, row)
            new = fedau.update_aux(self.path[t], old, x, y, ranks[t], self.eta)
            self.aux.index_copy_(0, row, new)
        require(torch.isfinite(self.aux).all(), "FedAU auxiliary heads")
        self.info = ssd.importance(self.x, self.y, self.path[-1])
        self.fisher = ssd.global_mean(self.info, [self.x.size(1)] * self.n)
        self.ctx.emit(
            "check",
            method="FedAU",
            aux_hash=digest(self.aux),
            aux_steps=self.rows.size,
            min_client_visits=int(np.bincount(self.rows.ravel(), minlength=self.n).min()),
            fisher_hash=digest(self.info),
            global_fisher_hash=digest(self.fisher),
            fisher_population="all_registered",
        )

    def auxiliary(self, c):
        from tbfu.baselines import fedau, ssd

        w = self.path[-1]
        mixed, fd = measured(fedau.mix, w, self.aux[c])
        fed = mixed["FedAU"]
        s = self.cfg["baselines"]["selective_synaptic_dampening"]
        (damp, mask), sd = measured(ssd.apply, w, self.info[c], self.fisher, (s["threshold"], s["dampening"]))
        require((damp.abs() <= w.abs()).all(), "SSD expansion")
        depth = self.cfg["baselines"]["NoT"]["retained_rounds"] if not self.ctx.smoke else 3
        plan = self.sample([c], depth, "fine_tune")
        clock = stamp()
        negated = w.clone()
        negated[:-1].neg_()
        require(torch.equal(w[-1], negated[-1]), "NoT intercept")
        b = negated
        for row in self.index(plan).unbind(0):
            b = b + self.delta(row, b).mean(0)
        nt = stamp() - clock
        clock = stamp()
        a = w
        for row in self.index(plan).unbind(0):
            a = a + self.delta(row, a).mean(0)
        ft = stamp() - clock
        return [
            self.item(
                "FedAU",
                fed,
                latency_ns=fd,
                prep=self.n * self.frame,
                prep_contacts=self.n,
                store=self.n * self.model,
                cache=self.n * self.model,
                aux_steps=self.rows.size,
            ),
            self.item(
                "selective_synaptic_dampening",
                damp,
                latency_ns=sd,
                prep=self.n * self.wire,
                prep_contacts=self.n,
                store=(1 + self.n) * self.model,
                selected=int(mask.sum()),
                fisher_rows=self.n * self.x.size(1),
            ),
            self.item(
                "NoT", b, len(plan) * self.k, latency_ns=nt, plan_hash=digest(plan), repair_rounds=depth
            ),
            self.item(
                "fine_tune", a, len(plan) * self.k, latency_ns=ft, plan_hash=digest(plan), repair_rounds=depth
            ),
        ]

    def extra(self, coop):
        if coop:
            from .peer_coop import Cooperative

            adapter = Cooperative(self)
        else:
            self.prepare_aux()
        count = 1 if self.ctx.smoke else 16
        for j, c in enumerate(map(int, self.ids[:count])):
            self.ctx.tick(f"{self.ctx.stage} independent branch {j + 1}/{count}")
            rows = self.filtered([c])
            answers = [timed_arm(self.propose, rows, [c])]
            answers.extend(adapter.evaluate(c) if coop else self.auxiliary(c))
            require(
                len(answers) == len({z.method for z in answers}) == (3 if coop else 5),
                "supplementary arm inventory",
            )
            ref, calls = self.replay(rows)
            for obj in answers:
                self.record(obj, ref[-1], [c], "single", j, 1, {}, reference_contacts=calls)
        require(len(self.pairs) == count * (3 if coop else 5), "supplementary arm count")


@torch.no_grad()
def run(ctx):
    from .data import load

    data = load(ctx)
    require(data.X.is_cuda, "CUDA required")
    p = Peer(ctx, data)
    if ctx.stage == "avg":
        p.static()
    elif ctx.stage == "fats":
        p.fats()
    elif ctx.stage in ("coop", "aux"):
        p.extra(ctx.stage == "coop")
    else:
        raise ValueError(ctx.stage)
    require(p.training_hash == digest(p.path), "original path mutated")
    ctx.emit(
        "check",
        method="peers_inventory",
        request_rows=len(p.pairs),
        method_count=len({k[4] for k in p.pairs}),
        paired=True,
    )
