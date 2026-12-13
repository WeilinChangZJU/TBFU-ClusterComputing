from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F
from .core import affine


class InvalidRun(Exception):
    pass


@dataclass
class State:
    W: torch.Tensor
    cache: torch.Tensor
    seen: set

    def clone(self):
        return State(self.W.clone(), self.cache.clone(), self.seen.copy())


class History:
    def __init__(self, init):
        self.states = [init.W]
        self.events = []
        self.writes = []
        self.contacts = 0
        self.offset_bounds = {}

    def append(self, model, state, row, reset, offset=None):
        self.states.append(state.W)
        self.events.append((row, np.zeros(len(row)) if offset is None else offset, reset))
        self.writes.append(state.cache.index_select(0, model.idx(row)))
        self.contacts += len(row)

    def states_cpu(self):
        return torch.stack(self.states).cpu().numpy()

    def prefix(self, k):
        obj = History.__new__(History)
        obj.states = self.states[: k + 1]
        obj.events = self.events[:k]
        obj.writes = self.writes[:k]
        obj.contacts = sum((len(row) for row, _, _ in obj.events))
        obj.offset_bounds = {t: v for t, v in self.offset_bounds.items() if t < k}
        return obj

    def restore(self, model, t):
        s = model.zero()
        s.W = self.states[t]
        last = {}
        for j, (row, _, reset) in enumerate(self.events[:t]):
            if reset:
                last.clear()
            for k, c in enumerate(row):
                last[c] = (j, k)
        if last:
            use = model.idx(list(last))
            s.cache.index_copy_(0, use, torch.stack([self.writes[j][k] for j, k in last.values()]))
            s.seen.update(last)
        return s

    def size(self, model):
        return (
            (len(self.states) + self.contacts) * model.tensor_bytes + 4 * self.contacts + len(self.events) * 5
        )


class Training:
    def __init__(self, ctx, data, rule="MeanPub", step="Adaptive", coef=None):
        self.data, self.rule, self.step = (data, rule, step)
        self.x = data.X
        self.N, self.n, self.d = self.x.shape
        self.k, self.eta = (data.C, data.eta)
        self.device = self.x.device
        self.coef = None if self.k == 1 else coef if coef is not None else affine(data)
        self.pub = data.X0
        self.eye = torch.eye(self.d, device=self.device, dtype=self.x.dtype)
        self.L0 = self.eta / len(self.pub) * (self.pub.T @ self.pub)
        if self.k == 1:
            self.L0 /= 4
            self.y = data.y.double().unsqueeze(-1)
        else:
            self.L0 += self.eta * 0.0001 * self.eye
            self.L0[-1, -1] -= self.eta * 0.0001
        g = next((q["g"] for q in ctx.config["fixed"]["tasks"] if q["task"] == ctx.task))
        self.g = g
        self.t = ctx.rounds
        self.decay = ctx.task.startswith("CIFAR") and step in ("Adaptive", "Matched")
        if step == "Adaptive":
            self.P = g * torch.linalg.solve(self.eye + g * self.L0, self.eye)
        else:
            self.P = self.eye * {"One": 1, "Four": 4, "Matched": g}[step]
        self.indices = {}
        self.tensor_bytes = self.d * self.k * 8
        self.frame_bytes = 2 * (20 + self.tensor_bytes)
        self.base_cost = ctx.rounds * ctx.K * self.frame_bytes
        self.roster_size = int(np.asarray(data.rows).size * 4 + ctx.rounds * 5)
        self.public_storage = 8 * (
            self.L0.numel() + self.P.numel() + (self.pub.numel() if self.k == 1 else 0)
        )

    def alpha(self, t):
        return (1 + math.cos(math.pi * t / self.t)) / 2 if self.decay and t < self.t else 1.0

    def idx(self, row):
        key = tuple(row)
        if key not in self.indices:
            self.indices[key] = torch.as_tensor(key, dtype=torch.long, device=self.device)
        return self.indices[key]

    def zero(self):
        return State(self.x.new_zeros(self.d, self.k), self.x.new_zeros(self.N, self.d, self.k), set())

    def client(self, row, z):
        if len(row) == 0:
            return z.new_empty((0, *z.shape))
        ix = self.idx(row)
        if self.k == 1:
            x = self.x.index_select(0, ix)
            y = self.y.index_select(0, ix)
            return (
                self.eta
                / self.n
                * (x.mT @ (y - (x @ z.unsqueeze(0).expand(len(row), -1, -1).contiguous()).sigmoid()))
            )
        G, B = self.coef
        return G.index_select(0, ix) @ z + B.index_select(0, ix)

    def shift(self, z):
        if self.k > 1:
            return self.L0 @ z
        return self.eta / len(self.pub) * (self.pub.T @ ((self.pub @ z).sigmoid() - 0.5))

    def step_once(self, s, t, row, u, reset=False, deleted=0, diagnose=False):
        if reset:
            s.cache.zero_()
            s.seen.clear()
        m = len(row)
        if m == 0:
            return
        h = len(s.seen)
        idx = self.idx(row)
        direction = u.mean(0)
        if self.rule != "Average":
            old = s.cache.index_select(0, idx)
            hits = len(s.seen.intersection(row))
            direction = direction - old.mean(0)
            if self.rule == "ZeroFill":
                direction += s.cache.sum(0) / (self.N - deleted)
            elif h and hits:
                direction += s.cache.sum(0) * (hits / (m * h))
        info = None
        if diagnose:
            pop = self.client(list(range(self.N)), s.W)
            mean = pop.mean(0)
            if self.rule == "Average":
                a = torch.zeros_like(s.cache)
            elif self.rule == "ZeroFill":
                a = s.cache - s.cache.mean(0)
            else:
                a = torch.zeros_like(s.cache)
                if h:
                    ids = self.idx(sorted(s.seen))
                    a.index_copy_(0, ids, s.cache.index_select(0, ids) - s.cache.sum(0) / h)
            pc = self.P @ a
            pu = self.P @ (pop - mean)
            gap = self.P @ (direction - mean)
            info = torch.stack(
                [
                    gap.square().sum(),
                    (pu * pc).sum() * 2,
                    pc.square().sum(),
                    (pu - pc).square().sum() / (self.N - 1),
                    gap.norm() / (self.P @ mean).norm().clamp_min(1e-30),
                ]
            )
        adjusted = u + self.shift(s.W) if self.rule == "MeanPub" else u
        s.cache.index_copy_(0, idx, adjusted)
        s.seen.update(row)
        s.W = s.W + self.alpha(t) * (self.P @ direction)
        return info

    def curve(self, Z, info):
        if self.k == 1:
            y = self.data.yval
            score = (self.data.Xval @ Z).flatten()
            acc = ((score >= 0) == y).double().mean()
            loss = F.binary_cross_entropy_with_logits(score, y.double())
        else:
            y = self.data.yval
            score = self.data.Xval @ Z
            acc = (score.argmax(1) == y).double().mean()
            loss = 0.5 * (score - F.one_hot(y, self.k)).square().sum(1).mean()
        return torch.cat((torch.stack((acc, loss, Z.norm())), info))

    def original(self, ctx, diagnostics):
        s = self.zero()
        hist = History(s)
        updates = []
        curves = []
        for t, row in enumerate(self.data.rows.tolist()):
            u = self.client(row, s.W)
            updates.append(u)
            info = self.step_once(s, t, row, u, diagnose=diagnostics)
            hist.append(self, s, row, False)
            if diagnostics:
                curves.append(self.curve(s.W, info))
        path = torch.stack(hist.states)
        if diagnostics:
            arr = torch.stack(curves).cpu().numpy()
            fields = "validation_acc validation_loss norm direction_mse alignment_lhs alignment_rhs corrected_variance relative_error".split()
            valid = True
            for j, row in enumerate(arr):
                valid = valid and bool(np.isfinite(row).all())
                ctx.emit(
                    "curve",
                    method=self.step + "_" + self.rule,
                    round=j + 1,
                    alpha=self.alpha(j),
                    status="ok" if valid else "diverged",
                    **{k: float(x) if np.isfinite(x) else None for k, x in zip(fields, row)},
                )
            if not valid:
                raise InvalidRun("nonfinite direction or loss")
        if not torch.isfinite(path).all():
            raise InvalidRun("nonfinite initial training")
        return (s, hist, path, torch.stack(updates))


class Stored:
    def __init__(self, mode, bank, *, retain_bounds=True):
        self.mode, self.bank = (mode, bank)
        self.data = {}
        self.bytes = 0
        self.contacts = 0
        self.worst = 0.0
        self.quantization = 0.0
        self.recenter = bool(
            retain_bounds and mode == "Offset8" and (bank is not None) and bank.guard and (bank.C > 1)
        )
        self.envelopes = {}
        self.broadcast_bytes = 0
        self.quant_bound_bytes = 0
        self.max_quant_bound = 0.0

    @property
    def offset_bytes(self):
        return self.bytes - self.broadcast_bytes - self.quant_bound_bytes

    def observe(self, t, row, w, u):
        self.contacts += len(row)
        if not row or self.mode == "Frozen":
            return
        if t in self.data:
            raise InvalidRun("duplicate continuation round")
        f = self.bank.response(None, row, w)
        delta = u - f
        if self.mode == "Offset8":
            peak = delta.abs().amax((-1, -2), keepdim=True)
            scales = torch.where(peak > 1e-13, peak / 127, 0.0).float()
            codes = (delta / scales.double().clamp_min(1e-30)).round().clamp(-127, 127).to(torch.int8)
            decoded = codes.double() * scales.double()
            err = (decoded - delta).abs()
            if bool((err > torch.where(scales > 0, scales.double() * 0.501, 1.01e-13)).any()):
                raise InvalidRun("offset quantization discrepancy")
            self.quantization = max(self.quantization, float(err.max()))
            self.bytes += 4 * len(row) + int((scales != 0).sum()) * w.numel()
            if self.recenter:
                if w.dtype != torch.float64 or delta.dtype != torch.float64:
                    raise InvalidRun("Offset8 guard requires binary64 responses")
                v = w.detach().cpu().numpy().copy()
                q = np.hypot.reduce(err.flatten(1).detach().cpu().numpy(), axis=1)
                q = np.nextafter(q * (1 + 1e-10) + 1e-250, np.inf)
                if not np.isfinite(q).all() or not np.isfinite(v).all():
                    raise InvalidRun("nonfinite continuation envelope")
                self.max_quant_bound = max(self.max_quant_bound, float(q.max()))
                self.envelopes[t] = (v, q)
                self.broadcast_bytes += v.nbytes
                self.quant_bound_bytes += q.nbytes
                self.bytes += v.nbytes + q.nbytes
            payload = (scales, codes)
        elif self.mode == "FullResidual":
            payload = (delta,)
            self.bytes += delta.numel() * 8
        elif self.mode == "FullPair":
            payload = (w, u)
            self.bytes += (w.numel() + u.numel()) * 8
        else:
            raise ValueError(self.mode)
        self.data[t] = (row, payload)

    def compute(self, t, row, z):
        base = self.bank.response(None, row, z)
        if self.mode == "Frozen" or not row:
            return (base, np.zeros(len(row)))
        callers, payload = self.data[t]
        pos = [callers.index(i) for i in row]
        if self.mode == "Offset8":
            s, q = payload
            correction = q[pos].double() * s[pos].double()
            result = base + correction
        elif self.mode == "FullResidual":
            correction = payload[0][pos]
            result = base + correction
        else:
            v, u = payload
            center = self.bank.response(None, row, v)
            correction = u[pos] - center
            result = u[pos] + (base - center)
            self.worst = max(self.worst, float((result - (base + correction)).abs().max()))
        return (result, correction.flatten(1).norm(dim=1).cpu().numpy())


def replay(
    model,
    rows,
    removed,
    *,
    bank=None,
    stored=None,
    reset_at=None,
    prefix=None,
    start=0,
    omit_reset=False,
    stop=None,
    exact=None,
):
    dead = set(map(int, removed))
    if prefix is not None:
        hist = prefix.prefix(start)
        s = prefix.restore(model, start)
    else:
        assert start == 0
        s = model.zero()
        hist = History(s)
    visits = 0
    for t in range(start, len(rows) if stop is None else stop):
        row = [int(i) for i in rows[t] if i not in dead]
        reset = t == reset_at and (not omit_reset)
        assert not dead.intersection(row) and len(row) == len(set(row))
        offset = None
        if exact is not None and row:
            if exact.C == 1:
                u = exact.client(model, row, s.W)
            else:
                u = exact.response(None, row, s.W)
        elif bank is None:
            u = model.client(row, s.W)
        elif t < model.t:
            u = bank.response(t, row, s.W)
        else:
            u, offset = stored.compute(t, row, s.W)
            if row and t in stored.envelopes:
                v, q = stored.envelopes[t]
                callers = stored.data[t][0]
                hist.offset_bounds[t] = (v, q[[callers.index(i) for i in row]])
        visits += len(row)
        model.step_once(s, t, row, u, reset=reset, deleted=len(dead))
        hist.append(model, s, row, reset, offset)
    if not torch.isfinite(s.W).all():
        raise InvalidRun("nonfinite replay")
    return (s, hist, visits)


def advance(model, s, hist, rows, start, stop, removed, reset_at, record=None):
    visits = 0
    dead = set(removed)
    for t in range(start, stop):
        row = [int(i) for i in rows[t] if i not in dead]
        assert not dead.intersection(row)
        u = model.client(row, s.W)
        if record is not None:
            record.observe(t, row, s.W, u)
        model.step_once(s, t, row, u, reset=t == reset_at, deleted=len(dead))
        if hist is not None:
            hist.append(model, s, row, t == reset_at)
        visits += len(row)
    return visits
