from dataclasses import dataclass
import hashlib
import json
import math
from operator import index
import random
import numpy as np
import torch


def _seed(*key):
    data = json.dumps(key, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big") % (1 << 63)


def _validate(path, plan, N):
    n = index(N)
    rows = tuple((tuple(map(index, r)) for r in plan))
    if not rows or len(rows[0]) < 2 or n < len(rows[0]):
        raise ValueError("need at least one cohort and two selected clients")
    m = len(rows[0])
    if any((len(r) != m or len(set(r)) != m or min(r) < 0 or (max(r) >= n) for r in rows)):
        raise ValueError("invalid client schedule")
    if (
        path.ndim != 2
        or path.shape[0] != len(rows) + 1
        or path.shape[1] == 0
        or (path.dtype != torch.float32)
    ):
        raise ValueError("expected path [T+1,p] in FP32")
    return (rows, n)


def _raw(path, u, rows):
    if (
        u.shape != (len(rows), len(rows[0]), path.shape[1])
        or u.dtype != path.dtype
        or u.device != path.device
    ):
        raise ValueError("expected FP32 update tensor [T,m,p] on the trajectory device")


@dataclass(frozen=True)
class _Archive:
    rows: tuple
    population: int
    path_ptr: int
    B: float | None
    data: object

    def validate(self, path, rows, N, B):
        if self.rows != rows or self.population != N or self.path_ptr != path.data_ptr() or (self.B != B):
            raise ValueError("archive and training history or sensitivity factor differ")


@torch.no_grad()
def prepare_sifu(path, updates, plan, N, B):
    rows, N = _validate(path, plan, N)
    _raw(path, updates, rows)
    B = float(B)
    if not 1.0 <= B < math.inf:
        raise ValueError("nonconvex H04 requires an assumed B >= 1")
    m = len(rows[0])
    inc = updates.new_empty(len(rows), m)
    for start in range(0, len(rows), 8):
        u = updates[start : start + 8]
        v = u - u.mean(1, keepdim=True)
        torch.linalg.vector_norm(v, dim=2, out=inc[start : start + len(u)])
    growth = inc.cpu().numpy().astype(np.float64) / (m - 1)
    psi = np.zeros((len(rows) + 1, N), dtype=np.float64)
    psi[np.arange(1, len(rows) + 1)[:, None], np.asarray(rows)] = growth
    with np.errstate(over="raise", invalid="raise"):
        for t in range(len(rows)):
            psi[t + 1] += B * psi[t]
    if not np.isfinite(psi).all():
        raise ArithmeticError("invalid sensitivity trajectory")
    psi.setflags(write=False)
    return _Archive(rows, N, path.data_ptr(), B, psi)


@torch.no_grad()
def prepare_eraser(path, updates, plan, N):
    rows, N = _validate(path, plan, N)
    _raw(path, updates, rows)
    lengths = torch.linalg.vector_norm(updates, dim=2)
    if not bool(torch.isfinite(lengths).all()):
        raise ArithmeticError("invalid archive length")
    return _Archive(rows, N, path.data_ptr(), None, lengths)


def _fresh(update, w, ids, t, client):
    if not ids or client in ids:
        raise ValueError("empty or retired cohort")
    with torch.enable_grad():
        out = update(w, ids, t)
    if out.shape != (len(ids), w.numel()) or out.dtype != w.dtype or out.device != w.device:
        raise ValueError("callback must return FP32 [number of clients,p] deltas")
    return out.detach()


def _meta(path, rows, calls, storage, ancestor):
    contacts = sum(map(len, calls))
    initial = sum(map(len, rows))
    width = path.shape[1] * path.element_size()
    return dict(
        contacts=contacts,
        rounds=len(calls),
        storage=int(storage),
        ancestor=int(ancestor),
        retired_contacts=0,
        initial_contacts=initial,
        upload_bytes=width * contacts,
        download_bytes=width * contacts,
        initial_payload=2 * initial * width,
        request_payload=2 * contacts * width,
        model_bytes=width,
        request_plan_sha256=hashlib.sha256(json.dumps(calls, separators=(",", ":")).encode()).hexdigest(),
    )


@torch.no_grad()
def sifu(path, updates, plan, N, client, seed, sigma, recover, update, B, eps=10.0, delta=0.01):
    rows, N = _validate(path, plan, N)
    client, seed, recover = map(index, (client, seed, recover))
    B, sigma, eps, delta = map(float, (B, sigma, eps, delta))
    m, T = (len(rows[0]), len(rows))
    if not (0 <= client < N and 0 <= recover and (not recover or m < N)):
        raise ValueError("invalid client or recovery schedule")
    if not (0 <= sigma < math.inf and 0 < eps < math.inf and (0 < delta < 1) and (1 <= B < math.inf)):
        raise ValueError("invalid sensitivity, noise or selection parameters")
    archive = updates if isinstance(updates, _Archive) else prepare_sifu(path, updates, rows, N, B)
    archive.validate(path, rows, N, B)
    limit = eps * sigma / math.sqrt(2 * (math.log(1.25) - math.log(delta)))
    if not math.isfinite(limit):
        raise ArithmeticError("invalid SIFU threshold")
    psi = archive.data[:, client]
    ancestor = int(np.flatnonzero(psi <= limit)[-1])
    noise_seed = _seed(seed, "sifu", "noise", client)
    g = torch.Generator(device=path.device).manual_seed(noise_seed)
    w = path[ancestor] + sigma * torch.randn(path.shape[1], generator=g, dtype=path.dtype, device=path.device)
    rng = random.Random(_seed(seed, "sifu", "repair", client))
    pool = [i for i in range(N) if i != client]
    calls = [tuple(rng.sample(pool, m)) for _ in range(recover)]
    for t, ids in enumerate(calls, T):
        w = w + _fresh(update, w, ids, t, client).mean(0)
    if not bool(torch.isfinite(w).all()):
        raise ArithmeticError("nonfinite SIFU endpoint")
    storage = T * path.shape[1] * path.element_size() + archive.data.nbytes
    meta = _meta(path, rows, calls, storage, ancestor)
    meta.update(
        B=B,
        eps=eps,
        delta=delta,
        sigma=sigma,
        recover=recover,
        threshold=limit,
        psi_ancestor=float(psi[ancestor]),
        psi_final=float(psi[-1]),
        noise_seed=noise_seed,
        repair_first_t=T if recover else None,
        B_is_assumed=True,
    )
    return (w, meta)


@torch.no_grad()
def eraser(path, updates, plan, N, client, seed, update):
    rows, N = _validate(path, plan, N)
    client = index(client)
    if not 0 <= client < N:
        raise ValueError("invalid client")
    index(seed)
    archive = updates if isinstance(updates, _Archive) else prepare_eraser(path, updates, rows, N)
    archive.validate(path, rows, N, None)
    calls = [tuple((i for i in row if i != client)) for row in rows]
    slots = [t * len(row) + j for t, row in enumerate(rows) for j, i in enumerate(row) if i != client]
    ix = torch.tensor(slots, device=path.device, dtype=torch.long)
    old = archive.data.flatten().index_select(0, ix).split(list(map(len, calls)))
    w = path[0].clone()
    failed = []
    for t, ids in enumerate(calls):
        u = _fresh(update, w, ids, t, client)
        length = torch.linalg.vector_norm(u, dim=1)
        zero = length == 0
        failed.append((zero & (old[t] != 0)).any())
        scaled = u * (old[t] / length.masked_fill(zero, 1))[:, None]
        w = w + scaled.mean(0)
    if bool(torch.stack(failed).any()):
        raise ArithmeticError("nonzero historical update with undefined new direction")
    if not bool(torch.isfinite(w).all()):
        raise ArithmeticError("nonfinite FedEraser endpoint")
    storage = path.shape[1] * path.element_size() + archive.data.numel() * archive.data.element_size()
    meta = _meta(path, rows, calls, storage, 0)
    meta.update(
        interval=1,
        calibration_steps=1,
        first_reuse=False,
        fixed_batches=True,
        printed_multiplier=False,
        archive="per_slot_fp32_norm",
    )
    return (w, meta)
