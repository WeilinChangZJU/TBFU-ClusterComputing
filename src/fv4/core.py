from __future__ import annotations
import hashlib
import math
import struct
import zlib
import numpy as np
import scipy.linalg as la
from scipy.special import expit
import torch
import torch.nn.functional as F


class RecoveryRequired(Exception):
    pass


def affine(data):
    X = data.X
    ridge = torch.eye(X.shape[-1], device=X.device, dtype=X.dtype) * 0.0001
    ridge[-1, -1] = 0
    G = -data.eta * (X.mT @ X / X.shape[1] + ridge)
    B = data.eta / X.shape[1] * (X.mT @ F.one_hot(data.y, data.C).double())
    return (G, B)


def _sym(a):
    return 0.5 * (a + a.T)


def _frame(payload, client, bits):
    return struct.pack("<4sIIII", b"FV2M", 2, int(client), bits, len(payload)) + payload


def _wire(payload, client, bits):
    msg = _frame(payload, client, bits)
    assert struct.unpack("<4sIIII", msg[:20]) == (b"FV2M", 2, int(client), bits, len(payload))
    return (msg[20:], len(msg))


def _basis(B, cutoff):
    d = B.shape[0]
    if not B.shape[1]:
        return (np.empty((d, 0)), np.empty(0), np.empty((0, 0)), np.eye(d))
    q, s, r = la.svd(B, full_matrices=False, lapack_driver="gesdd")
    rank = int(np.count_nonzero(s > cutoff * s[0]))
    q = q[:, :rank]
    if rank == d:
        v = np.empty((d, 0))
    else:
        v = la.qr(q, mode="full")[0][:, rank:] if rank else np.eye(d)
    return (q, s[:rank], r[:rank], np.ascontiguousarray(v))


def _design(w, bias):
    d = w.shape[1]
    m = (w[1:] - w[0]).transpose(1, 0, 2).reshape(d, -1)
    if bias:
        z = w[0].sum(axis=1)
        z[-1] -= 1
        m = np.column_stack((m, z))
    return m


def _basis_id(v):
    return struct.pack("<H", v.shape[1]) + hashlib.sha256(v.astype("<f8").tobytes()).digest()


def _send_schur(x, w, digest, bits, cutoff, bias):
    q, _, _, v = _basis(_design(w, bias), cutoff)
    if _basis_id(v) != digest:
        raise RecoveryRequired("independently calculated bases disagree")
    h = x.T @ x / len(x)
    h.flat[:: len(h) + 1] += 0.0001
    h[-1, -1] -= 0.0001
    residual = v.T @ h @ v
    if q.shape[1]:
        l = la.cholesky(_sym(q.T @ h @ q), lower=True)
        r = la.solve_triangular(l, q.T @ h @ v, lower=True)
        residual -= r.T @ r
    l = la.cholesky(_sym(residual), lower=True)
    a = l[np.tril_indices(len(l))]
    if bits == 64:
        return a.astype("<f8").tobytes()
    lim = 2 ** (bits - 1) - 1
    scale = np.float32(np.max(np.abs(a)) / lim)
    if not np.isfinite(scale) or scale <= 0:
        raise RecoveryRequired("invalid affine factor scale")
    codes = np.clip(np.rint(a / float(scale)), -lim, lim)
    dtype = "<i2" if bits == 16 else "i1"
    return struct.pack("<f", scale) + codes.astype(dtype).tobytes()


def _decode_schur(raw, bits, dim):
    if bits == 64:
        a = np.frombuffer(raw, dtype="<f8")
    else:
        (scale,) = struct.unpack("<f", raw[:4])
        dtype = "<i2" if bits == 16 else "i1"
        words = np.frombuffer(raw[4:], dtype=dtype)
        assert abs(words.astype(np.int32)).max() <= 2 ** (bits - 1) - 1
        a = words.astype(np.float64) * scale
    assert a.size == dim * (dim + 1) // 2 and np.isfinite(a).all()
    l = np.zeros((dim, dim))
    l[np.tril_indices(dim)] = a
    return l


def _curvature(x, w):
    p = expit(x @ w)
    return x.T @ (x * (p * (1 - p))) / len(x)


def _arc(w, locations):
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(w[:, :, 0], axis=0), axis=1))]
    if locations == 1 or lengths[-1] == 0:
        return (lengths, [len(w) - 1])
    ids = (
        [0]
        + [int(np.argmin(abs(lengths - t))) for t in np.linspace(0.0, lengths[-1], locations)[1:-1]]
        + [len(w) - 1]
    )
    return (lengths, sorted(dict(((lengths[j], j) for j in ids)).values()))


def _log_wire(client, Hs, bits):
    d = len(Hs[0])
    tri = np.triu_indices(d)
    L = len(tri[0])
    width = 2 if bits == 16 else 1
    codes = bytearray()
    old = np.zeros(L, np.int32)
    for h in Hs:
        a = h[tri]
        if bits == 64:
            codes.extend(a.astype("<f8").tobytes())
            continue
        b = np.max(abs(a))
        lim = 2 ** (bits - 1) - 1
        word = (
            np.rint(lim * np.sign(a) * np.sqrt(abs(a) / b)).astype(np.int32) if b > 0 else np.zeros_like(old)
        )
        codes.extend(struct.pack("<f", b))
        codes.extend((word - old).astype("<u2" if width == 2 else "u1").tobytes())
        old = word
    raw, price = _wire(zlib.compress(bytes(codes), level=6), client, bits)
    buf = zlib.decompress(raw)
    assert buf == codes
    out, pos = ([], 0)
    old = np.zeros(L, np.int32)
    for _ in Hs:
        if bits == 64:
            values = np.frombuffer(buf, "<f8", L, pos)
            pos += L * 8
        else:
            (b,) = struct.unpack_from("<f", buf, pos)
            pos += 4
            word = np.frombuffer(buf, "<u2" if width == 2 else "u1", L, pos)
            old = (word + old).astype("<i2" if width == 2 else "i1").astype(np.int32)
            assert np.max(abs(old)) <= lim
            values = (old.astype(float) * abs(old) * (b / lim**2)).astype(np.float32)
            pos += L * width
        h = np.empty((d, d))
        h[tri] = values
        h[tri[1], tri[0]] = values
        out.append(h)
    assert pos == len(buf)
    return (out, price)


def _lipschitz(x):
    return np.linalg.norm(x, axis=1).__pow__(3).mean() / (6 * math.sqrt(3))


def _inflate(x):
    return np.nextafter(np.asarray(x, dtype=np.float64) * (1 + 1e-10) + 1e-250, np.inf)


class Maps:
    def __init__(
        self,
        data,
        path,
        updates,
        *,
        bits=8,
        locations=3,
        cutoff=1e-10,
        variant="Full",
        guard=False,
        coefficients=None,
    ):
        self.eta = data.eta
        self.C = data.C
        self.device = path.device
        self.prep_bytes = self.server_bytes = self.client_bytes = 0
        self.bound_bytes = self.upload_bytes = self.download_bytes = 0
        self.n, _, self.d = data.X.shape
        self.visits = {}
        self.first = {}
        self.guard = guard
        self.bits = bits
        self.variant = variant
        self.missing = []
        self.anchor_count = 0
        self.basis_messages = 0
        self.lookup = {}
        self.last = {}
        self._tensor_keys = {}
        self.records = {}
        rows = np.asarray(data.rows)
        self.seen = set(map(int, np.unique(rows)))
        w = path.detach().cpu().numpy()
        u = updates.detach().cpu().numpy()
        assert w.shape == (len(rows) + 1, self.d, self.C)
        assert u.shape == (*rows.shape, self.d, self.C)
        assert bits in (6, 7, 8, 16, 64)
        assert not guard or variant == "Full"
        for i in sorted(self.seen):
            t, k = np.where(rows == i)
            self.visits[i] = t
            self.first[i] = int(t[0])
        x = data.X.detach().cpu().numpy()
        self.client_peak = int(rows.size * self.d * self.C * 8 * (2 if guard else 1))
        if self.C == 1:
            self._logistic(data, x, w, u, rows, locations)
        else:
            self._affine(data, x, w, u, rows, cutoff, coefficients)
        self.prep_bytes = self.upload_bytes + self.download_bytes
        assert np.isfinite(w).all() and np.isfinite(u).all()
        assert self.prep_bytes >= self.bound_bytes

    def _affine(self, data, x, w, u, rows, cutoff, coefficients):
        d, C, N = (self.d, self.C, self.n)
        G, F0 = (np.zeros((N, d, d)), np.zeros((N, d, C)))
        first = np.zeros_like(F0)
        if self.guard or self.variant == "FirstOrder":
            Gt, Ft = coefficients if coefficients is not None else affine(data)
            true_g, true_f = [a.detach().cpu().numpy() for a in (Gt, Ft)]
        self.factor_dim = {}
        self.condition_number = {}
        self.vectors = {}
        self.bounds = np.zeros((N, 5))
        bias = self.variant != "NoIntercept"
        for i in sorted(self.seen):
            tt, kk = np.where(rows == i)
            W, U = (w[tt], u[tt, kk])
            first[i] = W[0]
            if self.variant == "FirstOrder":
                tri = np.triu_indices(d)
                packet, size = _wire(true_g[i][tri].astype("<f8").tobytes(), i, 64)
                G[i][tri] = np.frombuffer(packet, "<f8")
                G[i][tri[1], tri[0]] = G[i][tri]
                self.upload_bytes += size
                self.download_bytes += 20
                F0[i] = U[0] - G[i] @ W[0]
                continue
            q, s, r, v = _basis(_design(W, bias), cutoff)
            rank = len(s)
            self.missing.append(d - rank)
            self.factor_dim[i] = d - rank
            self.condition_number[i] = float(s[0] / s[-1]) if rank else None
            if rank == 0 and bias:
                raise RecoveryRequired("zero history rank")
            Y = (U[0] - U[1:]).transpose(1, 0, 2).reshape(d, -1)
            if bias:
                Y = np.column_stack((Y, -U[0].sum(1)))
            try:
                if rank:
                    A = Y @ r.T / (self.eta * s)
                    K = _sym(q.T @ A)
                    A += q @ (K - q.T @ A)
                    l = la.cholesky(K, lower=True)
                    lA = la.solve_triangular(l, A.T, lower=True)
                    floor = _sym(A @ q.T) if rank == d else _sym(lA.T @ lA)
                else:
                    floor = np.zeros((d, d))
                if rank < d and self.variant != "NoComplement":
                    request, size = _wire(_basis_id(v), i, self.bits)
                    self.download_bytes += size
                    payload = _send_schur(x[i], W.copy(), request, self.bits, cutoff, bias)
                    packet, size = _wire(payload, i, self.bits)
                    self.upload_bytes += size
                    self.basis_messages += 1
                    B = v @ _decode_schur(packet, self.bits, d - rank)
                    floor = _sym(floor + B @ B.T)
            except (la.LinAlgError, ValueError) as exc:
                raise RecoveryRequired(f"client {i} rank {rank} invalid curvature") from exc
            G[i] = -self.eta * floor
            F0[i] = U[0] - G[i] @ W[0]
            if self.guard:
                a, b = (true_g[i] - G[i], true_f[i] - F0[i])
                sa, sb = (la.norm(a), la.norm(b))
                proj = np.eye(d) - v @ v.T
                sc = la.norm(a @ proj) + 1e-10 * (1 + sa)
                sq = la.norm(a @ W[0] + b) + 1e-10 * (1 + sa * la.norm(W[0]) + sb)
                bounds = _inflate([sa, sb, sc, sq])
                if v.shape[1] and la.norm(v.T @ v - np.eye(v.shape[1])) > 1e-09:
                    raise RecoveryRequired("basis orthogonality")
                frozen = G[i].tobytes() + F0[i].tobytes() + W[0].tobytes() + v.tobytes()
                digest = hashlib.sha256(frozen).digest()
                raw, up = _wire(digest + bounds.astype("<f8").tobytes(), i, 64)
                if raw[:32] != hashlib.sha256(frozen).digest():
                    raise RecoveryRequired("incorrect local bound digest")
                self.bounds[i, :4] = np.frombuffer(raw, "<f8", offset=32)
                self.bounds[i, 4] = 1.00000001 if v.size else 0.0
                self.vectors[i] = v
                self.upload_bytes += up
                self.download_bytes += 20
                self.bound_bytes += up + 20
                self.server_bytes += v.nbytes + W[0].nbytes + 64
        self.server_bytes += len(self.seen) * (d * (d + 1) // 2 + d * C) * 8
        self.G, self.F = (torch.as_tensor(t, device=self.device) for t in (G, F0))
        if self.guard:
            self.anchor_cpu = first
            self.G_cpu = G
            self.F_cpu = F0

    def _logistic(self, data, x, w, u, rows, locations):
        self.pub = data.X0
        self.public_change = self.variant not in ("PrivateSlope", "FirstOrder")
        Y = self.pub.detach().cpu().numpy()
        self.log_lip = _lipschitz(Y)
        self.log_lips = np.zeros(self.n)
        slopes, bases, centers = ([], [], [])
        kappas, constants = ([], [])
        d, n = (self.d, self.n)
        for i in sorted(self.seen):
            t, slot = np.where(rows == i)
            ws, us = (w[t], u[t, slot])
            distance, sel = _arc(ws, locations)
            if self.variant == "FirstOrder":
                sel = list(range(len(t)))
            if self.variant == "PublicOnly":
                maps = [np.zeros((d, d)) for _ in sel]
                errors = [0.0 for _ in sel]
            else:
                orig = [_curvature(x[i], ws[j]) for j in sel]
                bits = 64 if self.variant == "FirstOrder" else self.bits
                decoded, price = _log_wire(i, orig, bits)
                self.upload_bytes += price
                self.download_bytes += 20 + max(0, len(sel) - 4) * 2
                self.anchor_count += len(sel)
                errors = [la.norm(a - b) for a, b in zip(orig, decoded)]
                maps = [a - _curvature(Y, ws[j]) if self.public_change else a for a, j in zip(decoded, sel)]
                self.server_bytes += len(sel) * (d * (d + 1) // 2) * (8 if bits == 64 else 4)
            K = _lipschitz(x[i]) + self.log_lip
            if self.guard:
                extra = _inflate([*errors, K, np.square(x[i]).sum() / len(x[i])])
                msg, price = _wire(extra.astype("<f8").tobytes(), i, 64)
                sent = np.frombuffer(msg, dtype="<f8")
                errors, K = (sent[:-2], sent[-2])
                self.log_lips[i] = sent[-1] * self.eta / 4
                self.upload_bytes += price
                self.bound_bytes += price
                self.server_bytes += len(msg)
            ax = distance[sel]
            for j, time in enumerate(t):
                k = min(len(ax) - 1, int(np.searchsorted(ax, distance[j])))
                p = max(0, k - 1)
                frac = (distance[j] - ax[p]) / (ax[k] - ax[p]) if ax[k] > ax[p] else 0.0
                if self.variant == "FirstOrder":
                    p = k = j
                    frac = 0.0
                assert 0.0 <= frac <= 1.0 + 1e-12
                slope = maps[p] * (1 - frac) + maps[k] * frac

                def err(a):
                    return errors[a] + K * la.norm(ws[j] - ws[sel[a]])

                if self.guard:
                    kap = (1 - frac) * err(p) + frac * err(k)
                    kappas.append(kap)
                    constants.append(K)
                self.lookup[int(time), i] = len(slopes)
                self.last[i] = len(slopes)
                slopes.append(slope)
                bases.append(us[j])
                centers.append(ws[j])
        self.server_bytes += (len(w) - 1 + rows.size) * d * 8
        self.A, self.U, self.W = [
            torch.as_tensor(np.stack(t), device=self.device) for t in (slopes, bases, centers)
        ]
        self.mu = (self.W[..., 0] @ self.pub.T).sigmoid() @ self.pub / len(self.pub)
        if self.guard:
            self.kappa = np.asarray(kappas)
            self.K = np.asarray(constants)
            self.centers_cpu = np.array(centers)

    def keys(self, t, ids):
        return [self.last[int(i)] for i in ids] if t is None else [self.lookup[int(t), int(i)] for i in ids]

    def response(self, t, ids, W):
        if len(ids) == 0:
            return W.new_empty((0, *W.shape))
        if self.C > 1:
            key = tuple(map(int, ids))
            if key not in self._tensor_keys:
                self._tensor_keys[key] = torch.as_tensor(key, device=W.device)
            rows = self._tensor_keys[key]
            return self.G.index_select(0, rows) @ W + self.F.index_select(0, rows)
        keys = tuple(self.keys(t, ids))
        if keys not in self._tensor_keys:
            self._tensor_keys[keys] = torch.as_tensor(keys, device=W.device)
        r = self._tensor_keys[keys]
        out = self.A.index_select(0, r) @ (W - self.W.index_select(0, r))
        if self.public_change:
            m = (W[:, 0] @ self.pub.T).sigmoid() @ self.pub / len(self.pub)
            out += (m - self.mu.index_select(0, r))[..., None]
        return self.U.index_select(0, r) - self.eta * out
