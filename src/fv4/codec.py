from __future__ import annotations
from collections import Counter
from functools import lru_cache
import hashlib
import operator
import struct
import warnings
import zlib
import numpy as np
import scipy.linalg as la
import torch
from .core import Maps, RecoveryRequired, _wire

_HISTORY, _ZIP, _ASYM = (1, 2, 4)
_HEADER = struct.Struct("<BH")
_RANK_TOL = 1e-10
_EXTRA = 16
_F64, _U64 = (np.dtype("<f8"), np.dtype("<u8"))


@lru_cache(maxsize=260)
def _tri(n, strict=False):
    return np.triu_indices(n, int(strict))


def _digest(i, G, F):
    h = hashlib.sha256(struct.pack("<III", i, *F.shape))
    h.update(np.ascontiguousarray(G, dtype=_F64))
    h.update(np.ascontiguousarray(F, dtype=_F64))
    return h.digest()


def _pivots(X):
    R, permutation = la.qr(X, mode="r", pivoting=True, check_finite=False)
    a = np.abs(R.diagonal())
    r = int(np.count_nonzero(a > a[0] * _RANK_TOL))
    if not r:
        return None
    col = np.sort(permutation[:r])
    if r == X.shape[0]:
        row = np.arange(r)
    else:
        _, p = la.qr(X[:, col].T, mode="r", pivoting=True, check_finite=False)
        row = np.sort(p[:r])
    return (row, col)


def _design(w, u):
    d, c = w.shape[1:]
    stop = 1 + (d + _EXTRA - 1 + c - 1) // c

    def block(a):
        leading = a[0].sum(1)
        diff = (a[1:stop] - a[0]).transpose(1, 0, 2).reshape(d, -1)
        return np.column_stack((leading, diff[:, : d + _EXTRA - 1]))

    X, Y = (block(w), block(u))
    X[-1, 0] -= 1.0
    return (X, Y)


def _pack(flags, digest, words, pivots=None):
    data = np.concatenate(words).astype(_U64, copy=False)
    planes = data.view(np.uint8).reshape(-1, 8).T.copy()
    packed = zlib.compress(planes, level=1)
    if len(packed) < data.nbytes:
        flags |= _ZIP
    else:
        packed = data.tobytes()
    r, indices = (0, b"")
    if pivots is not None:
        r = len(pivots[0])
        indices = np.asarray(pivots, dtype="<u2").tobytes()
    return _HEADER.pack(flags, r) + digest + indices + packed


def _unpack(raw, count, compressed):
    if compressed:
        dec = zlib.decompressobj()
        buf = dec.decompress(raw, count * 8 + 1)
        if len(buf) != count * 8 or not dec.eof or dec.unused_data:
            raise RecoveryRequired("invalid compressed coefficient length")
        return np.frombuffer(buf, "u1").reshape(8, count).T.copy().view(_U64).reshape(-1)
    if len(raw) != count * 8:
        raise RecoveryRequired("invalid raw coefficient length")
    return np.frombuffer(raw, _U64)


def _xor(a, b):
    return np.bitwise_xor(a.view(_U64), b.view(_U64))


def _deviation(G):
    if np.array_equal(G.view(_U64), G.T.view(_U64)):
        return []
    t = _tri(len(G), True)
    return [_xor(G[t], G.T[t])]


def _complete(a, idx, rows, asym):
    t = _tri(len(rows))
    a[t] = idx.view(_F64)
    a[t[1], t[0]] = idx.view(_F64)
    if asym is not None:
        t = _tri(len(rows), True)
        a.T[t] = _xor(a[t], asym[rows[t[0]], rows[t[1]]]).view(_F64)
    return a


def _cross_predict(X, Y, piv, II):
    J, cols = piv
    mask = np.ones(X.shape[0], bool)
    mask[J] = False
    I = np.flatnonzero(mask)
    A, B = (np.ascontiguousarray(X[:, cols]), np.ascontiguousarray(Y[:, cols]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", la.LinAlgWarning)
        factor = la.lu_factor(A[J].T, check_finite=False)

    def solve(left, right, given):
        if not len(left):
            return np.empty((0, len(J)), _F64)
        rhs = B[left] - np.ascontiguousarray(given) @ A[right]
        return la.lu_solve(factor, rhs.T, check_finite=False).T.copy()

    return (I, solve(I, I, II), lambda JI: solve(J, I, JI))


def _client_encode(i, w, u, G, F, *, history=True):
    if not (np.isfinite(G).all() and np.isfinite(F).all()):
        raise RecoveryRequired("nonfinite source coefficients")
    digest = _digest(i, G, F)
    extra = _deviation(G)
    flags = _ASYM if extra else 0
    d = len(G)
    direct = _pack(flags, digest, [G[_tri(d)].view(_U64), F.ravel().view(_U64), *extra])
    if not history:
        return (direct, len(direct), 0)
    trial, rank = (None, 0)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            X, Y = _design(w, u)
            piv = _pivots(X)
            if piv is not None:
                J, _ = piv
                rank = len(J)
                I = np.setdiff1d(np.arange(d), J, assume_unique=True)
                II = G[np.ix_(I, I)]
                _, cross, square = _cross_predict(X, Y, piv, II)
                diag = square(G[np.ix_(J, I)])
                bias = u[0] - G @ w[0]
                if all((np.isfinite(a).all() for a in (cross, diag, bias))):
                    data = [
                        II[_tri(len(I))].view(_U64),
                        _xor(G[np.ix_(I, J)], cross).ravel(),
                        _xor(G[np.ix_(J, J)][_tri(rank)], diag[_tri(rank)]),
                        _xor(F, bias).ravel(),
                        *extra,
                    ]
                    trial = _pack(flags | _HISTORY, digest, data, piv)
    except (la.LinAlgError, la.LinAlgWarning, FloatingPointError):
        pass
    packet = trial if trial is not None and len(trial) < len(direct) else direct
    return (packet, len(direct), rank)


def _server_decode(i, w, u, packet):
    try:
        d, c = w.shape[1:]
        flags, r = _HEADER.unpack_from(packet)
        if flags & ~7 or bool(flags & _HISTORY) != bool(r) or r > d:
            raise RecoveryRequired("invalid coefficient header")
        digest = packet[_HEADER.size : _HEADER.size + 32]
        start = _HEADER.size + 32
        h = d * (d + 1) // 2
        opt = d * (d - 1) // 2 if flags & _ASYM else 0
        arr = _unpack(packet[start + 4 * r :], h + d * c + opt, flags & _ZIP)
        asym = None
        if opt:
            asym = np.zeros((d, d), _U64)
            t = _tri(d, True)
            asym[t] = asym.T[t] = arr[-opt:]
        G = np.empty((d, d), _F64)
        bias = arr[h : h + d * c].reshape(d, c)
        if not r:
            _complete(G, arr[:h], np.arange(d), asym)
            F = bias.view(_F64).copy()
        else:
            J, cols = np.frombuffer(packet, "<u2", 2 * r, start).reshape(2, r).astype(np.intp)
            X, Y = _design(w, u)
            if J[-1] >= d or cols[-1] >= X.shape[1] or np.any(np.diff(J) <= 0) or np.any(np.diff(cols) <= 0):
                raise RecoveryRequired("invalid principal coordinates")
            I = np.setdiff1d(np.arange(d), J, assume_unique=True)
            q = len(I)
            a, b = (q * (q + 1) // 2, q * (q + 1) // 2 + q * r)
            II = _complete(np.empty((q, q), _F64), arr[:a], I, asym)
            G[np.ix_(I, I)] = II
            _, cross, square = _cross_predict(X, Y, (J, cols), II)
            IJ = _xor(cross, arr[a:b].reshape(q, r)).view(_F64)
            JI = IJ.T if asym is None else _xor(IJ.T, asym[np.ix_(J, I)]).view(_F64)
            G[np.ix_(I, J)], G[np.ix_(J, I)] = (IJ, JI)
            vals = _xor(square(JI)[_tri(r)], arr[b:h])
            G[np.ix_(J, J)] = _complete(np.empty((r, r), _F64), vals, J, asym)
            F = _xor(u[0] - G @ w[0], bias).view(_F64)
        if _digest(i, G, F) != digest or not np.isfinite(G).all() or (not np.isfinite(F).all()):
            raise RecoveryRequired("coefficient digest or finiteness check failed")
        return (G, F, digest)
    except (
        ValueError,
        IndexError,
        struct.error,
        zlib.error,
        la.LinAlgError,
        la.LinAlgWarning,
        FloatingPointError,
    ) as exc:
        raise RecoveryRequired("undecodable affine packet") from exc


class ExactBank:
    guard = False
    response = Maps.response
    bound_bytes = 0
    client_bytes = 0
    bits = 64
    variant = "Exact"

    def __init__(self, data, path, updates, coefficients, *, history=True):
        self.C = c = int(data.C)
        self.n, self.d = n, d = (int(data.X.shape[0]), int(path.shape[1]))
        self.device = path.device
        self._tensor_keys = {}
        self.seen = set()
        self._digests = {}
        rows = np.asarray(data.rows)
        if (
            not (2 <= c and 1 <= d <= 65519)
            or coefficients is None
            or rows.ndim != 2
            or (not rows.size)
            or (rows.min() < 0)
            or (rows.max() >= n)
            or (path.shape != (len(rows) + 1, d, c))
            or (updates.shape != (*rows.shape, d, c))
            or (coefficients[0].shape != (n, d, d))
            or (coefficients[1].shape != (n, d, c))
            or any((x.dtype != torch.float64 for x in (path, updates, *coefficients)))
        ):
            raise RecoveryRequired("unsupported affine codec input")
        self.seen.update(map(int, np.unique(rows)))
        self.client_peak = int(16 * rows.size * d * c) if history else 0
        self.upload_bytes = self.download_bytes = 0
        self.server_bytes = 8 * n * (d * d + d * c) + 36 * len(self.seen)
        ids = sorted(self.seen)
        idx = torch.as_tensor(ids, device=path.device, dtype=torch.long)
        g, f = [v.detach().index_select(0, idx).cpu().contiguous().numpy() for v in coefficients]
        if history:
            w, u = [v.detach().cpu().numpy() for v in (path, updates)]
        else:
            wi = ui = np.empty((0, d, c), _F64)
        G, F = (np.zeros((n, d, d), _F64), np.zeros((n, d, c), _F64))
        modes = Counter()
        ranks = []
        direct_legacy = compressed = asymmetric = single_peak = 0
        for pos, i in enumerate(ids):
            if history:
                t, k = np.where(rows == i)
                wi, ui = (w[t], u[t, k])
                single_peak = max(single_peak, 16 * len(t) * d * c)
            _, dn = _wire(b"", i, 64)
            message, matched, r = _client_encode(i, wi, ui, g[pos], f[pos], history=history)
            packet, up = _wire(message, i, 64)
            self.download_bytes += dn
            self.upload_bytes += up
            G[i], F[i], self._digests[i] = _server_decode(i, wi, ui, packet)
            if not np.array_equal(G[i].view(_U64), g[pos].view(_U64)) or not np.array_equal(
                F[i].view(_U64), f[pos].view(_U64)
            ):
                raise RecoveryRequired("binary64 coefficient mismatch")
            flags = packet[0]
            mode = "history" if flags & _HISTORY else "direct"
            modes[mode + ("_zip" if flags & _ZIP else "_raw")] += 1
            ranks.append(r)
            asymmetric += int(bool(flags & _ASYM))
            direct_legacy += 40 + 8 * (d * c + (d * d if flags & _ASYM else d * (d + 1) // 2))
            compressed += 40 + matched
        self.G, self.F = [torch.as_tensor(x, device=self.device) for x in (G, F)]
        self.prep_bytes = self.upload_bytes + self.download_bytes
        if self.prep_bytes > compressed or not self.verify(ids):
            raise RecoveryRequired("staged affine bank failed verification")
        hist = modes["history_zip"] + modes["history_raw"]
        self.stats = dict(
            codec_version="principal-xor-v1" if history else "direct-xor-v1",
            contributors=len(ids),
            adaptive_bytes=self.prep_bytes,
            direct64_bytes=direct_legacy,
            compressed_direct64_bytes=compressed,
            upload_bytes=self.upload_bytes,
            download_bytes=self.download_bytes,
            history_clients=hist,
            direct_clients=len(ids) - hist,
            asymmetric_clients=asymmetric,
            rank_min=min(ranks),
            rank_max=max(ranks),
            rank_mean=float(np.mean(ranks)),
            ranks=ranks,
            mode_counts=dict(modes),
            client_history_peak=self.client_peak,
            single_client_history_peak=single_peak,
            server_bytes=self.server_bytes,
            client_bytes=self.client_bytes,
            prep_verified=True,
        )

    def verify(self, ids):
        try:
            selected = sorted(set(map(operator.index, ids)))
            if not selected:
                return True
            if (
                not self.seen.issuperset(selected)
                or self.G.shape != (self.n, self.d, self.d)
                or self.F.shape != (self.n, self.d, self.C)
                or any((x.device != self.device or x.dtype != torch.float64 for x in (self.G, self.F)))
            ):
                return False
            ix = torch.as_tensor(selected, device=self.device, dtype=torch.long)
            g, f = [x.detach().index_select(0, ix).cpu().numpy() for x in (self.G, self.F)]
            return all(
                (_digest(i, G, F) == self._digests.get(i) for i, G, F in zip(selected, g, f, strict=True))
            )
        except (ValueError, TypeError, IndexError, AttributeError, OverflowError):
            return False
