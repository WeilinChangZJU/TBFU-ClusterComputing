from __future__ import annotations
import math
import numpy as np
from scipy.linalg import cholesky, norm, solve_triangular, svdvals


def up(x):
    return math.nextafter(float(x) * (1 + 1e-10) + 1e-250, math.inf)


def op(A):
    if A.size == 0:
        return 0.0
    z = np.abs(A)
    return up(math.sqrt(z.sum(0).max()) * math.sqrt(z.sum(1).max()))


def fro(A):
    return up(norm(A.ravel(), check_finite=False))


def spectral(A):
    return float(svdvals(A)[0])


class Propagation:
    def __init__(self, model, bank):
        self.bank = bank
        self.N, self.d = (bank.n, bank.d)
        self.P = model.P.detach().cpu().numpy()
        self.shift = model.L0.detach().cpu().numpy()
        self.p = op(self.P)
        self.shift_norm = op(self.shift)
        self.rate = model.alpha
        self.healthy = (
            self.N <= 800
            and self.d <= 129
            and (bank.C <= 100)
            and (model.rule == "MeanPub")
            and bank.guard
            and (self.P.dtype == self.shift.dtype == np.float64)
            and np.isfinite(self.P).all()
            and np.isfinite(self.shift).all()
        )
        self.cache = {}
        self.weighted_cache = {}
        self.diagnostics = {}
        self.L = None
        self.logistic = bank.C == 1
        self.bank_rows = model.data.rows
        if self.healthy and (not self.logistic):
            self.healthy = (
                bank.G_cpu.dtype == bank.F_cpu.dtype == np.float64
                and np.isfinite(bank.G_cpu).all()
                and np.isfinite(bank.F_cpu).all()
                and np.isfinite(bank.bounds).all()
                and np.all(bank.bounds >= 0)
            )
        if self.healthy and (not self.logistic):
            self.h0 = np.asarray([op(A) for A in bank.G_cpu])
            self.response = self.h0 + bank.bounds[:, 0]
            self.bias = np.linalg.norm(bank.F_cpu, axis=(1, 2)) + bank.bounds[:, 1]
            self.cache_lip = np.array([op(a + self.shift) for a in bank.G_cpu])
            self.cache_lip += bank.bounds[:, 0] + 1e-10 * (1 + self.shift_norm + self.h0)
        self.clear()

    def clear(self):
        self.active = set()
        self.e = 0.0
        self.cache_max = 0.0
        self.b = np.zeros(self.N)

    def _rho(self, ids, alpha):
        key = (tuple(ids), alpha)
        if key in self.cache:
            return self.cache[key]
        avg = self.bank.G_cpu[ids].mean(0)
        err = 1e-10 * (1 + alpha * fro(self.P) * np.linalg.norm(self.bank.G_cpu[ids], axis=(1, 2)).mean())
        rho = op(np.eye(self.d) + alpha * self.P @ avg) + err
        rho = up(rho + alpha * self.p * self.bank.bounds[ids, 0].mean())
        self.cache[key] = rho
        return rho

    def _phi(self, ids, z, znorm):
        vals = []
        for i in ids:
            a, b, c, h, nv = self.bank.bounds[i]
            diff = z - self.bank.anchor_cpu[i]
            t = fro(diff)
            out = fro(self.bank.vectors[i].T @ diff)
            out += 1e-10 * (1 + t + znorm + fro(self.bank.anchor_cpu[i]))
            vals.append(up(min(a * znorm + b, a * nv * out + c * t + h)))
        return np.asarray(vals)

    def _recenter(self, ids, z, r, record):
        v, q = record
        if (
            q.shape != (len(ids),)
            or v.shape != z.shape
            or np.any(q < 0)
            or (not np.isfinite(q).all())
            or (not np.isfinite(v).all())
        ):
            raise ValueError("invalid Offset8 envelope")
        vr = fro(v)
        diff = z - v
        gap = fro(diff)
        padding = 1e-10 * (1 + gap + r + vr)
        vals = []
        for i, qe in zip(ids, q):
            a, _, c, _, nv = self.bank.bounds[i]
            out = fro(self.bank.vectors[i].T @ diff) + padding
            xi = up(1e-10 * (1 + (self.response[i] + self.h0[i]) * vr + 2 * self.bias[i]))
            local = min(a * gap, a * nv * out + c * gap)
            vals.append(up(local + qe + xi))
        return np.asarray(vals)

    def _metric(self):
        if self.L is not None:
            return
        L = cholesky(0.5 * (self.P + self.P.T), lower=True)
        Li = solve_triangular(L, np.eye(self.d), lower=True)
        R = Li @ self.P
        self.convert = spectral(L)
        self.inverse = spectral(Li)
        self.transport = spectral(R @ Li.T)
        self.left = spectral(R)
        self.R = R
        self.weighted_lip = {}
        self.L = L

    def _weighted(self, ids, alpha):
        self._metric()
        key = (tuple(ids), alpha)
        L = self.L
        if key not in self.weighted_cache:
            A = self.bank.G_cpu[ids].mean(0)
            nominal = spectral(np.eye(self.d) + alpha * self.R @ A @ L)
            perturb = alpha * self.left * self.convert * self.bank.bounds[ids, 0].mean()
            self.weighted_cache[key] = nominal + perturb
        for i in ids:
            if i not in self.weighted_lip:
                A = L.T @ (self.bank.G_cpu[i] + self.shift) @ L
                self.weighted_lip[i] = spectral(A) + self.bank.bounds[i, 0] * self.convert**2
        return (self.weighted_cache[key], np.asarray([self.weighted_lip[i] for i in ids]))

    def evaluate(self, trajectory, *, diagnostics=True):
        self.clear()
        self.diagnostics = result = dict(
            legacy_radius=None,
            legacy_status="skipped",
            offset_radius=None,
            offset_status="skipped",
            weighted_radius=None,
            weighted_status="skipped",
            offset_visits=0,
            offset_tightened=0,
            weighted_convert=None,
        )
        if not self.healthy:
            result["offset_status"] = "unverified_configuration"
            return (None, False, "unverified_configuration")
        weights = trajectory.states_cpu()
        if weights.dtype != np.float64 or not np.isfinite(weights).all():
            result["offset_status"] = "invalid_trajectory"
            return (None, False, "invalid_trajectory")
        terms = {} if diagnostics else None
        reply = self._run(trajectory, weights, "offset", terms)
        result.update(offset_radius=reply[0], offset_status=reply[2])
        if not diagnostics:
            return reply
        state = (self.active, self.b, self.e, self.cache_max)
        if result["offset_visits"] and (not self.logistic):
            legacy = self._run(trajectory, weights, "legacy", terms)
        else:
            legacy = reply
        result.update(legacy_radius=legacy[0], legacy_status=legacy[2])
        if self.logistic:
            result["weighted_status"] = "inapplicable_logistic"
        else:
            try:
                self._metric()
                weighted = self._run(trajectory, weights, "weighted", terms)
                result.update(
                    weighted_radius=weighted[0], weighted_status=weighted[2], weighted_convert=self.convert
                )
            except (ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError):
                result["weighted_status"] = "metric_unavailable"
        self.active, self.b, self.e, self.cache_max = state
        return reply

    def _run(self, trajectory, weights, mode, terms):
        self.clear()
        metric = mode == "weighted"
        rec = getattr(trajectory, "offset_bounds", {})
        for t, (ids, offset, reset) in enumerate(trajectory.events):
            if reset:
                self.b.fill(0)
                self.active.clear()
                self.cache_max = 0.0
            if not ids:
                continue
            m, h = (len(ids), len(self.active))
            if m > 40 or len(set(ids)) != m or any((i not in self.bank.seen for i in ids)):
                return (None, False, "unverified_cohort")
            if np.any(offset < 0) or not np.isfinite(offset).all():
                return (None, False, "invalid_offset")
            hits = len(self.active.intersection(ids))
            beta = np.zeros(self.N)
            if h:
                beta[list(self.active)] = hits / (h * m)
                for i in ids:
                    if i in self.active:
                        beta[i] = (hits - h) / (m * h)
            old = up(np.abs(beta) @ self.b)
            z = weights[t]
            r = fro(z)
            alpha = self.rate(t)
            if not math.isfinite(alpha) or alpha < 0:
                return (None, False, "invalid_step")
            if self.logistic:
                ix = self.bank.keys(t if t < len(self.bank_rows) else None, ids)
                d = np.linalg.norm(self.bank.centers_cpu[ix] - z, axis=(1, 2))
                phi = self.bank.eta * (self.bank.kappa[ix] * d + 0.5 * self.bank.K[ix] * d**2) + offset
                lips = self.bank.log_lips[ids]
                rho = 1 + alpha * self.p * lips.mean()
                lip = lips + self.shift_norm
                xiw = xip = 0.0
            else:
                if terms is not None and t in terms:
                    additive, tight = terms[t]
                else:
                    additive = self._phi(ids, z, r) + offset
                    tight = additive
                    if t in rec:
                        try:
                            tight = np.minimum(additive, self._recenter(ids, z, r, rec[t]))
                        except (ValueError, TypeError, AttributeError):
                            return (None, False, "invalid_offset_envelope")
                        if mode == "offset":
                            self.diagnostics["offset_visits"] += m
                            self.diagnostics["offset_tightened"] += int(np.sum(tight < additive))
                    if terms is not None:
                        terms[t] = (additive, tight)
                phi = additive if mode == "legacy" else tight
                if metric:
                    rho, lip = self._weighted(ids, alpha)
                else:
                    rho, lip = (self._rho(ids, alpha), self.cache_lip[ids])
                euclidean = (self.convert if metric else 1.0) * self.e
                M = (self.response[ids].max() + self.shift_norm) * (r + euclidean)
                M += self.bias[ids].max() + float(np.max(offset, initial=0))
                xip = up(1e-10 * (1 + M))
                xiw = up(1e-10 * (1 + r + euclidean + alpha * self.p * (M + 2 * self.cache_max)))
                self.cache_max = max(self.cache_max, up(M + xip))
            e_old = self.e
            if metric:
                phi = self.convert * phi
                xip *= self.convert
                xiw *= self.inverse
            p = self.transport if metric else self.p
            self.e = up(rho * e_old + alpha * p * (up(phi.mean()) + old) + xiw)
            self.b[ids] = (lip * e_old + phi + xip) * (1 + 1e-10) + 1e-250
            self.active.update(ids)
            if max(self.e, self.b.max(), self.cache_max) > 1e120:
                return (None, False, "radius_exceeds_numeric_range")
        radius = self.e * self.convert if metric else self.e
        if not math.isfinite(radius) or not np.isfinite(self.b).all():
            return (None, False, "nonfinite")
        if metric:
            return (radius, False, "svd_diagnostic_only")
        if self.logistic:
            return (self.e, False, "unverified_sigmoid_rounding")
        return (self.e, True, "binary64_affine_conditional")
