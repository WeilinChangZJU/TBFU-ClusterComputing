from __future__ import annotations
from pathlib import Path
import os, hashlib, time, json, math, collections
from datetime import datetime, timezone, timedelta
import numpy as np
import torch
from torch.nn import functional as F

TZ = timezone(timedelta(hours=8))


def now():
    return datetime.now(TZ).isoformat(timespec="seconds")


def convert(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    if torch.is_tensor(x):
        return x.item() if x.numel() == 1 else x.detach().cpu().tolist()
    raise TypeError(type(x))


def dump(x):
    return json.dumps(
        x, allow_nan=False, default=convert, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def atomic(path, x):
    tmp = path.with_suffix(".pending")
    tmp.write_text(dump(x) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def stats(z, y, binary):
    if binary:
        logits = z[..., 0]
        pred = (logits >= 0).long()
        return (
            pred,
            F.binary_cross_entropy_with_logits(logits, y.double(), reduction="none"),
            logits.sigmoid()[:, None],
            logits.abs(),
        )
    top = z.topk(2, dim=1).values
    return (
        z.argmax(-1),
        0.5 * (z - F.one_hot(y, z.shape[-1])).square().sum(-1),
        z.softmax(-1),
        (top[:, 0] - top[:, 1]) / math.sqrt(2),
    )


def auc(pos, neg):
    if pos.numel() == 0 or neg.numel() == 0:
        return None
    n = neg.sort().values
    return float(
        (torch.searchsorted(n, pos).double() + torch.searchsorted(n, pos, right=True)).mean()
        / (2 * n.numel())
    )


class Context:
    def __init__(self, job, root, out, config):
        self.job = dict(job)
        self.__dict__.update(job)
        self.root, self.out, self.config = (root, out, config)
        self.counts = collections.Counter()
        self.methods = collections.defaultdict(set)
        self.file = (out / "rows.jsonl").open("x", encoding="utf8", buffering=65536)
        self.started = time.monotonic()
        self._tick = 0.0
        self.info = {}
        self.tick("initializing")

    def key(self, *keys):
        h = hashlib.sha256(dump(["FV2-v1", self.task, self.seed, *keys]).encode()).digest()
        return 1 + int.from_bytes(h[:8], "little") % (2**31 - 2)

    def rng(self, *keys):
        return np.random.default_rng(self.key(*keys))

    def emit(self, kind, **kw):
        if set(self.job).intersection(kw):
            raise ValueError("reserved fields " + str(set(self.job).intersection(kw)))
        if not kind:
            raise ValueError("empty kind")
        if kind == "request":
            for col in (
                "method",
                "client",
                "status",
                "branch",
                "chain",
                "step",
                "total_bytes",
                "request_bytes",
                "contacts",
            ):
                if col not in kw:
                    raise ValueError("missing " + col)
            if not (kw["total_bytes"] >= kw["request_bytes"] >= 0 and kw["contacts"] >= 0):
                raise ValueError("accounting mismatch")
        self.counts[kind] += 1
        self.methods[kind].add(kw.get("method", ""))
        if kind == "check" and kw.get("method") == "partition":
            self.info = kw
        self.file.write(dump(dict(**self.job, kind=kind, **kw)) + "\n")
        if time.monotonic() - self._tick >= 12:
            self.tick(kind + " " + str(kw.get("method", "")))

    def tick(self, text):
        self.file.flush()
        self._tick = time.monotonic()
        atomic(
            self.out / "progress.json",
            dict(
                at=now(),
                pid=os.getpid(),
                elapsed=self._tick - self.started,
                note=str(text),
                counts=self.counts,
            ),
        )

    def close(self):
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()

    @torch.no_grad()
    def score(self, W, ref, data, removed, scale, *, members=False, tau=0.001):
        if W.shape != ref.shape or W.ndim != 2 or (not W.is_cuda) or (not ref.is_cuda):
            raise ValueError("metrics need paired CUDA matrices")
        deleted = list(map(int, removed))
        if len(set(deleted)) != len(deleted) or not all((0 <= i < self.N for i in deleted)):
            raise ValueError("withdrawal identity")
        mask = torch.ones(self.N, device=W.device, dtype=torch.bool)
        mask[deleted] = False
        keep = mask[data.owner]
        x = data.Xtest[keep]
        y = data.ytest[keep]
        if len(y) == 0:
            raise ValueError("empty held set")
        z = x @ W
        zs = x @ ref
        a, l, p, _ = stats(z, y, data.C == 1)
        b, ll, pp, margin = stats(zs, y, data.C == 1)
        e = torch.linalg.vector_norm(W - ref)
        prob = (p - pp).abs().amax(-1)
        norms = x.norm(dim=1)
        limit = float(scale) * float(tau)
        if not math.isfinite(limit) or limit < 0:
            raise ValueError("invalid scale")
        aa = (a == y).double().mean()
        bb = (b == y).double().mean()
        delta_score = (z - zs).norm(dim=1)
        cert = margin > norms * e
        if ((a != b) & (margin > norms * e + 1e-10)).any():
            raise ValueError("margin violation")

        def mean(x):
            return x.double().mean()

        vals = torch.stack(
            [
                e,
                aa,
                l.mean(),
                mean(a != b),
                prob.mean(),
                prob.max(),
                l.mean() - ll.mean(),
                aa - bb,
                bb,
                mean(cert),
                ll.mean(),
                delta_score.max(),
                norms.max(),
                mean(margin > limit * norms),
                mean((a != b) & (margin > limit * norms)),
            ]
        )
        if not torch.isfinite(vals).all():
            raise ValueError("nonfinite evaluation")
        fields = "distance acc loss flips prob_gap prob_max loss_gap acc_gap ref_acc stable_margin ref_loss score_max feature_max margin_at_delta flips_above_delta".split()
        res = dict(zip(fields, vals.tolist(), strict=True))
        res.update(
            n_eval=len(y),
            scale=float(scale),
            delta=limit,
            ratio=res["distance"] / limit if limit else None,
            inside=res["distance"] <= limit,
        )
        if limit:
            bins = torch.bucketize(
                margin / (norms * limit), margin.new_tensor([0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0])
            )
            hist = F.one_hot(bins, 8)
            res.update(margin_hist=hist.sum(0).tolist(), flip_hist=(hist * (a != b)[:, None]).sum(0).tolist())
        if members and len(deleted) == 1:
            i = deleted[0]
            m = data.owner == i
            yy = data.ytest[m]
            other = data.Xtest[m]
            nclass = 2 if data.C == 1 else data.C
            target = data.y[i].cpu().numpy()
            comparison = yy.cpu().numpy()
            g = self.rng("member-matching", self.N, i)
            ip = []
            ineg = []
            for k in range(nclass):
                pos = g.permutation(np.flatnonzero(target == k))
                neg = g.permutation(np.flatnonzero(comparison == k))
                cnt = min(len(pos), len(neg))
                ip.extend(pos[:cnt])
                ineg.extend(neg[:cnt])
            res.update(member_pairs=len(ip), unmatched_classes=nclass - len(set(target[ip].tolist())))
            for name, model in [("member_auc", W), ("ref_member_auc", ref)]:
                if ip:
                    pos = -stats(data.X[i, ip] @ model, data.y[i, ip], data.C == 1)[1]
                    neg = -stats(other[ineg] @ model, yy[ineg], data.C == 1)[1]
                    res[name] = auc(pos, neg)
                else:
                    res[name] = None
        return res
