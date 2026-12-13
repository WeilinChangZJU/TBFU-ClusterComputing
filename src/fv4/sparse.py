from __future__ import annotations
import numpy as np
import torch
from .core import _wire


class SparseBank:
    guard = False
    C = 1

    def __init__(self, model):
        x = model.x
        if x.ndim != 3 or x.dtype != torch.float64 or getattr(model.data, "C", 1) != 1:
            raise ValueError("sparse replay requires an unpenalized binary64 logistic head")
        N, self.n, self.d = x.shape
        if model.N != N or min(self.n, self.d) < 1:
            raise ValueError("invalid logistic feature dimensions")
        ids = np.unique(np.asarray(model.data.rows, dtype=np.int64))
        if not len(ids) or ids[0] < 0 or ids[-1] >= N:
            raise ValueError("invalid contributing clients")
        self.seen = set(ids.tolist())
        self._tensor_keys = {}
        self._source_id = id(x)
        clients = torch.as_tensor(ids, dtype=torch.long, device=x.device)
        values = x.index_select(0, clients)
        if not torch.isfinite(values).all():
            raise ValueError("nonfinite client features")
        support = (values.view(torch.int64) & 9223372036854775807).ne(0).any(dim=1)
        packed = np.packbits(support.cpu().numpy(), axis=1, bitorder="little")
        width = (self.d + 7) // 8
        self.download_bytes = self.upload_bytes = 0
        recv = np.empty_like(packed)
        for j, i in enumerate(ids.tolist()):
            _, down = _wire(b"", i, 1)
            payload, up = _wire(packed[j].tobytes(), i, 1)
            recv[j] = np.frombuffer(payload, dtype=np.uint8)
            self.download_bytes += down
            self.upload_bytes += up
        self.prep_bytes = self.download_bytes + self.upload_bytes
        if self.prep_bytes != len(ids) * (40 + width):
            raise ValueError("invalid support frame length")
        self.server_bytes = self.client_bytes = len(ids) * width
        self.client_peak = self.client_bytes
        self._packed = np.zeros((N, width), dtype=np.uint8)
        self._packed[ids] = recv
        self._packed.setflags(write=False)
        decoded = np.unpackbits(recv, axis=1, count=self.d, bitorder="little")
        words = np.zeros((N, self.d, 1), np.int64)
        words[ids, :, 0] = np.where(decoded, np.int64(-1), np.iinfo(np.int64).min)
        self._words = torch.as_tensor(words, device=x.device)
        counts = decoded.sum(axis=1, dtype=np.int64)
        pairs = 2 * (20 + 8 * counts + (self.d - counts + 7) // 8)
        self._prices = dict(zip(ids.tolist(), pairs.tolist(), strict=True))
        self.stats = dict(
            sparse_contributors=ids.tolist(),
            sparse_active=counts.tolist(),
            sparse_pair_bytes=pairs.tolist(),
            sparse_width=self.d,
            sparse_mask_bytes=width,
            sparse_expanded_bytes=self._words.numel() * 8,
            sparse_signs="one_bit_per_omitted_coordinate_each_way",
        )

    def verify(self, ids):
        ids = tuple(ids)
        if not ids:
            return True
        if not self.seen.issuperset(ids) or not self._prices.keys() >= set(ids):
            return False
        ix = np.asarray(ids, dtype=np.int64)
        act = np.unpackbits(self._packed[ix], axis=1, bitorder="little")
        if act[:, self.d :].any():
            return False
        act = act[:, : self.d]
        h = act.sum(1, dtype=np.int64)
        prices = np.fromiter(map(self._prices.__getitem__, ids), dtype=np.int64, count=len(ids))
        if not np.array_equal(prices, 2 * (20 + 8 * h + (self.d - h + 7) // 8)):
            return False
        expanded = np.where(act, np.int64(-1), np.iinfo(np.int64).min)
        dev = self._words.device
        rows = torch.as_tensor(ix, device=dev)
        return torch.equal(self._words.index_select(0, rows)[..., 0], torch.as_tensor(expanded, device=dev))

    def charge(self, row):
        return sum(map(self._prices.__getitem__, row))

    @staticmethod
    def _transmit(tensor, words):
        return torch.bitwise_and(tensor.view(torch.int64), words).view(torch.float64)

    def client(self, model, row, w):
        if len(row) == 0:
            return w.new_empty((0, self.d, 1))
        if id(model.x) != self._source_id or not self.seen.issuperset(row):
            raise ValueError("changed feature source or client lacks a support mask")
        if w.shape != (self.d, 1) or w.dtype != torch.float64:
            raise ValueError("invalid logistic input")
        ix = model.idx(row)
        mask = self._words.index_select(0, ix)
        local = self._transmit(w.unsqueeze(0), mask)
        x = model.x.index_select(0, ix)
        y = model.y.index_select(0, ix)
        if y.ndim == 2:
            y = y.unsqueeze(-1).to(x)
        response = model.eta / self.n * (x.mT @ (y - (x @ local).sigmoid()))
        return self._transmit(response, mask)


def _selftest():
    from types import SimpleNamespace
    from .fix_train import Training

    gen = torch.Generator(device="cpu").manual_seed(17303)
    N, n, d = (7, 19, 109)
    x = torch.randn(N, n, d, generator=gen, dtype=torch.float64, device="cpu")
    x[:, :, -1] = 1.0
    for i in range(N - 1):
        x[i, :, i * 13 : 108] = -0.0 if i % 2 else 0.0
    x[3, 2, 101] = torch.finfo(torch.float64).tiny
    data = SimpleNamespace(
        X=x,
        X0=x[-1],
        y=torch.randint(2, (N, n), generator=gen),
        C=1,
        eta=0.03,
        rows=np.array([[6, 0, 2], [5, 4, 3], [0, 6, 4]]),
    )
    ctx = SimpleNamespace(
        task="Adult", K=3, rounds=3, config={"fixed": {"tasks": [{"task": "Adult", "g": 16}]}}
    )
    m = Training(ctx, data)
    bank = SparseBank(m)
    assert bank.seen == {0, 2, 3, 4, 5, 6}
    assert bank.verify(bank.seen) and bank.verify([]) and (not bank.verify([1]))
    bank._words[0, 1, 0] ^= 1
    assert not bank.verify({0, 3}) and bank.verify([6])
    bank._words[0, 1, 0] ^= 1
    assert bank.verify(bank.seen)
    assert bank.prep_bytes == 6 * (40 + 14)
    assert bank.client_bytes == bank.server_bytes == 6 * 14
    assert bank.charge([]) == 0
    assert bank.charge([6]) == 2 * (20 + 8 * d)
    assert bank.charge([0]) == 2 * (20 + 8 + 14)

    def equal(a, b):
        return torch.equal(a.view(torch.int64), b.view(torch.int64))

    def packed_test(a, i):
        keep = x[i].ne(0).any(dim=0).numpy()
        src = a[:, 0].numpy()
        values = src[keep].tobytes()
        signs = np.packbits(np.signbit(src[~keep]), bitorder="little").tobytes()
        assert 2 * (20 + len(values) + len(signs)) == bank.charge([i])
        dest = np.zeros(d, dtype=np.float64)
        dest[keep] = np.frombuffer(values, dtype=np.float64)
        signmask = np.unpackbits(
            np.frombuffer(signs, dtype=np.uint8), bitorder="little", count=int((~keep).sum())
        )
        dest[~keep] = np.where(signmask, -0.0, 0.0)
        return torch.from_numpy(dest[:, None])

    a, b = (m.zero(), m.zero())
    for t, row in enumerate([[6, 0, 2], [3, 0], [4], [], [0, 6, 5], [5, 4, 3, 2, 0]] * 10):
        u, v = (m.client(row, a.W), bank.client(m, row, b.W))
        assert equal(u, v)
        for j, i in enumerate(row):
            assert equal(packed_test(a.W, i), bank._transmit(a.W, bank._words[i]))
            assert equal(packed_test(u[j], i), v[j])
        m.step_once(a, t, row, u, reset=t % 11 == 3)
        m.step_once(b, t, row, v, reset=t % 11 == 3)
        assert equal(a.W, b.W) and equal(a.cache, b.cache) and (a.seen == b.seen)
    try:
        bank.client(m, [1], a.W)
    except ValueError:
        pass
    else:
        raise AssertionError("unprepared client accepted")
    print("PASS: 60 CPU rounds, frame packing, signed zeros, responses and full state")


if __name__ == "__main__":
    _selftest()
