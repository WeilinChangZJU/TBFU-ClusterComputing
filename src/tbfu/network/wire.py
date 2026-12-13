import torch
from torch.nn.functional import pad

P = 268650
SIZE = P * 4
FRAME = 4


def low_length(bits):
    assert bits in (4, 8)
    return FRAME + 4 * ((P + 63) // 64) + (bits * P + 7) // 8


def low(x, old, bits):
    assert bits in (4, 8) and x.shape == old.shape and (x.shape[-1] == P)
    a = x - old
    a = pad(a, (0, -P % 64)).reshape(*a.shape[:-1], -1, 64)
    limit = (1 << bits - 1) - 1
    s = a.abs().amax(-1, keepdim=True) / limit
    scale = torch.where(s == 0, 1.0, s)
    q = (a / scale).round().clamp_(-limit, limit).to(torch.int8)
    return old + (q.float() * scale).flatten(-2)[..., :P]


def exact(x, old):
    assert x.shape == old.shape and x.shape[-1] == P and (x.dtype == old.dtype == torch.float32)
    u, v = (x.view(torch.int32), old.view(torch.int32))
    r = torch.bitwise_xor(u, v)
    tags = torch.where(r >> 24 != 0, 32, torch.where(r >> 20 != 0, 24, torch.where(r >> 16 != 0, 20, 16)))
    nb = (tags.sum(-1, dtype=torch.int32) + 7) // 8 + (P * 2 + 7) // 8
    length = torch.where(r.any(-1), nb.clamp_max(SIZE), 0) + FRAME
    return ((r ^ v).view(torch.float32), length)
