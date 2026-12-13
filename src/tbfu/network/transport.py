import torch
from .core import P
from .wire import low_length, SIZE, FRAME

FULL = SIZE + FRAME
PACK = low_length(4)


def retained(plan, t, c):
    return tuple((i for i in plan[t] if i != c))


def select(U, t, row, ids):
    return U[t] if ids == row else U[t, [row.index(i) for i in ids]]


def q(u, z):
    nu = P["nu"]
    d = torch.linalg.vector_norm(u - z, dim=1, dtype=torch.float64)
    return nu / torch.sqrt(nu * nu + d.square())


def ratio_update(w, u, new, ix):
    m = len(u)
    k = len(new)
    a = m / k
    sampled = u[ix]
    z = 0.5 * (u.mean(0) + (new - sampled).mean(0))
    for j in range(5):
        q0 = q(u, z)
        q1 = q(new, z)
        q2 = q0[ix]
        den = m + q0.sum() + a * (q1.sum() - q2.sum())
        num = q0.float() @ u + a * (q1.float() @ new - q2.float() @ sampled)
        z = num / den.float()
    return w + 2 * z
