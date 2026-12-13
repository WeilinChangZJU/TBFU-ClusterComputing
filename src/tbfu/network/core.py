import torch
from torch.nn import functional as F
from tbfu.config import seed, tensor_hash
from tbfu.local import model_for, Local
from fv4.plan import readcfg

settings = readcfg()["network"]
P = dict(
    task=settings["task"],
    batch=settings["batch"],
    lr=settings["eta"],
    nu=settings["nu"],
    public=settings["calibration_seed"],
    sifu_grid={"recover": settings["sifu_public_grid"]["recovery"]},
)


def nrm(w):
    return float(torch.linalg.vector_norm(w.double()))


def net(s):
    row = dict(task=P["task"], network="standard", seed=str(s), parameters="268650", batch=str(P["batch"]))
    loc = Local(model_for(row), row, P["lr"])
    assert all((v.requires_grad for v in loc.model.parameters())) and loc.d == 268650
    return loc


class Batches:
    def __init__(self, loc, s, X, Y, T):
        self.loc = loc
        self.s = s
        self.X = X
        self.Y = Y
        self.count = 0
        self.blocked = -1
        assert X.shape[:2] == Y.shape and X.is_cuda and Y.is_cuda and (X.dtype == torch.float32)
        g = torch.Generator().manual_seed(seed("h04.batches", s))
        ix = torch.randint(
            len(X[0]), (T + max(P["sifu_grid"]["recover"]) + 1, len(X), P["batch"]), generator=g
        )
        self.fingerprint = tensor_hash(ix)
        self.ids = ix.to(device=X.device)
        self.gradient = torch.func.vmap(loc.lossgrad, in_dims=(None, 0, 0))

    def data(self, ids, t):
        assert (
            len(ids) == len(set(ids)) > 0
            and self.blocked not in ids
            and (min(ids) >= 0)
            and (max(ids) < len(self.X))
        )
        i = torch.tensor(ids, device=self.X.device)
        j = self.ids[t].index_select(0, i)
        self.count += len(ids)
        return (self.X[i[:, None], j], self.Y[i[:, None], j])

    def __call__(self, w, ids, t):
        x, y = self.data(ids, t)
        return -self.loc.lr * self.gradient(w, x, y)

    def hvp(self, w, h, ids, t):
        x, y = self.data(ids, t)
        return -self.loc.lr * torch.func.jvp(lambda a: self.gradient(a, x, y), (w,), (h,))[1]


def root(w, u, logs=False):
    nu = P["nu"]
    m = len(u)
    z = 0.5 * u.mean(0)
    for _ in range(5):
        q = nu / torch.sqrt(nu * nu + torch.linalg.vector_norm(u - z, dim=1, dtype=torch.float64).square())
        z = q.float() @ u / (m + q.sum()).float()
    v = w + 2 * z
    if not logs:
        return v
    z = 0.5 * (v.double() - w.double())
    a = torch.linalg.vector_norm(u.double() - z, dim=1)
    q = nu / torch.sqrt(nu * nu + a.square())
    residual = (z.double() * (m + q.sum()) - q @ u.double()) / m
    return (v, residual.norm(), a.max())


def train(loc, b, plan, robust, *, drop=None, save=False, init=None, trajectory=False):
    w = loc.theta.clone() if init is None else init.clone()
    log = w.new_empty(len(plan), 20, len(w)) if save else None
    path = w.new_empty(len(plan) + 1, len(w)) if save or trajectory else None
    if path is not None:
        path[0] = w
    assert drop is None or b.blocked == drop
    for t, ids in enumerate(plan):
        ids = tuple((i for i in ids if i != drop))
        u = b(w, ids, t)
        if save:
            log[t] = u
        w = root(w, u) if robust else w + u.mean(0)
        if path is not None:
            path[t + 1] = w
    if not torch.isfinite(w).all():
        raise ArithmeticError("nonfinite")
    return (w, path, log)


def predict(loc, w, X):
    pars = loc.params(w)
    return torch.cat([torch.func.functional_call(loc.model, pars, (v,)) for v in X.split(256)]).double()


def quality(scores, val, c=-999, ref=None):
    _, y, owners = val
    keep = owners != c
    z = scores[keep]
    labels = y[keep]
    acc = z.argmax(1) == labels
    v = dict(n=len(labels), acc=float(acc.double().mean()), loss=float(F.cross_entropy(z, labels)))
    if ref is not None:
        target = ref[keep]
        diff = (z.softmax(-1) - target.softmax(-1)).abs().amax(1)
        v.update(gap=float(diff.mean()), flip=float((z.argmax(-1) != target.argmax(-1)).double().mean()))
    return v
