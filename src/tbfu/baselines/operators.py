import math, torch
from torch import nn
from torch.nn import functional as F


def _renorm(projected, original):
    pn = projected.norm(dim=-1, keepdim=True)
    n = original.norm(dim=-1, keepdim=True)
    if torch.any((n > 0) & (pn <= 1e-10 * n)):
        raise ArithmeticError("FedOSD near-zero projection, cannot restore length")
    return projected * (n / pn.masked_fill(n == 0, 1))


def osd_direction(gu, retained, source=False):
    if retained.ndim != 2 or retained.shape[0] < 1:
        raise ValueError("at least one retained gradient required")
    gram = retained @ retained.T
    if source:
        u, s, vh = torch.linalg.svd(gram, full_matrices=False)
        inv = vh.T * torch.where(s >= 1e-06, 1 / s, s) @ u.T
    else:
        inv = torch.linalg.pinv(gram, hermitian=True)
    g = gu - retained.T @ (inv @ (retained @ gu))
    return -_renorm(g, gu)


def osd_post(grads, shift, source=False):
    if shift.dot(shift) == 0:
        return grads.clone()
    dots = grads @ shift
    mask = torch.ones_like(dots, dtype=torch.bool) if source else dots > 0
    sub = grads[mask]
    out = grads.clone()
    out[mask] = _renorm(sub - (dots[mask] / shift.dot(shift))[:, None] * shift, sub)
    return out


def safe_direction(delta, normal, eps):
    if eps <= 0:
        raise ValueError("positive stabilization required")
    return delta - delta.dot(normal).clamp_min(0) / (normal.dot(normal) + eps) * normal


class Decoder(nn.Module):
    def __init__(self, shape, classes, latent, width):
        super().__init__()
        c, h, w = shape
        if h % 4 or w % 4 or width < 2:
            raise ValueError("use an image shape divisible by 4 and width >= 2")
        self.classes, self.latent = (classes, latent)
        self.layers = nn.Sequential(
            nn.Linear(latent + classes, width * (h // 4) * (w // 4)),
            nn.Unflatten(1, (width, h // 4, w // 4)),
            *[
                m
                for _ in range(2)
                for m in (
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(width, width, 3, padding=1),
                    nn.GroupNorm(math.gcd(width, 8), width),
                    nn.ReLU(),
                )
            ],
            nn.Conv2d(width, c, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z, labels):
        return self.layers(torch.cat((z, F.one_hot(labels, self.classes).to(z)), dim=1))


def tv_div(images1, images2, z1, z2, eps):
    im = torch.cat([images1, images2])
    tv = im.diff(dim=2).abs().sum() + im.diff(dim=3).abs().sum()
    dx = (images1 - images2).flatten(1).abs().sum(1)
    dz = (z1 - z2).abs().sum(1)
    if torch.any(dz == 0):
        raise ArithmeticError("FedCARE identical latent pair")
    return (tv, (dx / dz + eps).reciprocal().mean())
