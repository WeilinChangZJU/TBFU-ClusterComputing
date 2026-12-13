from __future__ import annotations
import math
import numpy as np
import torch
from torch.nn import functional as F
from tbfu.baselines.operators import Decoder, osd_direction, osd_post, safe_direction, tv_div
from .peers import digest, require

GEN_STEPS = 200
PROXY_BATCH = 32
FORGET = 100
REPAIR = 100
GAMMA = 0.01
EPS = 1e-08
DIVERSITY = 0.5
WIDTH = LATENT = 16
OSD_DECAY = 0.999


def _resize(device):
    x = (torch.arange(16, 240, dtype=torch.float64) + 0.5) / 8 - 0.5
    a = torch.arange(32, dtype=x.dtype)
    return (1 - (x[:, None] - a).abs()).clamp_min(0).to(device, dtype=torch.float32)


class FrozenFeatures:
    def __init__(self, p):
        from tbfu.datasets.raw import CACHE, read, sha
        from tbfu.datasets.encoder import WEIGHTS

        feat = CACHE / p.data.meta["transform"]
        device = p.device
        self.task = p.ctx.task
        self.mu, self.sd, self.axes = [
            torch.as_tensor(np.array(read(feat, k), copy=True), device=device, dtype=torch.float64)
            for k in ("mean", "scale", "axes")
        ]
        require((self.sd > 0).all() and self.axes.shape[1] + 1 == p.x.size(-1), "public image transform")
        self.shape = (1, 28, 28) if self.task == "FEMNIST" else (3, 32, 32)
        self.encoder = None
        if self.task != "FEMNIST":
            import torchvision as tv

            file = CACHE / "resnet18-f37072fd.pth"
            require(sha(file) == WEIGHTS, "frozen ResNet weights")
            model = tv.models.resnet18(weights=None)
            model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
            model.fc = torch.nn.Identity()
            self.encoder = model.eval().requires_grad_(False).to(device)
            spec = tv.models.ResNet18_Weights.IMAGENET1K_V1.transforms()
            require(spec.crop_size == [224] and spec.resize_size == [256], "ImageNet transform changed")
            self.resize = _resize(device)
            self.mean = torch.tensor(spec.mean, dtype=torch.float32, device=device)[None, :, None, None]
            self.std = torch.tensor(spec.std, dtype=torch.float32, device=device)[None, :, None, None]

    def __call__(self, images):
        if self.encoder is None:
            raw = images.flatten(1)
        else:
            x = self.resize @ images @ self.resize.T
            raw = self.encoder((x - self.mean) / self.std)
        z = ((raw.double() - self.mu) / self.sd @ self.axes).float().double()
        if self.task == "FEMNIST":
            z = z * (9.9 / z.norm(dim=1, keepdim=True).clamp_min(9.9))
        if self.task == "CIFAR-100":
            z = z * 0.8
        return F.pad(z, (0, 1), value=1.0)


def ce_grad(x, y, w, target=False):
    prob = (x @ w).softmax(-1)
    diff = prob - y
    if target:
        hit = (prob * y).sum(-1, keepdim=True)
        diff = -diff * hit / (2.0 - hit)
    return x.mT @ diff / x.size(-2)


def projected(move, normal, eps=EPS):
    v, a = (move.flatten(), normal.flatten())
    d = safe_direction(v, a, eps)
    vdot = v.dot(a)
    expected = torch.where(vdot > 0, vdot * eps / (a.dot(a) + eps), vdot)
    err = (d.dot(a) - expected).abs() / (1 + v.norm() * a.norm())
    return (d.view_as(move), err)


class Cooperative:
    def __init__(self, p):
        self.p = p
        require(p.data.C > 1 and p.k == 5, "cooperative image task only")
        self.forget = 2 if p.ctx.smoke else FORGET
        self.repair = 2 if p.ctx.smoke else REPAIR
        self.batch = 4 if p.ctx.smoke else PROXY_BATCH
        self.steps = 2 if p.ctx.smoke else GEN_STEPS
        with (
            torch.inference_mode(False),
            torch.enable_grad(),
            torch.random.fork_rng(devices=[p.device] if p.device.type == "cuda" else []),
        ):
            torch.manual_seed(p.ctx.key("FedCARE", "weights"))
            self.encoder = FrozenFeatures(p)
            self.gen = self.fit_generator()
        self.gen_bytes = sum((v.numel() * v.element_size() for v in self.gen.state_dict().values()))

    def draw(self, gen, *seed, paired=False):
        rng = torch.Generator(device=self.p.device).manual_seed(self.p.ctx.key("FedCARE", *seed))
        y = torch.randint(self.p.data.C, (self.batch,), device=self.p.device, generator=rng)
        if paired:
            y = y.repeat(2)
        z = torch.randn((len(y), LATENT), device=self.p.device, generator=rng)
        return (y, z, gen(z, y))

    def fit_generator(self):
        p = self.p
        gen = Decoder(self.encoder.shape, p.data.C, LATENT, WIDTH).to(p.device)
        opt = torch.optim.Adam(gen.parameters(), lr=0.001)
        head = p.path[-1].detach().clone()
        tv_weight = None
        for step in range(self.steps):
            if step % 25 == 0:
                p.ctx.tick(f"FedCARE synthetic images {step + 1}/{self.steps}")
            labels, z, images = self.draw(gen, "generator", step, paired=True)
            tv, div = tv_div(*images.chunk(2), *z.chunk(2), EPS)
            semantic = F.cross_entropy(self.encoder(images) @ head, labels)
            if tv_weight is None:
                require(tv > 0, "zero total variation")
                tv_weight = GAMMA * semantic.detach() / tv.detach()
            value = semantic + tv_weight * tv + DIVERSITY * div
            require(torch.isfinite(value), "nonfinite FedCARE generator")
            opt.zero_grad(set_to_none=True)
            value.backward()
            require(
                all((a.grad is not None and torch.isfinite(a.grad).all() for a in gen.parameters())),
                "invalid generator gradients",
            )
            opt.step()
        p.ctx.emit(
            "check",
            method="FedCARE",
            generator_steps=self.steps,
            proxy_batch=self.batch,
            loss_final=float(value.detach()),
            gamma=GAMMA,
            tv_weight=float(tv_weight),
            generator_hash=digest(torch.nn.utils.parameters_to_vector(gen.parameters()).detach()),
        )
        return gen.eval().requires_grad_(False)

    def osd(self, c, repair):
        p = self.p
        start = p.path[-1]
        w = start
        ids = p.sample([c], self.forget, "osd_forget", k=p.k - 1)
        checks = []
        for j, row in enumerate(p.index(ids).unbind(0)):
            target = ce_grad(p.x[c], p.y[c], w, target=True).flatten()
            retained = ce_grad(p.x.index_select(0, row), p.y.index_select(0, row), w).flatten(1)
            v = osd_direction(target, retained)
            checks.append(((retained @ v).abs().max() / (1.0 + retained.norm() * v.norm())).detach())
            w = w + p.eta * OSD_DECAY**j * v.view_as(w)
        residual = float(torch.stack(checks).max())
        require(math.isfinite(residual) and residual < 1e-07, "FedOSD projection residual")
        changes = []
        for j, row in enumerate(p.index(repair).unbind(0)):
            grads = ce_grad(p.x.index_select(0, row), p.y.index_select(0, row), w).flatten(1)
            shift = (w - start).flatten()
            changes.append((grads @ shift > 0).sum())
            v = osd_post(grads, shift)
            w = w - p.eta * OSD_DECAY ** (self.forget + j) * v.mean(0).view_as(w)
        return p.item(
            "FedOSD",
            w,
            (self.forget + self.repair) * p.k,
            store=p.model,
            requester_contacts=self.forget,
            projection_residual=residual,
            num_projections=int(torch.stack(changes).sum()),
            forget_rounds=self.forget,
            repair_rounds=self.repair,
            repair_hash=digest(repair),
            forget_hash=digest(ids),
            decay=OSD_DECAY,
            adjustment_loss="UCE/CE",
            repair_loss="CE",
        )

    def care(self, c, repair):
        p = self.p
        start = p.path[-1]
        w = start
        errors = []
        for step in range(self.forget):
            labels, _, images = self.draw(self.gen, "proxy", int(c), step)
            synthetic = self.encoder(images)
            target = ce_grad(p.x[c], p.y[c], w)
            normal = ce_grad(synthetic, F.one_hot(labels, p.data.C).to(w), w)
            v, err = projected(target, normal)
            errors.append(err)
            w = w + p.eta * v
        rollback = F.normalize((start - w).flatten(), dim=0, eps=1e-30).view_as(w)
        for row in p.index(repair).unbind():
            updates = -p.eta * ce_grad(p.x.index_select(0, row), p.y.index_select(0, row), w)
            v, err = projected(updates.mean(0), rollback)
            errors.append(err)
            w = w + v
        residual = float(torch.stack(errors).max())
        require(math.isfinite(residual) and residual <= 5e-12, "FedCARE projection residual")
        return p.item(
            "FedCARE",
            w,
            1 + self.repair * p.k,
            store=p.model + self.gen_bytes,
            overhead=p.header + self.gen_bytes,
            requester_contacts=1,
            generator_bytes=self.gen_bytes,
            projection_residual=residual,
            generator_steps=self.steps,
            forget_steps=self.forget,
            repair_rounds=self.repair,
            proxy_batch=self.batch,
            repair_hash=digest(repair),
            requester_gradients=2 * self.forget,
            adjustment_loss="CE",
            repair_loss="CE",
            proxy="synthetic_images",
        )

    def evaluate(self, c):
        repair = self.p.sample([c], self.repair, "cooperative_recovery")
        from .timer import arm

        return [arm(self.osd, c, repair), arm(self.care, c, repair)]
