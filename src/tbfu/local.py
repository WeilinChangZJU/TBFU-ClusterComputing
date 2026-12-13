import copy
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import grad, jvp, functional_call, vmap
from torch.nn.utils import parameters_to_vector
from .config import TASKS, seed


def model_for(row):
    task = row["task"]
    net = row["network"]
    out = TASKS[task]
    h = 2 if net == "compact" else 1
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed(task, int(row["seed"]), net, "init"))
        if net in ("logistic", "ridge128", "ridge32"):
            model = nn.Linear(
                {"logistic": 108, "ridge128": 128, "ridge32": 32}[net], 1 if task == "Adult" else out
            )
        elif net == "ResNet18":
            from torchvision.models import resnet18

            model = resnet18(weights=None, num_classes=out)
            for m in model.modules():
                if isinstance(m, nn.ReLU):
                    m.inplace = False
        elif task == "Adult":
            model = nn.Sequential(
                nn.Linear(108, 64 // h),
                nn.Tanh(),
                nn.Linear(64 // h, 32 // h),
                nn.Tanh(),
                nn.Linear(32 // h, 1),
            )
        else:
            ch, side = (1, 7) if task == "FEMNIST" else (3, 8)
            model = nn.Sequential(
                nn.Conv2d(ch, 16 // h, 3, padding=1),
                nn.Tanh(),
                nn.AvgPool2d(2),
                nn.Conv2d(16 // h, 32 // h, 3, padding=1),
                nn.Tanh(),
                nn.AvgPool2d(2),
                nn.Flatten(),
                nn.Linear(32 // h * side**2, 128 // h),
                nn.Tanh(),
                nn.Linear(128 // h, out),
            )
        for mod in model.modules():
            if isinstance(mod, (nn.Linear, nn.Conv2d)):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
    count = sum((p.numel() for p in model.parameters()))
    if row["parameters"].isdigit() and int(row["parameters"]) != count:
        raise ValueError((net, task, count, row["parameters"]))
    return model.eval().cuda()


class Local:
    def __init__(self, model, row, lr, smoke=False):
        self.model = model.eval()
        self.sizes = [(n, p.shape, p.numel()) for n, p in model.named_parameters()]
        self.theta = parameters_to_vector(model.parameters()).detach()
        self.d = self.theta.numel()
        self.ridge = row["network"].startswith("ridge")
        self.batch = (
            0
            if row["batch"] == "full"
            else 4
            if smoke
            else int(row["batch"] if row["batch"].isdigit() else "32")
        )
        self.lr = lr
        self.lossgrad = grad(self.loss)

    def params(self, t):
        chunks = t[: self.d].split([v[2] for v in self.sizes])
        return {name: c.view(shape) for (name, shape, _), c in zip(self.sizes, chunks)}

    def module(self, t):
        m = copy.deepcopy(self.model)
        m.load_state_dict(self.params(t), strict=False)
        return m.eval()

    def loss(self, t, x, y):
        p = self.params(t)
        z = functional_call(self.model, p, (x,))
        if self.ridge:
            target = (y[:, None] == torch.arange(z.shape[1], device=y.device)).to(z)
            return 0.5 * ((z - target).square().sum(1).mean() + 0.0001 * p["weight"].square().sum())
        if z.shape[1] == 1:
            return F.binary_cross_entropy_with_logits(z.flatten(), y.to(z))
        return F.cross_entropy(z, y)

    def batches(self, client, c, i, steps):
        x, y = client
        return [
            (x[ix].cuda(), y[ix].long().cuda())
            for ix in [c.indices(i, k, len(y), self.batch).to(x.device) for k in range(steps)]
        ]

    def update(self, t, batches):
        w = t
        for x, y in batches:
            w = w - self.lr * self.lossgrad(w, x, y)
        return w - t

    def directions(self, t, batches, z):

        def one(direction):
            return jvp(lambda u: self.update(u, batches), (t,), (direction,))[1]

        if z.size(1) == 1:
            return one(z[:, 0])[:, None]
        return vmap(one, in_dims=1, out_dims=1)(z.contiguous())
