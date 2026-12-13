from time import perf_counter_ns
import torch


def stamp(model):
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    return perf_counter_ns()


class Timers:
    arms = ("TBFU-Candidate", "TBFU-Envelope", "Replay", "PrefixReplay", "TBFU-Policy", "DirectMatched")

    def __init__(self, experiment, branch, index):
        self.exp = experiment
        if experiment.model.k == 1:
            self.arms = self.arms[:-1]
        self.enabled = experiment.timed
        self.branch = branch
        self.index = index
        self.previous = {}
        self.totals = {}
        self.live = {}
        self.fields = {}
        self.indices = {}
        self.keys = {}
        if self.enabled:
            self.indices = {name: experiment.initial_indices.copy() for name in (*self.arms, "Unchanged")}
            self.keys = {name: {} for name in self.indices}
            if experiment.prop is not None:
                experiment.prop.cache.clear()
                experiment.prop.weighted_cache.clear()

    def order(self, step):
        if not self.enabled:
            return self.arms
        off = (self.exp.ctx.seed + self.index + step - 1) % len(self.arms)
        return self.arms[off:] + self.arms[:off]

    def select(self, name):
        if self.enabled:
            self.exp.model.indices = self.indices[name]
            for b in [self.exp.bank, *getattr(self.exp, "exact_banks", {}).values()]:
                if b is not None:
                    b._tensor_keys = self.keys[name]

    def read(self):
        return stamp(self.exp.model) if self.enabled else 0

    def continuation(self, name, elapsed):
        if self.enabled and name in self.arms:
            assert elapsed > 0
            self.previous[name] = elapsed
            self.live[name] = self.live.get(name, 0) + elapsed

    def record(self, name, order, elapsed, *, reconstruct=0, guard=0, fallback=0):
        if not self.enabled:
            return
        assert elapsed > 0 and min(reconstruct, guard, fallback) >= 0
        if name in ("TBFU-Policy", "TBFU-Envelope", "DirectMatched"):
            assert elapsed == reconstruct + guard + fallback
        self.totals[name] = self.totals.get(name, 0) + elapsed
        initial = self.exp.initial_ns
        prep = (
            self.exp.setup_times[name]
            if name in self.exp.setup_times
            else self.exp.prep_ns
            if name.startswith("TBFU-")
            else 0
        )
        live = self.live.get(name, 0)
        self.fields[name] = dict(
            latency_ns=elapsed,
            reconstruct_ns=reconstruct,
            guard_ns=guard,
            fallback_ns=fallback,
            live_ns=self.previous.get(name, 0),
            live_cumulative_ns=live,
            initial_ns=initial,
            prep_ns=prep,
            request_cumulative_ns=self.totals[name],
            lifecycle_ns=initial + prep + live + self.totals[name],
            timing_order=order,
        )
