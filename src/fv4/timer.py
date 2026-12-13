from time import perf_counter_ns
import torch


def stamp():
    torch.cuda.synchronize()
    return perf_counter_ns()


def measured(fn, *args, **kwargs):
    t = stamp()
    result = fn(*args, **kwargs)
    return (result, stamp() - t)


def arm(fn, *args, **kwargs):
    item, elapsed = measured(fn, *args, **kwargs)
    item.meta["latency_ns"] = elapsed
    return item
