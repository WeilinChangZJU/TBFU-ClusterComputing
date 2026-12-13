from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest
from pathlib import Path
import csv
import json

import components
import evidence
import peers


def load_json(path):
    return json.loads(path.read_bytes())


def job_key(stage, seed, task, mode, n, k):
    return f"{stage}_{seed}_{task}_{mode}_N{n}_K{k}"


def expected_keys():
    grid = {}
    sizes = {"Adult": 100, "CIFAR-10": 100, "FEMNIST": 200, "CIFAR-100": 100}
    for stage in (
        "fixed",
        "avg",
        "fats",
        "aux",
        "coop",
        "ablation",
        "sensitivity",
        "fault",
        "scale",
        "network",
    ):
        for task, n in sizes.items():
            if stage == "coop" and task == "Adult":
                continue
            if stage in {"network", "scale"} and task != "CIFAR-10":
                continue
            pairs = {
                "network": [(100, 20)],
                "fats": [(250, 1)],
                "scale": [(m, k) for m in (100, 200, 400, 800) for k in {5, m // 20}],
            }.get(stage, [(n, 5)])
            end = 1011 if stage in {"fixed", "avg", "fats"} else 1006
            for seed in range(1001, end):
                for mode in ("iid", "skew03"):
                    for clients, width in pairs:
                        key = job_key(stage, seed, task, mode, clients, width)
                        grid[key] = stage
    return grid


def verify(path):
    if not __debug__:
        raise RuntimeError("Run without -O to preserve integrity checks")
    src = path.resolve()
    if (src / "summary" / "coverage.json").is_file():
        src = src / "summary"
    controls = src if (src / "success.json").is_file() else src.parent
    receipt = load_json(controls / "success.json")
    status = load_json(controls / "status.json")
    assert receipt["smoke"] is False and status["status"] == "FORMAL_DONE"
    assert len(receipt["tables"]) == 63
    for name, digest in receipt["tables"].items():
        file = src / name
        assert file.resolve().parent == src
        with file.open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == digest, name
    cov = load_json(src / "coverage.json")
    assert receipt["id"] == status["id"] == cov["source_id"]
    assert cov["role"] == "FORMAL" and cov["unit"] == "seed"
    assert cov["diagnostic_unavailable"] == 0
    keys = expected_keys()
    assert len(keys) == cov["work_items"] == 510
    assert keys.keys() == receipt["completed"].keys()
    assert Counter(keys.values()) == cov["n_by_stage"]
    with (src / "T1_inputs.csv").open(encoding="utf-8-sig", newline="") as f:
        seen = set()
        for row in csv.DictReader(f):
            key = job_key(*(row[x] for x in ("stage", "seed", "task", "mode", "N", "K")))
            assert key not in seen and key in keys
            assert row["role"] == "official" and int(row["rounds"]) == 200
            assert row["smoke"].lower() in ("0", "false")
            seen.add(key)
        assert seen == set(keys)
    return src, receipt


def main():
    cli = ArgumentParser()
    cli.add_argument("summary", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    src, receipt = verify(args.summary)
    target = args.output.resolve()
    if target == src or src in target.parents:
        raise ValueError("Use a separate output directory")
    for module in (components, peers, evidence):
        folder = target / module.__name__
        folder.mkdir(parents=True, exist_ok=True)
        module.run(src, folder, receipt)


if __name__ == "__main__":
    main()
