import argparse
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["Adult", "CIFAR-10", "FEMNIST", "CIFAR-100"]
P, E, C, R, D = "TBFU-Policy", "TBFU-Envelope", "TBFU-Candidate", "PrefixReplay", "DirectMatched"


def paths():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    return args.results, args.output


def boolean(x):
    raw = x.astype(str).str.lower()
    if not set(raw[x.notna()]).issubset({"true", "false", "0", "1", "0.0", "1.0"}):
        raise ValueError(x.name)
    return raw.isin(["1", "true", "1.0"])


def compact(summary, analysis, output):
    groups = {
        "evidence": [
            "fixed",
            "fixed_all",
            "fixed_layout",
            "adult_square",
            "adult_square_layout",
            "image_chains",
            "codec",
            "paired_images",
            "paired_single",
            "paired_task",
            "paired_layout",
            "paired_total",
            "bounds",
            "fault",
            "fault_layout",
            "approximate_faults",
            "reset",
            "reset_layout",
            "margin_chain",
            "margin_single",
            "membership",
            "timing_components",
            "chain_positions",
            "scale",
            "scale_layout",
            "scale_methods",
        ],
        "components": [
            "table4",
            "responses_tasks",
            "responses_layouts",
            "responses_pooled",
            "chain_steps",
            "map_cost_tasks",
            "paired_effects_tasks",
            "tolerance_pooled",
            "tolerance_tasks",
            "training_tasks",
            "training_layouts",
            "training_contrasts_tasks",
        ],
        "peers": [
            "FATS_all_by_hit",
            "FATS_layouts_by_hit",
            "FATS_tasks",
            "T3_selected",
            "T3_SIFU_depths",
            "T3_layouts",
            "T3_tasks",
            "T3_chain_steps",
            "T3_paired_descriptive",
            "T3_cooperative_diagnostics",
            "T5_network_all",
            "T5_network_layouts",
            "T5_paired_descriptive",
            "T5_public_calibration",
        ],
    }

    def save(table, name):
        table.to_csv(output / (name + ".csv"), index=False, float_format="%.17g", lineterminator="\n")

    def read(name, fields):
        return pd.read_csv(summary / (name + ".csv"), usecols=fields.split(), low_memory=False)

    inference = pd.read_csv(summary / "T2_inference.csv")
    if len(inference) != 8 or not inference.n.eq(10).all() or set(inference.task) != set(TASKS):
        raise ValueError("Expected the complete ten-seed fixed-head comparisons")
    output.mkdir(parents=True, exist_ok=True)
    for name in ["T2_inference", "T2_paired_seeds", "T2_primary", "T2_wall_clock"]:
        shutil.copyfile(summary / (name + ".csv"), output / (name + ".csv"))
    for group, names in groups.items():
        for name in names:
            f = analysis / group / (name + ".csv")
            shutil.copyfile(f, output / f.name)

    data = read("all_requests", "stage branch method task ratio acc_gap recovery")
    fixed = data[data.stage.eq("fixed") & data.branch.eq("chain") & data.method.isin([C, "Unchanged"])]
    ratios = fixed.groupby(["method", "task"]).ratio.agg(["min", "median", "max", "size"])
    if len(ratios) != 8 or not ratios["size"].eq(320).all():
        raise ValueError("Incomplete error distribution")
    save(ratios.reset_index(), "distances")
    sifu = data[data.stage.eq("avg") & data.branch.eq("chain") & data.method.eq("SIFU")]
    save(sifu.groupby(["task", "recovery"], as_index=False).acc_gap.mean(), "recovery")
    cost = pd.read_csv(analysis / "evidence" / "cost_positions.csv")
    cum = (
        cost[cost.method.eq(R)]
        .groupby(["task", "step"], as_index=False)[["total_MiB_policy", "total_MiB"]]
        .sum()
    )
    save(cum, "sequence_traffic")

    controls = read("F4_faults", "method status post_reset absent_since_reset ratio")
    controls = controls[controls.status.eq("control") & boolean(controls.post_reset)].copy()
    controls["absent_since_reset"] = boolean(controls.absent_since_reset)
    q = controls.groupby(["method", "absent_since_reset"]).ratio.quantile([0.1, 0.5, 0.9]).unstack()
    q.columns = ["p10", "median", "p90"]
    save(q.reset_index(), "reset_quantiles")
    faults = read("strict_fault", "task method contacts")
    contacts = (
        faults[~faults.method.eq("lost_schedule")].groupby(["task", "method"], as_index=False).contacts.mean()
    )
    save(contacts, "recovery_contacts")

    curves = read(
        "F5_curves",
        "stage seed N method task round validation_acc validation_loss corrected_variance alignment_lhs alignment_rhs",
    )
    x = curves[curves.stage.eq("fixed") & curves.seed.le(1005)].copy()
    x["base"] = x.corrected_variance + (x.alignment_lhs - x.alignment_rhs) / (x.N - 1)
    y = curves[curves.stage.eq("ablation") & curves.method.str.startswith("Adaptive_")]
    steps = x.groupby(["task", "round"], as_index=False)[
        ["validation_acc", "base", "corrected_variance"]
    ].mean()
    compare = y.groupby(["task", "method", "round"], as_index=False)[
        ["validation_acc", "validation_loss"]
    ].mean()
    if len(steps) != 800 or len(compare) != 3200 or len(cum) != 32:
        raise ValueError("Incomplete training or withdrawal series")
    save(steps, "training")
    save(compare, "training_comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    compact(args.summary, args.analysis, args.output)
