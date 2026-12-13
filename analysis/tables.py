if __package__:
    from .compact import TASKS, P, E, C, R, D, paths
else:
    from compact import TASKS, P, E, C, R, D, paths

import pandas as pd


def ev(s):
    return pd.read_csv(RESULTS / (s + ".csv"))


def n(v, k=2):
    if pd.isna(v):
        return r"\textemdash"
    if v == 0:
        return "0"
    if abs(v) < 10 ** (-k):
        m, e = f"{v:.1e}".split("e")
        return r"\(" + m + r"\!\times\!10^{" + str(int(e)) + "}" + r"\)"
    return f"{v:.{k}f}"


def cell(*args):
    return " & ".join(map(str, args)) + r"\\" + "\n"


def head(k, s):
    return r"\multicolumn{" + str(k) + r"}{@{}l}{\textit{" + s + r"}}\\" + "\n"


def block(spec):
    return r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}" + spec + r"@{}}" + "\n" + r"\toprule" + "\n"


def begin(title, key):
    return (
        r"\begin{table*}[t]"
        + "\n"
        + r"\caption{"
        + title
        + r"}"
        + "\n"
        + r"\label{tab:"
        + key
        + r"}"
        + "\n"
        + r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}\renewcommand{\arraystretch}{1.07}"
        + "\n"
    )


mid = "\\midrule\n"
bot = "\\bottomrule\n\\end{tabular*}\n"


def end(s):
    return bot + r"\par\smallskip\raggedright\scriptsize\noindent " + s + "\n" + r"\end{table*}" + "\n"


def main_table():
    x = ev("fixed_layout").query("method=='TBFU-Policy' and branch=='chain'").set_index(["task", "mode"])
    y = ev("paired_task").query("method=='PrefixReplay'").set_index("task")
    z = ev("T2_inference").query("endpoint=='traffic_MiB'").set_index("task")
    t = begin("Replay fidelity, traffic and service time", "main") + block("lrrrrrrrr")
    t += head(9, "A. Eight withdrawals per sequence, 40 sequences per task")
    t += (
        cell(
            "Task",
            "Base",
            "Skew",
            "Direct",
            "TBFU",
            "Prefix",
            r"\(\Delta\) MiB",
            r"95\% interval",
            r"Saved \%",
        )
        + mid
    )
    for k in TASKS:
        h = y.loc[k]
        v = z.loc[k]
        assert abs(h.delta_MiB - v.estimate) < 1e-7
        t += cell(
            k,
            *[n(x.loc[(k, i), "accuracy"] * 100) for i in ["iid", "skew03"]],
            str(x.loc[k].direct.sum()) + "/320",
            n(h.policy_MiB),
            n(h.baseline_MiB),
            r"\(" + n(v.estimate) + r"\)",
            r"\([" + n(v.lower) + ", " + n(v.upper) + r"]\)",
            n(h.save_pct),
        )
    t += bot + r"\par\vspace{5pt}\noindent" + "\n" + block("lrrrrrrrr")
    t += head(9, "B. Resident computation and logical server storage")
    t += (
        cell(
            "Method",
            "Requests",
            "P50 ms",
            "P90 ms",
            "P95 ms",
            "Setup s",
            "Service s",
            "Total s",
            "Server MiB",
        )
        + mid
    )
    y = ev("fixed_all").query("branch=='chain'").set_index("method")
    for k, name in [
        (P, "TBFU"),
        (R, "Prefix replay"),
        ("Replay", "Full replay"),
        (E, "Bounded approximation"),
        (C, "Unchecked approximation"),
        ("images", "TBFU on images"),
        (D, "Matched direct on images"),
    ]:
        q = y.loc[k] if k != "images" else ev("image_chains").set_index("method").loc[P]
        if k == "images":
            t += mid
        t += cell(
            name,
            int(q.n),
            *[n(v, 1) for v in [q.median_ms, q.p90_ms, q.p95_ms]],
            *[n(v, 3) for v in [q.mean_prep_s, q.mean_request_s, q.mean_end_s]],
            n(q.mean_end_server_MiB, 1),
        )
    return t + end(
        r"Base and Skew give mean retained accuracy in percent for the reference and label-skewed partitions in Section~\ref{subsubsec:data}. Direct counts releases without client contact. Traffic includes initial training, preparation, live rounds and all requests in mebibytes. Differences subtract prefix replay from TBFU. Intervals use ten paired seed means. All accuracy differences are zero. P50, P90 and P95 are pooled request percentiles. Service sums the eight requests. Total includes training and preparation. Server storage refers to the last release."
    )


def peers():
    x = ev("T3_selected").set_index(["stage", "branch", "arm"])
    t = begin("Comparisons within matched training histories", "peers") + block("lrrrrrrrrr")
    t += cell(
        "Method",
        r"\(r\le1\)",
        r"Mean \(r\)",
        "Acc.",
        r"\(\Delta\)Acc.",
        "Flips",
        "Visits",
        "Request",
        "Total",
        "ms",
    )
    aliases = {
        "SIFU_default": "SIFU",
        "compatible_prefix_replay": "Prefix replay",
        "unchanged": "Unchanged",
        "CoupledReplay": "Coupled replay",
        "Fresh": "New schedule",
        "fine_tune": "Fine-tuning",
        "selective_synaptic_dampening": "Dampening",
    }
    for st, branch, heading, arms in [
        (
            "avg",
            "chain",
            "A. Averaging with eight withdrawals, 1,280 positions per method",
            ["TBFU", "compatible_prefix_replay", "SIFU_default", "unchanged"],
        ),
        (
            "avg",
            "single",
            "B. Averaging with single withdrawals, 1,280 requests per method",
            ["TBFU", "compatible_prefix_replay", "FedEraser", "SIFU_default", "unchanged"],
        ),
        (
            "fats",
            "single",
            "C. One client per round, 1,280 requests per method",
            ["TBFU", "FATS-CU", "CoupledReplay", "Fresh"],
        ),
        (
            "aux",
            "single",
            "D. Auxiliary information and recovery, 640 requests per method",
            ["TBFU", "FedAU", "selective_synaptic_dampening", "NoT", "fine_tune"],
        ),
        (
            "coop",
            "single",
            "E. Cooperative departures on image tasks, 480 requests per method",
            ["TBFU", "FedOSD", "FedCARE"],
        ),
    ]:
        t += mid + head(10, heading)
        for k in arms:
            q = x.loc[(st, branch, k)]
            null = r"\textemdash"
            t += cell(
                aliases.get(k, k),
                int(q.within) if k != "Fresh" else null,
                n(q.mean_r, 2) if k != "Fresh" else null,
                n(q.acc_pct),
                n(q.delta_pp, 3),
                n(q.flips_pct, 3),
                n(q.visits, 1),
                n(q.mean_request_MiB),
                n(q.total_MiB),
                n(q.p50_ms, 2),
            )
    return t + end(
        r"Within each block we weight tasks equally. The second column counts outputs within tolerance. Accuracy and disagreement use percent. Accuracy changes use percentage points relative to replay. Visits count mean client contacts during removal, including predeparture access in E. Request and total traffic use MiB. Total includes setup and, in A, all eight requests. Times give median removal computation on resident inputs and exclude generator training. SIFU uses the prespecified task depths. The independent draw in C supplies a distributional comparison. Its prediction differences use the coupled run."
    )


def components():
    x = ev("table4").set_index(["scope", "stage", "branch", "method"])
    t = begin("Response information and reconstruction error", "ablation") + block("lrrrrrrrr")
    t += cell(
        "Variant",
        r"\(r\le1\)",
        r"Max \(r\)",
        r"Flips \%",
        r"\(|\Delta L|\)",
        "Setup KiB",
        "Total MiB",
        "Server MiB",
        "ms",
    )
    t += mid + head(9, "A. Exact image service, 960 positions per method")
    z = ev("image_chains").set_index("method")
    for k, name in [(P, "History prediction"), (D, "Matched direct"), (R, "Prefix replay")]:
        q = z.loc[k]
        t += cell(
            name,
            int(q.passed),
            0,
            0,
            0,
            n(q.mean_prep_MiB * 1024, 1),
            n(q.mean_total_MiB),
            n(q.mean_end_server_MiB),
            n(q.median_ms, 1),
        )
    for scope, b, title, methods in [
        (
            "images",
            "chain",
            "B. Image candidates across eight withdrawals, 480 positions per method",
            [
                ("Direct64", "Direct 64"),
                ("Schur64", "Schur 64"),
                ("Direct8", "Direct 8"),
                ("Schur8", "Schur 8 with Offset8"),
                ("Frozen", "Frozen map"),
                ("FullResidual", "Full residual"),
                ("FullPair", "Full pair"),
            ],
        ),
        (
            "images",
            "single",
            "C. Image candidates after one withdrawal, 480 requests per method",
            [
                ("TBFU-Candidate", "Schur 8"),
                ("NoComplement", "No complement"),
                ("NoIntercept", "No intercept identity"),
                ("FirstOrder", "First order"),
            ],
        ),
        (
            "logistic",
            "single",
            "D. Logistic candidates after one withdrawal, 160 requests per method",
            [
                ("TBFU-Candidate", "Three locations"),
                ("PublicOnly", "Public change"),
                ("PrivateSlope", "Private slope"),
                ("FirstOrder", "First order"),
            ],
        ),
        (
            "logistic",
            "chain",
            "E. Logistic candidates across eight withdrawals, 160 positions per method",
            [
                ("TBFU-Candidate", "Offset8"),
                ("Frozen", "Frozen map"),
                ("FullResidual", "Full residual"),
                ("FullPair", "Full pair"),
            ],
        ),
    ]:
        t += mid + head(9, title)
        for key, name in methods:
            h = "statistics" if key.startswith(("Direct", "Schur")) else "ablation"
            q = x.loc[(scope, h, b, key)]
            t += cell(
                name,
                int(q.inside),
                n(q.max_r, 3),
                n(q.mean_flip_pct, 4),
                n(q.mean_absolute_loss_gap, 4),
                n(q.prep_KiB, 1),
                n(q.terminal_MiB),
                n(q.server_MiB),
                n(q.p50_ms, 1),
            )
    return t + end(
        r"Panel A uses ten seeds. Panels B through E measure unchecked outputs before recovery on five seeds. Flips denote mean disagreement. \(|\Delta L|\) averages absolute differences in mean prediction loss. Setup measures preparation traffic. Total and server columns refer to the last position. Times are median request times. A dash denotes an untimed comparison. Direct 64 uses raw statistics. Matched direct in A uses compression and integrity checks."
    )


def network():
    x = ev("T5_network_all").set_index("arm")
    t = begin("Single withdrawals with a trainable CIFAR-10 network", "network") + block("lrrrrrrrrrr")
    t += cell(
        "Method",
        r"\(r\le1\)",
        r"Mean \(r\)",
        r"Max \(r\)",
        "Acc.",
        "Flips",
        "Loss",
        "Visits",
        "Request",
        "Total",
        "ms",
    )
    for title, items in [
        (
            "A. Anchored training",
            [
                ("adaptive", "Adaptive"),
                ("width6", "Width 6"),
                ("width10", "Width 10"),
                ("all4bit", "All, four bits"),
                ("lossless", "Lossless"),
            ],
        ),
        (
            "B. Averaging",
            [("matched_average", "Matched widths"), ("FedEraser", "FedEraser"), ("SIFU_single", "SIFU")],
        ),
    ]:
        t += mid + head(11, title)
        for k, name in items:
            q = x.loc[k]
            t += cell(
                name,
                int(q.within),
                n(q.mean_r, 3),
                n(q.max_r, 3),
                n(q.acc_pct, 3),
                n(q.flips_pct, 3),
                n(q.loss, 4),
                n(q.visits, 1),
                n(q.mean_request_MiB, 1),
                n(q.total_MiB, 1),
                n(q.p50_ms, 0),
            )
    return t + end(
        r"Each method processes 40 requests from ten histories. Fidelity and disagreement refer to replay under the corresponding training rule. Accuracy and disagreement use percent. Loss is cross-entropy. Visits count retained client rounds during removal. Request and total traffic use MiB. Total includes initial training. The final column reports median request time."
    )


if __name__ == "__main__":
    RESULTS, OUTPUT = paths()
    for k, content in enumerate([main_table(), peers(), components(), network()], 2):
        (OUTPUT / f"Table{k}.tex").write_text(content, encoding="utf8", newline="\n")
