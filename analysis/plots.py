if __package__:
    from .compact import TASKS, P, E, C, R, paths
else:
    from compact import TASKS, P, E, C, R, paths

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "font.weight": "normal",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "legend.frameon": False,
        "legend.fontsize": 7.3,
        "legend.handlelength": 1.55,
        "legend.columnspacing": 1.1,
        "legend.handletextpad": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "lines.linewidth": 1.55,
        "axes.axisbelow": True,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)
navy = "#162E46"
blue = "#3166A5"
teal = "#007D74"
orange = "#C85C24"
purple = "#8456A1"
muted = "#506376"
palette = [teal, blue, orange, purple]
marks = ["o", "s", "^", "D"]
short = ["Adult", "CIFAR-10", "FEMNIST", "CIFAR-100"]
plt.rcParams.update(
    {
        "text.color": navy,
        "axes.labelcolor": navy,
        "axes.edgecolor": "#8997A5",
        "xtick.color": muted,
        "ytick.color": muted,
    }
)


def ev(f):
    return pd.read_csv(RESULTS / (f + ".csv"))


def series(f):
    return pd.read_csv(RESULTS / (f + ".csv"), float_precision="round_trip")


def line(c, m, label):
    return Line2D([], [], marker=m, color=c, label=label, ms=4, markeredgecolor="white", markeredgewidth=0.45)


def save(f, name):
    f.savefig(OUTPUT / (name + ".pdf"), metadata={"Creator": "TBFU", "CreationDate": None})
    f.savefig(OUTPUT / (name + ".png"), dpi=360)
    plt.close(f)


def axes(a, title, letter, grid="y"):
    a.text(
        0,
        1.09,
        letter,
        ha="left",
        va="center",
        transform=a.transAxes,
        color=teal,
        weight="bold",
        fontsize=9.1,
    )
    a.text(0.094, 1.09, title, ha="left", va="center", transform=a.transAxes, weight="bold", fontsize=8.6)
    if grid:
        a.grid(axis=grid, color="#DDE4EA", lw=0.55)
    a.tick_params(pad=3)


def layout():
    f, axs = plt.subplots(2, 2, figsize=(7.02, 4.85))
    f.subplots_adjust(left=0.101, right=0.974, bottom=0.109, top=0.917, hspace=0.65, wspace=0.37)
    return f, axs.flat


def top_legend(f):
    f.legend(
        handles=[line(c, m, k) for c, m, k in zip(palette, marks, short)],
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.524, 0.999),
        fontsize=8.1,
        columnspacing=2.6,
    )


def violin_points(a, y, s, color, mark, ls=None):
    a.plot(y, s, color=color, marker=mark, ms=4.6, mec="white", mew=0.5, linestyle=ls or "-", lw=1.45)


def tolerance():
    f, (a, b, c, d) = layout()
    g = series("distances").set_index(["method", "task"])
    axes(a, "Error relative to tolerance", "a", "x")
    a.axvline(0, color=muted, lw=1, ls="--")
    for j, (name, col, mark) in enumerate([(C, teal, "o"), ("Unchanged", orange, "D")]):
        for i, t in enumerate(TASKS):
            z = g.loc[(name, t), ["min", "median", "max"]]
            if z["min"] <= 0:
                raise ValueError("Log scale requires positive error ratios")
            mn, med, mx = np.log10(z.to_numpy())
            y = 3 - i + 0.115 - 0.23 * j
            a.plot([mn, mx], [y, y], lw=1.55, color=col)
            a.plot([med], [y], marker=mark, color=col, ms=4.8, mec="white", mew=0.45)
    a.set(
        yticks=range(4),
        yticklabels=short[::-1],
        ylim=(-0.45, 4.14),
        xlim=(-13.3, 2.6),
        xlabel=r"$\log_{10}$ (distance / tolerance)",
        xticks=[-12, -9, -6, -3, 0, 2],
    )
    a.legend(
        handles=[line(teal, "o", "Unchecked"), line(orange, "D", "No rollback")],
        loc="upper left",
        ncol=2,
        borderaxespad=0.12,
    )
    axes(b, "Approximate release decisions", "b")
    z = ev("tolerance_pooled").sort_values("tau")
    idx = np.arange(len(z))
    b.bar(idx, 100 * z.eligible / z.n, width=0.62, color=blue, alpha=0.94)
    b.scatter(idx, 100 * z.direct / z.n, color=orange, s=22, marker="D", zorder=4, ec="white", lw=0.4)
    for i, n, count in zip(idx, z.eligible, z.n):
        b.text(i, 100 * n / count + 2.3, str(int(n)), ha="center", fontsize=7.6)
    if z.direct.sum() == 0:
        b.text(
            2,
            37,
            "0 direct releases",
            ha="center",
            fontsize=7.5,
            weight="bold",
            bbox=dict(fc="white", ec="none", alpha=0.95, boxstyle="round,pad=.28"),
        )
    b.set(
        ylim=(-5, 118),
        xticks=idx,
        xticklabels=["0.1", "0.3", "1", "3", "10"],
        yticks=[0, 25, 50, 75, 100],
        ylabel="Within tolerance (%)",
        xlabel=r"Relative tolerance $\tau$  ($10^{-3}$)",
    )
    axes(c, "Stable labels from margins", "c", "x")
    z = ev("fixed").query("method=='TBFU-Candidate' and branch=='chain'").set_index("task").reindex(TASKS)
    for i, (t, r) in enumerate(z.iterrows()):
        xx = 100 * r.margin_delta
        yy = 100 * r.margin_actual
        c.hlines(3 - i, xx, yy, color="#AABACC", lw=1.8)
        c.scatter([xx, yy], [3 - i] * 2, color=[blue, teal], s=25, edgecolor="white", lw=0.5, zorder=3)
        c.text(xx - 0.43, 3 - i, f"{xx:.1f}", ha="right", va="center", fontsize=7.2, color=blue)
    c.set(
        yticks=range(4),
        yticklabels=short[::-1],
        ylim=(-0.52, 4.25),
        xlim=(82, 101.1),
        xticks=[85, 90, 95, 100],
        xlabel="Examples satisfying the margin test (%)",
    )
    c.legend(
        handles=[line(blue, "o", "At tolerance"), line(teal, "o", "At observed error")],
        loc="upper center",
        ncol=2,
        borderaxespad=0.12,
    )
    axes(d, "Prediction and loss changes", "d", "x")
    for i, (t, r) in enumerate(z.iterrows()):
        for val, col, mark, shift in [(r.worst_prob, teal, "o", 0.11), (r.max_abs_loss, purple, "s", -0.11)]:
            d.plot(np.log10(val), 3 - i + shift, marker=mark, ms=5, color=col, mew=0.45, mec="white")
    d.set(
        yticks=range(4),
        yticklabels=short[::-1],
        ylim=(-0.52, 4.25),
        xlim=(-16.8, -2),
        xticks=[-16, -13, -10, -7, -4],
        xlabel=r"$\log_{10}$ (maximum absolute change)",
    )
    d.legend(
        handles=[line(teal, "o", "Class probability"), line(purple, "s", "Mean loss")],
        ncol=2,
        loc="upper center",
        borderaxespad=0.12,
    )
    save(f, "Fig3")


def sequence():
    f, (a, b, c, d) = layout()
    axes(a, "Savings over the sequence", "a")
    f.subplots_adjust(left=0.125, right=0.98, wspace=0.36)
    h = series("sequence_traffic").set_index(["task", "step"])
    a.axvline(5.5, ymax=0.76, color="#8499A9", ls="--", lw=1)
    a.text(5.4, 17, "Reset", ha="right", va="top", color=muted, fontsize=7.2)
    for t, col, m in zip(TASKS, palette, marks):
        z = h.loc[t]
        violin_points(a, z.index, 100 * (1 - z.total_MiB_policy / z.total_MiB), col, m)
    a.legend(
        handles=[line(q, r, s) for q, r, s in zip(palette, marks, short)],
        loc="upper center",
        ncol=2,
        borderaxespad=0.12,
    )
    a.set(
        xticks=range(1, 9),
        ylim=(0, 122),
        yticks=[0, 20, 40, 60, 80, 100],
        ylabel="Traffic saved (%)",
        xlabel="Withdrawal",
    )
    axes(b, "Time per eight withdrawals", "b", "x")
    z = ev("fixed_all").query("branch=='chain'").set_index("method").loc[[P, R, "Replay", E]]
    y = np.arange(3, -1, -1)
    xx = np.zeros(4)
    for name, k, col in [
        ("Initial", "initial", "#8FACCA"),
        ("Setup", "prep", orange),
        ("Live", "live", purple),
        ("Requests", "request", teal),
    ]:
        vals = z["mean_" + k + "_s"].values
        b.barh(y, vals, left=xx, height=0.51, color=col, label=name)
        xx += vals
    for i, t in zip(y, xx):
        b.text(t + 0.06, i, f"{t:.2f}", va="center", fontsize=7.2)
    b.set(
        yticks=y,
        yticklabels=["TBFU", "Prefix", "Full", "Bounded"],
        xlim=(0, 4.3),
        ylim=(-0.58, 4.32),
        xlabel="Mean computation time (s)",
        xticks=[0, 1, 2, 3, 4],
    )
    b.legend(ncol=4, loc="upper center", handlelength=1, columnspacing=0.76, borderaxespad=0.1, fontsize=7.0)
    axes(c, "Effect of ignoring history", "c", "x")
    v = series("reset_quantiles").set_index(["method", "absent_since_reset"])
    labels = ["Full history", "Ignore exit", "Post-reset", "Skip reset"]
    c.axvline(1, ymax=0.83, color="#8094A4", ls="--", lw=1)
    for i, k in enumerate(["CompleteHistory", "IgnoreLatest", "CurrentSegment", "OmitReset"]):
        for j, (absent, col, m) in enumerate([(True, teal, "o"), (False, orange, "s")]):
            lo, mid, hi = v.loc[(k, absent), ["p10", "median", "p90"]].to_numpy()
            y = 3 - i + 0.12 - 0.24 * j
            c.plot([lo, hi], [y, y], lw=1.65, c=col)
            c.plot(mid, y, marker=m, ms=5.1, mec="white", mew=0.45, color=col)
    c.set_xscale("symlog", linthresh=1, linscale=0.55)
    c.set(
        ylim=(-0.48, 4.3),
        xlim=(-0.17, 210),
        yticks=range(4),
        yticklabels=labels[::-1],
        xticks=[0, 1, 3, 10, 30, 100],
        xticklabels=["0", "1", "3", "10", "30", "100"],
        xlabel="Distance / tolerance",
    )
    c.legend(
        handles=[line(teal, "o", "Absent after reset"), line(orange, "s", "Seen again")],
        loc="upper center",
        ncol=2,
        borderaxespad=0.09,
    )
    axes(d, "Contacts after record loss", "d", None)
    z = series("recovery_contacts")
    a1 = z.pivot(index="task", columns="method", values="contacts").loc[
        TASKS, ["missing_checkpoint", "missing_summary", "corrupt_record", "both_missing"]
    ]
    colors = LinearSegmentedColormap.from_list("fade", ["#F0F5F7", "#B1DCD8", "#508F9B", "#185477"])
    d.imshow(a1.values, cmap=colors, aspect="auto", vmin=0, vmax=1250)
    for i in range(4):
        for j in range(4):
            n = a1.iloc[i, j]
            d.text(
                j, i, f"{n:.0f}", ha="center", va="center", fontsize=8.3, color="white" if n > 600 else navy
            )
    d.set(
        yticks=range(4),
        yticklabels=short,
        xticks=range(4),
        xticklabels=["Checkpoint", "Record", "Corrupt", "Both"],
    )
    d.tick_params(length=0)
    d.spines[:].set_visible(False)
    d.set_xticks(np.arange(0.5, 3.6, 1.0), minor=True)
    d.set_yticks(np.arange(0.5, 3.6, 1.0), minor=True)
    d.grid(which="minor", color="white", lw=1.5)
    d.tick_params(which="minor", length=0)
    save(f, "Fig4")


def training():
    f, (a, b, c, d) = layout()
    f.subplots_adjust(top=0.849)
    top_legend(f)
    cv2 = series("training").set_index(["task", "round"])
    axes(a, "Validation accuracy", "a")
    axes(b, "Update variance reduction", "b")
    for t, col, m in zip(TASKS, palette, marks):
        u = cv2.loc[t]
        for ax, v in [(a, u.validation_acc * 100), (b, 100 * (1 - u.corrected_variance / u.base))]:
            ax.plot(
                u.index,
                v,
                color=col,
                marker=m,
                markevery=(6 + 11 * TASKS.index(t), 49),
                mec="white",
                mew=0.45,
                ms=4.4,
                lw=1.25,
            )
    for ax in (a, b):
        ax.set(xticks=[1, 50, 100, 150, 200], xlim=(-1, 205), xlabel="Training round")
    a.set(ylabel="Accuracy (%)", ylim=(10, 92))
    b.set(ylabel="Reduction (%)", ylim=(-5, 104))
    axes(c, "SIFU recovery sweep", "c")
    q = series("recovery").set_index(["task", "recovery"])
    for t, col, m in zip(TASKS, palette, marks):
        u = q.loc[t].acc_gap
        violin_points(c, range(5), 100 * u.values, col, m)
    c.axhline(0, color=muted, ls="--", lw=0.85, zorder=0)
    c.set(
        xticks=range(5),
        xticklabels=["0", "5", "25", "50", "100"],
        ylim=(-36, 3),
        yticks=[-30, -20, -10, 0],
        xlabel="Recovery rounds per withdrawal",
        ylabel="Accuracy gap (pp)",
    )
    axes(d, "Scaling on CIFAR-10", "d")
    z = ev("scale")
    for idx, (q, col, m) in enumerate([(z[z.K == 5], blue, "o"), (z[z.K == z.N / 20], orange, "s")]):
        violin_points(d, range(4), q.save_pct.values, col, m)
        if idx == 0:
            for i, h in enumerate(q.first_mean):
                d.text(
                    i, q.save_pct.iloc[i] - 2.2, f"{h:.2f}", ha="center", va="top", color=blue, fontsize=7.4
                )
    d.set(
        xlim=(-0.23, 3.23),
        xticks=range(4),
        xticklabels=["100", "200", "400", "800"],
        ylim=(54, 94),
        yticks=[60, 70, 80, 90],
        xlabel="Client population",
        ylabel="Traffic saved (%)",
    )
    d.legend(
        handles=[line(blue, "o", "5 clients"), line(orange, "s", "5% of clients")],
        ncol=2,
        loc="upper center",
        borderaxespad=0.12,
    )
    save(f, "Fig5")
    u = series("training_comparison").set_index(["task", "method", "round"])
    f, g = plt.subplots(4, 2, figsize=(7.02, 8.7))
    f.subplots_adjust(left=0.107, right=0.974, bottom=0.06, top=0.916, hspace=0.57, wspace=0.35)
    names = ["MeanPub", "MeanRaw", "ZeroFill", "Average"]
    lab = ["Public correction", "Raw cache", "Zero fill", "Average"]
    f.legend(
        handles=[line(q, r, s) for q, r, s in zip(palette, marks, lab)],
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.52, 0.995),
    )
    for i, t in enumerate(TASKS):
        for j, metric in enumerate(["validation_acc", "validation_loss"]):
            a = g[i, j]
            axes(a, t + "   /   " + ["Accuracy", "Loss"][j], chr(97 + i * 2 + j))
            for k in reversed(range(len(names))):
                s = u.loc[(t, "Adaptive_" + names[k]), metric]
                a.plot(
                    s.index,
                    s.values * (1 if j else 100),
                    color=palette[k],
                    marker=marks[k],
                    markevery=(8 + k * 9, 50),
                    ms=3.7,
                    ls=["-", "--", "-.", ":"][k],
                    lw=1.25,
                    mec="white",
                    mew=0.35,
                )
            a.set(
                xticks=[1, 50, 100, 150, 200], xlim=(-1, 203), ylabel=["Accuracy (%)", "Validation loss"][j]
            )
            if i == 3:
                a.set_xlabel("Training round")
    save(f, "S1_training")


if __name__ == "__main__":
    RESULTS, OUTPUT = paths()
    tolerance()
    sequence()
    training()
