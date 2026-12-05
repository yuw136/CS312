"""Reproduce p1a single-variable comparisons from the captured W&B metrics."""

import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator


ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "p1a_final_metrics.json").read_text(encoding="utf-8"))
RUNS = DATA["runs"]
LR_VALUES = [0.001, 0.003, 0.03]
BATCH_VALUES = [64, 128]
WARMUP_VALUES = [0.01, 0.05]
TRAIN_COLOR = "#2563A6"
VAL_COLOR = "#D25D29"
INK = "#203044"
MUTED = "#586778"


def validate_data():
    expected = set(itertools.product(LR_VALUES, BATCH_VALUES, WARMUP_VALUES))
    observed = {
        (r["learning_rate"], r["batch_size"], r["warmup_percent"])
        for r in RUNS
    }
    assert len(RUNS) == len(observed) == 12
    assert observed == expected, "The single-variable comparisons require a complete grid."
    assert len({r["run_id"] for r in RUNS}) == 12
    for run in RUNS:
        assert run["warmup_steps"] == int(run["total_steps"] * run["warmup_percent"])


def plot_comparisons(variable, fixed_keys, groups, title, xlabel, filename):
    nrows = 2 if len(groups) == 4 else 3
    fig, axes = plt.subplots(nrows, 2, figsize=(13, 3.05 * nrows + 1.95))
    fig.patch.set_facecolor("white")
    fig.suptitle(title, x=0.075, y=0.978, ha="left", fontsize=22, weight="bold", color=INK)
    fig.text(0.075, 0.929, "P1a | Final logged losses | Other hyperparameters fixed within each panel",
             ha="left", fontsize=11, color=MUTED)
    handles = [
        Line2D([0], [0], color=VAL_COLOR, marker="o", lw=2.3, label="Final validation loss"),
        Line2D([0], [0], color=TRAIN_COLOR, marker="s", lw=2.3, label="Final train loss (last batch)"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.071, 0.91),
               ncol=2, frameon=False, fontsize=10.5, handlelength=2.6, columnspacing=3)

    for ax, group in zip(axes.flat, groups):
        fixed = dict(zip(fixed_keys, group))
        selected = sorted(
            [r for r in RUNS if all(r[k] == v for k, v in fixed.items())],
            key=lambda r: r[variable],
        )
        expected_points = 3 if variable == "learning_rate" else 2
        assert len(selected) == expected_points
        xs = [r[variable] * (100 if variable == "warmup_percent" else 1) for r in selected]
        for key, color, marker, offset, va in [
            ("val_loss", VAL_COLOR, "o", 9, "bottom"),
            ("train_loss", TRAIN_COLOR, "s", -10, "top"),
        ]:
            ys = [r[key] for r in selected]
            ax.plot(xs, ys, color=color, marker=marker, linewidth=2.2,
                    markersize=6, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
            for x, y in zip(xs, ys):
                ax.annotate(f"{y:.4f}", (x, y), xytext=(0, offset), textcoords="offset points",
                            ha="center", va=va, fontsize=9, color=color,
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.92})

        def display(k, v):
            if k == "warmup_percent":
                return f"Warmup = {v:.0%}"
            if k == "batch_size":
                return f"Batch = {v}"
            return f"LR = {v:g}"

        ax.set_title("  |  ".join(display(k, v) for k, v in fixed.items()),
                     loc="left", pad=12, fontsize=12, color=INK, weight="semibold")
        if variable == "learning_rate":
            ax.set_xscale("log")
            ax.set_xlim(0.0007, 0.043)
            ax.xaxis.set_minor_locator(NullLocator())
        else:
            margin = (max(xs) - min(xs)) * 0.18
            ax.set_xlim(min(xs) - margin, max(xs) + margin)
        ax.xaxis.set_major_locator(FixedLocator(xs))
        ax.set_xticklabels([f"{x:g}%" if variable == "warmup_percent" else f"{x:g}" for x in xs])
        ax.set_ylim(2.86, 3.065)
        ax.set_yticks([2.88, 2.92, 2.96, 3.00, 3.04])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_xlabel(xlabel, color=MUTED, labelpad=7, fontsize=10)
        ax.set_ylabel("Final loss", color=MUTED, fontsize=10)
        ax.tick_params(colors=MUTED, labelsize=9.5, length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E4E9EF", linewidth=0.8)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for spine in ["bottom", "left"]:
            ax.spines[spine].set_color("#CDD5DF")

    fig.subplots_adjust(left=0.075, right=0.97, top=0.825, bottom=0.125,
                        hspace=0.60 if nrows == 3 else 0.55, wspace=0.23)
    fig.text(0.075, 0.051, "Same y-axis scale in every panel. Points are observed runs; lines only connect tested settings.",
             fontsize=9, color=MUTED)
    fig.text(0.075, 0.029, "Actual W&B config used (r5 LR = 0.001; r7 warmup = 5%). Source: cs312 / p1a_12_run_grid_lr_wp_bs.",
             fontsize=8.5, color=MUTED)
    for suffix in ["png", "svg"]:
        path = ROOT / f"{filename}.{suffix}"
        fig.savefig(path, dpi=190, facecolor="white")
        print(path)
    plt.close(fig)


def main():
    validate_data()
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    plot_comparisons(
        "learning_rate", ["batch_size", "warmup_percent"],
        list(itertools.product(BATCH_VALUES, WARMUP_VALUES)),
        "Vary learning rate", "Learning rate (log scale)", "p1a_vary_learning_rate",
    )
    plot_comparisons(
        "warmup_percent", ["learning_rate", "batch_size"],
        list(itertools.product(LR_VALUES, BATCH_VALUES)),
        "Vary warmup rate", "Warmup rate", "p1a_vary_warmup_rate",
    )
    plot_comparisons(
        "batch_size", ["learning_rate", "warmup_percent"],
        list(itertools.product(LR_VALUES, WARMUP_VALUES)),
        "Vary batch size", "Batch size (sequences / optimizer update)", "p1a_vary_batch_size",
    )
    print("Verified: 12 unique runs, complete 3 x 2 x 2 grid, 16 controlled comparisons.")


if __name__ == "__main__":
    main()
