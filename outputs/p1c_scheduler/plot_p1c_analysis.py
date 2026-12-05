"""Two compact p1c figures, preserving the four original six-run blocks."""

import itertools
import json
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter


ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "p1c_final_metrics.json").read_text(encoding="utf-8"))
RUNS, BLOCKS = DATA["runs"], DATA["blocks"]
SCHEDULES = ["linear", "wsd0.2", "cos"]
SCHEDULE_LABELS = ["Linear", "WSD (20%)", "Cosine"]
INK, MUTED = "#203044", "#586778"
VAL, TRAIN = "#D25D29", "#2563A6"


def fmt(factor, value):
    return f"{value:.0%}" if factor == "wp" else f"{value:g}"


def compute_summary():
    assert DATA["all_finished"] and len(RUNS) == 24
    assert {r["run"] for r in RUNS} == set(range(24))
    summary = []
    for block in BLOCKS:
        members = [r for r in RUNS if block["run_start"] <= r["run"] <= block["run_end"]]
        factor = block["factor"]
        assert len(members) == 6
        assert {(r["schedule"], r[factor]) for r in members} == set(
            itertools.product(SCHEDULES, [block["low"], block["high"]])
        )
        assert all(all(r[k] == v for k, v in block["fixed"].items()) for r in members)
        entries = []
        for schedule in SCHEDULES:
            pair = sorted([r for r in members if r["schedule"] == schedule], key=lambda r: r[factor])
            assert len(pair) == 2
            low, high = pair
            entries.append({
                "schedule": schedule,
                "low_run": low["run"], "high_run": high["run"],
                "low_train": low["train"], "high_train": high["train"],
                "low_val": low["val"], "high_val": high["val"],
                "mean_train": fmean(r["train"] for r in pair),
                "mean_val": fmean(r["val"] for r in pair),
                "delta_train": high["train"] - low["train"],
                "delta_val": high["val"] - low["val"],
            })
        summary.append({**block, "schedules": entries})
    return summary


def save(fig, stem):
    for suffix in ["png", "svg"]:
        path = ROOT / f"{stem}.{suffix}"
        fig.savefig(path, dpi=190, facecolor="white")
        print(path)
    plt.close(fig)


def scheduler_means(summary):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))
    fig.suptitle("P1c | Scheduler comparison by variable", x=0.075, y=0.975,
                 ha="left", fontsize=23, weight="bold", color=INK)
    fig.text(0.075, 0.926, "Each point averages the low and high settings in the same six-run block (n = 2).",
             fontsize=11, color=MUTED)
    fig.legend(handles=[
        Line2D([0], [0], color=VAL, marker="o", lw=2.4, label="Mean final validation loss"),
        Line2D([0], [0], color=TRAIN, marker="s", lw=2.4, label="Mean final train loss"),
    ], loc="upper left", bbox_to_anchor=(0.07, 0.908), ncol=2, frameon=False, fontsize=11, columnspacing=3)
    for ax, block in zip(axes.flat, summary):
        factor = block["factor"]
        level_text = f"{fmt(factor, block['low'])} and {fmt(factor, block['high'])}"
        ax.set_title(f"{block['label']}: {level_text}", loc="left", fontsize=14, weight="bold", color=INK, pad=32)
        names = {"lr": "LR", "wd": "WD", "bs": "batch", "wp": "warmup"}
        fixed = "; ".join(f"{names[k]} = {fmt(k, v)}" for k, v in block["fixed"].items())
        ax.text(0, 1.03, "Fixed: " + fixed, transform=ax.transAxes, fontsize=9.8, color=MUTED)
        for metric, color, marker, offset, va in [
            ("mean_val", VAL, "o", 10, "bottom"),
            ("mean_train", TRAIN, "s", -10, "top"),
        ]:
            ys = [r[metric] for r in block["schedules"]]
            ax.plot(range(3), ys, color=color, marker=marker, lw=2.4, ms=6.5,
                    markeredgecolor="white", markeredgewidth=0.8)
            for x, y in enumerate(ys):
                ax.annotate(f"{y:.5f}", (x, y), xytext=(0, offset), textcoords="offset points",
                            ha="center", va=va, fontsize=10, color=color,
                            bbox={"facecolor":"white", "edgecolor":"none", "pad":0.5})
        ax.set_xticks(range(3), SCHEDULE_LABELS)
        ax.set_xlim(-0.3, 2.3)
        ax.set_ylim(2.87, 3.005)
        ax.set_yticks([2.88, 2.91, 2.94, 2.97, 3.00])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_xlabel("Scheduler", fontsize=11, color=MUTED, labelpad=9)
        ax.set_ylabel("Mean final loss", fontsize=11, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=10, length=0, pad=8)
        ax.grid(axis="y", color="#E4E9EF", lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#CDD5DF")
    fig.subplots_adjust(left=0.075, right=0.975, top=0.79, bottom=0.13, hspace=0.66, wspace=0.23)
    fig.text(0.075, 0.055, "24 finished runs; four blocks of 6. Repeated baseline configs stay in their original blocks.", fontsize=9.5, color=MUTED)
    fig.text(0.075, 0.027, "WSD (20%) = wsd0.2. Train loss is the last batch. Same y-axis scale across panels.", fontsize=9.5, color=MUTED)
    save(fig, "p1c_scheduler_means")


def interaction_changes(summary):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8))
    fig.suptitle("P1c | What changes when the variable increases?", x=0.155, y=0.965,
                 ha="left", fontsize=22, weight="bold", color=INK)
    fig.text(0.155, 0.895, "Cell = final loss at HIGH setting minus final loss at LOW setting, within the same scheduler.",
             fontsize=10.7, color=MUTED)
    fig.text(0.155, 0.848, "Blue / negative: lower loss at HIGH.     Red / positive: higher loss at HIGH.", fontsize=11, color=MUTED)
    cmap = LinearSegmentedColormap.from_list("effect", ["#1D64A5", "#F7F9FC", "#BD403B"])
    norm = TwoSlopeNorm(vmin=-0.05, vcenter=0, vmax=0.05)
    row_labels = [f"{b['label']}\n{fmt(b['factor'], b['low'])} → {fmt(b['factor'], b['high'])}" for b in summary]
    for index, (ax, metric, title) in enumerate(zip(axes, ["delta_val", "delta_train"], ["Final validation loss", "Final train loss"])):
        matrix = np.array([[entry[metric] for entry in b["schedules"]] for b in summary])
        im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(title, fontsize=15, weight="bold", color=INK, pad=16)
        ax.set_xticks(range(3), SCHEDULE_LABELS)
        ax.set_yticks(range(4), row_labels if index == 0 else [""] * 4)
        ax.tick_params(axis="both", length=0, pad=10, colors=MUTED, labelsize=11)
        ax.set_xlabel("Scheduler", fontsize=11, color=MUTED, labelpad=12)
        for row in range(4):
            for col in range(3):
                value = matrix[row, col]
                ax.text(col, row, f"{value:+.5f}", ha="center", va="center", fontsize=13,
                        weight="semibold", color="white" if abs(value) > 0.034 else INK)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=3)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=0.155, right=0.885, top=0.735, bottom=0.20, wspace=0.10)
    color_ax = fig.add_axes([0.915, 0.20, 0.018, 0.535])
    colorbar = fig.colorbar(im, cax=color_ax)
    colorbar.set_label("Change in final loss (HIGH − LOW)", color=MUTED, fontsize=10)
    colorbar.ax.tick_params(labelsize=9, colors=MUTED)
    colorbar.outline.set_visible(False)
    fig.text(0.155, 0.085, "Each cell is one matched low/high comparison. Other hyperparameters are fixed within that block.", fontsize=9.8, color=MUTED)
    fig.text(0.155, 0.04, "Fixed data and epoch budget; batch 64 / 128 use 9,375 / 4,688 updates. Source: cs312 / p1c-pairs-v1.", fontsize=9.5, color=MUTED)
    save(fig, "p1c_scheduler_size_effects")


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans", "svg.fonttype":"none"})
    summary = compute_summary()
    scheduler_means(summary)
    interaction_changes(summary)
    (ROOT / "p1c_analysis_values.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Validated four complete 2-level x 3-scheduler blocks; other config values fixed within each block.")
    for block in summary:
        print(block["label"])
        for entry in block["schedules"]:
            print(entry["schedule"], "mean_val=", round(entry["mean_val"], 6), "delta_val=", round(entry["delta_val"], 6))


if __name__ == "__main__":
    main()
