"""Six-panel p1a overview: three marginal means and three pairwise means."""

import itertools
import json
from statistics import fmean

from matplotlib.lines import Line2D

from plot_final_losses import (
    ROOT, RUNS, TRAIN_COLOR, VAL_COLOR, INK, MUTED,
    FormatStrFormatter, NullLocator, plt, validate_data,
)


FACTORS = ["learning_rate", "warmup_percent", "batch_size"]
NAMES = {"learning_rate": "LR", "warmup_percent": "warmup", "batch_size": "batch size"}
VALUES = {factor: sorted({r[factor] for r in RUNS}) for factor in FACTORS}


def summarize(factors):
    records = []
    for combination in itertools.product(*(VALUES[f] for f in factors)):
        fixed = dict(zip(factors, combination))
        members = [r for r in RUNS if all(r[k] == v for k, v in fixed.items())]
        expected = 12 // len(list(itertools.product(*(VALUES[f] for f in factors))))
        assert len(members) == expected
        records.append({
            **fixed,
            "n_runs": len(members),
            "runs": [r["run"] for r in members],
            "train_loss": fmean(r["train_loss"] for r in members),
            "val_loss": fmean(r["val_loss"] for r in members),
        })
    for metric in ["train_loss", "val_loss"]:
        assert abs(fmean(r[metric] for r in records) - fmean(r[metric] for r in RUNS)) < 1e-12
    return records


def display(factor, value):
    return f"{value:.0%}" if factor == "warmup_percent" else f"{value:g}"


def draw_panel(ax, factors, records, letter):
    is_pair = len(factors) == 2
    remaining = [f for f in FACTORS if f not in factors]
    title = " × ".join(NAMES[f] for f in factors)
    if not is_pair:
        title = {"learning_rate": "Learning rate", "warmup_percent": "Warmup rate", "batch_size": "Batch size"}[factors[0]]
    subtitle = "Average over " + " + ".join(NAMES[f] for f in remaining)
    subtitle += f" | n = {records[0]['n_runs']} per point"
    ax.set_title(f"{letter}  {title}", loc="left", fontsize=16, weight="bold", color=INK, pad=35)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, ha="left", va="bottom", fontsize=10, color=MUTED)

    if is_pair:
        xs = list(range(len(records)))
        labels = ["\n".join(display(f, r[f]) for f in factors) for r in records]
        ax.set_xlim(-0.45, len(records) - 0.55)
        ax.set_xlabel(" / ".join(NAMES[f] for f in factors) + " combinations", fontsize=11, color=MUTED, labelpad=11)
        # A light band separates levels of the first factor in the categorical pair axis.
        group_width = len(VALUES[factors[1]])
        for group_index in range(len(VALUES[factors[0]])):
            if group_index % 2 == 0:
                ax.axvspan(group_index * group_width - 0.45,
                           (group_index + 1) * group_width - 0.55,
                           color="#F5F7FA", zorder=0)
    else:
        factor = factors[0]
        xs = [r[factor] * (100 if factor == "warmup_percent" else 1) for r in records]
        labels = [display(factor, r[factor]) for r in records]
        if factor == "learning_rate":
            ax.set_xscale("log")
            ax.set_xlim(0.00065, 0.048)
            ax.xaxis.set_minor_locator(NullLocator())
        else:
            margin = (max(xs) - min(xs)) * 0.22
            ax.set_xlim(min(xs) - margin, max(xs) + margin)
        xlabel = {"learning_rate": "Learning rate (log scale)", "warmup_percent": "Warmup rate", "batch_size": "Batch size"}[factor]
        ax.set_xlabel(xlabel, fontsize=11, color=MUTED, labelpad=11)

    for metric, color, marker, offset, va in [
        ("val_loss", VAL_COLOR, "o", 9, "bottom"),
        ("train_loss", TRAIN_COLOR, "s", -10, "top"),
    ]:
        ys = [r[metric] for r in records]
        ax.plot(xs, ys, color=color, marker=marker, linewidth=2.4, markersize=6.5,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.4f}", (x, y), xytext=(0, offset), textcoords="offset points",
                        ha="center", va=va, color=color, fontsize=9.5,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.92})
    ax.set_xticks(xs, labels)
    ax.set_yticks([2.88, 2.92, 2.96, 3.00, 3.04])
    ax.set_ylim(2.87, 3.055)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_ylabel("Mean final loss", fontsize=11, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=10.5, length=0, pad=8)
    ax.grid(axis="y", color="#E0E6EE", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#CBD5E1")


def main():
    validate_data()
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    specs = [(factor,) for factor in FACTORS] + list(itertools.combinations(FACTORS, 2))
    summaries = {"__".join(factors): summarize(factors) for factors in specs}
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.patch.set_facecolor("white")
    fig.suptitle("P1a | Single-factor and pairwise averages", x=0.06, y=0.977,
                 ha="left", fontsize=27, weight="bold", color=INK)
    fig.text(0.06, 0.932, "12 completed runs · Equal-weight means over all omitted parameter settings · Lower loss is better",
             fontsize=12, color=MUTED)
    fig.legend(handles=[
        Line2D([0], [0], color=VAL_COLOR, marker="o", lw=2.5, label="Mean final validation loss"),
        Line2D([0], [0], color=TRAIN_COLOR, marker="s", lw=2.5, label="Mean final train loss (last batch)"),
    ], loc="upper left", bbox_to_anchor=(0.055, 0.914), ncol=2, frameon=False,
       fontsize=12, handlelength=2.6, columnspacing=3)
    for index, (ax, factors) in enumerate(zip(axes.flat, specs)):
        draw_panel(ax, factors, summaries["__".join(factors)], chr(ord("A") + index))
    fig.subplots_adjust(left=0.06, right=0.975, bottom=0.14, top=0.81, wspace=0.24, hspace=0.63)
    fig.text(0.06, 0.065,
             "Top: average over the other two factors. Bottom: average over the remaining factor; the x-axis lists categorical pairs.",
             fontsize=10.5, color=MUTED)
    fig.text(0.06, 0.040,
             "Same y-axis scale in all panels. Lines connect tested settings. Fixed data/epoch budget; optimizer update counts vary with batch size.",
             fontsize=10, color=MUTED)
    fig.text(0.06, 0.016,
             "Source: cs312 / p1a_12_run_grid_lr_wp_bs · Actual W&B config used: r5 LR = 0.001, r7 warmup = 5%.",
             fontsize=9.5, color=MUTED)
    for suffix in ["png", "svg"]:
        path = ROOT / f"p1a_six_panel_overview.{suffix}"
        fig.savefig(path, dpi=190, facecolor="white")
        print(path)
    plt.close(fig)
    (ROOT / "p1a_single_and_pair_means.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print("Validated all six aggregations against the complete 12-run grid.")
    for key, rows in summaries.items():
        print(key, "points=", len(rows), "runs_per_point=", rows[0]["n_runs"])


if __name__ == "__main__":
    main()
