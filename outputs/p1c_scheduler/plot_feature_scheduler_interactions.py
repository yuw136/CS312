"""Interaction plots preserving all p1c feature levels and individual runs."""

from plot_p1c_analysis import (
    INK, MUTED, FormatStrFormatter, Line2D, compute_summary, fmt, plt, save,
)


COLORS = {"linear": "#2473B4", "wsd0.2": "#D65B38", "cos": "#208570"}
MARKERS = {"linear": "o", "wsd0.2": "s", "cos": "^"}
LABELS = {"linear": "Linear", "wsd0.2": "WSD (20%)", "cos": "Cosine"}
ORDER = ["lr", "wd", "wp", "bs"]


def spread_labels(values, gap=0.0055):
    """Separate endpoint labels in display space; leaders retain the true values."""
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    positions = [ordered[0][1]]
    for _, value in ordered[1:]:
        positions.append(max(value, positions[-1] + gap))
    shift = (sum(positions) - sum(values)) / len(values)
    return {index: position - shift for (index, _), position in zip(ordered, positions)}


def plot_interactions(summary, metric):
    is_validation = metric == "val"
    ylabel = "Final validation loss" if is_validation else "Final train loss (last batch)"
    title = "P1c | How each feature changes scheduler performance"
    if not is_validation:
        title = "P1c | Training-loss companion"
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle(title, x=0.075, y=0.974, ha="left", fontsize=24, weight="bold", color=INK)
    fig.text(0.075, 0.929,
             "Each panel varies one feature; the other settings are fixed. Each point is one completed run.",
             fontsize=11.5, color=MUTED)
    fig.legend(handles=[
        Line2D([0], [0], color=COLORS[s], marker=MARKERS[s], lw=2.5, ms=7, label=LABELS[s])
        for s in COLORS
    ], loc="upper left", bbox_to_anchor=(0.069, 0.908), ncol=3,
       frameon=False, fontsize=12, columnspacing=3, handlelength=2.5)
    fig.text(0.65, 0.879, "Lower loss is better", fontsize=11.5, color=MUTED)

    for panel, (ax, factor) in enumerate(zip(axes.flat, ORDER)):
        block = next(b for b in summary if b["factor"] == factor)
        entries = block["schedules"]
        ax.set_title(f"{chr(ord('A') + panel)}  {block['label']}", loc="left",
                     fontsize=16, weight="bold", color=INK, pad=33)
        short = {"lr": "LR", "wd": "WD", "bs": "batch", "wp": "warmup"}
        fixed = "; ".join(f"{short[k]} = {fmt(k, v)}" for k, v in block["fixed"].items())
        ax.text(0, 1.035, "Fixed: " + fixed, transform=ax.transAxes, fontsize=10.2, color=MUTED)
        for entry in entries:
            scheduler = entry["schedule"]
            ax.plot([0, 1], [entry[f"low_{metric}"], entry[f"high_{metric}"]],
                    color=COLORS[scheduler], marker=MARKERS[scheduler], linewidth=2.6,
                    markersize=7.5, markeredgecolor="white", markeredgewidth=0.9, zorder=3)
        for x, level in [(0, "low"), (1, "high")]:
            values = [entry[f"{level}_{metric}"] for entry in entries]
            label_y = spread_labels(values)
            for index, entry in enumerate(entries):
                value = values[index]
                label_x = -0.07 if x == 0 else 1.07
                ax.annotate(f"{value:.4f}", xy=(x, value), xytext=(label_x, label_y[index]),
                            textcoords="data", ha="right" if x == 0 else "left", va="center",
                            color=COLORS[entry["schedule"]], fontsize=10.3,
                            arrowprops={"arrowstyle": "-", "color": COLORS[entry["schedule"]],
                                        "lw": 0.65, "alpha": 0.65},
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
        ax.set_xticks([0, 1], [fmt(factor, block["low"]), fmt(factor, block["high"])])
        ax.set_xlim(-0.32, 1.32)
        if is_validation:
            ax.set_ylim(2.915, 3.007)
            ax.set_yticks([2.92, 2.94, 2.96, 2.98, 3.00])
        else:
            ax.set_ylim(2.870, 2.962)
            ax.set_yticks([2.88, 2.90, 2.92, 2.94, 2.96])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_xlabel(block["label"], fontsize=11, color=MUTED, labelpad=9)
        ax.set_ylabel(ylabel, fontsize=11, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=10.5, length=0, pad=8)
        ax.grid(axis="y", color="#E4E9EF", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#CDD5DF")
        for position, entry in zip([0.00, 0.36, 0.72], entries):
            label = LABELS[entry["schedule"]].replace(" (20%)", "")
            ax.text(position, -0.29, f"{label} Δ {entry[f'delta_{metric}']:+.4f}",
                    transform=ax.transAxes, fontsize=10, color=COLORS[entry["schedule"]])

    fig.subplots_adjust(left=0.075, right=0.98, top=0.80, bottom=0.17, hspace=0.70, wspace=0.25)
    fig.text(0.075, 0.065, "Δ = loss at the higher feature value − loss at the lower value. A negative Δ means improvement.",
             fontsize=10, color=MUTED)
    fig.text(0.075, 0.040, "Two tested values per feature, one seed (42). Lines connect observations; only within-panel comparisons hold other features fixed.",
             fontsize=9.5, color=MUTED)
    fig.text(0.075, 0.015, "Source: cs312 / p1c-pairs-v1. Fixed data/epoch budget; batch 64 / 128 use 9,375 / 4,688 updates. WSD uses 20% decay.",
             fontsize=9.5, color=MUTED)
    save(fig, f"p1c_feature_scheduler_{'validation' if is_validation else 'train'}")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    summary = compute_summary()
    plot_interactions(summary, "val")
    plot_interactions(summary, "train")


if __name__ == "__main__":
    main()
