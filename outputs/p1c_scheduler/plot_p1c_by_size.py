"""Compare schedulers while preserving each variable's low/high settings."""

from plot_p1c_analysis import (
    INK, MUTED, SCHEDULE_LABELS, FormatStrFormatter, Line2D,
    compute_summary, fmt, plt, save,
)


LOW, HIGH = "#2563A6", "#D25D29"


def main():
    summary = compute_summary()
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))
    fig.suptitle("P1c | Scheduler performance at low vs high settings", x=0.075, y=0.975,
                 ha="left", fontsize=23, weight="bold", color=INK)
    fig.text(0.075, 0.932, "Each point is an individual run. Colors distinguish parameter size; line styles distinguish the loss metric.",
             fontsize=10.8, color=MUTED)
    fig.legend(handles=[
        Line2D([0], [0], color=LOW, marker="o", lw=2.5, label="Low setting: validation"),
        Line2D([0], [0], color=HIGH, marker="o", lw=2.5, label="High setting: validation"),
        Line2D([0], [0], color=LOW, marker="s", lw=1.8, ls="--", label="Low setting: train"),
        Line2D([0], [0], color=HIGH, marker="s", lw=1.8, ls="--", label="High setting: train"),
    ], loc="upper left", bbox_to_anchor=(0.07, 0.914), ncol=4, frameon=False, fontsize=10.5, columnspacing=2)

    for ax, block in zip(axes.flat, summary):
        factor = block["factor"]
        ax.set_title(f"{block['label']}: {fmt(factor, block['low'])} (low) vs {fmt(factor, block['high'])} (high)",
                     loc="left", fontsize=13.5, weight="bold", color=INK, pad=32)
        names = {"lr": "LR", "wd": "WD", "bs": "batch", "wp": "warmup"}
        ax.text(0, 1.03, "Fixed: " + "; ".join(f"{names[k]} = {fmt(k, v)}" for k, v in block["fixed"].items()),
                transform=ax.transAxes, fontsize=9.8, color=MUTED)
        entries = block["schedules"]
        for level, color in [("low", LOW), ("high", HIGH)]:
            ax.plot(range(3), [e[f"{level}_train"] for e in entries], color=color,
                    ls="--", marker="s", lw=1.7, ms=5.5, alpha=0.8,
                    markeredgecolor="white", markeredgewidth=0.7, zorder=2)
            ax.plot(range(3), [e[f"{level}_val"] for e in entries], color=color,
                    ls="-", marker="o", lw=2.5, ms=7,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        # Label validation values, keeping the two settings' labels separated.
        for x, entry in enumerate(entries):
            for level, other, color in [("low", "high", LOW), ("high", "low", HIGH)]:
                value = entry[f"{level}_val"]
                above = value >= entry[f"{other}_val"]
                ax.annotate(f"{value:.4f}", (x, value), xytext=(0, 10 if above else -12),
                            textcoords="offset points", ha="center", va="bottom" if above else "top",
                            fontsize=10, color=color,
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.94})
        ax.set_xticks(range(3), SCHEDULE_LABELS)
        ax.set_xlim(-0.3, 2.3)
        ax.set_ylim(2.865, 3.015)
        ax.set_yticks([2.88, 2.91, 2.94, 2.97, 3.00])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_xlabel("Scheduler", fontsize=11, color=MUTED, labelpad=9)
        ax.set_ylabel("Final loss", fontsize=11, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=10, length=0, pad=8)
        ax.grid(axis="y", color="#E4E9EF", lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#CDD5DF")

    fig.subplots_adjust(left=0.075, right=0.975, top=0.80, bottom=0.13, hspace=0.64, wspace=0.23)
    fig.text(0.075, 0.055, "Labels show validation loss. Train loss is each run's last training batch. Same y-axis scale in all panels.",
             fontsize=9.7, color=MUTED)
    fig.text(0.075, 0.027, "Source: cs312 / p1c-pairs-v1. Four original six-run blocks; 24 completed runs. WSD (20%) = wsd0.2.",
             fontsize=9.7, color=MUTED)
    save(fig, "p1c_scheduler_by_size")


if __name__ == "__main__":
    main()
