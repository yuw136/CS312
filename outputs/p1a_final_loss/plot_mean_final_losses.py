"""Average final losses over the other two factors in the complete p1a grid."""

import json
from statistics import fmean

from plot_final_losses import (
    ROOT, RUNS, TRAIN_COLOR, VAL_COLOR, INK, MUTED,
    FixedLocator, FormatStrFormatter, NullLocator, plt, validate_data,
)


SPECS = [
    ("learning_rate", "Learning rate", "Learning rate (log scale)",
     "Batch size x warmup combinations", 4),
    ("warmup_percent", "Warmup rate", "Warmup rate",
     "Learning rate x batch size combinations", 6),
    ("batch_size", "Batch size", "Batch size (sequences / optimizer update)",
     "Learning rate x warmup combinations", 6),
]


def aggregate(variable, expected_count):
    rows = []
    for value in sorted({r[variable] for r in RUNS}):
        members = [r for r in RUNS if r[variable] == value]
        assert len(members) == expected_count
        rows.append({
            variable: value,
            "n_runs": len(members),
            "run_ids": [r["run_id"] for r in members],
            "mean_final_train_loss": fmean(r["train_loss"] for r in members),
            "mean_final_validation_loss": fmean(r["val_loss"] for r in members),
        })
    # Every factor level has equal coverage of the other two parameters.
    for metric, raw_metric in [
        ("mean_final_train_loss", "train_loss"),
        ("mean_final_validation_loss", "val_loss"),
    ]:
        assert abs(fmean(r[metric] for r in rows) - fmean(r[raw_metric] for r in RUNS)) < 1e-12
    return rows


def plot_means(variable, title, xlabel, averaged_over, expected_count, rows):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.patch.set_facecolor("white")
    fig.suptitle(f"{title}: mean final loss", x=0.11, y=0.97,
                 ha="left", fontsize=20, weight="bold", color=INK)
    fig.text(0.11, 0.895, f"Equal-weight average over {expected_count} runs per point",
             fontsize=11, color=MUTED)
    xs = [r[variable] * (100 if variable == "warmup_percent" else 1) for r in rows]
    for metric, color, marker, label, offset, va in [
        ("mean_final_validation_loss", VAL_COLOR, "o", "Mean final validation loss", 10, "bottom"),
        ("mean_final_train_loss", TRAIN_COLOR, "s", "Mean final train loss", -10, "top"),
    ]:
        ys = [r[metric] for r in rows]
        ax.plot(xs, ys, color=color, marker=marker, linewidth=2.5, markersize=7,
                markeredgecolor="white", markeredgewidth=1, label=label)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.5f}", (x, y), xytext=(0, offset), textcoords="offset points",
                        ha="center", va=va, color=color, fontsize=11,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7})
    if variable == "learning_rate":
        ax.set_xscale("log")
        ax.set_xlim(0.0007, 0.045)
        ax.xaxis.set_minor_locator(NullLocator())
    else:
        margin = (max(xs) - min(xs)) * 0.2
        ax.set_xlim(min(xs) - margin, max(xs) + margin)
    ax.xaxis.set_major_locator(FixedLocator(xs))
    ax.set_xticklabels([f"{x:g}%" if variable == "warmup_percent" else f"{x:g}" for x in xs])
    ax.set_ylim(2.875, 3.035)
    ax.set_yticks([2.88, 2.92, 2.96, 3.00, 3.04])
    ax.set_ylim(2.875, 3.035)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_xlabel(xlabel, fontsize=11, color=MUTED, labelpad=10)
    ax.set_ylabel("Mean final loss", fontsize=11, color=MUTED, labelpad=9)
    ax.tick_params(colors=MUTED, labelsize=10.5, length=0, pad=8)
    ax.grid(axis="y", color="#E4E9EF", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#CDD5DF")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.16), ncol=2,
              frameon=False, fontsize=10, columnspacing=2)
    fig.subplots_adjust(left=0.11, right=0.96, bottom=0.23, top=0.75)
    fig.text(0.11, 0.08, f"Averaged over: {averaged_over}. Same y-axis scale across all three charts.",
             fontsize=8.5, color=MUTED)
    fig.text(0.11, 0.035, "Source: p1a W&B runs, actual config. Train loss uses each run's last training batch.",
             fontsize=8.5, color=MUTED)
    for extension in ["png", "svg"]:
        path = ROOT / f"p1a_mean_{variable}.{extension}"
        fig.savefig(path, dpi=180, facecolor="white")
        print(path)
    plt.close(fig)


def main():
    validate_data()
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    summary = {}
    for variable, title, xlabel, averaged_over, expected_count in SPECS:
        rows = aggregate(variable, expected_count)
        summary[variable] = rows
        plot_means(variable, title, xlabel, averaged_over, expected_count, rows)
    (ROOT / "p1a_mean_final_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
