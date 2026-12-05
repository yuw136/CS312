"""Plot Part (a)'s four recipes using only the observed d4-d7 runs."""

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


OUTPUT_DIR = Path(__file__).resolve().parent
SETUPS = (
    ("Baseline", 0.003, "linear", 0.0, "#2563eb", "o"),
    ("Constant LR", 0.003, "constant", 0.0, "#ea580c", "s"),
    ("Dropout", 0.003, "linear", 0.2, "#15803d", "^"),
    ("High LR", 0.03, "linear", 0.0, "#9333ea", "D"),
)


def main():
    payload = json.loads((OUTPUT_DIR / "p2_final_metrics.json").read_text(encoding="utf-8-sig"))
    rows = [row for row in payload["rows"]
            if row["experiment"] == "p2a-d4-d9-v2" and row["depth"] in (4, 5, 6, 7)]
    assert len(rows) == 16
    assert all(row["batch_size"] == 64 and row["num_train_sequences"] == 600_000 for row in rows)
    assert all(math.isfinite(row["val_loss"]) and row["val_loss"] > 0 for row in rows)
    parameter_by_depth = {}
    for depth in (4, 5, 6, 7):
        values = {row["parameter_count"] for row in rows if row["depth"] == depth}
        assert len(values) == 1
        parameter_by_depth[depth] = values.pop()

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none",
    })
    figure, axis = plt.subplots(figsize=(10.2, 7.2), layout="constrained")
    selected_rows = []
    for name, learning_rate, schedule, dropout, color, marker in SETUPS:
        selected = sorted(
            [row for row in rows
             if math.isclose(row["learning_rate"], learning_rate, rel_tol=0, abs_tol=1e-12)
             and row["lr_schedule"] == schedule
             and row["dropout"] == dropout],
            key=lambda row: row["depth"],
        )
        assert [row["depth"] for row in selected] == [4, 5, 6, 7]
        selected_rows.extend({"setup": name, **row} for row in selected)
        axis.plot(
            [row["parameter_count"] / 1e6 for row in selected],
            [row["val_loss"] for row in selected],
            color=color, marker=marker, markersize=7.5, markerfacecolor="white",
            markeredgewidth=1.7, linewidth=2,
            label=f"{name}: LR {learning_rate:g}, {schedule}, dropout {dropout:g}",
        )

    axis.set_xscale("log", base=10)
    axis.set_yscale("log", base=10)
    x_ticks = [parameter_by_depth[depth] / 1e6 for depth in (4, 5, 6, 7)]
    axis.xaxis.set_major_locator(FixedLocator(x_ticks))
    axis.set_xticklabels([f"{value:.2f}M\nd{depth}" for depth, value in zip((4, 5, 6, 7), x_ticks)])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_major_locator(FixedLocator([3.0, 3.1, 3.2, 3.3, 3.4]))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:.1f}"))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_ylim(2.96, 3.49)
    axis.margins(x=0.065)
    axis.set_xlabel("Model parameters (log scale)", labelpad=10)
    axis.set_ylabel("Final validation loss (log scale)", labelpad=10)
    axis.set_title("Part (a): model scaling, d4\N{EN DASH}d7", fontsize=18, fontweight="bold", pad=35)
    axis.text(0.5, 1.025, "Batch size 64 | 600k training sequences | 1 epoch",
              ha="center", va="bottom", transform=axis.transAxes, color="#475569", fontsize=11)
    axis.grid(which="major", alpha=0.2)
    axis.set_axisbelow(True)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2,
                frameon=False, fontsize=9.5, columnspacing=1.5, handlelength=2.3)
    figure.supxlabel("Both axes are logarithmic; ticks show original values. Lines connect observations, without fitting.",
                     fontsize=9, color="#475569")
    assert axis.get_xscale() == axis.get_yscale() == "log"
    assert len(axis.lines) == 4 and all(len(line.get_xdata()) == 4 for line in axis.lines)

    for extension in ("png", "svg"):
        destination = OUTPUT_DIR / f"p2a_d4_d7_loglog.{extension}"
        figure.savefig(destination, dpi=220, facecolor="white", bbox_inches="tight")
        print(destination)
    plt.close(figure)

    destination = OUTPUT_DIR / "p2a_d4_d7_metrics.csv"
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected_rows[0]))
        writer.writeheader()
        writer.writerows(selected_rows)
    print(destination)
    print("Validated 16 observations: four setups, each with d4, d5, d6, d7; both axes logarithmic.")


if __name__ == "__main__":
    main()
