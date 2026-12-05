"""Plot exported P2 final validation losses without fitting or changing values."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


OUTPUT_DIR = Path(__file__).resolve().parent
INPUT_PATH = OUTPUT_DIR / "p2_final_metrics.json"
COLORS = {64: "#2563eb", 128: "#ea580c"}
MODEL_EXPERIMENTS = {64: "p2a-d4-d9-v2", 128: "p2bc-model-data-scaling-v1"}
DATA_SIZES = (75_000, 150_000, 300_000, 600_000)


def is_standard_recipe(row):
    return (
        math.isclose(float(row["learning_rate"]), 0.003, rel_tol=0, abs_tol=1e-12)
        and row["lr_schedule"] == "linear"
        and float(row["dropout"]) == 0.0
    )


def select_points(rows):
    """Keep the requested runs and reject missing or duplicate measurements."""
    model_rows = [
        row for row in rows
        if row["batch_size"] in MODEL_EXPERIMENTS
        and row["experiment"] == MODEL_EXPERIMENTS[row["batch_size"]]
        and row["num_train_sequences"] == 600_000
        and row["depth"] in (range(4, 10) if row["batch_size"] == 64 else (4, 6, 8, 9))
        and is_standard_recipe(row)
    ]
    # The 600k/batch-64 endpoint comes from (a); all other data-scaling
    # points come from (b). This avoids silently choosing between repeated runs.
    data_rows = [
        row for row in rows
        if row["batch_size"] in COLORS
        and row["depth"] == 6
        and row["num_train_sequences"] in DATA_SIZES
        and row["experiment"] == (
            "p2a-d4-d9-v2"
            if row["batch_size"] == 64 and row["num_train_sequences"] == 600_000
            else "p2bc-model-data-scaling-v1"
        )
        and is_standard_recipe(row)
    ]

    assert len(model_rows) == 10, f"Expected 10 model-scaling points, got {len(model_rows)}"
    assert len(data_rows) == 8, f"Expected 8 data-scaling points, got {len(data_rows)}"
    assert len({(r["batch_size"], r["parameter_count"]) for r in model_rows}) == 10, (
        "Model-scaling data has duplicate parameter-count/batch pairs"
    )
    assert len({(r["batch_size"], r["num_train_sequences"]) for r in data_rows}) == 8, (
        "Data-scaling data has duplicate sequence-count/batch pairs"
    )
    for batch, expected_depths in ((64, set(range(4, 10))), (128, {4, 6, 8, 9})):
        assert {r["depth"] for r in model_rows if r["batch_size"] == batch} == expected_depths
        assert {
            r["num_train_sequences"] for r in data_rows if r["batch_size"] == batch
        } == set(DATA_SIZES)
    assert len({r["parameter_count"] for r in data_rows}) == 1, (
        "Data-scaling points must use the same d6 parameter count"
    )
    for row in model_rows + data_rows:
        assert row["parameter_count"] > 0 and row["num_train_sequences"] > 0
        assert math.isfinite(float(row["val_loss"])), f"Nonfinite loss in {row}"
    return model_rows, data_rows


def style_axis(axis, *, loglog=False):
    if loglog:
        axis.set_yscale("log", base=10)
        low, high = axis.get_ylim()
        step = 0.1 if high - low < 0.8 else 0.2
        ticks = [
            round(index * step, 10)
            for index in range(math.ceil(low / step), math.floor(high / step) + 1)
        ]
        axis.yaxis.set_major_locator(FixedLocator(ticks))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:.1f}"))
        axis.yaxis.set_minor_locator(NullLocator())
    axis.set_ylabel("Final validation loss (log scale)" if loglog else "Final validation loss")
    axis.grid(axis="both", which="major", alpha=0.22, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(axis="both", length=4, color="#64748b")
    axis.legend(frameon=False, title="Effective batch size")


def plot_model(axis, rows, *, loglog=False):
    for batch in COLORS:
        selected = sorted(
            (row for row in rows if row["batch_size"] == batch),
            key=lambda row: row["parameter_count"],
        )
        x = [row["parameter_count"] / 1e6 for row in selected]
        y = [row["val_loss"] for row in selected]
        axis.plot(x, y, "o-", color=COLORS[batch], label=str(batch), linewidth=1.8, markersize=5)
        if batch == 64:
            for value, loss, row in zip(x, y, selected):
                axis.annotate(
                    f"d{row['depth']}", (value, loss), xytext=(0, -14),
                    textcoords="offset points", ha="center", va="center",
                    fontsize=8, color=COLORS[batch],
                )
    ticks = sorted({row["parameter_count"] / 1e6 for row in rows})
    axis.set_xscale("log")
    axis.xaxis.set_major_locator(FixedLocator(ticks))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:,.1f}"))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_xlabel("Model parameters (millions; logarithmic scale)")
    axis.set_title("Model scaling at 600k training sequences", pad=13, fontweight="bold")
    axis.margins(x=0.08, y=0.15)
    style_axis(axis, loglog=loglog)


def plot_data(axis, rows, *, loglog=False):
    for batch in COLORS:
        selected = sorted(
            (row for row in rows if row["batch_size"] == batch),
            key=lambda row: row["num_train_sequences"],
        )
        axis.plot(
            [row["num_train_sequences"] for row in selected],
            [row["val_loss"] for row in selected],
            "o-", color=COLORS[batch], label=str(batch), linewidth=1.8, markersize=5,
        )
    axis.set_xscale("log", base=10 if loglog else 2)
    axis.xaxis.set_major_locator(FixedLocator(DATA_SIZES))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value / 1000:g}k"))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_xlabel("Training sequences (logarithmic scale)" if loglog else "Training sequences (logarithmic scale, base 2)")
    axis.set_title("Data scaling with the d6 model", pad=13, fontweight="bold")
    axis.margins(x=0.08, y=0.10)
    style_axis(axis, loglog=loglog)


def save_figure(figure, stem):
    for extension in ("png", "svg"):
        destination = OUTPUT_DIR / f"{stem}.{extension}"
        figure.savefig(destination, dpi=220, facecolor="white", bbox_inches="tight")
        print(destination)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loglog", action="store_true", help="Use log scales on both axes and save separate loglog figures.")
    args = parser.parse_args()
    payload = json.loads(INPUT_PATH.read_text(encoding="utf-8-sig"))
    model_rows, data_rows = select_points(payload["rows"])
    if args.loglog:
        assert all(row["val_loss"] > 0 for row in model_rows + data_rows)
    suffix = "loglog" if args.loglog else "log_x"
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "legend.title_fontsize": 9,
        "svg.fonttype": "none",
    })

    figure, axis = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    plot_model(axis, model_rows, loglog=args.loglog)
    save_figure(figure, f"model_scaling_{suffix}")

    figure, axis = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    plot_data(axis, data_rows, loglog=args.loglog)
    save_figure(figure, f"data_scaling_{suffix}")

    figure, axes = plt.subplots(1, 2, figsize=(13.8, 5.1), layout="constrained")
    plot_model(axes[0], model_rows, loglog=args.loglog)
    plot_data(axes[1], data_rows, loglog=args.loglog)
    figure.suptitle(
        ("P2 log-log scaling" if args.loglog else "P2 scaling observations")
        + " | LR 0.003, linear schedule, dropout 0",
        fontsize=14, fontweight="bold",
    )
    figure.supxlabel(
        "Both axes are logarithmic; ticks show original values. Raw loss, no floor subtracted; lines connect observations."
        if args.loglog else "Observed final losses; lines connect measurements without fitting.",
        fontsize=9,
    )
    if args.loglog:
        assert all(axis.get_xscale() == axis.get_yscale() == "log" for axis in axes)
    save_figure(figure, f"scaling_summary_{suffix}")
    print(f"Validated {len(model_rows)} model-scaling points and {len(data_rows)} data-scaling points.")


if __name__ == "__main__":
    main()
