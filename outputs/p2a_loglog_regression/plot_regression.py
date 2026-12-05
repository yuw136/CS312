"""Fit four Part (a) log-log regressions on d4-d7 and evaluate d8/d9."""

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent
INPUT_PATH = OUTPUT_DIR.parent / "p2_log_scaling" / "p2_final_metrics.json"
SETUPS = (
    ("Baseline", 0.003, "linear", 0.0, "#2563eb"),
    ("Constant LR", 0.003, "constant", 0.0, "#ea580c"),
    ("Dropout", 0.003, "linear", 0.2, "#15803d"),
    ("High LR", 0.03, "linear", 0.0, "#9333ea"),
)


def main():
    source = json.loads(INPUT_PATH.read_text(encoding="utf-8-sig"))
    rows = [r for r in source["rows"] if r["experiment"] == "p2a-d4-d9-v2"]
    assert len(rows) == 24
    assert all(r["batch_size"] == 64 and r["num_train_sequences"] == 600_000 for r in rows)
    assert all(r["parameter_count"] > 0 and math.isfinite(r["val_loss"]) and r["val_loss"] > 0 for r in rows)
    params = {}
    for depth in range(4, 10):
        values = {r["parameter_count"] for r in rows if r["depth"] == depth}
        assert len(values) == 1
        params[depth] = values.pop()

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none",
    })
    figure, axis = plt.subplots(figsize=(12.5, 8.1))
    figure.subplots_adjust(left=0.085, right=0.98, bottom=0.28, top=0.86)
    fit_results, predictions, color_handles = [], [], []

    for name, learning_rate, schedule, dropout, color in SETUPS:
        selected = sorted(
            [r for r in rows if math.isclose(r["learning_rate"], learning_rate, rel_tol=0, abs_tol=1e-12)
             and r["lr_schedule"] == schedule and r["dropout"] == dropout],
            key=lambda r: r["depth"],
        )
        assert [r["depth"] for r in selected] == list(range(4, 10))
        train = [r for r in selected if r["depth"] <= 7]
        test = [r for r in selected if r["depth"] >= 8]
        x = np.log10([r["parameter_count"] for r in train])
        y = np.log10([r["val_loss"] for r in train])
        slope, intercept = np.polyfit(x, y, 1)
        # Confirm the numerical fit against the centered OLS expression.
        centered_slope = np.dot(x - x.mean(), y - y.mean()) / np.dot(x - x.mean(), x - x.mean())
        assert np.isclose(slope, centered_slope, rtol=1e-10)
        fitted_y = intercept + slope * x
        r_squared = 1 - float(np.sum((y - fitted_y) ** 2) / np.sum((y - y.mean()) ** 2))
        fit_results.append({
            "setup": name, "learning_rate": learning_rate, "lr_schedule": schedule, "dropout": dropout,
            "fit_depths": [4, 5, 6, 7], "intercept_a": float(intercept),
            "slope_b": float(slope), "train_log_space_r_squared": r_squared,
        })

        def predict(parameter_counts):
            return 10 ** (intercept + slope * np.log10(parameter_counts))

        fit_grid = np.geomspace(params[4], params[7], 100)
        extrapolation_grid = np.geomspace(params[7], params[9], 100)
        axis.plot(fit_grid / 1e6, predict(fit_grid), color=color, linewidth=1.8, zorder=2)
        axis.plot(extrapolation_grid / 1e6, predict(extrapolation_grid), color=color,
                  linewidth=1.8, linestyle="--", zorder=2)
        axis.scatter([r["parameter_count"] / 1e6 for r in train], [r["val_loss"] for r in train],
                     marker="o", s=48, facecolor="white", edgecolor=color, linewidth=1.6, zorder=4)

        for row in test:
            predicted = float(predict(row["parameter_count"]))
            actual = row["val_loss"]
            predictions.append({
                "setup": name, "depth": row["depth"], "parameter_count": row["parameter_count"],
                "predicted_loss": predicted, "actual_loss": actual,
                "prediction_minus_actual": predicted - actual,
                "relative_error_percent": 100 * (predicted - actual) / actual,
            })
            at_x = row["parameter_count"] / 1e6
            axis.plot([at_x, at_x], [predicted, actual], color=color, alpha=0.65, linewidth=1.2, zorder=2)
            axis.scatter([at_x], [predicted], marker="D", s=94, facecolor="white",
                         edgecolor=color, linewidth=1.7, zorder=5)
            axis.scatter([at_x], [actual], marker="o", s=40, facecolor=color,
                         edgecolor=color, linewidth=1, zorder=6)

        color_handles.append(Line2D([], [], color=color, linewidth=2.5,
            label=f"{name}: LR {learning_rate:g}, {schedule}, dropout {dropout:g}"))

    boundary = math.sqrt(params[7] * params[8]) / 1e6
    right_limit = params[9] / 1e6 * 1.08
    axis.axvspan(boundary, right_limit, color="#e2e8f0", alpha=0.45, zorder=0)
    axis.axvline(boundary, color="#94a3b8", linewidth=1, linestyle=":", zorder=1)
    axis.text(0.02, 0.97, "Fit uses d4-d7 only", transform=axis.transAxes,
              ha="left", va="top", fontsize=10, color="#475569")
    axis.text(math.sqrt(boundary * right_limit), 0.97, "d8 / d9 comparison",
              transform=axis.get_xaxis_transform(), ha="center", va="top", fontsize=10, color="#475569")
    axis.set_xscale("log", base=10)
    axis.set_yscale("log", base=10)
    ticks = [params[d] / 1e6 for d in range(4, 10)]
    axis.xaxis.set_major_locator(FixedLocator(ticks))
    axis.set_xticklabels([f"{value:.2f}M\nd{depth}" for depth, value in zip(range(4, 10), ticks)])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_major_locator(FixedLocator([2.8, 2.9, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5]))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:.1f}"))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_xlim(params[4] / 1e6 / 1.06, right_limit)
    axis.set_ylim(2.82, 3.51)
    axis.set_xlabel("Model parameters (log scale)", labelpad=8)
    axis.set_ylabel("Final validation loss (log scale)", labelpad=10)
    axis.grid(which="major", alpha=0.18)
    axis.set_axisbelow(True)
    figure.suptitle("Part (a): log-log regression and d8 / d9 predictions", fontsize=19, fontweight="bold", y=0.975)
    figure.text(0.5, 0.92, r"$\log_{10} L = a + b\,\log_{10} N$   |   Batch 64, 600k training sequences, 1 epoch",
                ha="center", fontsize=11, color="#475569")
    figure.legend(handles=color_handles, loc="lower center", bbox_to_anchor=(0.53, 0.105),
                  ncol=2, frameon=False, fontsize=10, columnspacing=2)
    meaning_handles = [
        Line2D([], [], color="#475569", marker="o", markerfacecolor="white", linestyle="none", label="d4-d7 observed"),
        Line2D([], [], color="#475569", linewidth=1.6, label="OLS fit"),
        Line2D([], [], color="#475569", linestyle="--", label="Extrapolation"),
        Line2D([], [], color="#475569", marker="D", markerfacecolor="white", linestyle="none", label="d8/d9 predicted"),
        Line2D([], [], color="#475569", marker="o", linestyle="none", label="d8/d9 actual"),
    ]
    figure.legend(handles=meaning_handles, loc="lower center", bbox_to_anchor=(0.53, 0.055),
                  ncol=5, frameon=False, fontsize=9.5, columnspacing=1.7)
    figure.text(0.5, 0.025, "Both axes are logarithmic; ticks show original values. Fits use raw loss, with no loss floor subtracted.",
                ha="center", fontsize=9, color="#64748b")
    assert axis.get_xscale() == axis.get_yscale() == "log"
    assert len(fit_results) == 4 and len(predictions) == 8

    for extension in ("png", "svg"):
        path = OUTPUT_DIR / f"p2a_d4_d7_fit_d8_d9_predictions.{extension}"
        figure.savefig(path, dpi=220, facecolor="white", bbox_inches="tight")
        print(path)
    plt.close(figure)
    results = {
        "source": source["source"], "input_file": str(INPUT_PATH),
        "formula": "log10(final_val_loss) = a + b * log10(parameter_count)",
        "prediction_formula": "10 ** a * parameter_count ** b",
        "fit_depths": [4, 5, 6, 7], "evaluation_depths": [8, 9],
        "fits": fit_results, "predictions": predictions,
    }
    (OUTPUT_DIR / "regression_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    with (OUTPUT_DIR / "d8_d9_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(json.dumps({"fits": fit_results, "predictions": predictions}, indent=2))


if __name__ == "__main__":
    main()
