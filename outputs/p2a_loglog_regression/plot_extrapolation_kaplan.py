"""Extend the existing d4-d7 fits through d20 and overlay Kaplan's published law."""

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
COLORS = {"Baseline": "#2563eb", "Constant LR": "#ea580c", "Dropout": "#15803d", "High LR": "#9333ea"}
KAPLAN_SOURCE = "https://arxiv.org/pdf/2001.08361"


def parameter_count(depth):
    """Exact total count for this repository's untied, QK-normalized model family.

    Width=64*d, MLP width=3.5*width, vocab=4096. Counts both vocabulary
    matrices, four attention projections, three MLP matrices, layer RMSNorms,
    two head_dim=64 Q/K RMSNorms per block, and the final RMSNorm.
    """
    width = 64 * depth
    intermediate = int(3.5 * width)
    return 2 * 4096 * width + depth * (4 * width**2 + 3 * width * intermediate + 2 * width + 128) + width


def main():
    prior = json.loads((OUTPUT_DIR / "regression_results.json").read_text(encoding="utf-8"))
    source = json.loads((OUTPUT_DIR.parent / "p2_log_scaling" / "p2_final_metrics.json").read_text(encoding="utf-8-sig"))
    assert prior["fit_depths"] == [4, 5, 6, 7] and len(prior["fits"]) == 4
    for row in source["rows"]:
        assert parameter_count(row["depth"]) == row["parameter_count"]
    params = {d: parameter_count(d) for d in range(4, 21)}
    assert params[20] == 485_676_800

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none",
    })
    figure, axis = plt.subplots(figsize=(13.7, 8.6))
    figure.subplots_adjust(left=0.075, right=0.98, bottom=0.285, top=0.86)
    fit_grid = np.geomspace(params[4], params[7], 120)
    prediction_grid = np.geomspace(params[7], params[20], 260)
    reference_grid = np.geomspace(params[4], params[20], 350)
    predictions, color_handles = [], []

    for fit in prior["fits"]:
        name = fit["setup"]
        color = COLORS[name]
        a, b = fit["intercept_a"], fit["slope_b"]

        def predict(n):
            return 10 ** (a + b * np.log10(n))

        axis.plot(fit_grid / 1e6, predict(fit_grid), color=color, linewidth=2.1, zorder=3)
        axis.plot(prediction_grid / 1e6, predict(prediction_grid), color=color, linewidth=1.8,
                  linestyle="--", zorder=3)
        depth_values = list(range(8, 21))
        axis.scatter([params[d] / 1e6 for d in depth_values], [predict(params[d]) for d in depth_values],
                     marker="D", s=28, facecolor="white", edgecolor=color, linewidth=1.25, zorder=4)
        for depth in depth_values:
            loss = float(predict(params[depth]))
            assert math.isfinite(loss) and loss > 0
            predictions.append({"setup": name, "depth": depth, "parameter_count_total": params[depth], "predicted_loss": loss})
        color_handles.append(Line2D([], [], color=color, linewidth=2.4,
            label=f"{name}: LR {fit['learning_rate']:g}, {fit['lr_schedule']}, dropout {fit['dropout']:g}"))

    # Reproduce Eq. (1.1), not digitized empirical data and not a recalibrated fit.
    # Kaplan's N counts non-embedding parameters; the course curves above use total N.
    kaplan_losses = (8.8e13 / reference_grid) ** 0.076
    axis.plot(reference_grid / 1e6, kaplan_losses, color="#202938", linestyle="-.", linewidth=2.0, zorder=2)
    assert len(predictions) == 52
    boundary = params[7] / 1e6
    right_limit = params[20] / 1e6 * 1.065
    axis.axvspan(boundary, right_limit, color="#e2e8f0", alpha=0.32, zorder=0)
    axis.axvline(boundary, color="#94a3b8", linestyle=":", linewidth=1.1)
    axis.text(math.sqrt(params[4] * params[7]) / 1e6, 0.965, "d4-d7 fitted region",
              transform=axis.get_xaxis_transform(), ha="center", va="top", color="#475569", fontsize=10)
    axis.text(math.sqrt(params[8] * params[20]) / 1e6, 0.965, "d8-d20 extrapolation (predictions only)",
              transform=axis.get_xaxis_transform(), ha="center", va="top", color="#475569", fontsize=10)
    axis.set_xscale("log", base=10)
    axis.set_yscale("log", base=10)
    label_depths = [4, 5, 6, 7, 8, 10, 12, 16, 20]
    axis.xaxis.set_major_locator(FixedLocator([params[d] / 1e6 for d in label_depths]))
    axis.set_xticklabels([f"{params[d] / 1e6:.1f}M\nd{d}" for d in label_depths], fontsize=10)
    axis.xaxis.set_minor_locator(FixedLocator([params[d] / 1e6 for d in range(4, 21) if d not in label_depths]))
    axis.xaxis.set_minor_formatter(FuncFormatter(lambda value, position: ""))
    axis.yaxis.set_major_locator(FixedLocator([2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6]))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:.1f}"))
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_xlim(params[4] / 1e6 / 1.06, right_limit)
    axis.set_ylim(2.38, 3.65)
    axis.set_xlabel("Parameter count N (log scale; parameter definitions differ, see note)", labelpad=10)
    axis.set_ylabel("Predicted / reference loss (log scale)", labelpad=10)
    axis.grid(which="major", alpha=0.16)
    axis.set_axisbelow(True)
    figure.suptitle("Part (a): predictions through d20 with Kaplan reference", fontsize=19, fontweight="bold", y=0.975)
    figure.text(0.5, 0.92, r"Four OLS fits: $\log_{10} L = a + b\log_{10} N$ using d4-d7 only | Batch 64, 600k sequences",
                ha="center", fontsize=11, color="#475569")
    figure.legend(handles=color_handles, loc="lower center", bbox_to_anchor=(0.53, 0.135),
                  ncol=2, frameon=False, fontsize=10, columnspacing=2)
    style_handles = [
        Line2D([], [], color="#475569", linewidth=1.8, label="Fitted region"),
        Line2D([], [], color="#475569", linestyle="--", marker="D", markerfacecolor="white", markersize=5,
               label="Predictions d8-d20"),
        Line2D([], [], color="#202938", linestyle="-.", linewidth=2,
               label=r"Kaplan et al. (2020): $L=(8.8\times10^{13}/N)^{0.076}$"),
    ]
    figure.legend(handles=style_handles, loc="lower center", bbox_to_anchor=(0.53, 0.078),
                  ncol=3, frameon=False, fontsize=10, columnspacing=2)
    figure.text(0.5, 0.043, "Course curves use total parameters; Kaplan uses non-embedding parameters and WebText2. Absolute losses are not directly comparable.",
                ha="center", fontsize=9, color="#475569")
    figure.text(0.5, 0.019, "Kaplan reference reproduced from Eq. (1.1), arXiv:2001.08361. d19/d20 extend the same architecture rule; no new training was run.",
                ha="center", fontsize=9, color="#64748b")
    assert axis.get_xscale() == axis.get_yscale() == "log"
    assert len(axis.collections) == 4  # Only four sets of predicted points; no observed values.

    for extension in ("png", "svg"):
        path = OUTPUT_DIR / f"p2a_d4_d20_predictions_kaplan.{extension}"
        figure.savefig(path, dpi=220, facecolor="white", bbox_inches="tight")
        print(path)
    plt.close(figure)
    csv_path = OUTPUT_DIR / "d8_d20_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    metadata = {
        "fit_source": "regression_results.json", "fits": prior["fits"],
        "prediction_formula": "10**a * N_total**b", "observed_points_plotted": False,
        "parameter_count_formula": "59392*d**3 + 128*d**2 + 524480*d",
        "architecture_source": ["model_config.py:depth_model_config", "modeling.py:AutoregressiveLM"],
        "depths_19_20": "Same architecture rule, extrapolated beyond named MODEL_CONFIGS d4-d18.",
        "kaplan_reference": {"source": KAPLAN_SOURCE, "equation": "1.1", "formula": "(8.8e13 / N_non_embedding)**0.076", "note": "Published curve on its own parameter-count convention; not recalibrated to course data."},
        "predictions": predictions,
    }
    (OUTPUT_DIR / "d20_extrapolation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(csv_path)
    print("Validated 4 unchanged fits, 52 predictions for d8-d20, no observed points, and both axes logarithmic.")
    print(json.dumps([r for r in predictions if r["depth"] == 20], indent=2))


if __name__ == "__main__":
    main()
