"""Answer-focused figures for A1 Problem 4, drawn from precomputed paired statistics."""

from __future__ import annotations

from math import isfinite


MAGNITUDE_COLORS = {0: "#64748b", 1: "#0072B2", 4: "#E69F00", 16: "#009E73", 64: "#CC79A7"}
TIMING_COLORS = {0: "#1f77b4", 1000: "#ff7f0e", 4000: "#2ca02c", 8000: "#d62728"}
WINDOWS = ((1, 20), (21, 100), (101, 500), (501, 1000), (1001, 2000), (2001, 4000))
LINEAR_THRESHOLD = 1e-6


def _number(value):
    if value is None or value == "":
        return None
    value = float(value)
    return value if isfinite(value) else None


def _style(axis):
    axis.set_facecolor("#fafbfc")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.22, linewidth=0.7, zorder=0)
    axis.tick_params(labelsize=10)


def _annotated_bars(axis, labels, values, colors, *, signed):
    """Keep measured zeros at zero; missing values receive text but no bar."""
    numeric = [value for value in values if value is not None]
    extent = max((abs(value) for value in numeric), default=0.0) or 1e-6
    for index, (value, color) in enumerate(zip(values, colors)):
        if value is None:
            axis.text(index, 0.08, "missing", ha="center", color="#64748b",
                      transform=axis.get_xaxis_transform(), fontsize=10)
            continue
        axis.bar(index, value, width=0.62, color=color, zorder=3)
        if value == 0:
            axis.scatter([index], [0], s=35, color=color, zorder=4, clip_on=False)
        label = "0" if value == 0 else f"{value:+.3g}" if signed else f"{value:.3g}"
        axis.annotate(label, (index, value), xytext=(0, 7 if value >= 0 else -7),
                      textcoords="offset points", ha="center",
                      va="bottom" if value >= 0 else "top", fontsize=10)
    axis.axhline(0, color="#475569", linewidth=0.9, zorder=2)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_xlim(-0.6, len(labels) - 0.4)
    lower = min([0.0, *numeric])
    upper = max([0.0, *numeric])
    axis.set_ylim(lower - extent * (0.17 if signed else 0.03), upper + extent * 0.25)
    axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
    _style(axis)


def _terminal_figure(plt, run_stats):
    baseline = next((row for row in run_stats if row["role"] == "baseline"), None)
    if baseline is None:
        raise ValueError("Part (a) requires baseline statistics.")
    selected = sorted((row for row in run_stats
                       if row["group"] == "a" and row["role"] != "baseline"),
                      key=lambda row: (int(row["N"]), row["role"]))
    if not selected:
        raise ValueError("Part (a) requires at least one non-baseline run.")
    labels = ["Repeat control\nN=0" if int(row["N"]) == 0 else f"N={int(row['N'])}"
              for row in selected]
    colors = [MAGNITUDE_COLORS.get(int(row["N"]), "#475569") for row in selected]
    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.5))
    figure.subplots_adjust(left=0.085, right=0.97, bottom=0.22, top=0.75, wspace=0.30)
    figure.suptitle("Problem 4(a): how much does a tiny data change alter the final loss?",
                   x=0.085, y=0.98, ha="left", fontsize=15, fontweight="semibold")
    base_value = _number(baseline.get("final_train"))
    baseline_text = "unavailable" if base_value is None else f"{base_value:.8f}"
    figure.text(0.085, 0.885, f"All perturbations occur at T=0. Baseline final training loss = {baseline_text}.",
                fontsize=10.5, color="#334155")
    _annotated_bars(axes[0], labels, [_number(row.get("final_train_delta")) for row in selected],
                    colors, signed=True)
    axes[0].set(title="Signed difference at the final training step",
                ylabel="Final training loss minus baseline")
    _annotated_bars(axes[1], labels, [_number(row.get("tail500_mean_abs_delta")) for row in selected],
                    colors, signed=False)
    axes[1].set(title="Mean absolute difference over the final 500 steps",
                ylabel="Mean absolute training-loss difference")
    figure.text(0.085, 0.045,
                "Left: positive means higher loss, negative means lower loss. Zero is plotted exactly.\n"
                "The final loss is one minibatch; the right panel summarizes a trajectory window, "
                "not a confidence interval or a full-training-set evaluation.",
                fontsize=9, color="#475569", va="bottom")
    return figure


def _magnitude_figure(plt, np, run_stats):
    from matplotlib.colors import SymLogNorm

    selected = [row for row in run_stats if int(row["N"]) > 0]
    if not selected:
        raise ValueError("Part (b) requires intervention statistics.")
    events = sorted({int(row["T"]) for row in selected})
    magnitudes = sorted({int(row["N"]) for row in selected})
    lookup = {}
    for row in selected:
        key = int(row["T"]), int(row["N"])
        if key in lookup:
            raise ValueError(f"Duplicate intervention statistics for T,N={key}.")
        lookup[key] = row
    values = np.full((len(events), len(magnitudes)), np.nan)
    for i, event in enumerate(events):
        for j, count in enumerate(magnitudes):
            row = lookup.get((event, count))
            value = None if row is None else _number(row.get("first1000_mean_abs_delta"))
            if value is not None:
                if value < 0:
                    raise ValueError("Mean absolute differences cannot be negative.")
                values[i, j] = value
    finite = values[np.isfinite(values)]
    upper = max(float(finite.max()), LINEAR_THRESHOLD) if finite.size else LINEAR_THRESHOLD
    norm = SymLogNorm(linthresh=LINEAR_THRESHOLD, vmin=0, vmax=upper, base=10)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e5e7eb")
    figure, axis = plt.subplots(figsize=(9.6, 6.0))
    figure.subplots_adjust(left=0.13, right=0.86, bottom=0.22, top=0.77)
    figure.suptitle("Problem 4(b): compare perturbation size at the same elapsed time",
                   x=0.07, y=0.98, ha="left", fontsize=14.5, fontweight="semibold")
    figure.text(0.13, 0.875, "Each cell: mean |training-loss difference| over elapsed updates 1-1,000.",
                fontsize=10.5, color="#334155")
    image = axis.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm,
                        interpolation="none", aspect="auto")
    axis.set_xticks(range(len(magnitudes)), [str(count) for count in magnitudes])
    axis.set_yticks(range(len(events)), [f"{event:,}" for event in events])
    axis.set(xlabel="Number of changed tokens N", ylabel="Perturbation step T")
    axis.tick_params(labelsize=11)
    for i in range(len(events)):
        for j in range(len(magnitudes)):
            value = values[i, j]
            if isfinite(value):
                label = "0" if value == 0 else f"{value:.3e}"
                color = "#132033" if float(norm(value)) > 0.65 else "white"
            else:
                label, color = "missing", "#475569"
            axis.text(j, i, label, ha="center", va="center", fontsize=11, color=color)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.055, pad=0.04)
    colorbar.set_label("Mean absolute loss difference", fontsize=10)
    figure.text(0.13, 0.045,
                "Compare columns within one row to study N; compare rows at fixed N to study T.\n"
                "Gray = no available combination/window. Colors use a zero-preserving symmetric-log scale.\n"
                "All cells use the same 1,000 post-perturbation updates; no confidence intervals are implied.",
                fontsize=9, color="#475569", va="bottom")
    return figure


def _evolution_figure(plt, window_stats):
    selected = [row for row in window_stats if int(row["N"]) == 1]
    if not selected:
        raise ValueError("Evolution figure requires N=1 window statistics.")
    events = sorted({int(row["T"]) for row in selected})
    lookup = {}
    for row in selected:
        start, end = int(row["start_elapsed"]), int(row["end_elapsed"])
        if (start, end) not in WINDOWS:
            continue
        if int(row["n"]) != end - start + 1:
            raise ValueError(f"Expected a complete window [{start}, {end}], got n={row['n']}.")
        key = int(row["T"]), start, end
        if key in lookup:
            raise ValueError(f"Duplicate window statistics for {key}.")
        value = _number(row.get("mean_abs_delta"))
        if value is not None and value < 0:
            raise ValueError("Mean absolute differences cannot be negative.")
        lookup[key] = value
    finite = [value for value in lookup.values() if value is not None]
    upper = max(finite, default=LINEAR_THRESHOLD) or LINEAR_THRESHOLD
    columns = 2
    rows = (len(events) + columns - 1) // columns
    figure, axes_grid = plt.subplots(rows, columns, figsize=(12.8, 3.5 * rows + 1.6),
                                    squeeze=False, sharey=True)
    figure.subplots_adjust(left=0.08, right=0.97, bottom=0.18, top=0.83, wspace=0.16, hspace=0.56)
    figure.suptitle("Problem 4(b): how does the effect of one changed token evolve?",
                   x=0.08, y=0.975, ha="left", fontsize=15, fontweight="semibold")
    figure.text(0.08, 0.91,
                "One panel per perturbation time T; every point averages an explicitly labeled elapsed-step window.",
                fontsize=10.5, color="#334155")
    labels = [f"{start:,}-{end:,}" for start, end in WINDOWS]
    markers = ("o", "s", "^", "D")
    for index, axis in enumerate(axes_grid.flat):
        if index >= len(events):
            axis.set_axis_off()
            continue
        event = events[index]
        color = TIMING_COLORS.get(event, plt.get_cmap("tab10")(index % 10))
        for position, (start, end) in enumerate(WINDOWS):
            value = lookup.get((event, start, end))
            if value is None:
                axis.axvspan(position - 0.35, position + 0.35, color="#e5e7eb", alpha=0.7, zorder=0)
                axis.text(position, 0.09, "not\navailable", transform=axis.get_xaxis_transform(),
                          ha="center", va="bottom", fontsize=8, color="#64748b")
                continue
            axis.scatter([position], [value], color=color, marker=markers[index % len(markers)],
                         s=55, zorder=3)
            axis.annotate("0" if value == 0 else f"{value:.2g}", (position, value),
                          xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
        axis.set_yscale("symlog", linthresh=LINEAR_THRESHOLD)
        axis.set_ylim(0, upper * 2.2)
        axis.set_xlim(-0.5, len(WINDOWS) - 0.5)
        axis.set_xticks(range(len(WINDOWS)), labels, rotation=25, ha="right")
        axis.set(title=f"T={event:,}  |  N=1", xlabel="Elapsed-step window (unequal durations)")
        if index % columns == 0:
            axis.set_ylabel("Mean absolute training-loss difference")
        _style(axis)
    figure.text(0.08, 0.045,
                "Window positions are categorical, not a uniformly spaced time axis; points are not joined.\n"
                "Only complete windows are plotted. Gray windows are unavailable, not zero. "
                "All panels share the same zero-preserving symmetric-log y-axis.\n"
                "These within-run averages describe a trajectory, not independent repetitions or confidence intervals.",
                fontsize=9, color="#475569", va="bottom")
    return figure


def build_report_figures(run_stats, window_stats):
    """Build the three answer figures from root-computed scalar statistics.

    No files are read or written, no input records are modified, and no
    interpolation, artificial epsilon, or uncertainty estimates are added.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    figures = {}
    try:
        figures["p4a_terminal"] = _terminal_figure(plt, run_stats)
        figures["p4b_magnitude"] = _magnitude_figure(plt, np, run_stats)
        figures["p4b_evolution"] = _evolution_figure(plt, window_stats)
    except Exception:
        for figure in figures.values():
            plt.close(figure)
        raise
    return figures
