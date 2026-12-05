"""Focused P4 figures: separate magnitude, timing, and terminal comparisons."""

from __future__ import annotations

from collections import defaultdict
from math import isfinite


MAGNITUDE_COLORS = {1: "#0072B2", 4: "#E69F00", 16: "#009E73", 64: "#CC79A7"}
MAGNITUDE_MARKERS = {1: "o", 4: "s", 16: "^", 64: "D"}
MARKERS = ("o", "s", "^", "D", "v", "P")
LINEAR_THRESHOLD = 1e-6


def block_mean(points, block_size, *, origin=1):
    """Return (mean step, mean value) for fixed, non-overlapping step bins.

    Bins are anchored at ``origin``; missing/nonfinite observations split a
    bin into separate segments. NaN separators prevent a line from bridging
    those gaps. Values are averaged as supplied: callers computing mean
    absolute differences must take abs *before* this function. Duplicate
    steps keep their last value. Partial edge bins use their observed points.
    """
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    values = {}
    for step, value in points:
        if not isfinite(float(step)) or int(step) != step:
            raise ValueError("steps must be finite integers")
        values[int(step)] = float(value)
    segments, segment = [], []
    for step, value in sorted(values.items()):
        if not isfinite(value):
            if segment:
                segments.append(segment)
                segment = []
            continue
        if segment and step != segment[-1][0] + 1:
            segments.append(segment)
            segment = []
        segment.append((step, value))
    if segment:
        segments.append(segment)
    output = []
    for segment in segments:
        if output:
            output.append((float("nan"), float("nan")))
        bins = defaultdict(list)
        for step, value in segment:
            bins[(step - origin) // block_size].append((step, value))
        for samples in bins.values():
            output.append((sum(step for step, _ in samples) / len(samples),
                           sum(value for _, value in samples) / len(samples)))
    return output


def _line(axis, points, *, label, color, marker=None, alpha=1.0, linewidth=1.8):
    if not points:
        return
    x, y = zip(*points)
    axis.plot(x, y, label=label, color=color, marker=marker,
              markersize=3.5, markevery=max(1, len(points) // 12),
              alpha=alpha, linewidth=linewidth)


def _difference_axis(axis):
    axis.set_yscale("symlog", linthresh=LINEAR_THRESHOLD)
    axis.set_ylim(bottom=0)
    axis.set_ylabel("Absolute training-loss difference")
    axis.grid(alpha=0.22, linewidth=0.7)
    axis.set_facecolor("#fafbfc")
    axis.spines[["top", "right"]].set_visible(False)


def _figure(plt, title, footer):
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    figure.subplots_adjust(left=0.075, right=0.97, bottom=0.20, top=0.81, wspace=0.28)
    figure.suptitle(title, x=0.075, ha="left", fontsize=16, fontweight="semibold", y=0.97)
    figure.text(0.075, 0.035, footer, fontsize=9, color="#475569", va="bottom")
    return figure, axes


def _event(run):
    return int(run["config"].get("perturb_step", 0))


def _magnitude(run):
    return int(run["config"].get("perturb_num_tokens", 0))


def _complete_final(run, baseline, metric, metric_by_step):
    end = run["config"].get("end_step")
    if (not isinstance(end, int) or end != baseline["config"].get("end_step")
            or run.get("summary", {}).get("completed_training") is not True
            or baseline.get("summary", {}).get("completed_training") is not True):
        return None
    if metric == "train_loss" and _magnitude(run) and _event(run) == end - 1:
        return None  # The final minibatch itself has different inputs.
    observed = metric_by_step(run, metric).get(end - 1)
    reference = metric_by_step(baseline, metric).get(end - 1)
    if observed is None or reference is None or not all(map(isfinite, (observed, reference))):
        return None
    return observed - reference


def _terminal_figure(plt, np, interventions, baseline, metric_by_step):
    events = sorted({_event(run) for run in interventions})
    magnitudes = sorted({_magnitude(run) for run in interventions})
    lookup = {(_event(run), _magnitude(run)): run for run in interventions}
    figure, axes = _figure(
        plt, "Final loss differences: each cell is one paired run",
        "Signed difference = perturbed minus baseline. Blue: lower loss; red: higher loss.\n"
        "Training uses the final minibatch; validation uses the unchanged validation set. "
        "Gray cells have no final comparison.",
    )
    for axis, metric, title in zip(axes, ("train_loss", "val_loss"),
                                   ("Final training minibatch", "Final validation set")):
        values = np.full((len(events), len(magnitudes)), np.nan)
        labels = {}
        for row, event in enumerate(events):
            for column, count in enumerate(magnitudes):
                run = lookup.get((event, count))
                value = None if run is None else _complete_final(run, baseline, metric, metric_by_step)
                if value is not None:
                    values[row, column] = value
                labels[row, column] = ("not run" if run is None else "no final") if value is None else f"{value:+.2e}"
        finite = np.abs(values[np.isfinite(values)])
        bound = float(finite.max()) if finite.size and finite.max() else 1e-7
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#e5e7eb")
        image = axis.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=-bound, vmax=bound,
                            interpolation="none", aspect="auto")
        axis.set(title=title, xlabel="Number of changed tokens N", ylabel="Perturbation step T")
        axis.set_xticks(range(len(magnitudes)), [str(value) for value in magnitudes])
        axis.set_yticks(range(len(events)), [str(value) for value in events])
        for (row, column), label in labels.items():
            value = values[row, column]
            color = "white" if isfinite(value) and abs(value) > 0.58 * bound else "#172033"
            axis.text(column, row, label, ha="center", va="center", color=color, fontsize=9)
        colorbar = figure.colorbar(image, ax=axis, shrink=0.85, pad=0.025)
        colorbar.set_label("Signed loss difference")
        colorbar.formatter.set_powerlimits((-3, 3))
        colorbar.update_ticks()
    return figure


def focused_figures(runs, baseline, *, paired_points, metric_by_step):
    """Return up to six figures without changing or downloading any run data.

    ``paired_points`` and ``metric_by_step`` are injected by the P4 analysis
    module. Paired comparisons use common steps and omit the injection batch.
    Aggregation summarizes one trajectory; it is not a confidence interval.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    interventions = [run for run in runs if _magnitude(run) > 0]
    if not interventions:
        return {}
    combinations = [(_event(run), _magnitude(run)) for run in interventions]
    if len(set(combinations)) != len(combinations):
        raise ValueError("Focused figures require one run per (perturbation step, token count).")
    elapsed = {
        (_event(run), _magnitude(run)): [
            (step - _event(run), abs(delta))
            for step, delta in paired_points(baseline, run, post_only=True)
            if step > _event(run)
        ] for run in interventions
    }
    outputs = {"p4/01_terminal_deltas": _terminal_figure(
        plt, np, interventions, baseline, metric_by_step)}

    # At fixed N, every curve uses the same elapsed steps, capped at 1,000.
    timing_runs = sorted((run for run in interventions if _magnitude(run) == 1), key=_event)
    if timing_runs:
        maps = { _event(run): {step: value for step, value in elapsed[(_event(run), 1)]
                              if 1 <= step <= 1000 and isfinite(value)} for run in timing_runs }
        common = sorted(set.intersection(*(set(values) for values in maps.values())))
        figure, axes = _figure(
            plt, "When does one changed token have a larger effect?",
            "N=1 throughout. Both panels use the same observed post-perturbation steps for every T.\n"
            "Left: 50-update block means of |difference|. Right: mean over that shared window. "
            "These are trajectory summaries, not confidence intervals.\n"
            "Both y-axes use a symmetric-log scale that preserves exact zero.",
        )
        colors = [plt.get_cmap("tab10")(index) for index in range(len(timing_runs))]
        means = []
        for index, run in enumerate(timing_runs):
            event = _event(run)
            points = [(step, maps[event][step]) for step in common]
            _line(axes[0], block_mean(points, 50), label=f"T={event:,}",
                  color=colors[index], marker=MARKERS[index % len(MARKERS)])
            means.append(sum(value for _, value in points) / len(points) if points else float("nan"))
        _difference_axis(axes[0])
        axes[0].set(title="Same elapsed-time window", xlabel="Updates since perturbing batch", xlim=(0, 1000))
        if common:
            axes[0].legend(fontsize=9)
            bars = axes[1].bar(range(len(timing_runs)), means, color=colors, width=0.6)
            _difference_axis(axes[1])
            axes[1].set_ylabel("Mean absolute training-loss difference")
            axes[1].set_title(f"Average over {len(common):,} shared updates")
            axes[1].set_xticks(range(len(timing_runs)), [f"T={_event(run):,}" for run in timing_runs])
            axes[1].bar_label(bars, labels=[f"{value:.3g}" for value in means], padding=5, fontsize=9)
            axes[1].margins(y=0.25)
        else:
            axes[1].text(0.5, 0.5, "No shared post-perturbation observations yet", ha="center", va="center")
            axes[1].set_axis_off()
        outputs["p4/02_timing_n1"] = figure

    for index, event in enumerate(sorted({_event(run) for run in interventions}), start=3):
        selected = sorted((run for run in interventions if _event(run) == event), key=_magnitude)
        figure, axes = _figure(
            plt, f"Changing more tokens at T={event:,}: compare magnitude within one time",
            "Left: 50-update block means of |difference|. Right: faint raw values and 10-update block means.\n"
            "Injection batch excluded; block means are not confidence intervals. "
            "Both y-axes use a symmetric-log scale that preserves exact zero.",
        )
        maximum_elapsed = 1
        for position, run in enumerate(selected):
            count = _magnitude(run)
            color = MAGNITUDE_COLORS.get(count, plt.get_cmap("tab10")(position % 10))
            marker = MAGNITUDE_MARKERS.get(count, MARKERS[position % len(MARKERS)])
            points = elapsed[event, count]
            if points:
                maximum_elapsed = max(maximum_elapsed, max(step for step, _ in points))
            _line(axes[0], block_mean(points, 50), label=f"N={count} (50-step mean)", color=color, marker=marker)
            zoom = [(step, value) for step, value in points if step <= 200]
            _line(axes[1], block_mean(zoom, 1), label=f"_raw N={count}", color=color, alpha=0.22, linewidth=0.8)
            _line(axes[1], block_mean(zoom, 10), label=f"N={count} (10-step mean)", color=color, marker=marker)
        for axis in axes:
            _difference_axis(axis)
            axis.set_xlabel("Updates since perturbing batch")
            if axis.lines:
                axis.legend(fontsize=9)
        axes[0].set(title="Full post-perturbation trace", xlim=(0, maximum_elapsed))
        axes[1].set(title="Zoom: first 200 post-perturbation updates", xlim=(0, 200))
        outputs[f"p4/{index:02d}_magnitude_t{event}"] = figure
    return outputs
