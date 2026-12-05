"""Reproduce descriptive statistics and answer-focused figures for completed P4 runs.

This command only reads downloaded metrics. It never submits training or treats
successive training steps as independent experimental replicates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path
from statistics import median

from experiments.a1_basics import p4_amplification as p4


WINDOWS = ((1, 20), (21, 100), (101, 500), (501, 1000),
           (1001, 2000), (2001, 4000))


def summarize_deltas(values):
    """Descriptive summaries of paired differences, not sampling uncertainty."""
    values = list(values)
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("A summary needs finite, nonempty paired observations.")
    absolute = [abs(value) for value in values]
    return {
        "n": len(values),
        "mean_delta": math.fsum(values) / len(values),
        "mean_abs_delta": math.fsum(absolute) / len(values),
        "rms_delta": math.sqrt(math.fsum(value * value for value in values) / len(values)),
        "median_abs_delta": median(absolute),
        "max_abs_delta": max(absolute),
    }


def compute_statistics(runs):
    """Require the full completed design, then compare matching minibatches."""
    baseline = p4.baseline_run(runs, required=True)
    expected = {"baseline": (0, 0), "repeat": (0, 0)}
    expected.update({f"n{n}-t{t}": (n, t) for t in p4.PERTURB_STEPS for n in p4.MAGNITUDES})
    expected["n64-t4000"] = (64, 4000)
    roles = [p4.run_label(run) for run in runs]
    if len(roles) != len(expected) or set(roles) != set(expected):
        raise ValueError("This report requires all 15 unique formal P4 roles.")
    end = baseline["config"]["end_step"]
    if end < 1001:
        raise ValueError("The report requires at least 1,001 training steps.")
    reference_train = p4.metric_by_step(baseline, "train_loss")
    reference_val = p4.metric_by_step(baseline, "val_loss")
    run_stats, window_stats, checks = [], [], []
    for run in sorted(runs, key=lambda item: list(expected).index(p4.run_label(item))):
        role, config = p4.run_label(run), run["config"]
        n, event = config.get("perturb_num_tokens", 0), config.get("perturb_step", 0)
        if (n, event) != expected[role] or config.get("perturb_one_token"):
            raise ValueError(f"Unexpected intervention for {role}.")
        expected_group = "a" if event == 0 else "b"
        group_tags = [tag for tag in config.get("wandb_tags", []) if tag.startswith("p4:group:")]
        if (config.get("perturb_token_start") != 100
                or group_tags != [f"p4:group:{expected_group}"]):
            raise ValueError(f"Unexpected perturbation position or part label for {role}.")
        p4.comparable_runs(baseline, run)
        if (config.get("end_step") != end
                or run.get("summary", {}).get("completed_training") is not True
                or run["summary"].get("last_completed_step") != end):
            raise ValueError(f"Incomplete run or inconsistent endpoint: {role}.")
        train, val = p4.metric_by_step(run, "train_loss"), p4.metric_by_step(run, "val_loss")
        if (set(train) != set(range(end)) or set(val) != set(reference_val)
                or end - 1 not in val
                or not all(math.isfinite(value) for value in [*train.values(), *val.values()])):
            raise ValueError(f"Missing/nonfinite metrics or mismatched evaluations: {role}.")
        history = p4.merged_history(run["history"])
        events = [row["optimizer_step"] for row in history if row.get("perturbation_applied")]
        if events != ([event] if n else []):
            raise ValueError(f"Unexpected perturbation events for {role}: {events}.")
        paired = dict(p4.paired_points(baseline, run))
        post = {step - event: delta for step, delta in paired.items() if n and step > event}
        before = [abs(delta) for step, delta in paired.items() if n and step < event]
        control_max = max(map(abs, paired.values())) if not n else None
        control_val_max = max(abs(val[step] - reference_val[step]) for step in val) if not n else None
        checks.append({
            "role": role, "train_observations": len(train), "val_observations": len(val),
            "perturbation_events": events,
            "preperturb_max_abs_delta": max(before) if before else None,
            "control_max_abs_train_delta": control_max,
            "control_max_abs_val_delta": control_val_max,
        })
        tail_steps = range(end - 500, end)
        if not all(step in paired and (not n or step > event) for step in tail_steps):
            raise ValueError(f"A full comparable final 500-step window is unavailable: {role}.")
        tail = summarize_deltas(paired[step] for step in tail_steps)
        first = summarize_deltas(post[step] for step in range(1, 1001)) if n and all(
            step in post for step in range(1, 1001)) else None
        if n and first is None:
            raise ValueError(f"A full first 1,000 post-perturbation steps is unavailable: {role}.")
        group = next(tag.rsplit(":", 1)[1] for tag in config["wandb_tags"]
                     if tag.startswith("p4:group:"))
        row = {
            "role": role, "N": n, "T": event, "group": group,
            "total_updates": end, "postperturb_comparable_batches": len(post) if n else None,
            "logged_learning_rate_at_event": next(item["learning_rate"] for item in history
                                                  if item["optimizer_step"] == event),
            "final_train": train[end - 1],
            "final_train_delta": train[end - 1] - reference_train[end - 1],
            "final_val": val[end - 1],
            "final_val_delta": val[end - 1] - reference_val[end - 1],
        }
        for key, value in tail.items():
            row[f"tail500_{key}"] = value
        for key in ("n", "mean_delta", "mean_abs_delta", "rms_delta", "median_abs_delta", "max_abs_delta"):
            row[f"first1000_{key}"] = first[key] if first else None
        run_stats.append(row)
        for start, stop in WINDOWS:
            if not n or not all(step in post for step in range(start, stop + 1)):
                continue
            window_stats.append({
                "role": role, "N": n, "T": event,
                "start_elapsed": start, "end_elapsed": stop,
                **summarize_deltas(post[step] for step in range(start, stop + 1)),
            })
    part_a = [row for row in run_stats if row["group"] == "a"]
    controls_exact = all(
        row[key] in (None, 0) for row in checks
        for key in ("preperturb_max_abs_delta", "control_max_abs_train_delta", "control_max_abs_val_delta")
    )
    audit = {
        "run_count": len(runs), "updates_per_run": end,
        "all_controls_and_preperturbation_losses_exact": controls_exact,
        "checks": checks,
        "part_a_final_train_min": min(row["final_train"] for row in part_a),
        "part_a_final_train_max": max(row["final_train"] for row in part_a),
        "part_a_final_train_range": max(row["final_train"] for row in part_a) - min(
            row["final_train"] for row in part_a),
        "interpretation": {
            "delta": "perturbed loss minus baseline loss at matching optimizer_step",
            "train_timing": "forward loss before that step's optimizer update",
            "val_timing": "fixed validation set after that step's optimizer update",
            "logged_learning_rate": "logged after scheduler.step(); the rate for the next update",
            "excluded": "training loss at the injection step T, where inputs differ",
            "elapsed": "optimizer_step minus T; first comparable training batch is elapsed=1",
            "window_summary": "mean(abs(delta)); window length is observed batches, not independent replicates",
            "terminal": "final recorded minibatch loss, not a full-training-set evaluation of final weights",
            "inference": "descriptive fixed-seed paired effects; no p-values or confidence intervals",
            "timing_confounders": "different T also changes learning rate, model state and perturbed sample",
        },
    }
    return run_stats, window_stats, audit


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/p4_metrics"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/p4_report"))
    parser.add_argument("--experiment-key", default=p4.EXPERIMENT_KEY)
    args = parser.parse_args(argv)
    runs = p4.load_local_runs(args.input_dir, experiment_key=args.experiment_key)
    run_stats, window_stats, audit = compute_statistics(runs)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.a1_basics.p4_report_plots import build_report_figures

    figures = build_report_figures(run_stats, window_stats)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "run_statistics.csv", run_stats)
    write_csv(args.output_dir / "window_statistics.csv", window_stats)
    sources = []
    for config_path in sorted(args.input_dir.rglob("training_metrics_config.json")):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if f"experiment:{args.experiment_key}" not in config.get("wandb_tags", []):
            continue
        for filename in ("training_metrics_config.json", "history.jsonl", "training_metrics_summary.json"):
            path = config_path.with_name(filename)
            sources.append({"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    audit["sources"] = sources
    audit["python_version"] = platform.python_version()
    audit["matplotlib_version"] = matplotlib.__version__
    (args.output_dir / "analysis_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    try:
        for name, figure in figures.items():
            for extension in ("png", "svg"):
                figure.savefig(args.output_dir / f"{name}.{extension}", dpi=180)
    finally:
        for figure in figures.values():
            plt.close(figure)
    print(f"Saved {len(run_stats)} run summaries, {len(window_stats)} time windows and "
          f"{len(figures)} figures (PNG + SVG) to {args.output_dir}")
    print(f"Exact control/pre-perturbation checks: {audit['all_controls_and_preperturbation_losses_exact']}")
    print(f"Part (a) final training-loss range: {audit['part_a_final_train_range']:.10f}")
    if not audit["all_controls_and_preperturbation_losses_exact"]:
        print("WARNING: background differences exist; inspect analysis_audit.json before attributing effects.")


if __name__ == "__main__":
    main()
