"""P4: controlled token perturbations, Modal submission, and local paired analysis."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

from train import TrainConfig


EXPERIMENT_KEY = "a1-p4-v1"
MAGNITUDES = (1, 4, 16)
PERTURB_STEPS = (0, 1000, 4000, 8000)


def build_runs(experiment_key=EXPERIMENT_KEY):
    """Five part-(a) runs and ten part-(b) runs; both controls share all seeds."""
    specifications = [("baseline", 0, 0, "a"), ("repeat", 0, 0, "a")]
    specifications += [
        (f"n{count}-t{step}", count, step, "a" if step == 0 else "b")
        for step in PERTURB_STEPS for count in MAGNITUDES
    ]
    specifications.append(("n64-t4000", 64, 4000, "b"))
    return [
        TrainConfig(
            model_name="d8", num_train_sequences=600_000, batch_size=64,
            num_micro_batches=1, num_epochs=1.0, learning_rate=0.003,
            lr_schedule="linear", dropout=0.0, deterministic=True,
            model_seed=42, data_seed=42, perturb_num_tokens=count,
            perturb_step=step, perturb_token_start=100,
            run_name_suffix=f"{experiment_key}-{label}",
            wandb_tags=("a1", "p4", f"experiment:{experiment_key}",
                        f"p4:group:{group}", f"p4:role:{label}"),
            save_training_metrics=True,
        )
        for label, count, step, group in specifications
    ]


RUNS = build_runs()


def select_runs(*, group="all", indices=None, pilot=False,
                experiment_key=EXPERIMENT_KEY, offline=False):
    configs = build_runs(experiment_key + "-pilot" if pilot else experiment_key)
    if pilot:
        configs = [replace(configs[index], stop_at_step=100, num_evals=1000)
                   for index in (0, 2)]
    eligible = [index for index, config in enumerate(configs)
                if group == "all" or f"p4:group:{group}" in config.wandb_tags]
    if indices is not None:
        try:
            chosen = [int(part.strip()) for part in indices.split(",")]
        except ValueError as exc:
            raise ValueError("--indices must be comma-separated integers, e.g. 0,2") from exc
        if not chosen or len(chosen) != len(set(chosen)):
            raise ValueError("Choose at least one index without duplicates.")
        if any(index not in eligible for index in chosen):
            raise ValueError(f"Indices must belong to the selected group: {eligible}")
    else:
        chosen = eligible
    if not chosen:
        raise ValueError("This selection contains no runs.")
    return [(index, replace(configs[index], wandb_online=not offline)) for index in chosen]


def print_plan(selected, *, pilot=False):
    print("P4 pilot: 100 updates per run; extra GPU work outside the 15 formal runs."
          if pilot else "P4 formal experiment: 15 runs total, 9,375 updates per run.")
    print("T is zero-based: perturb before update T+1, once in the first microbatch.")
    print("index  group  N    T      label")
    for index, config in selected:
        group = next(tag.rsplit(":", 1)[1] for tag in config.wandb_tags
                     if tag.startswith("p4:group:"))
        print(f"{index:>5}  {group:>5}  {config.perturb_num_tokens:>2}  "
              f"{config.perturb_step:>5}  {config.run_name_suffix}")
    print(f"Selected {len(selected)} run(s); model/data seeds=42, H100, deterministic=True.")
    print("Metrics: history.jsonl in each checkpoint directory; W&B "
          + ("online." if selected[0][1].wandb_online else "disabled."))


def merged_history(rows):
    """Merge evaluation rows and keep the latest metrics after checkpoint replay."""
    merged = {}
    for row in rows:
        if row.get("optimizer_step") is not None:
            step = int(row["optimizer_step"])
            merged.setdefault(step, {}).update(
                {key: value for key, value in row.items() if value is not None})
    return [merged[step] for step in sorted(merged)]


def metric_by_step(run, key):
    return {row["optimizer_step"]: float(row[key])
            for row in merged_history(run["history"]) if row.get(key) is not None}


def baseline_run(runs, *, required=False):
    candidates = [run for run in runs
                  if "p4:role:baseline" in run["config"].get("wandb_tags", ())]
    if len(candidates) == 1:
        return candidates[0]
    if required:
        raise ValueError("Analysis needs exactly one tagged baseline from the same "
                         "experiment. Download its metrics together with the other runs.")
    return None


def comparable_runs(baseline, run):
    """Allow only the planned intervention and bookkeeping fields to differ."""
    keys = ("model_name", "model_config", "model_seed", "data_seed", "batch_size",
            "num_micro_batches", "num_train_sequences", "num_epochs", "learning_rate",
            "lr_schedule", "dropout", "deterministic", "precision", "stop_at_step",
            "train_dataset", "val_dataset", "warmup_percent", "weight_decay",
            "optimizer_name", "beta1", "beta2", "grad_norm", "qk_norm", "tie_word_embeddings",
            "embedding_init_scale", "model_builder", "model_builder_kwargs", "init_checkpoint_path",
            "warmup_steps", "min_lr_ratio", "lr_dip", "ema_decays", "batch_order_seed",
            "fork_from_run", "fork_from_step")
    differences = [key for key in keys if baseline["config"].get(key) != run["config"].get(key)]
    if differences:
        raise ValueError(f"Cannot pair {run['name']} with baseline; differing settings: {differences}")


def paired_points(baseline, run, key="train_loss", *, post_only=False):
    comparable_runs(baseline, run)
    reference, observed = metric_by_step(baseline, key), metric_by_step(run, key)
    count = run["config"].get("perturb_num_tokens", 0)
    event = run["config"].get("perturb_step", 0)
    points = []
    for step in sorted(reference.keys() & observed.keys()):
        # At T the minibatches differ. Its raw training loss is not a clean
        # measurement of divergence between models on the same examples.
        if key == "train_loss" and count and step == event:
            continue
        if post_only and count and step <= event:
            continue
        points.append((step, observed[step] - reference[step]))
    return points


def run_label(run):
    return next((tag.removeprefix("p4:role:") for tag in run["config"].get("wandb_tags", ())
                 if tag.startswith("p4:role:")), run["name"])


def analyze(runs):
    """Group paired results by one intervention variable at a time."""
    baseline = baseline_run(runs)
    if baseline is None:
        from experiments.a1_basics._analysis import loss_curves
        return {"p4/loss_curves": loss_curves(runs)}
    from experiments.a1_basics.p4_plots import focused_figures
    return focused_figures(
        runs, baseline, paired_points=paired_points, metric_by_step=metric_by_step,
    )


def completion_status(run):
    completed = run.get("summary", {}).get("completed_training")
    return "complete" if completed is True else "incomplete" if completed is False else "unknown"


def comparison_table(runs):
    baseline = baseline_run(runs, required=True)
    records = []
    for run in runs:
        if run is baseline:
            continue
        points = paired_points(baseline, run)
        count = run["config"].get("perturb_num_tokens", 0)
        event = run["config"].get("perturb_step", 0)
        status = completion_status(run)
        end_step = run["config"].get("end_step")
        same_end = end_step is not None and end_step == baseline["config"].get("end_step")
        terminal = (status == "complete" and completion_status(baseline) == "complete"
                    and same_end and points and points[-1][0] == end_step - 1)
        before = [abs(delta) for step, delta in points if count and step < event]
        after = [abs(delta) for step, delta in points if not count or step > event]
        val_points = paired_points(baseline, run, "val_loss")
        reference_loss = metric_by_step(baseline, "train_loss")
        observed_loss = metric_by_step(run, "train_loss")
        records.append({
            "run_name": run["name"], "perturb_num_tokens": count, "perturb_step": event,
            "status": status, "baseline_status": completion_status(baseline),
            "last_common_step": points[-1][0] if points else "",
            "last_common_train_delta": points[-1][1] if points else "",
            "terminal_baseline_train_loss": reference_loss[end_step - 1] if terminal else "",
            "terminal_observed_train_loss": observed_loss[end_step - 1] if terminal else "",
            "terminal_train_delta": points[-1][1] if terminal else "",
            "terminal_val_delta": (val_points[-1][1] if terminal and val_points
                                   and val_points[-1][0] == end_step - 1 else ""),
            "preperturb_max_abs_train_delta": max(before) if before else "",
            "postperturb_peak_abs_train_delta": max(after) if after else "",
        })
    return records


def load_local_runs(input_dir, *, experiment_key=EXPERIMENT_KEY):
    runs = []
    for path in sorted(Path(input_dir).rglob("training_metrics_config.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        if f"experiment:{experiment_key}" not in config.get("wandb_tags", ()):
            continue
        history_path = path.with_name("history.jsonl")
        if not history_path.is_file():
            print(f"Skipping {path.parent}: history.jsonl has not been written.")
            continue
        rows = []
        lines = history_path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
                print(f"Ignoring incomplete final metrics line: {history_path}")
        summary_path = path.with_name("training_metrics_summary.json")
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        runs.append({"name": config.get("run_name") or path.parent.name,
                     "config": config, "summary": summary, "history": merged_history(rows)})
    if not runs:
        raise ValueError(f"No local P4 metrics found for {experiment_key!r} under {input_dir}.")
    return runs


def save_analysis(runs, output_dir):
    import matplotlib.pyplot as plt

    records = comparison_table(runs)  # Validate pairing before writing anything.
    figures = analyze(runs)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        for name, figure in figures.items():
            figure.savefig(output_dir / (name.replace("/", "_") + ".png"), dpi=160)
    finally:
        for figure in figures.values():
            plt.close(figure)
    if records:
        with (output_dir / "p4_comparisons.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(f"Saved {len(figures)} figures and {len(records)} comparisons to {output_dir}")
    incomplete = [run["name"] for run in runs if completion_status(run) != "complete"]
    if incomplete:
        print("Unfinished/unconfirmed runs have no terminal comparison: " + ", ".join(incomplete))
    for record in records:
        delta = (record["postperturb_peak_abs_train_delta"] if record["perturb_num_tokens"] == 0
                 else record["preperturb_max_abs_train_delta"])
        if delta != "" and delta != 0:
            print(f"Reproducibility check: {record['run_name']} differs from baseline before "
                  "any intervention. Inspect this background variation before attributing "
                  f"differences to the perturbation (max absolute delta={delta:g}).")
    print("Injection-batch training loss is excluded. Positive delta means higher loss than baseline.")


def download_metrics(output_dir, *, experiment_key=EXPERIMENT_KEY, pilot=False):
    """Fetch only the three small metrics files per run; never download model weights."""
    import modal
    from modal_utils import MODAL_ENVIRONMENT, VOLUME_NAME
    from train import training_run_name

    volume = modal.Volume.from_name(VOLUME_NAME, environment_name=MODAL_ENVIRONMENT)
    downloaded = 0
    for _, config in select_runs(pilot=pilot, experiment_key=experiment_key):
        name = training_run_name(config)
        directory = Path(output_dir) / name
        for filename in ("training_metrics_config.json", "history.jsonl", "training_metrics_summary.json"):
            remote_path = f"/ckpts/{name}/{filename}"
            try:
                content = b"".join(volume.read_file(remote_path))
            except (FileNotFoundError, modal.exception.NotFoundError):
                print(f"Not available yet: {remote_path}")
                continue
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / filename
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_bytes(content)
            temporary.replace(destination)
            downloaded += 1
    print(f"Downloaded {downloaded} metrics files to {output_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action")
    for action in ("plan", "launch"):
        sub = subparsers.add_parser(action)
        sub.add_argument("--group", choices=("a", "b", "all"), default="all" if action == "plan" else "a")
        sub.add_argument("--indices", help="Global zero-based indices, e.g. 0,2; within --group")
        sub.add_argument("--pilot", action="store_true", help="Separate baseline/N=1 pair, stop after 100 updates")
        sub.add_argument("--offline", action="store_true", help="Disable W&B; keep metrics in the output Volume")
        sub.add_argument("--experiment-key", default=EXPERIMENT_KEY)
        if action == "launch":
            sub.add_argument("--max-parallel-runs", type=int, default=2)
    analysis = subparsers.add_parser("analyze")
    analysis.add_argument("--input-dir", type=Path, required=True)
    analysis.add_argument("--output-dir", type=Path, default=Path("outputs/p4"))
    analysis.add_argument("--experiment-key", default=EXPERIMENT_KEY)
    download = subparsers.add_parser("download", help="Download metrics only from the output Volume")
    download.add_argument("--output-dir", type=Path, default=Path("outputs/p4_metrics"))
    download.add_argument("--experiment-key", default=EXPERIMENT_KEY)
    download.add_argument("--pilot", action="store_true")
    args = parser.parse_args(argv)
    if args.action is None:
        print_plan(list(enumerate(RUNS)))
        print("Preview only. Use 'launch --group a' to submit, or 'launch --pilot' for a short check.")
        return
    if args.action == "analyze":
        save_analysis(load_local_runs(args.input_dir, experiment_key=args.experiment_key), args.output_dir)
        return
    if args.action == "download":
        download_metrics(args.output_dir, experiment_key=args.experiment_key, pilot=args.pilot)
        return
    try:
        selected = select_runs(group=args.group, indices=args.indices, pilot=args.pilot,
                               experiment_key=args.experiment_key, offline=args.offline)
        if args.action == "launch" and args.max_parallel_runs < 1:
            raise ValueError("--max-parallel-runs must be positive")
    except ValueError as exc:
        parser.error(str(exc))
    print_plan(selected, pilot=args.pilot)
    if args.action == "launch":
        from modal_train import launch_training_jobs
        launch_training_jobs([config for _, config in selected], gpu="H100",
                             max_parallel_runs=args.max_parallel_runs)


if __name__ == "__main__":
    main()
