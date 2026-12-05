"""Run a script's A1 experiments and publish its analysis to W&B online."""
from __future__ import annotations

import argparse
import importlib
import os
import signal
from dataclasses import replace
from datetime import datetime, timezone
from math import gcd
from pathlib import Path
from uuid import uuid4


def experiment_tags(module_name: str, experiment_id: str, kind: str) -> tuple[str, ...]:
    return ("a1", "colab", f"module:{module_name}", f"experiment:{experiment_id}", kind)


def resolve_micro_batch_size(batch_size, micro_batch_size):
    if micro_batch_size < 0:
        raise ValueError("micro-batch-size must be nonnegative (0 uses the full batch)")
    # gcd(batch, 0) uses the full batch; positive requests keep it divisible.
    return gcd(batch_size, micro_batch_size)


def hyperparameter_label(config):
    warmup = f"wp{config.warmup_percent:g}"
    if config.warmup_steps is not None:
        warmup += f"-ws{config.warmup_steps}"
    return (f"lr{config.learning_rate:g}wd{config.weight_decay:g}"
            f"-bs{config.batch_size}-{warmup}-sched{config.lr_schedule}")


def selected_indices(selection, count, fallback=0):
    """Validate the entire queue before starting any training."""
    selection = selection.strip().lower()
    if not selection:
        indices = [fallback]
    elif selection == "all":
        indices = list(range(count))
    else:
        indices = []
        for part in selection.split(","):
            bounds = [value.strip() for value in part.split("-")]
            if len(bounds) not in (1, 2) or not all(value.isdecimal() for value in bounds):
                raise ValueError("Use indices such as '0,2,5', '1-11', or 'all'.")
            start, end = int(bounds[0]), int(bounds[-1])
            if not 0 <= start <= end < count:
                raise ValueError(f"Selection {part!r} is outside RUNS[0:{count}] or reversed.")
            indices.extend(range(start, end + 1))
    if not indices or any(index < 0 or index >= count for index in indices):
        raise ValueError(f"Select at least one valid index from RUNS[0:{count}].")
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate indices would repeat training; remove overlapping selections.")
    return indices


def run_queue(args, indices):
    """Run each configuration in a fresh process from this same source snapshot."""
    from colab.workspace import run_module

    def stop_queue(signum, frame):
        raise KeyboardInterrupt

    # The notebook terminates this coordinator when its cell is stopped.
    # Convert termination to an interrupt so run_module also stops its worker.
    previous = {sig: signal.signal(sig, stop_queue) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for position, index in enumerate(indices, 1):
            print(f"Queue {position}/{len(indices)}: RUN_INDEX={index}", flush=True)
            run_module(
                Path.cwd(), "colab.a1_runner", "train",
                "--module", args.module, "--experiment-id", args.experiment_id,
                "--index", index, "--model-dir", args.model_dir,
                "--precision", args.precision, "--micro-batch-size", args.micro_batch_size,
            )
        print(f"Queue complete: {len(indices)} runs.", flush=True)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def prepare_config(config, *, module_name, experiment_id, index, model_dir,
                   precision, micro_batch_size):
    """Keep the script's experiment and hooks; adapt only its execution settings."""
    micro_batch = resolve_micro_batch_size(config.batch_size, micro_batch_size)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_name = f"{experiment_id}-r{index}-{hyperparameter_label(config)}-{stamp}-{uuid4().hex[:8]}"
    tags = tuple(dict.fromkeys((*config.wandb_tags,
                               *experiment_tags(module_name, experiment_id, "train"))))
    return replace(
        config,
        run_name=run_name,
        model_dir=str(model_dir),
        precision=precision,
        num_micro_batches=config.batch_size // micro_batch,
        resume_from_checkpoint=False,
        latest_checkpoint_frequency=None,
        keep_checkpoint_steps=(),
        force_run=True,
        wandb_online=True,
        wandb_entity=os.environ["WANDB_ENTITY"],
        wandb_project=os.environ["WANDB_PROJECT"],
        wandb_tags=tags,
    )


def merge_history(rows) -> list[dict]:
    """Training and evaluation log separately at the same optimizer step."""
    merged = {}
    for row in rows:
        if row.get("optimizer_step") is not None:
            step = int(row["optimizer_step"])
            merged.setdefault(step, {}).update(
                {key: value for key, value in row.items() if value is not None}
            )
    return [merged[step] for step in sorted(merged)]


def fetch_runs(module_name: str, experiment_id: str) -> list[dict]:
    """Read complete histories, not the API's sampled history() default."""
    import wandb

    project = f"{os.environ['WANDB_ENTITY']}/{os.environ['WANDB_PROJECT']}"
    filters = {
        "tags": {"$all": list(experiment_tags(module_name, experiment_id, "train"))},
        "state": "finished",
    }
    return [
        {
            "name": run.name,
            "id": run.id,
            "url": run.url,
            "config": dict(run.config),
            "summary": dict(run.summary),
            "history": merge_history(run.scan_history()),
        }
        for run in wandb.Api().runs(project, filters=filters, order="+created_at")
    ]


def upload_analysis(experiment, module_name: str, experiment_id: str, runs: list[dict]):
    """Each script returns figures/tables; authentication and upload stay here."""
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    import wandb

    if not runs:
        raise ValueError("No finished training runs for this module and experiment ID yet.")
    outputs = experiment.analyze(runs)
    with wandb.init(
        entity=os.environ["WANDB_ENTITY"],
        project=os.environ["WANDB_PROJECT"],
        name=f"{experiment_id}-analysis",
        job_type="analysis",
        group=experiment_id,
        tags=list(experiment_tags(module_name, experiment_id, "analysis")),
        config={
            "module": module_name,
            "experiment_id": experiment_id,
            "source_runs": [run["url"] for run in runs],
            "source_snapshot": os.environ.get("CS312_SOURCE_SNAPSHOT"),
        },
    ) as analysis_run:
        analysis_run.log({
            key: wandb.Image(value) if isinstance(value, Figure) else value
            for key, value in outputs.items()
        })
        print(f"WANDB_ANALYSIS_URL={analysis_run.url}")
    for value in outputs.values():
        if isinstance(value, Figure):
            plt.close(value)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("list", "train", "analyze"))
    parser.add_argument("--module", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--indices", default="",
                        help="Sequential queue, e.g. '0,2,5', '1-11', or 'all'; empty uses --index")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--precision", choices=("mp", "bf16", "fp32"), default="mp")
    parser.add_argument("--micro-batch-size", type=int, default=0,
                        help="0 uses the selected run's batch_size; positive values cap the microbatch")
    args = parser.parse_args(argv)

    os.environ.setdefault("MPLBACKEND", "Agg")
    experiment = importlib.import_module(args.module)
    if args.action == "list":
        indices = selected_indices(args.indices, len(experiment.RUNS), args.index)
        print(f"Selected queue ({len(indices)} runs): {indices}")
        for index, config in enumerate(experiment.RUNS):
            model = config.model_config.name if config.model_config else config.model_name
            micro_batch = resolve_micro_batch_size(config.batch_size, args.micro_batch_size)
            print(f"[{index}] {model}  lr={config.learning_rate:g}  "
                  f"batch={config.batch_size}  microbatch={micro_batch}  "
                  f"accumulation={config.batch_size // micro_batch}  "
                  f"sequences={config.num_train_sequences}  "
                  f"model_seed={config.model_seed}  data_seed={config.data_seed}  "
                  f"label={hyperparameter_label(config)}")
        return

    os.environ["WANDB_MODE"] = "online"
    os.environ["WANDB_RUN_GROUP"] = args.experiment_id
    if args.action == "analyze":
        upload_analysis(experiment, args.module, args.experiment_id,
                        fetch_runs(args.module, args.experiment_id))
        return

    indices = selected_indices(args.indices, len(experiment.RUNS), args.index)
    if args.indices.strip():
        run_queue(args, indices)
        return

    from train import train

    config = prepare_config(
        experiment.RUNS[args.index], module_name=args.module,
        experiment_id=args.experiment_id, index=args.index,
        model_dir=args.model_dir, precision=args.precision,
        micro_batch_size=args.micro_batch_size,
    )
    print(f"Run: {config.run_name}")
    print(f"Effective batch: {config.batch_size}; "
          f"microbatch: {config.batch_size // config.num_micro_batches}; "
          f"accumulation: {config.num_micro_batches}; precision: {config.precision}")
    print(f"Source snapshot: {os.environ.get('CS312_SOURCE_SNAPSHOT', Path.cwd())}")
    train(config)
    if config.save_model:
        print(f"Final model: {Path(config.model_dir) / config.run_name}")


if __name__ == "__main__":
    main()
