"""Run a script's A1 experiments and publish its analysis to W&B online."""
from __future__ import annotations

import argparse
import importlib
import os
from dataclasses import replace
from datetime import datetime, timezone
from math import gcd
from pathlib import Path
from uuid import uuid4


def experiment_tags(module_name: str, experiment_id: str, kind: str) -> tuple[str, ...]:
    return ("a1", "colab", f"module:{module_name}", f"experiment:{experiment_id}", kind)


def prepare_config(config, *, module_name, experiment_id, index, model_dir,
                   precision, micro_batch_size):
    """Keep the script's experiment and hooks; adapt only its execution settings."""
    if micro_batch_size < 1:
        raise ValueError("micro-batch-size must be positive")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_name = f"{experiment_id}-r{index}-{stamp}-{uuid4().hex[:8]}"
    tags = tuple(dict.fromkeys((*config.wandb_tags,
                               *experiment_tags(module_name, experiment_id, "train"))))
    # A divisor keeps the effective batch unchanged, including small batch sweeps.
    micro_batch = gcd(config.batch_size, micro_batch_size)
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
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--precision", choices=("mp", "bf16", "fp32"), default="mp")
    parser.add_argument("--micro-batch-size", type=int, default=4)
    args = parser.parse_args(argv)

    os.environ.setdefault("MPLBACKEND", "Agg")
    experiment = importlib.import_module(args.module)
    if args.action == "list":
        for index, config in enumerate(experiment.RUNS):
            model = config.model_config.name if config.model_config else config.model_name
            print(f"[{index}] {model}  lr={config.learning_rate:g}  "
                  f"batch={config.batch_size}  sequences={config.num_train_sequences}  "
                  f"model_seed={config.model_seed}  data_seed={config.data_seed}")
        return

    os.environ["WANDB_MODE"] = "online"
    os.environ["WANDB_RUN_GROUP"] = args.experiment_id
    if args.action == "analyze":
        upload_analysis(experiment, args.module, args.experiment_id,
                        fetch_runs(args.module, args.experiment_id))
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
