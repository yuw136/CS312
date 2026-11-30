from train import TrainConfig


RUNS = [
    TrainConfig(
        deterministic=True,
        run_name_suffix="deterministic-reference-1",
    ),
    TrainConfig(
        deterministic=True,
        run_name_suffix="deterministic-reference-2",
    ),
]


# TODO: Vary model_seed and data_seed separately and together.
# For hardware nondeterminism, run the same config on at least two GPU
# types by passing `gpu=...` to launch_training_jobs from a local experiment.


def analyze(runs):
    import math

    import matplotlib.pyplot as plt

    from experiments.a1_basics._analysis import final_value, loss_curves

    results = [(run, final_value(run)) for run in runs]
    results = [(run, loss) for run, loss in results if loss is not None]
    nonfinite = sum(not math.isfinite(loss) for run, loss in results)
    # Diverged results cannot be histogram bins; report their count separately.
    results = [(run, loss) for run, loss in results if math.isfinite(loss)]
    labels = [
        f"{run['name']}\nmodel={run['config']['model_seed']}, data={run['config']['data_seed']}"
        for run, loss in results
    ]
    losses = [loss for run, loss in results]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    axes[0].scatter(range(len(losses)), losses)
    axes[0].set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize="small")
    axes[0].set(ylabel="Final validation loss", title="Individual seed runs")
    # Keep one controlled set of conditions in an experiment ID before pooling its losses.
    axes[1].hist(losses, bins="auto")
    axes[1].set(xlabel="Final validation loss", ylabel="Run count", title="Selected-run distribution")
    return {"p3/variation": figure, "p3/loss_curves": loss_curves(runs), "p3/nonfinite_runs": nonfinite}


def main():
    from modal_train import launch_training_jobs

    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
