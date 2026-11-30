from train import TrainConfig


RUNS = [
    TrainConfig(),
]


# TODO: Design individual sweeps, paired sweeps, and scheduler comparisons.


def analyze(runs):
    from experiments.a1_basics._analysis import loss_curves

    # Add plots of terminal loss against the hyperparameters you sweep here.
    return {"p1/loss_curves": loss_curves(runs)}


def main():
    from modal_train import launch_training_jobs

    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
