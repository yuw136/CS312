"""A short pipeline check; its loss is not a full-budget assignment result."""

from train import TrainConfig


RUNS = [
    TrainConfig(num_train_sequences=6_400, num_evals=5, save_model=False),
]


def analyze(runs):
    from experiments.a1_basics._analysis import loss_curves

    return {"pilot/loss_curves": loss_curves(runs)}


def main():
    from modal_train import launch_training_jobs

    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
