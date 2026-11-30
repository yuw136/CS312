from train import TrainConfig


RUNS = [
    TrainConfig(deterministic=True),
    TrainConfig(deterministic=True, perturb_one_token=True),
]


def analyze(runs):
    from experiments.a1_basics._analysis import loss_curves

    # Extend this analysis with paired loss differences for your chosen perturbations.
    return {"p4/loss_curves": loss_curves(runs)}


def main():
    from modal_train import launch_training_jobs

    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
