from train import TrainConfig


RUNS = [
    TrainConfig(),
]


# TODO: Add additional runs that test the loss-curve factors you want to study.


def analyze(runs):
    from experiments.a1_basics._analysis import loss_curves

    # Curves are unsmoothed so short-term fluctuations remain visible.
    return {"p5/loss_curves": loss_curves(runs)}


def main():
    from modal_train import launch_training_jobs

    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
