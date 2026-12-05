from model_config import depth_model_config
from train import TrainConfig


RUNS = []
seen_configs = set()
for depth in range(4, 10):
    for learning_rate, lr_schedule, dropout in [
        (0.003, "linear", 0.0),
        (0.003, "constant", 0.0),
        (0.003, "linear", 0.2),
        (0.03, "linear", 0.0),
    ]:
        config_key = (depth, learning_rate, lr_schedule, dropout)
        if config_key in seen_configs:
            continue
        seen_configs.add(config_key)
        RUNS.append(
            TrainConfig(
                model_config=depth_model_config(depth),
                learning_rate=learning_rate,
                lr_schedule=lr_schedule,
                dropout=dropout,
            )
        )


# TODO: Add your own slope-bending and scaling-law-breaking interventions for
# parts (b) and (c). The generated run name will encode the config changes.


def analyze(runs):
    from collections import defaultdict

    import matplotlib.pyplot as plt

    from experiments.a1_basics._analysis import final_value

    series = defaultdict(list)
    for run in runs:
        config = run["config"]
        recipe = (config["learning_rate"], config["lr_schedule"], config["dropout"])
        depth = config["model_config"]["num_hidden_layers"]
        loss = final_value(run)
        if loss is not None:
            series[recipe].append((depth, loss))

    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    for (lr, schedule, dropout), points in sorted(series.items()):
        depths, losses = zip(*sorted(points))
        axis.plot(depths, losses, "o-", label=f"LR={lr:g}, {schedule}, dropout={dropout:g}")
    axis.set(xlabel="Model depth", ylabel="Final validation loss", title="Observed scaling runs")
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small")
    # This shows observations only. Add your compute-axis fit and preregistered predictions.
    return {"p2/scaling_observations": figure}


def main():
    from modal_train import launch_training_jobs

    launch_training_jobs(
        RUNS[:1],             # 只提交第一组
        gpu="H100",
        max_parallel_runs=1,
    )

if __name__ == "__main__":
    main()
