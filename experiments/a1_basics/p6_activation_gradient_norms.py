from train import TrainConfig


RUNS = [TrainConfig()]


def analyze(runs):
    import re

    import matplotlib.pyplot as plt

    from experiments.a1_basics._analysis import metric_points, trajectory_samples

    figures = {}
    for run in runs:
        # The default logger saves module RMS, not every individual activation.
        keys = {
            key
            for row in run["history"]
            for key, value in row.items()
            if key.startswith("logging/rms/") and ".layers." in key and value is not None
        }
        # Natural ordering keeps layer 2 before layer 10.
        ordered = sorted(keys, key=lambda key: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", key)])
        figure, axes = plt.subplots(3, 1, figsize=(14, 12), layout="constrained")
        for axis, metric in zip(axes, ("parameter", "activation", "gradient")):
            selected = [key for key in ordered if key.endswith("/" + metric)]
            snapshots = [trajectory_samples(metric_points(run, key)) for key in selected]
            for index, phase in enumerate(("start", "middle", "end")):
                axis.plot(range(len(selected)), [items[index][1] for items in snapshots], ".-", label=phase)
            labels = [key.removeprefix("logging/rms/").removesuffix("/" + metric) for key in selected]
            axis.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6)
            axis.set(title=f"{metric.capitalize()} RMS — {run['name']}", ylabel="RMS")
            axis.grid(alpha=0.25)
            axis.legend()
        # Start/middle/end are the nearest available logged steps for each metric.
        figures[f"p6/module_rms/{run['id']}"] = figure
    return figures


def main():
    from modal_train import launch_training_jobs

    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()
