"""Small plotting helpers; figures are uploaded by the notebook's analysis runner."""


def metric_points(run, key):
    """History contains one merged row per optimizer step, including sparse metrics."""
    return sorted(
        (row["optimizer_step"], row[key])
        for row in run["history"]
        if row.get(key) is not None
    )


def final_value(run, key="val_loss"):
    points = metric_points(run, key)
    return points[-1][1] if points else run["summary"].get(key)


def training_tokens(run, step):
    config = run["config"]
    context_length = config.get("train_dataset", {}).get("context_length", 1024)
    # optimizer_step is zero-based; gradient accumulation keeps the effective batch.
    return (step + 1) * config["batch_size"] * context_length


def loss_curves(runs):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for run in runs:
        for axis, key in zip(axes, ("train_loss", "val_loss")):
            points = metric_points(run, key)
            axis.plot(
                [training_tokens(run, step) / 1e6 for step, value in points],
                [value for step, value in points],
                label=run["name"],
                alpha=0.8,
            )
    for axis, title in zip(axes, ("Training loss", "Validation loss")):
        axis.set(title=title, xlabel="Training tokens (millions)", ylabel="Loss")
        axis.grid(alpha=0.25)
        axis.legend(fontsize="small")
    return figure


def trajectory_samples(points):
    """Use actual logged steps nearest the start, midpoint, and end of a trajectory."""
    first, last = points[0][0], points[-1][0]
    targets = (first, (first + last) / 2, last)
    return [min(points, key=lambda item: abs(item[0] - target)) for target in targets]
