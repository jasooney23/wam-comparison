"""Plot agent training results from saved metrics."""

from itertools import chain

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiment_config import check_metrics_family
from plotting import model_label, output_argument, plot_paths, save_figures

PPO_UPDATES = "PPO updates"


def load_results(data_dir, model_type):
    """Read evaluation metrics and training rollout errors for each run."""
    tags = {
        "eval/return_ood": "Return",
        "compute/agent_training_seconds": "Wall time (seconds)",
        "compute/agent_updates": PPO_UPDATES,
    }
    metrics = ["Return", "Episode", "Wall time (seconds)", PPO_UPDATES]
    rollouts = {}
    runs = {}
    for path in sorted(data_dir.glob("seed-*/*/metrics.csv")):
        check_metrics_family(path, model_type)
        records = pd.read_csv(path).rename(columns={"step": "Episode"})
        training = records.loc[records.metric.str.startswith("train/wm/")]
        rollouts[path.parent.parent.name, path.parent.name] = (
            training.pivot(index="Episode", columns="metric", values="value")
            .rename_axis(PPO_UPDATES)
            .reset_index()
        )
        for tag in records.metric.unique():
            if tag.startswith(("eval/mae_", "eval/mse_")):
                tags[tag] = tag.removeprefix("eval/")
        records = records.loc[records.metric.isin(tags)]
        values = records.pivot(index="Episode", columns="metric", values="value")
        runs[path.parent.parent.name, path.parent.name] = values.rename(
            columns=tags
        ).reset_index()
    metrics.extend(
        label
        for tag, label in tags.items()
        if tag.startswith(("eval/mae_", "eval/mse_"))
    )
    if not runs:
        raise FileNotFoundError(f"No agent metrics.csv files found under {data_dir}")
    print(f"Loaded {len(runs)} agent runs from {data_dir.resolve()}")
    return runs, metrics, rollouts


# Average episodes directly and interpolate on the other axes.
def mean_curve(curves, axis, metrics):
    if axis == "Episode":
        return pd.concat(curves).groupby(axis, as_index=False).mean()
    curves = [
        run.drop_duplicates(axis, keep="last").sort_values(axis) for run in curves
    ]
    grid = np.unique(np.concatenate([run[axis] for run in curves]))
    metrics = list(dict.fromkeys([axis, *metrics]))
    values = [
        [
            np.interp(grid, run[axis], run[metric], left=np.nan, right=np.nan)
            for metric in metrics
        ]
        for run in curves
    ]
    return pd.DataFrame(np.mean(values, axis=0).T, columns=metrics).dropna(
        subset=[axis]
    )


def plot_metrics(runs, metrics, model_type, axis, average):
    """Plot agent metrics against an episode, time, or update axis."""
    fig, axes = plt.subplots(
        len(metrics),
        1,
        squeeze=False,
        sharex=True,
        figsize=(8, 3.3 * len(metrics)),
        layout="constrained",
    )
    axes = axes[:, 0]
    seeds = sorted({seed for seed, _ in runs})
    seed_colors = {seed: plt.get_cmap("tab20")(i % 20) for i, seed in enumerate(seeds)}

    for modality, style, color in (
        ("vector", ".-", "tab:blue"),
        ("image", ".--", "tab:green"),
        ("combined", ".:", "tab:orange"),
    ):
        curves = {
            seed: run.reindex(columns=list(dict.fromkeys([axis, *metrics]))).dropna(
                subset=[axis]
            )
            for (seed, name), run in runs.items()
            if name == modality
        }
        curves = {seed: run for seed, run in curves.items() if not run.empty}
        if average and curves:
            curves = {None: mean_curve(curves.values(), axis, metrics)}
        for seed, run in curves.items():
            label = modality if average else f"{modality} / {seed}"
            line_color = color if average else seed_colors[seed]
            for ax, metric in zip(axes, metrics):
                if run[metric].isna().all():
                    continue
                ax.plot(run[axis], run[metric], style, color=line_color, label=label)

    for ax, metric in zip(axes, metrics):
        ax.set(title=metric, xlabel=axis)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize="small")
    summary = "Mean across seeds" if average else "Individual seeds"
    fig.suptitle(f"{model_label(model_type)} world model | {summary}")
    return fig


def plot_rollout_metrics(rollouts, model_type):
    """Yield named rollout-error figures when the runs recorded those metrics."""
    metrics = sorted(
        {
            metric
            for run in rollouts.values()
            for metric in run
            if metric.startswith("train/wm/")
        }
    )
    if metrics:
        for average, summary in ((True, "mean"), (False, "seeds")):
            yield (
                f"rollout_ppo_updates_{summary}",
                plot_metrics(rollouts, metrics, model_type, PPO_UPDATES, average),
            )


def main():
    """Save the agent training plots as PNG files."""
    output_root = output_argument("Plot agent training results.")
    plt.switch_backend("Agg")
    model_type, data_dir, figure_dir = plot_paths("agents", output_root)
    runs, metrics, rollouts = load_results(data_dir, model_type)
    figures = (
        (f"{name}_{summary}", plot_metrics(runs, metrics, model_type, axis, average))
        for axis, name in (
            ("Episode", "episode"),
            ("Wall time (seconds)", "wall_time"),
            (PPO_UPDATES, "ppo_updates"),
        )
        for average, summary in ((True, "mean"), (False, "seeds"))
    )
    save_figures(
        chain(figures, plot_rollout_metrics(rollouts, model_type)), figure_dir / "agent"
    )


if __name__ == "__main__":
    main()
