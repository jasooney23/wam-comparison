"""Plot world-model training results from saved metrics."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from experiment_config import check_metrics_family
from plotting import model_label, output_argument, plot_paths, save_figures

STYLES = {"vector": "-", "image": "--", "combined": ":"}


def load_results(data_dir, model_type):
    """Read world-model runs and build a summary by seed and modality."""
    files = sorted(data_dir.glob("seed-*/*/metrics.csv"))
    if not files:
        raise FileNotFoundError(f"No metrics.csv files found under {data_dir}")

    # Load each run and attach its seed, modality, and recorded wall time.
    runs = []
    for path in files:
        check_metrics_family(path, model_type)
        seed, modality = path.parent.parent.name, path.parent.name
        if not seed.startswith("seed-") or modality not in STYLES:
            raise ValueError(f"Unexpected run path: {path}")
        frame = pd.read_csv(path)
        if frame.empty or not {"metric", "step", "value"}.issubset(frame.columns):
            raise ValueError(f"Expected nonempty metric,step,value CSV: {path}")
        frame["step"] = pd.to_numeric(frame["step"], errors="raise")
        frame["value"] = pd.to_numeric(frame["value"], errors="raise")
        if (
            frame["metric"].isna().any()
            or not np.isfinite(frame[["step", "value"]]).all().all()
        ):
            raise ValueError(f"Missing or nonfinite metric data: {path}")
        if frame.duplicated(["metric", "step"]).any():
            raise ValueError(f"Duplicate metric/step rows: {path}")
        times = frame.loc[frame.metric == "pretrain/wm/wall_time", ["step", "value"]]
        times = times.sort_values("step").rename(columns={"value": "wall_time"})
        if times.empty or (times.wall_time.diff().dropna() <= 0).any():
            raise ValueError(f"Missing or non-increasing training wall time: {path}")
        frame = frame.merge(times, on="step", how="left", validate="many_to_one")
        if frame.wall_time.isna().any():
            raise ValueError(f"Missing wall time for recorded steps: {path}")
        runs.append(frame.assign(seed=seed, modality=modality))

    data = pd.concat(runs, ignore_index=True)
    if data.duplicated(["seed", "modality", "metric", "step"]).any():
        raise ValueError("Multiple CSVs contain the same seed/modality/metric/step.")
    metrics = sorted(data.metric.unique())
    seeds = sorted(data.seed.unique())
    print(f"Loaded {len(files)} CSVs, {len(seeds)} seeds, and {len(metrics)} metrics.")
    summary = data.groupby(["seed", "modality"]).agg(
        rows=("value", "size"), metrics=("metric", "nunique")
    )
    return data, summary


def mean_curve(frame, axis):
    """Average seed curves at recorded steps or shared training times.

    Args:
        frame: Rows for one metric and modality.
        axis: The step or wall_time column.

    Returns:
        Horizontal coordinates and the equally weighted seed mean.
    """
    if axis == "step":
        mean = frame.groupby("step").value.mean()
        return mean.index.to_numpy(), mean.to_numpy()

    curves = [run.sort_values(axis) for _, run in frame.groupby("seed")]
    start = max(run[axis].min() for run in curves)
    stop = min(run[axis].max() for run in curves)
    if start > stop:
        raise ValueError(f"Seeds have no common time range for {frame.metric.iloc[0]}")
    grid = np.unique(np.concatenate([run[axis].to_numpy() for run in curves]))
    grid = grid[(grid >= start) & (grid <= stop)]
    values = [np.interp(grid, run[axis], run.value) for run in curves]
    return grid, np.mean(values, axis=0)


def plot_metrics(data, model_type, axis, average):
    """Plot metric groups in columns with a shared horizontal axis.

    Args:
        data: Recorded metrics for all runs.
        model_type: World-model family selected in the config.
        axis: The step or wall_time column.
        average: Whether to average seeds or draw each seed separately.

    Returns:
        The Matplotlib figure.
    """
    seeds = sorted(data.seed.unique())
    seed_colors = {seed: plt.get_cmap("tab20")(i % 20) for i, seed in enumerate(seeds)}

    # Arrange metrics down each column.
    available = set(data.metric)
    test_suffixes = ("0_test", "1_test")
    if not any(metric.endswith(("_0_test", "_1_test")) for metric in available):
        test_suffixes = ("test",)
    errors = ("mae_cartVel", "mae_poleVel", "mse_image", "mse_latent")
    losses = ("loss_total", "loss_rec", "loss_dyn", "loss_sigreg")
    columns = [
        [name for name in losses if f"pretrain/wm/{name}" in available],
        *[
            [
                f"{name}_{split}"
                for name in errors
                if f"pretrain/wm/{name}_{split}" in available
            ]
            for split in ("train", *test_suffixes)
        ],
        ["grad_steps", "wall_time"],
    ]
    columns = [names for names in columns if names]
    rows = max(map(len, columns))
    fig, axes = plt.subplots(
        rows,
        len(columns),
        sharex=True,
        squeeze=False,
        figsize=(5 * len(columns), 3.3 * rows),
        layout="constrained",
    )
    positions = [
        (axes[row, col], f"pretrain/wm/{name}")
        for col, names in enumerate(columns)
        for row, name in enumerate(names)
    ]
    for ax, metric in positions:
        frame = data.loc[data.metric == metric]
        for modality, style in STYLES.items():
            subset = frame.loc[frame.modality == modality]
            if subset.empty:
                continue
            if average:
                x, y = mean_curve(subset, axis)
                ax.plot(
                    x,
                    y,
                    linestyle=style,
                    marker=".",
                    label=modality,
                    color={
                        "vector": "tab:blue",
                        "image": "tab:green",
                        "combined": "tab:orange",
                    }[modality],
                )
            else:
                for seed, run in subset.groupby("seed"):
                    run = run.sort_values(axis)
                    ax.plot(
                        run[axis],
                        run.value,
                        linestyle=style,
                        marker=".",
                        color=seed_colors[seed],
                        label=f"{modality} / {seed}",
                    )
        ax.set_title(metric.removeprefix("pretrain/wm/"))
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize="small")
    # Label the last occupied axis in each column.
    xlabel = (
        "Training step (epoch)" if axis == "step" else "Training wall time (seconds)"
    )
    for col, names in enumerate(columns):
        for ax in axes[len(names) :, col]:
            ax.set_visible(False)
        if not names:
            continue
        bottom = axes[len(names) - 1, col]
        bottom.set_xlabel(xlabel)
        bottom.tick_params(axis="x", labelbottom=True)
    summary = "Mean across seeds" if average else "Individual seeds"
    fig.suptitle(f"{model_label(model_type)} world model | {summary}")
    return fig


def main():
    """Save the world-model training plots as PNG files."""
    output_root = output_argument("Plot world-model training results.")
    plt.switch_backend("Agg")
    model_type, data_dir, figure_dir = plot_paths("world-models", output_root)
    data, _ = load_results(data_dir, model_type)
    figures = (
        (f"{axis}_{summary}", plot_metrics(data, model_type, axis, average))
        for average, summary in ((True, "mean"), (False, "seeds"))
        for axis in ("step", "wall_time")
    )
    save_figures(figures, figure_dir / "world-model")


if __name__ == "__main__":
    main()
