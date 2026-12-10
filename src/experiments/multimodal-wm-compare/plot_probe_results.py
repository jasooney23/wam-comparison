"""Plot latent probe errors over prediction horizons."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from experiment_config import check_metrics_family
from plotting import model_label, plot_paths, save_figures

TARGETS = {
    "mae_cart_vel": ("Cart velocity", "MAE"),
    "mae_pole_vel": ("Pole velocity", "MAE"),
    "mse_image": ("Image", "Pixel MSE"),
}
COLORS = {"vector": "tab:blue", "image": "tab:green", "combined": "tab:orange"}
STYLES = {"linear": "-", "mlp": "--"}


def load_results(directory, model_type):
    """Read probe metrics and verify that runs cover the same steps and targets."""
    files = sorted(directory.glob("seed-*/*/metrics.csv"))
    if not files:
        raise FileNotFoundError(f"No probe metrics.csv files found under {directory}")

    runs, expected = [], None
    for path in files:
        check_metrics_family(path, model_type)
        modality = path.parent.name
        frame = pd.read_csv(path)
        if modality not in COLORS or not {"metric", "step", "value"}.issubset(
            frame.columns
        ):
            raise ValueError(f"Invalid probe metrics file: {path}")
        parsed = frame.metric.str.extract(
            r"^probe/(?P<probe>linear|mlp)/(?P<target>mae_cart_vel|mae_pole_vel|mse_image)$"
        )
        if (
            frame.empty
            or parsed.isna().any().any()
            or not np.isfinite(frame[["step", "value"]]).all().all()
            or frame.duplicated(["metric", "step"]).any()
        ):
            raise ValueError(f"Invalid probe metric values: {path}")
        steps = sorted(frame.step.unique())
        targets = sorted(parsed.target.unique())
        coverage = set(zip(parsed.probe, parsed.target, frame.step, strict=True))
        if (
            steps != list(range(len(steps)))
            or coverage
            != {
                (probe, target, step)
                for probe in STYLES
                for target in targets
                for step in steps
            }
            or (expected is not None and coverage != expected)
        ):
            raise ValueError(f"Inconsistent probe horizons or targets: {path}")
        expected = coverage
        runs.append(
            frame.join(parsed).assign(seed=path.parent.parent.name, modality=modality)
        )
    return pd.concat(runs, ignore_index=True)


def plot_results(data, model_type, *, average):
    """Draw one error panel per target, with mean or individual seed curves."""
    targets = [target for target in TARGETS if target in set(data.target)]
    fig, axes = plt.subplots(
        1,
        len(targets),
        sharex=True,
        squeeze=False,
        figsize=(max(6, 5 * len(targets)), 4 if average else 5),
        layout="constrained",
    )
    groups = ["modality", "probe"]
    if average:
        data = data.groupby(["target", *groups, "step"], as_index=False).value.mean()
    else:
        groups.append("seed")

    markers = ("o", "s", "^", "v", "D", "P", "x")
    seed_markers = (
        {
            seed: markers[index % len(markers)]
            for index, seed in enumerate(sorted(data.seed.unique()))
        }
        if not average
        else {}
    )
    for ax, target in zip(axes[0], targets, strict=True):
        for (modality, probe, *seed), run in data.loc[data.target == target].groupby(
            groups
        ):
            run = run.sort_values("step")
            seed_label = f" / {seed[0]}" if seed else ""
            ax.plot(
                run.step,
                run.value,
                color=COLORS[modality],
                linestyle=STYLES[probe],
                marker=seed_markers[seed[0]] if seed else ".",
                markersize=3,
                label=f"{modality} / {probe}{seed_label}",
            )
        title, ylabel = TARGETS[target]
        ax.set(title=title, ylabel=ylabel, xlabel="Prediction steps")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, min_n_ticks=1))
        ax.grid(alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=min(3, len(labels)),
        fontsize="small",
    )
    summary = "Mean across seeds" if average else "Individual seeds"
    fig.suptitle(f"{model_label(model_type)} latent probes | {summary}")
    return fig


def main():
    """Export the probe figures next to the metrics as PNGs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path, nargs="?")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--world-model-dir", type=Path)
    args = parser.parse_args()
    plt.switch_backend("Agg")
    model_type, stage = plot_paths(
        "world-models", args.output_root, config_path=args.config
    )
    directory = (args.world_model_dir or stage) / "probes"
    data = load_results(directory, model_type)
    save_figures(
        (
            (f"step_{name}", plot_results(data, model_type, average=average))
            for name, average in (("mean", True), ("seeds", False))
        ),
        directory,
    )


if __name__ == "__main__":
    main()
