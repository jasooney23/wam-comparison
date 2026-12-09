"""Shared paths and PNG export for the result plots."""

import argparse
import tomllib
from pathlib import Path

import matplotlib.pyplot as plt
from experiment_config import stage_directory, world_model_type

EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[2]


def model_label(model_type):
    """Return the world-model family name used in figure titles."""
    return "JEPA" if model_type == "jepa" else "Generative"


def output_argument(description):
    """Read the optional experiment output root from the command line."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "output_root",
        type=Path,
        nargs="?",
        help="Experiment output root (defaults to run.output in config.toml).",
    )
    return parser.parse_args().output_root


def plot_paths(stage, output_root=None):
    """Resolve the metrics and figure directories for the selected family.

    Args:
        stage: Training stage containing the metrics.
        output_root: Optional experiment output root.

    Returns:
        The model family, metrics directory, and figure directory.
    """
    with (EXPERIMENT / "config.toml").open("rb") as handle:
        config = tomllib.load(handle)

    if output_root is not None:
        config["run"]["output"] = Path(output_root).resolve()
    else:
        # Keep the notebook's search order for existing relative output paths.
        metrics = stage_directory(config, stage)
        base = next(
            (p for p in (Path.cwd(), ROOT, EXPERIMENT) if (p / metrics).is_dir()),
            ROOT,
        )
        config["run"]["output"] = base / config["run"]["output"]

    return (
        world_model_type(config),
        stage_directory(config, stage),
        stage_directory(config, "world-models") / "figures",
    )


def save_figures(figures, directory):
    """Save each named figure as a PNG and close it."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, figure in figures:
        try:
            figure.savefig(directory / f"{name}.png")
        finally:
            plt.close(figure)
    print(f"Saved figures to {directory}")
