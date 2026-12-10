"""Fit and evaluate readouts of a frozen pretrained world model."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from experiment_config import (
    build_world_model,
    environment_settings,
    load_config,
    matches_environment,
    probe_horizon,
    stage_directory,
    world_model_type,
)
from pretrain_world_model import load_dataset
from training_utils import (
    EXPERIMENT_VERSION,
    MODALITIES,
    MetricWriter,
    checked_step,
    prepare_run,
    run_directory,
    seed_run,
    setup_device,
    to_device,
)

# isort: split
from src.common.environments.cartpole.observations import (
    STATE_NAMES,
    observation_layout,
)
from src.common.models.common.basic import MLP
from src.common.models.world_model import next_history

VELOCITIES = {"cart_vel": "cartVel", "pole_vel": "poleVel"}


def target_columns(config):
    """Validate probe options and locate each target in the dataset.

    Args:
        config: Experiment configuration with probe settings.

    Returns:
        The vector column for each velocity target and None for the image.
    """
    settings = config["world_model"]["probe"]
    for key in ("linear_rank", "epochs", "batch_size"):
        value = settings.get(key)
        if type(value) is not int or value < 1:
            raise ValueError(f"world_model.probe.{key} must be a positive integer")
    widths = settings.get("mlp_hidden_widths")
    if (
        not isinstance(widths, list)
        or not widths
        or any(type(width) is not int or width < 1 for width in widths)
    ):
        raise ValueError(
            "world_model.probe.mlp_hidden_widths must list positive integers"
        )
    lr = settings.get("learning_rate")
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("world_model.probe.learning_rate must be finite and positive")

    available = [*VELOCITIES, "image"]
    targets = settings.get("targets")
    if (
        not isinstance(targets, list)
        or not targets
        or any(name not in available for name in targets)
        or len(targets) != len(set(targets))
    ):
        raise ValueError(
            "world_model.probe.targets must select distinct cart_vel, pole_vel, or image targets"
        )

    _, indices = observation_layout(config["environment"])
    names = [list(STATE_NAMES.values())[index] for index in indices]
    for name in targets:
        if name in VELOCITIES and VELOCITIES[name] not in names:
            raise ValueError(
                f"The dataset needs environment.input_{name} for the {name} target"
            )
    return {
        name: None if name == "image" else names.index(VELOCITIES[name])
        for name in targets
    }


def select_targets(vector, image, columns):
    """Select velocity columns and flatten each target image."""
    return {
        name: image.flatten(-2) if column is None else vector[..., column : column + 1]
        for name, column in columns.items()
    }


def target_to_device(name, values, device):
    """Transfer targets and scale pixels to the world model's [0, 1] range."""
    values = values.to(device)
    return values.float() / 255 if name == "image" else values


def load_world(config, seed, modality, path, device):
    """Check a final checkpoint and load its frozen encoder and dynamics."""
    state = torch.load(path, weights_only=True, map_location="cpu")
    saved_config = state.get("config", {})
    saved_pretrain = saved_config.get("pretrain", {})
    if (
        state.get("experiment_version") != EXPERIMENT_VERSION
        or state.get("world_model_type", "generative") != world_model_type(config)
        or state.get("seed") != seed
        or state.get("modality") != modality
        or state.get("epoch") is None
        or state["epoch"] != saved_pretrain.get("epochs")
        or saved_pretrain.get("transitions") != config["pretrain"]["transitions"]
        or not matches_environment(
            state.get("environment"), environment_settings(config)
        )
        or not matches_environment(
            state.get("evaluation_environment"), environment_settings(config, ood=True)
        )
    ):
        raise ValueError(f"World checkpoint is incomplete or incompatible: {path}")
    world = build_world_model(modality, config)
    world.load_state_dict(state["world"])
    return world.to(device).requires_grad_(False).eval()


@torch.no_grad()
def encode_pairs(world, data, batch_size, device):
    """Encode each training pair's initial and successor histories once.

    Args:
        world: Frozen world model.
        data: In-distribution transition pairs from pretraining.
        batch_size: Number of pairs to encode at once.
        device: Device holding the world model.

    Returns:
        Initial latents followed by successor latents in dataset order.
    """
    current, successor = [], []
    for indices in torch.arange(len(data["action"])).split(batch_size):
        batch = to_device(data, indices, device, world)
        current.append(world.encode(batch.get("vector"), batch.get("image")))
        successor.append(
            world.encode(
                next_history(batch, "vector") if world.has_vector else None,
                next_history(batch, "image") if world.has_image else None,
            )
        )
    return torch.cat(current + successor)


def fit(probe, latents, targets, spans, config):
    """Fit one readout with equal MSE weight for each target."""
    settings = config["world_model"]["probe"]
    batch_size = settings["batch_size"]
    optimizer = torch.optim.Adam(probe.parameters(), lr=settings["learning_rate"])
    for _ in range(settings["epochs"]):
        for indices in torch.randperm(len(latents)).split(batch_size):
            predictions = probe(latents[indices])
            loss = sum(
                (
                    predictions[:, spans[name]]
                    - target_to_device(name, values[indices], latents.device)
                )
                .square()
                .mean()
                for name, values in targets.items()
            ) / len(targets)
            checked_step(
                loss, optimizer, probe.parameters(), config["pretrain"]["max_grad_norm"]
            )
    probe.eval()


@torch.no_grad()
def evaluate(world, probes, data, columns, spans, horizon, batch_size, device):
    """Measure reconstruction and rollout errors on held-out windows.

    Args:
        world: Frozen world model.
        probes: Fitted probe readouts by name.
        data: Initial histories, recorded actions, and target frames.
        columns: Dataset target columns.
        spans: Probe output slices for each target.
        horizon: Number of future steps to predict.
        batch_size: Number of windows to evaluate at once.
        device: Device holding the world model and probes.

    Returns:
        Mean errors indexed by probe, rollout step, and target order.
    """
    count = len(data["actions"])
    totals = torch.zeros((len(probes), horizon + 1, len(columns)), device=device)
    for indices in torch.arange(count).split(batch_size):
        latent = world.encode(
            data["vector"][indices].to(device) if world.has_vector else None,
            data["image"][indices].to(device) if world.has_image else None,
        )
        actions = data["actions"][indices, :horizon].to(device)
        targets = select_targets(
            data["target_vector"][indices, : horizon + 1],
            data["target_image"][indices, : horizon + 1],
            columns,
        )
        targets = {
            name: target_to_device(name, values, device)
            for name, values in targets.items()
        }

        # Step zero reads the encoded observation directly.
        for step in range(horizon + 1):
            if step:
                latent = world.predict(latent, actions[:, step - 1])
            for probe_index, probe in enumerate(probes.values()):
                predictions = probe(latent)
                for target_index, (name, values) in enumerate(targets.items()):
                    difference = predictions[:, spans[name]] - values[:, step]
                    error = difference.square() if name == "image" else difference.abs()
                    totals[probe_index, step, target_index] += error.mean(dim=-1).sum()
    if not torch.isfinite(totals).all():
        raise FloatingPointError("Nonfinite probe evaluation error")
    return (totals / count).cpu()


def run_probes(config, seed, modality, checkpoint, directory, payload, columns, device):
    """Train both readouts and publish the completed probe run."""
    seed_run(seed)
    world = load_world(config, seed, modality, checkpoint, device)
    data = payload["training"]
    latents = encode_pairs(world, data, config["pretrain"]["batch_size"], device)
    targets = select_targets(
        torch.cat((data["vector"][:, -1], data["next_vector"])),
        torch.cat((data["image"][:, -1], data["next_image"])),
        columns,
    )

    # Give each target its own slice of the probe output.
    spans, width = {}, 0
    for name, values in targets.items():
        spans[name] = slice(width, width + values.shape[-1])
        width += values.shape[-1]
    settings = config["world_model"]["probe"]
    input_size = latents.shape[-1]
    probes = {
        "linear": MLP(
            input_size, width, [settings["linear_rank"]], hidden_act_fn=nn.Identity
        ),
        "mlp": MLP(input_size, width, settings["mlp_hidden_widths"]),
    }
    for name, probe in probes.items():
        print(f"Fitting {name} probe for seed={seed} {modality}...", flush=True)
        fit(probe.to(device), latents, targets, spans, config)

    errors = evaluate(
        world,
        probes,
        payload["probe_evaluation"],
        columns,
        spans,
        settings["horizon"],
        config["pretrain_eval"]["batch_size"],
        device,
    )

    # Publish weights and metrics together, once evaluation has finished.
    root = directory.parents[1]
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".probe-") as tmp:
        run = Path(tmp) / "run"
        prepare_run(run, config)
        writer = MetricWriter(run)
        try:
            for (name, probe), steps in zip(probes.items(), errors, strict=True):
                torch.save(
                    {
                        "state_dict": probe.cpu().state_dict(),
                        "input_size": input_size,
                        "target_widths": {
                            target: span.stop - span.start
                            for target, span in spans.items()
                        },
                        "world_checkpoint": str(checkpoint.resolve()),
                        "probe_settings": settings,
                    },
                    run / f"{name}.pt",
                )
                for step, values in enumerate(steps):
                    for target, value in zip(columns, values, strict=True):
                        metric = "mse" if target == "image" else "mae"
                        writer.add_scalar(
                            f"probe/{name}/{metric}_{target}", value.item(), step
                        )
        finally:
            writer.close()
        directory.parent.mkdir(parents=True, exist_ok=True)
        run.rename(directory)


def main():
    """Fit probes for each final world model in the configured stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.toml")
    )
    parser.add_argument(
        "--world-model-dir", type=Path, help="Override the world-model stage directory"
    )
    args = parser.parse_args()
    config = load_config(args.config, "pretrain")
    horizon = probe_horizon(config)
    columns = target_columns(config)
    source = args.world_model_dir or stage_directory(config, "world-models")
    runs = []
    for seed in config["pretrain"]["seeds"]:
        for modality in MODALITIES:
            checkpoint = run_directory(source, seed, modality) / "world-final.pt"
            directory = run_directory(source / "probes", seed, modality)
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"Required final world model is missing: {checkpoint}"
                )
            if directory.exists():
                raise FileExistsError(f"Probe results already exist: {directory}")
            runs.append((seed, modality, checkpoint, directory))

    device = setup_device(config)
    payload = load_dataset(config, probe_horizon=horizon)
    for seed, modality, checkpoint, directory in runs:
        run_probes(
            config, seed, modality, checkpoint, directory, payload, columns, device
        )


if __name__ == "__main__":
    main()
