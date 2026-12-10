"""Pretrain vector, image, and combined world models on a fixed dataset."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from experiment_config import (
    build_world_model,
    environment_settings,
    load_config,
    matches_environment,
    stage_directory,
    world_model_type,
)
from training_utils import (
    EXPERIMENT_VERSION,
    MODALITIES,
    MetricWriter,
    check_output,
    checked_step,
    dataset_errors,
    prepare_run,
    run_directory,
    save_snapshot,
    seed_run,
    setup_device,
    to_device,
)

# isort: split
from src.common.environments.cartpole.observations import IMAGE_SIZE


def load_dataset(config, *, probe_horizon=None):
    """Load ID/OOD pairs and optionally check and load probe rollout windows.

    Args:
        config: Experiment configuration.
        probe_horizon: Number of future steps required for probe evaluation.

    Returns:
        The training and test pairs, plus rollout windows when requested.
    """
    dataset = torch.load(
        config["pretrain"]["dataset"], weights_only=False, map_location="cpu"
    )
    if not matches_environment(
        dataset.get("environment"), environment_settings(config)
    ) or not matches_environment(
        dataset.get("evaluation_environment"), environment_settings(config, ood=True)
    ):
        raise ValueError("Dataset environment changed; regenerate the ID/OOD dataset")
    for key, section in (("training", "pretrain"), ("evaluation", "pretrain_eval")):
        if (
            key not in dataset
            or len(dataset[key]["action"]) != config[section]["transitions"]
        ):
            raise ValueError(f"Dataset size does not match {section}.transitions")
        for name in ("image", "next_image"):
            images = dataset[key].get(name)
            if images is None or images.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError(
                    f"Regenerate the dataset with {IMAGE_SIZE}x{IMAGE_SIZE} images"
                )
    payload = {
        "training": dataset["training"],
        "pretrain_evaluation": dataset["evaluation"],
    }
    if probe_horizon is not None:
        rollouts = dataset.get("probe_evaluation", {})
        pairs = dataset["evaluation"]
        actions = rollouts.get("actions")
        if (
            actions is None
            or actions.ndim != 2
            or actions.shape[0] != len(pairs["action"])
            or actions.shape[1] < probe_horizon
        ):
            raise ValueError(
                f"Regenerate the dataset with {probe_horizon}-step probe rollouts"
            )
        for key in ("vector", "image"):
            if (
                key not in rollouts
                or rollouts[key].shape != pairs[key].shape
                or f"target_{key}" not in rollouts
                or rollouts[f"target_{key}"].shape
                != (len(actions), actions.shape[1] + 1, *pairs[key].shape[2:])
            ):
                raise ValueError(
                    f"Invalid probe rollout {key} shape; regenerate the dataset"
                )
        payload["probe_evaluation"] = rollouts
    return payload


def run_pretraining(config, seed, modality, payload, directory):
    """Train and evaluate one world model, then publish its final weights.

    Args:
        config: Experiment configuration.
        seed: World-model training seed.
        modality: Vector, image, or combined observations.
        payload: Shared training and OOD evaluation pairs.
        directory: New output directory for this run.
    """
    prepare_run(directory, config)
    seed_run(seed)
    device = torch.device(config["run"]["device"])
    world = build_world_model(modality, config).to(device)
    model_type = world_model_type(config)
    jepa = model_type == "jepa"
    settings = config["pretrain"]
    data = payload["training"]
    auxiliary_metric = "loss_sigreg" if jepa else "loss_rec"
    auxiliary_key = "sigreg_loss" if jepa else "reconstruction_loss"
    optimizer = torch.optim.Adam(world.parameters(), lr=settings["world_lr"])
    updates, training_seconds = 0, 0.0
    writer = MetricWriter(directory)
    try:
        # Train each epoch on the same fixed dataset.
        for epoch in range(1, settings["epochs"] + 1):
            start = perf_counter()
            order = torch.randperm(len(data["action"]))
            totals = {"loss_total": 0.0, "loss_dyn": 0.0, auxiliary_metric: 0.0}
            for indices in order.split(settings["batch_size"]):
                batch = to_device(data, indices, device, world)
                if jepa:
                    loss, losses = world.loss(batch)
                else:
                    loss, losses = world.loss(
                        batch, settings["vector_weight"], settings["image_weight"]
                    )
                checked_step(
                    loss, optimizer, world.parameters(), settings["max_grad_norm"]
                )
                updates += 1
                for key, value in (
                    ("loss_total", loss),
                    ("loss_dyn", losses["dynamics_loss"]),
                    (auxiliary_metric, losses[auxiliary_key]),
                ):
                    totals[key] += value.item() * len(indices)
            if device.type == "cuda":
                torch.cuda.synchronize()
            training_seconds += perf_counter() - start
            metrics = {key: value / len(order) for key, value in totals.items()}
            metrics.update(wall_time=training_seconds, grad_steps=updates)

            # Evaluate and snapshot at the configured cadence and final epoch.
            evaluating = (
                epoch % settings["eval_every"] == 0 or epoch == settings["epochs"]
            )
            if evaluating:
                test_data = payload["pretrain_evaluation"]
                evaluations = [("train", data, jepa), ("1_test", test_data, True)]
                if not jepa:
                    evaluations.insert(1, ("0_test", test_data, False))
                for suffix, observations, next_step in evaluations:
                    metrics.update(
                        {
                            f"{name}_{suffix}": value
                            for name, value in dataset_errors(
                                world, observations, config, device, next_step=next_step
                            ).items()
                        }
                    )
            for key, value in metrics.items():
                writer.add_scalar(f"pretrain/wm/{key}", value, epoch)
            if evaluating:
                state = {
                    "experiment_version": EXPERIMENT_VERSION,
                    "world": world.state_dict(),
                    "world_model_type": model_type,
                    "modality": modality,
                    "seed": seed,
                    "epoch": epoch,
                    "world_updates": updates,
                    "world_training_seconds": training_seconds,
                    "environment": environment_settings(config),
                    "evaluation_environment": environment_settings(config, ood=True),
                    "config": config,
                }
                save_snapshot(directory / f"world-epoch-{epoch:03d}.pt", state)
            print(
                f"{model_type} world model seed={seed} {modality}: "
                f"epoch {epoch}/{settings['epochs']}, "
                f"loss={metrics['loss_total']:.6f}, updates={updates:,}",
                flush=True,
            )
    finally:
        writer.close()
    save_snapshot(directory / "world-final.pt", state)


def main():
    """Pretrain all three modalities for each configured world-model seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.toml")
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="Override the world-model output directory"
    )
    args = parser.parse_args()
    config = load_config(args.config, "pretrain", args.smoke)
    setup_device(config)
    output = args.output or stage_directory(config, "world-models")
    check_output(output, config["pretrain"]["seeds"])
    payload = load_dataset(config)
    for seed in config["pretrain"]["seeds"]:
        for modality in MODALITIES:
            run_pretraining(
                config, seed, modality, payload, run_directory(output, seed, modality)
            )


if __name__ == "__main__":
    main()
