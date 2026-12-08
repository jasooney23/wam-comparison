"""Shared logging, model measurements, and run setup for both training stages."""

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from experiment_config import world_model_type
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter

EXPERIMENT_VERSION = 15
MODALITIES = ("vector", "image", "combined")


class MetricWriter:
    """Write every scalar to CSV and TensorBoard.

    Args:
        directory: Run directory for one seed and modality.
        resume_at: Saved episode and update counts, if resuming an agent run.
    """

    def __init__(self, directory, *, resume_at=None):
        path = directory / "metrics.csv"
        log_directory = directory / "tensorboard"
        if resume_at is not None:
            episodes, updates = resume_at
            temporary = path.with_suffix(".tmp")
            old_events = list(log_directory.glob("events.out.tfevents.*"))

            # Keep only metrics covered by the checkpoint.
            with (
                path.open(newline="") as source,
                temporary.open("w", newline="") as target,
            ):
                reader = csv.reader(source)
                writer = csv.writer(target)
                writer.writerow(next(reader))
                for row in reader:
                    if len(row) != 3:
                        continue
                    metric, step, value = row
                    limit = updates if metric.startswith("train/wm/") else episodes
                    if int(step) <= limit:
                        writer.writerow((metric, step, value))
            temporary.replace(path)

            # TensorBoard uses both episode and update steps in this run.
            self.writer = SummaryWriter(str(log_directory))
            with path.open(newline="") as source:
                for row in csv.DictReader(source):
                    self.writer.add_scalar(
                        row["metric"], float(row["value"]), int(row["step"])
                    )
            self.writer.flush()
            for event in old_events:
                event.unlink()
            self.handle = path.open("a", newline="")
            self.csv = csv.writer(self.handle)
            return

        self.handle = path.open("x", newline="")
        self.csv = csv.writer(self.handle)
        self.csv.writerow(("metric", "step", "value"))
        self.writer = SummaryWriter(str(log_directory))

    def add_scalar(self, metric, value, step):
        """Record a scalar with the same tag and step in both destinations."""
        self.writer.add_scalar(metric, value, step)
        self.csv.writerow((metric, step, float(value)))
        self.handle.flush()

    def flush(self):
        """Flush pending metrics."""
        self.handle.flush()
        self.writer.flush()

    def close(self):
        """Close both metric outputs."""
        self.writer.close()
        self.handle.close()


def setup_device(config):
    """Configure Torch threads and check the requested device."""
    torch.set_num_threads(config["run"]["cpu_threads"])
    device = torch.device(config["run"]["device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; configure device='cpu'")
        probe = torch.ones(4, device=device, requires_grad=True)
        probe.square().sum().backward()
    return device


def seed_run(seed):
    """Reset random generators for one seed and modality."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_directory(output, seed, modality):
    """Return the stage directory for one seed and modality."""
    return Path(output) / f"seed-{seed}" / modality


def check_output(output, seeds):
    """Reject existing run directories before starting either modality."""
    for seed in seeds:
        for modality in MODALITIES:
            directory = run_directory(output, seed, modality)
            if directory.exists():
                raise FileExistsError(
                    f"Run already exists: {directory}; choose a new output"
                )


def prepare_run(directory, config):
    """Create a fresh run directory and save its configuration."""
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def save_snapshot(path, state):
    """Publish a snapshot only after its complete contents have been written."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def to_device(data, indices, device, world):
    """Select a batch and transfer only the model's required modalities."""
    return TensorDict(
        {
            key: value
            for key, value in data.items()
            if (world.has_image or "image" not in key)
            and (world.has_vector or "vector" not in key)
        },
        batch_size=[len(data["action"])],
    )[indices].to(device)


def checked_step(loss, optimizer, parameters, max_norm):
    """Backpropagate finite losses and fail on nonfinite gradients."""
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    parameters = list(parameters)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True)
    optimizer.step()


def observation_errors(world, predictions, targets):
    """Return per-observation velocity MAE and pixel MSE for decoded outputs."""
    errors = {}
    if world.has_vector:
        absolute = (predictions["vector"][:, -1] - targets["vector"]).abs()
        for index, name in enumerate(world.state_names):
            errors[f"mae_{name}"] = absolute[:, index]
    if world.has_image:
        difference = predictions["image"][:, -1] - targets["image"].float() / 255
        errors["mse_image"] = difference.square().mean(dim=(-2, -1))
    return errors


def latent_errors(prediction, target):
    """Return latent mean squared errors for each transition."""
    return {"mse_latent": (prediction - target).square().mean(dim=-1)}


@torch.no_grad()
def dataset_errors(world, data, config, device, *, next_step=False):
    """Average observation or latent errors across the chosen dataset."""
    jepa = world_model_type(config) == "jepa"
    if jepa and not next_step:
        raise ValueError("JEPA dataset evaluation requires successor transitions")
    totals = {}
    count = len(data["action"])
    for indices in torch.arange(count).split(config["pretrain_eval"]["batch_size"]):
        batch = to_device(data, indices, device, world)
        latent = world.encode(batch.get("vector", None), batch.get("image", None))
        if next_step:
            latent = world.predict(latent, batch["action"])
        if jepa:
            errors = latent_errors(latent, world.encode_next(batch))
        else:
            predictions = world.decode(latent)
            targets = {
                key: batch[f"next_{key}"] if next_step else batch[key][:, -1]
                for key in predictions
            }
            errors = observation_errors(world, predictions, targets)
        for key, values in errors.items():
            totals[key] = totals.get(key, 0) + values.sum()
    return {key: total.item() / count for key, total in totals.items()}
