"""Shared environment settings for dataset generation and training."""

import copy
import json
import math
import sys
import tomllib
from pathlib import Path

import torch

# Allow the experiment scripts to run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.common.environments.cartpole.observations import (
    OBSERVATION_DEFAULTS,
    observation_layout,
)
from src.common.models.jepa import DEFAULT_SIGREG_WEIGHT, JEPA
from src.common.models.world_model import WorldModel


def world_model_type(config):
    """Read the model family, treating older configs as generative."""
    model_type = config.get("world_model", {}).get("type", "generative")
    if model_type not in ("generative", "jepa"):
        raise ValueError("world_model.type must be 'generative' or 'jepa'")
    return model_type


def probe_horizon(config):
    """Read the probe rollout length and check that it fits in an episode.

    Args:
        config: Experiment configuration with probe settings.

    Returns:
        Number of future steps in each probe rollout.

    Raises:
        ValueError: The horizon is missing or outside the supported range.
    """
    horizon = config.get("world_model", {}).get("probe", {}).get("horizon")
    frames, _ = observation_layout(config["environment"])
    if (
        type(horizon) is not int
        or not 0 <= horizon <= config["environment"]["max_steps"] - frames + 1
    ):
        raise ValueError(
            "world_model.probe.horizon must be a nonnegative integer that fits after the observation history"
        )
    return horizon


def stage_directory(config, stage):
    """Resolve a training stage directory for the selected model family."""
    if world_model_type(config) == "jepa":
        stage += "-jepa"
    return Path(config["run"]["output"]) / stage


def check_metrics_family(path, model_type):
    """Check that a metrics CSV belongs to the selected family."""
    saved_config = path.with_name("config.json")
    saved_type = (
        world_model_type(json.loads(saved_config.read_text()))
        if saved_config.is_file()
        else "generative"
    )
    if saved_type != model_type:
        raise ValueError(f"Expected {model_type} metrics, found {saved_type}: {path}")


def parameter_count(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_world_model(modality, config):
    """Build the requested world model from the experiment configuration."""
    environment = config["environment"]
    settings = config["world_model"][modality]
    if world_model_type(config) == "generative":
        return WorldModel(modality, environment, **settings)

    # Adjust the single-modality encoder or the combined model's image head.
    width_key = "vector_width" if modality == "vector" else "image_width"
    options = {**settings, "vector_width": settings.get("hidden_width", 32)}
    options["sigreg_weight"] = config["world_model"].get(
        "sigreg_weight", DEFAULT_SIGREG_WEIGHT
    )
    with torch.device("meta"):
        target = parameter_count(WorldModel(modality, environment, **settings))
        one, two = [
            parameter_count(
                JEPA(modality, environment, **(options | {width_key: width}))
            )
            for width in (1, 2)
        ]
    # The count grows linearly with this hidden width.
    width = max(1, 1 + round((target - one) / (two - one)))
    matched = one + (width - 1) * (two - one)
    if abs(matched - target) > target * 0.01:
        raise ValueError(
            f"{modality} JEPA has {matched:,} parameters, more than 1% away "
            f"from the generative model's {target:,}"
        )
    return JEPA(modality, environment, **(options | {width_key: width}))


def environment_settings(config, *, ood=False):
    """Build wrapper settings from the shared constants and parameter ranges.

    Args:
        config: Experiment configuration.
        ood: Whether to use evaluation ranges minus the training ranges.

    Returns:
        Environment settings accepted by HistoryStackWrapper.
    """
    environment = config["environment"]
    ranges = environment["ood"] if ood else config["train"]
    result = {
        "pole_mass": environment["pole_mass"],
        "max_steps": environment["max_steps"],
        **{
            key: environment.get(key, default)
            for key, default in OBSERVATION_DEFAULTS.items()
        },
        **{key: ranges[key] for key in ("cart_mass", "hinge_damping")},
    }
    observation_layout(result)
    if ood:
        result["excluded_ranges"] = {
            key: config["train"][key] for key in ("cart_mass", "hinge_damping")
        }
    return result


def matches_environment(saved, expected):
    """Check saved settings with observation defaults for older artifacts.

    Args:
        saved: Environment settings saved in the artifact.
        expected: Environment settings for this run.

    Returns:
        Whether the saved settings match this run.
    """
    return isinstance(saved, dict) and (OBSERVATION_DEFAULTS | saved) == expected


def validate_ranges(config):
    """Reject invalid ranges and empty OOD ranges after excluding training.

    Args:
        config: Experiment configuration.

    Raises:
        ValueError: A range is invalid or has no values outside training.
    """
    train = environment_settings(config)
    test = environment_settings(config, ood=True)
    for ranges in (train, test):
        for key in ("cart_mass", "hinge_damping"):
            bounds = ranges[key]
            if (
                len(bounds) != 2
                or not all(math.isfinite(x) for x in bounds)
                or bounds[0] > bounds[1]
                or bounds[0] < 0
                or (key == "cart_mass" and bounds[0] == 0)
            ):
                raise ValueError(f"Invalid {key} range")
    for key in ("cart_mass", "hinge_damping"):
        if train[key][0] <= test[key][0] <= test[key][1] <= train[key][1]:
            raise ValueError(f"OOD {key} has no values outside the training range")


def validate(config, stage):
    """Reject invalid ranges, weights, and training sizes early."""
    model_type = world_model_type(config)
    if model_type == "jepa":
        weight = config["world_model"].get("sigreg_weight", DEFAULT_SIGREG_WEIGHT)
        if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("world_model.sigreg_weight must be finite and positive")

    seeds = config[stage]["seeds"]
    if not seeds or any(
        type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds
    ):
        raise ValueError(
            f"{stage}.seeds must contain integers between zero and 2**32 - 1"
        )
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{stage}.seeds must be distinct")

    # Training sizes
    positive = {
        "run": ["cpu_threads"],
        "environment": ["pole_mass", "max_steps"],
        "pretrain_eval": ["batch_size"],
    }
    if stage == "pretrain":
        positive.update(
            pretrain=[
                "transitions",
                "epochs",
                "eval_every",
                "batch_size",
                "world_lr",
                "max_grad_norm",
                "vector_weight",
                "image_weight",
            ],
            pretrain_eval=["transitions", "batch_size"],
        )
    else:
        positive.update(
            train=["episodes", "policy_lr"],
            ppo=["rollout_steps", "minibatch_size", "epochs", "max_grad_norm", "clip"],
            train_eval=["interval", "eval_episodes"],
        )
    for section, keys in positive.items():
        for key in keys:
            value = config[section][key]
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{section}.{key} must be finite and positive")
            if (
                key
                not in {
                    "pole_mass",
                    "world_lr",
                    "policy_lr",
                    "max_grad_norm",
                    "clip",
                    "vector_weight",
                    "image_weight",
                }
                and type(value) is not int
            ):
                raise ValueError(f"{section}.{key} must be an integer")

    if stage == "train":
        for key in ("gamma", "gae_lambda"):
            if not 0 <= config["ppo"][key] <= 1:
                raise ValueError(f"ppo.{key} must be between zero and one")
        for key in ("value_weight", "entropy_weight"):
            value = config["ppo"][key]
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"ppo.{key} must be finite and nonnegative")

    # Shared ID and OOD ranges
    validate_ranges(config)
    if stage != "train":
        return
    horizon = config["train_eval"]["horizon"]
    if (
        type(horizon) is not int
        or not 0 <= horizon < config["environment"]["max_steps"]
    ):
        raise ValueError("train_eval.horizon must be an integer below max_steps")


def smoke_config(config):
    """Return a small real-training configuration for end-to-end checks."""
    config = copy.deepcopy(config)
    config["pretrain"]["seeds"] = [0]
    config["train"]["seeds"] = [0]
    frames, _ = observation_layout(config["environment"])
    config["environment"]["max_steps"] = max(30, frames)
    config["pretrain"].update(transitions=32, epochs=1, batch_size=8)
    config["train"]["episodes"] = 2
    config["ppo"].update(rollout_steps=16, minibatch_size=8, epochs=1)
    config["train_eval"].update(interval=1, eval_episodes=1)
    return config


def load_config(path, stage, smoke=False):
    """Read and validate the configuration for one training stage."""
    with path.open("rb") as handle:
        config = tomllib.load(handle)
    if "world_model" not in config:
        with Path(__file__).with_name("config.toml").open("rb") as handle:
            config["world_model"] = tomllib.load(handle)["world_model"]
        config["world_model"]["type"] = "generative"
    if smoke:
        config = smoke_config(config)
    validate(config, stage)
    return config
