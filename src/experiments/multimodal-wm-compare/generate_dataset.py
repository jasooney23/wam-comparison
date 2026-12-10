"""Generate a fixed dataset of synthesized CartPole transitions."""

import argparse
import sys
import tomllib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment_config import environment_settings, probe_horizon, validate_ranges

# isort: split
from src.common.environments.cartpole.observations import observation_layout
from src.common.environments.history_stack_wrapper import HistoryStackWrapper


def generate(env_settings, count, seed, fixed_params=None, *, horizon=None):
    """Sample states and simulate one-step pairs or full rollout windows.

    Args:
        env_settings: Environment configuration.
        count: Number of pairs to generate.
        seed: Random sampling seed.
        fixed_params: Optional OOD cart mass and hinge damping.
        horizon: Number of rollout actions. None selects the one-step pair format.

    Returns:
        Initial histories, actions, and target observations as CPU tensors.
    """
    frames, _ = observation_layout(env_settings)
    if count <= 0 or env_settings["max_steps"] < frames:
        raise ValueError(
            "Dataset size must be positive and max_steps must be at least history_frames"
        )
    if (
        horizon is not None
        and not 0 <= horizon <= env_settings["max_steps"] - frames + 1
    ):
        raise ValueError("The rollout horizon must fit after the observation history")
    rng = np.random.default_rng(seed)
    env = HistoryStackWrapper(env_settings, images=True, fixed_params=fixed_params)
    vector_space = env.observation_space["vector"]
    image_space = env.observation_space["image"]
    spaces = {"vector": vector_space, "image": image_space}
    arrays = {
        key: np.empty((count, *space.shape), space.dtype)
        for key, space in spaces.items()
    }
    steps = 1 if horizon is None else horizon
    if horizon is None:
        arrays["action"] = np.empty(count, np.int64)
        for key, space in spaces.items():
            arrays[f"next_{key}"] = np.empty((count, *space.shape[1:]), space.dtype)
    else:
        arrays["actions"] = np.empty((count, steps), np.int64)
        for key, space in spaces.items():
            arrays[f"target_{key}"] = np.empty(
                (count, steps + 1, *space.shape[1:]), space.dtype
            )
    start = perf_counter()
    last_report = start
    print(f"Generating {count:,} samples...", flush=True)
    try:
        for i in range(count):
            # Retry if the episode ends before the last required observation.
            for _ in range(1000):
                env.reset(seed=int(rng.integers(2**32)))
                base = env.unwrapped
                limits = np.array(
                    [base.x_threshold, 2.0, base.theta_threshold_radians, 2.0]
                )
                base.state = rng.uniform(-limits, limits)
                observation = env._observe(base.state, initial=True)

                # Fill the history with random actions.
                for _ in range(frames - 1):
                    observation, _, terminated, truncated, _ = env.step(
                        int(rng.integers(2))
                    )
                    if terminated or truncated:
                        break

                else:
                    actions, observations = [], [observation]
                    for step in range(steps):
                        action = int(rng.integers(2))
                        future, _, terminated, truncated, _ = env.step(action)
                        if (terminated or truncated) and step + 1 < steps:
                            break
                        actions.append(action)
                        observations.append(future)
                    else:
                        break
            else:
                raise RuntimeError(
                    f"Could not sample a complete {steps}-step window after 1,000 attempts"
                )

            # Store the initial history and the latest frame at each target step.
            for key in spaces:
                arrays[key][i] = observation[key]
                if horizon is None:
                    arrays[f"next_{key}"][i] = observations[1][key][-1]
                else:
                    arrays[f"target_{key}"][i] = [obs[key][-1] for obs in observations]
            if horizon is None:
                arrays["action"][i] = actions[0]
            else:
                arrays["actions"][i] = actions
            now = perf_counter()

            # print info
            if now - last_report >= 5 or i + 1 == count:
                print(
                    f"Generated {i + 1:,}/{count:,} samples "
                    f"({(i + 1) / count:.1%}); elapsed {now - start:.0f}s",
                    flush=True,
                )
                last_report = now
    finally:
        env.close()
    return {key: torch.from_numpy(value) for key, value in arrays.items()}


def main():
    """Generate the configured dataset without overwriting an existing file."""

    # clargs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.toml")
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with args.config.open("rb") as handle:
        config = tomllib.load(handle)
    if args.smoke:
        frames, _ = observation_layout(config["environment"])
        config["environment"]["max_steps"] = max(30, frames)
        config["pretrain"]["transitions"] = 32
    torch.set_num_threads(config["run"]["cpu_threads"])
    validate_ranges(config)
    horizon = (
        probe_horizon(config) if "probe" in config.get("world_model", {}) else None
    )
    path = args.output or Path(config["pretrain"]["dataset"])
    if path.exists():
        raise FileExistsError(f"Dataset already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)

    # Generate
    train_settings = environment_settings(config)
    test_settings = environment_settings(config, ood=True)
    data = generate(train_settings, config["pretrain"]["transitions"], args.seed)
    evaluation = generate(
        test_settings, config["pretrain_eval"]["transitions"], args.seed + 1
    )

    dataset = {
        "environment": train_settings,
        "training": data,
        "evaluation": evaluation,
        "evaluation_environment": test_settings,
    }
    if horizon is not None:
        print("Generating held-out probe rollouts...", flush=True)
        dataset["probe_evaluation"] = generate(
            test_settings,
            config["pretrain_eval"]["transitions"],
            args.seed + 2,
            horizon=horizon,
        )

    print(f"Saving dataset to {path}...", flush=True)
    torch.save(dataset, path)
    print(f"Saved {len(data['action']):,} samples to {path}")


if __name__ == "__main__":
    main()
