"""Print the architecture and parameter count of each world model."""

from pathlib import Path

from experiment_config import (
    build_world_model,
    load_config,
    parameter_count,
    world_model_type,
)

if __name__ == "__main__":
    config = load_config(Path(__file__).with_name("config.toml"), "pretrain")
    model_type = world_model_type(config)
    reference = {
        **config,
        "world_model": dict(config["world_model"], type="generative"),
    }
    for modality, label in (
        ("vector", "Vector WM"),
        ("image", "Image WM"),
        ("combined", "Vector+image WM"),
    ):
        model = build_world_model(modality, config)
        print(f"\n{label} ({model_type})\n{model}")
        count = parameter_count(model)
        print(f"Parameters: {count:,}")
        if model_type == "jepa":
            target = parameter_count(build_world_model(modality, reference))
            print(
                f"Generative parameters: {target:,} ({(count - target) / target:+.2%})"
            )
