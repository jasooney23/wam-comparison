"""World model for observation prediction."""

import torch
from torch import nn

from ..environments.cartpole.observations import (
    IMAGE_SIZE,
    STATE_NAMES,
    observation_layout,
)
from .common.basic import CNN, MLP, TransposeCNN

LATENT_SIZE = 16


def next_history(batch, modality):
    """Shift an observation history and append the next frame."""
    return torch.cat((batch[modality][:, 1:], batch[f"next_{modality}"][:, None]), 1)


class ActionConditionedWorldModel(nn.Module):
    """Share observation encoding and the action-conditioned predictor."""

    def __init__(self, modality, settings):
        super().__init__()
        if modality not in {"vector", "image", "combined"}:
            raise ValueError(f"Unknown modality: {modality}")
        self.has_image = modality != "vector"
        self.has_vector = modality != "image"
        self.frames, indices = observation_layout(
            settings if settings is not None else {}
        )
        state_names = tuple(STATE_NAMES.values())
        self.state_names = tuple(state_names[index] for index in indices)

    def make_image_encoder(self, channels, outputs, hidden_width=None):
        """Build the shared convolutional encoder and its output head."""
        stem = CNN(
            self.frames,
            2 * channels,
            [channels, 2 * channels],
            kernel_size=4,
            stride=2,
            padding=1,
            output_act_fn=nn.ReLU,
        )
        features = 2 * channels * (IMAGE_SIZE // 8) ** 2
        if hidden_width is None:
            head = nn.Linear(features, outputs)
        else:
            head = MLP(features, outputs, [hidden_width])
        return nn.Sequential(*stem, nn.Flatten(), head)

    def make_predictor(self, hidden_width):
        """Build the same latent dynamics MLP for either training objective."""
        return MLP(LATENT_SIZE + 2, LATENT_SIZE, [hidden_width])

    def encode(self, vector=None, image=None):
        """Encode a batch of observation histories."""
        features = []
        if self.has_vector:
            features.append(self.vector_encoder(vector.flatten(1)))
        if self.has_image:
            features.append(self.image_encoder(image.float() / 255))
        return torch.cat(features, dim=1)

    def predict(self, latent, action):
        """Predict the next latent from the current latent and action."""
        action = torch.nn.functional.one_hot(action.long(), 2).float()
        return self.dynamics(torch.cat((latent, action), dim=1))


class WorldModel(ActionConditionedWorldModel):
    """Encode observation histories and predict the next history given an action.

    Args:
        modality: Vector, image, or combined.
        settings: Optional CartPole observation settings.
        hidden_width: Hidden width for vector encoding, decoding, and dynamics.
        image_channels: First image encoder layer's channel count.
    """

    def __init__(
        self, modality: str, settings=None, *, hidden_width=32, image_channels=16
    ):
        super().__init__(modality, settings)
        frames = self.frames
        vector_size = len(self.state_names)
        history_size = frames * vector_size
        if self.has_vector:
            self.vector_encoder = MLP(history_size, LATENT_SIZE, [hidden_width])
            self.vector_decoder = nn.Sequential(
                MLP(LATENT_SIZE, history_size, [hidden_width]),
                nn.Unflatten(1, (frames, vector_size)),
            )
        if self.has_image:
            # Three stride-two layers reduce each image side by a factor of eight.
            feature_side = IMAGE_SIZE // 8
            feature_channels = 2 * image_channels
            feature_count = feature_channels * feature_side**2
            self.image_encoder = self.make_image_encoder(image_channels, LATENT_SIZE)
            self.image_decoder = nn.Sequential(
                MLP(LATENT_SIZE, feature_count, [32]),
                nn.Unflatten(1, (feature_channels, feature_side, feature_side)),
                *TransposeCNN(
                    feature_channels,
                    frames,
                    [feature_channels, image_channels],
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    output_act_fn=nn.Sigmoid,
                ),
            )
        self.projection = nn.Linear(
            LATENT_SIZE * (self.has_vector + self.has_image), LATENT_SIZE
        )
        self.dynamics = self.make_predictor(hidden_width)
        self.register_buffer("mean", torch.zeros(vector_size))
        self.register_buffer("std", torch.ones(vector_size))

    def encode(self, vector=None, image=None):
        """Encode a batch of observation histories."""
        return self.projection(super().encode(vector, image))

    def decode(self, latent):
        """Reconstruct observation histories for the active modalities."""
        result = {}
        if self.has_vector:
            result["vector"] = self.vector_decoder(latent)
        if self.has_image:
            result["image"] = self.image_decoder(latent)
        return result

    def forward(self, vector, image, action):
        """Predict the next observation history from the current history."""
        return self.decode(self.predict(self.encode(vector, image), action))

    def loss(self, batch, vector_weight=1.0, image_weight=1.0):
        """Sum reconstruction and dynamics MSE, averaging each modality separately.

        Args:
            batch: Histories, actions, and the next single frame for each modality.
            vector_weight: Weight for vector MSE in each loss.
            image_weight: Weight for image MSE in each loss.

        Returns:
            Total loss and separate reconstruction, dynamics, and modality losses.
        """
        latent = self.encode(batch.get("vector"), batch.get("image"))
        outputs = {
            "reconstruction": self.decode(latent),
            "dynamics": self.decode(self.predict(latent, batch["action"])),
        }
        metrics = {}
        for loss_kind, predictions in outputs.items():
            errors = []
            for out_mode, prediction in predictions.items():
                target = batch[out_mode]

                if loss_kind == "dynamics":
                    target = next_history(batch, out_mode)

                if out_mode == "vector":
                    weight = vector_weight
                else:
                    target = target.float() / 255
                    weight = image_weight

                # MSE for all modalities
                # average over each loss kind and output modality
                error = (prediction - target).square().mean()
                metrics[f"{out_mode}_{loss_kind}_loss"] = error
                errors.append(weight * error)

            metrics[f"{loss_kind}_loss"] = sum(errors)

        return metrics["reconstruction_loss"] + metrics["dynamics_loss"], metrics
