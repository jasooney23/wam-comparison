"""Action-conditioned joint-embedding prediction with SIGReg."""

import torch
from torch import nn
from torch.nn import functional as F

from .common.basic import MLP
from .world_model import LATENT_SIZE, ActionConditionedWorldModel, next_history

DEFAULT_SIGREG_WEIGHT = 0.09


class SIGReg(nn.Module):
    """Encourage isotropic Gaussian embeddings using random unit projections."""

    def __init__(self):
        super().__init__()
        frequencies = torch.linspace(0, 3, 17)
        gaussian = torch.exp(-frequencies.square() / 2)
        weights = torch.full_like(frequencies, 2 * 3 / 16)
        weights[[0, -1]] *= 0.5
        self.register_buffer("frequencies", frequencies)
        self.register_buffer("gaussian", gaussian)
        self.register_buffer("weights", weights * gaussian)

    def forward(self, embeddings):
        """Score each time step's embedding distribution across the batch."""
        # Compare projected characteristic functions to a standard Gaussian.
        embeddings = embeddings.to(self.frequencies)
        directions = embeddings.new_empty(embeddings.shape[-1], 1024).normal_()
        projections = embeddings @ F.normalize(directions, dim=0)
        phase = projections.unsqueeze(-1) * self.frequencies
        real_error = (phase.cos().mean(dim=1) - self.gaussian).square()
        imaginary_error = phase.sin().mean(dim=1).square()
        return (
            (real_error + imaginary_error) @ self.weights
        ).mean() * embeddings.shape[1]


class JEPA(ActionConditionedWorldModel):
    """Predict the next observation embedding from a history and an action.

    Args:
        modality: Vector, image, or combined.
        settings: Optional CartPole observation settings.
        hidden_width: Hidden width of the action-conditioned predictor.
        image_channels: First image encoder layer's channel count.
        vector_width: Hidden width of the vector encoder.
        image_width: Hidden width of the image encoder's output head.
        sigreg_weight: Weight of the embedding regularizer.
    """

    def __init__(
        self,
        modality,
        settings=None,
        *,
        hidden_width=32,
        image_channels=16,
        vector_width=32,
        image_width=32,
        sigreg_weight=DEFAULT_SIGREG_WEIGHT,
    ):
        super().__init__(modality, settings)
        features = LATENT_SIZE // 2 if modality == "combined" else LATENT_SIZE
        if self.has_vector:
            self.vector_encoder = MLP(
                self.frames * len(self.state_names), features, [vector_width]
            )
        if self.has_image:
            self.image_encoder = self.make_image_encoder(
                image_channels, features, image_width
            )
        self.dynamics = self.make_predictor(hidden_width)
        self.sigreg = SIGReg()
        self.sigreg_weight = sigreg_weight

    def encode_next(self, batch):
        """Encode the successor histories in a batch of transitions."""
        return self.encode(
            vector=next_history(batch, "vector") if self.has_vector else None,
            image=next_history(batch, "image") if self.has_image else None,
        )

    def forward(self, vector, image, action):
        """Predict the successor embedding."""
        return self.predict(self.encode(vector, image), action)

    def loss(self, batch):
        """Return the regularized prediction loss and its two components."""
        current = self.encode(batch.get("vector"), batch.get("image"))
        target = self.encode_next(batch)
        dynamics = F.mse_loss(self.predict(current, batch["action"]), target)
        sigreg = self.sigreg(torch.stack((current, target)))
        return dynamics + self.sigreg_weight * sigreg, {
            "dynamics_loss": dynamics,
            "sigreg_loss": sigreg,
        }
