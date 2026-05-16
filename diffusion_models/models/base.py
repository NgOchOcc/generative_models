"""Base model class for diffusion models."""
import torch
import torch.nn as nn
from abc import ABC, abstractmethod


class DiffusionModel(nn.Module, ABC):
    """Abstract base class for diffusion models."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')

    @abstractmethod
    def forward(self, x, t, context=None):
        """
        Forward pass for the model.

        Args:
            x: Input tensor
            t: Time step tensor
            context: Optional conditioning information

        Returns:
            Model output (predicted noise, mean, or logvar)
        """
        pass

    @abstractmethod
    def sample(self, batch_size, steps=None):
        """
        Generate samples from the model.

        Args:
            batch_size: Number of samples to generate
            steps: Optional number of sampling steps

        Returns:
            Generated samples
        """
        pass

    def to_device(self):
        """Move model to specified device."""
        return self.to(self.device)
