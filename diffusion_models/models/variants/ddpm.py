"""DDPM (Denoising Diffusion Probabilistic Models) implementation."""
import torch
import torch.nn as nn
from models.base import DiffusionModel
from models.unet import UNet


class DDPM(DiffusionModel):
    """
    DDPM implementation.

    Reference: Ho et al. "Denoising Diffusion Probabilistic Models" (NeurIPS 2020)
    """

    def __init__(self, config):
        super().__init__(config)

        # TODO: Initialize UNet backbone
        # Steps:
        # 1. Create UNet with dimensions from config
        # 2. Store scheduler from config
        # 3. Store timestep information

        # Model should predict noise (epsilon)
        self.objective = 'noise_prediction'

    def forward(self, x, t, context=None):
        """
        Predict noise given noisy data and timestep.

        Args:
            x: Noisy data (batch_size, channels, height, width)
            t: Timesteps (batch_size,)
            context: Optional conditioning (not used in basic DDPM)

        Returns:
            Predicted noise (batch_size, channels, height, width)
        """
        # TODO: Implement forward pass
        # Pass x and t through UNet to predict noise
        pass

    def sample(self, batch_size, steps=None):
        """
        Generate samples using reverse diffusion.

        Args:
            batch_size: Number of samples
            steps: Number of diffusion steps (defaults to num_timesteps)

        Returns:
            Generated samples (batch_size, channels, height, width)
        """
        # TODO: Implement reverse diffusion sampling
        # Steps:
        # 1. Start with noise (x_T ~ N(0, I))
        # 2. Iterate from T to 1:
        #    a. Predict noise with model
        #    b. Compute mean
        #    c. Add noise (except at last step)
        # 3. Return final samples
        pass

    @torch.no_grad()
    def sample_step(self, x_t, t):
        """
        Single sampling step.

        Args:
            x_t: Current noisy sample
            t: Current timestep

        Returns:
            x_{t-1}
        """
        # TODO: Implement single reverse diffusion step
        # Formula:
        # x_{t-1} = 1/sqrt(alpha_t) * (x_t - (1-alpha_t)/sqrt(1-alpha_cumprod_t) * predicted_noise)
        #           + sqrt(beta_t) * z  (if t > 1)
        pass
