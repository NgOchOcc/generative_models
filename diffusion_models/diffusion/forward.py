"""Forward diffusion process."""
import torch


class ForwardDiffusion:
    """Forward diffusion process for diffusion models."""

    def __init__(self, scheduler):
        """
        Args:
            scheduler: Noise scheduler instance
        """
        self.scheduler = scheduler

    def add_noise(self, x0, t, noise=None):
        """
        Add noise to data at timestep t using the formula:
        x_t = sqrt(alpha_cumprod_t) * x0 + sqrt(1 - alpha_cumprod_t) * epsilon

        Args:
            x0: Clean data (batch_size, channels, height, width)
            t: Timesteps (batch_size,)
            noise: Optional pre-generated noise

        Returns:
            x_t: Noisy data at timestep t
            noise: The noise used
        """
        # TODO: Implement forward diffusion
        # Steps:
        # 1. Generate noise if not provided
        # 2. Get sqrt_alpha_cumprod_t and sqrt_one_minus_alpha_cumprod_t from scheduler
        # 3. Apply formula to add noise
        # 4. Return noisy data and noise
        pass

    def get_noise_level(self, t):
        """Get the noise level at timestep t."""
        # TODO: Return sqrt(1 - alpha_cumprod_t) at timestep t
        pass

    def get_signal_level(self, t):
        """Get the signal retention level at timestep t."""
        # TODO: Return sqrt(alpha_cumprod_t) at timestep t
        pass
