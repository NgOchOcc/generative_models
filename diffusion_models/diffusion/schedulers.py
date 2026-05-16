import numpy as np
from typing import Dict, Any, Optional, Union

# torch import optional for now (will be needed later)
try:
    import torch
except ImportError:
    torch = None

class NoiseScheduler:
    """Base class for noise scheduling."""

    def __init__(
        self,
        num_timesteps: Optional[int] = 1000,
        schedule_type: str = 'linear'
    ):
        self.num_timesteps = num_timesteps
        self.schedule_type = schedule_type

        # Get betas from schedule
        self.beta_t = self.get_betas()

        # Compute alphas: α_t = 1 - β_t
        self.alpha_t = self.get_alphas()

        # Compute cumulative products: ᾱ_t = ∏ α_i
        self.alpha_cumprod_t = self.get_alpha_cumprods()

        # Precompute square roots for efficiency
        self.sqrt_alpha_cumprod_t = np.sqrt(self.alpha_cumprod_t)
        self.sqrt_one_minus_alpha_cumprod_t = np.sqrt(1.0 - self.alpha_cumprod_t)
        self.sqrt_beta_t = np.sqrt(self.beta_t)


    def get_betas(self):
        """Compute betas for the given schedule."""
        # To be implemented by subclasses
        raise NotImplementedError("Subclasses must implement get_betas()")

    def get_alphas(self):
        """Compute alphas from betas."""
        # α_t = 1 - β_t
        return 1.0 - self.beta_t

    def get_alpha_cumprods(self):
        """Compute cumulative products of alphas."""
        # ᾱ_t = ∏(i=0 to t) α_i
        return np.cumprod(self.alpha_t)


class LinearScheduler(NoiseScheduler):
    """Linear noise schedule."""

    def __init__(self, num_timesteps, beta_min=1e-4, beta_max=2e-2):
        self.beta_min = beta_min
        self.beta_max = beta_max
        super().__init__(num_timesteps, 'linear')

    def get_betas(self):
        """
        Compute linear schedule: β_t = β_min + (t/T) * (β_max - β_min)

        Returns:
            beta_t: numpy array of shape (num_timesteps,)
        """
        # Linear interpolation from beta_min to beta_max
        t = np.arange(self.num_timesteps)
        betas = self.beta_min + (t / self.num_timesteps) * (self.beta_max - self.beta_min)
        return betas


class CosineScheduler(NoiseScheduler):
    """Cosine-based noise schedule (empirically better than linear)."""

    def __init__(self, num_timesteps, s=0.008):
        """
        Initialize cosine schedule.

        Args:
            num_timesteps: Number of diffusion steps
            s: Small offset to prevent variance collapse (default 0.008)
        """
        self.s = s
        super().__init__(num_timesteps, 'cosine')

    def get_betas(self):
        """
        Compute cosine schedule.

        Formula: α_cumprod_t = cos^2((t + s) / (1 + s) * π/2)
                 β_t = 1 - α_t = 1 - α_cumprod_t / α_cumprod_{t-1}

        Returns:
            beta_t: numpy array of shape (num_timesteps,)
        """
        steps = np.arange(self.num_timesteps)

        # Compute cumulative alpha using cosine schedule
        alpha_cumprod = np.cos(((steps + self.s) / (1 + self.s)) * np.pi / 2) ** 2

        # Normalize so that alpha_cumprod starts at 1
        alpha_cumprod = alpha_cumprod / alpha_cumprod[0]

        # Clip to prevent numerical issues
        alpha_cumprod = np.clip(alpha_cumprod, 0, 1)

        # Compute alphas from cumulative products
        # α_t = α_cumprod_t / α_cumprod_{t-1}
        alphas = np.ones(self.num_timesteps)
        alphas[1:] = alpha_cumprod[1:] / alpha_cumprod[:-1]

        # Compute betas: β_t = 1 - α_t
        betas = 1.0 - alphas

        # Clip to reasonable range
        return np.clip(betas, 0.0001, 0.9999)


class SqrtScheduler(NoiseScheduler):
    """Square root based noise schedule."""

    def __init__(self, num_timesteps):
        super().__init__(num_timesteps, 'sqrt')
        # TODO: Implement sqrt schedule initialization

    # TODO: Implement schedule methods
