"""Forward diffusion process."""
import numpy as np

try:
    import torch
except ImportError:
    torch = None


class ForwardDiffusion:
    """Forward diffusion process for diffusion models."""

    def __init__(self, scheduler):
        """
        Args:
            scheduler: Noise scheduler instance (LinearScheduler, CosineScheduler, etc.)
        """
        self.scheduler = scheduler
        self.device = 'cuda' if torch and torch.cuda.is_available() else 'cpu'

    def add_noise(self, x0, t, noise=None):
        """
        Add noise to data at timestep t using the formula:
        x_t = sqrt(ᾱ_t) * x0 + sqrt(1 - ᾱ_t) * ε

        Args:
            x0: Clean data (torch.Tensor or np.ndarray of shape (batch_size, ...))
            t: Timesteps (torch.Tensor or np.ndarray of shape (batch_size,))
            noise: Optional pre-generated noise (same shape as x0)

        Returns:
            x_t: Noisy data at timestep t
            noise: The noise used
        """
        # Check if using torch or numpy
        is_torch = torch and isinstance(x0, torch.Tensor)

        # Generate noise if not provided
        if noise is None:
            if is_torch:
                noise = torch.randn_like(x0)
            else:
                noise = np.random.randn(*x0.shape).astype(np.float32)

        # Get sqrt_alpha_cumprod and sqrt_one_minus_alpha_cumprod from scheduler
        if is_torch:
            # Convert numpy arrays to torch tensors
            sqrt_alpha_cumprod_t = torch.from_numpy(
                self.scheduler.sqrt_alpha_cumprod_t[t]
            ).float().to(x0.device)

            sqrt_one_minus_alpha_cumprod_t = torch.from_numpy(
                self.scheduler.sqrt_one_minus_alpha_cumprod_t[t]
            ).float().to(x0.device)

            # Reshape to broadcast correctly with x0
            # If x0 is (B, C, H, W), we need (B, 1, 1, 1)
            while len(sqrt_alpha_cumprod_t.shape) < len(x0.shape):
                sqrt_alpha_cumprod_t = sqrt_alpha_cumprod_t.unsqueeze(-1)
            while len(sqrt_one_minus_alpha_cumprod_t.shape) < len(x0.shape):
                sqrt_one_minus_alpha_cumprod_t = sqrt_one_minus_alpha_cumprod_t.unsqueeze(-1)

        else:
            # Numpy version
            sqrt_alpha_cumprod_t = self.scheduler.sqrt_alpha_cumprod_t[t]
            sqrt_one_minus_alpha_cumprod_t = self.scheduler.sqrt_one_minus_alpha_cumprod_t[t]

            # Reshape to broadcast
            while len(sqrt_alpha_cumprod_t.shape) < len(x0.shape):
                sqrt_alpha_cumprod_t = sqrt_alpha_cumprod_t[:, np.newaxis]
            while len(sqrt_one_minus_alpha_cumprod_t.shape) < len(x0.shape):
                sqrt_one_minus_alpha_cumprod_t = sqrt_one_minus_alpha_cumprod_t[:, np.newaxis]

        # Apply formula: x_t = √(ᾱ_t) * x0 + √(1 - ᾱ_t) * ε
        x_t = sqrt_alpha_cumprod_t * x0 + sqrt_one_minus_alpha_cumprod_t * noise

        return x_t, noise

    def get_noise_level(self, t):
        """
        Get the noise level at timestep t.

        Returns:
            √(1 - ᾱ_t): Noise contribution level
        """
        if isinstance(t, (list, tuple)):
            return self.scheduler.sqrt_one_minus_alpha_cumprod_t[t]
        else:
            return self.scheduler.sqrt_one_minus_alpha_cumprod_t[t]

    def get_signal_level(self, t):
        """
        Get the signal retention level at timestep t.

        Returns:
            √(ᾱ_t): Signal contribution level
        """
        if isinstance(t, (list, tuple)):
            return self.scheduler.sqrt_alpha_cumprod_t[t]
        else:
            return self.scheduler.sqrt_alpha_cumprod_t[t]
