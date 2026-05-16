"""DDPM (Denoising Diffusion Probabilistic Models) implementation."""
import torch
import torch.nn as nn
import numpy as np
from models.base import DiffusionModel
from models.unet import UNet


class DDPM(DiffusionModel):
    """
    DDPM (Denoising Diffusion Probabilistic Models) implementation.

    The model learns to reverse the diffusion process by predicting the noise
    added at each timestep.

    Reference: Ho et al. "Denoising Diffusion Probabilistic Models" (NeurIPS 2020)
    https://arxiv.org/abs/2006.11239
    """

    def __init__(self, config):
        """
        Initialize DDPM model.

        Args:
            config: Configuration dictionary with keys:
                - 'device': 'cuda' or 'cpu'
                - 'scheduler': Noise scheduler instance
                - 'model': Model configuration dict with:
                  - 'input_channels': Number of input channels
                  - 'output_channels': Number of output channels
                  - 'hidden_dims': List of hidden dimensions
                  - 'time_emb_dim': Time embedding dimension
                  - 'num_heads': Number of attention heads
                  - 'num_residual_blocks': Number of residual blocks per level
        """
        super().__init__(config)

        # Store scheduler (contains noise schedules)
        self.scheduler = config.get('scheduler')

        # Store number of timesteps
        self.num_timesteps = self.scheduler.num_timesteps if self.scheduler else config.get('num_timesteps', 1000)

        # Create UNet backbone
        model_config = config.get('model', {})
        self.unet = UNet(
            in_channels=model_config.get('input_channels', 3),
            out_channels=model_config.get('output_channels', 3),
            hidden_dims=model_config.get('hidden_dims', [64, 128, 256, 512]),
            time_emb_dim=model_config.get('time_emb_dim', 128),
            num_heads=model_config.get('num_heads', 8),
            num_residual_blocks=model_config.get('num_residual_blocks', 2),
        )

        # Move model to device
        self.unet = self.unet.to(self.device)

        # Model should predict noise (epsilon)
        self.objective = 'noise_prediction'

    def forward(self, x, t, context=None):
        """
        Predict noise given noisy data and timestep.

        This is the main forward pass used during training to predict the noise
        that was added at timestep t.

        Args:
            x: Noisy data (batch_size, channels, height, width)
            t: Timesteps (batch_size,) - integer tensor from 0 to num_timesteps-1
            context: Optional conditioning (not used in basic DDPM)

        Returns:
            Predicted noise (batch_size, channels, height, width)
        """
        # Ensure t is on the correct device
        if not isinstance(t, torch.Tensor):
            t = torch.tensor(t, dtype=torch.long, device=self.device)
        else:
            t = t.to(self.device)

        # Pass through UNet to predict noise
        noise_pred = self.unet(x, t)

        return noise_pred

    @torch.no_grad()
    def sample(self, batch_size, steps=None, image_shape=None):
        """
        Generate samples using reverse diffusion (denoising).

        This is the generation/sampling process - we start from pure noise
        and progressively denoise it using the trained model.

        Args:
            batch_size: Number of samples to generate
            steps: Number of diffusion steps (defaults to num_timesteps)
            image_shape: Shape of images to generate (e.g., (3, 32, 32))
                        if None, uses first layer of UNet

        Returns:
            Generated samples (batch_size, channels, height, width)
        """
        if steps is None:
            steps = self.num_timesteps

        if image_shape is None:
            # Assume 3-channel images at 32x32 by default
            image_shape = (3, 32, 32)

        # Start with pure noise: x_T ~ N(0, I)
        x_t = torch.randn(batch_size, *image_shape, device=self.device)

        # Reverse diffusion: iterate from T to 1
        # We go through timesteps in reverse: [T-1, T-2, ..., 1, 0]
        timesteps = np.linspace(self.num_timesteps - 1, 0, steps, dtype=int)

        for t_idx in timesteps:
            t = torch.tensor([t_idx] * batch_size, dtype=torch.long, device=self.device)

            # Single denoising step
            x_t = self.sample_step(x_t, t)

        return x_t

    @torch.no_grad()
    def sample_step(self, x_t, t):
        """
        Single reverse diffusion step: x_t -> x_{t-1}

        Uses the DDPM formula:
        x_{t-1} = 1/√(α_t) * (x_t - β_t/√(1-ᾱ_t) * ε_θ(x_t, t)) + √(β_t) * z

        Where:
        - α_t = 1 - β_t
        - β_t is the noise variance at step t
        - ᾱ_t is the cumulative product of alphas
        - ε_θ is the model's noise prediction
        - z is random Gaussian noise (only if t > 0)

        Args:
            x_t: Current noisy sample (batch_size, channels, height, width)
            t: Current timestep (batch_size,) - integer tensor

        Returns:
            x_{t-1}: Denoised sample
        """
        # Predict noise at this timestep
        noise_pred = self.unet(x_t, t)

        # Get scheduler values for this timestep
        # Convert t to numpy for indexing
        t_np = t.cpu().numpy()

        # Get alpha values from scheduler
        alpha_cumprod_t = torch.from_numpy(
            self.scheduler.alpha_cumprod_t[t_np]
        ).float().to(x_t.device)

        # Get alpha from previous step (t-1)
        t_prev_np = np.maximum(t_np - 1, 0)
        alpha_cumprod_t_prev = torch.from_numpy(
            self.scheduler.alpha_cumprod_t[t_prev_np]
        ).float().to(x_t.device)

        # Get beta values
        beta_t = torch.from_numpy(
            self.scheduler.beta_t[t_np]
        ).float().to(x_t.device)

        sqrt_one_minus_alpha_cumprod_t = torch.from_numpy(
            self.scheduler.sqrt_one_minus_alpha_cumprod_t[t_np]
        ).float().to(x_t.device)

        sqrt_alpha_cumprod_t = torch.from_numpy(
            self.scheduler.sqrt_alpha_cumprod_t[t_np]
        ).float().to(x_t.device)

        # Reshape for broadcasting with (batch, channels, height, width)
        for _ in range(len(x_t.shape) - 1):
            alpha_cumprod_t = alpha_cumprod_t.unsqueeze(-1)
            alpha_cumprod_t_prev = alpha_cumprod_t_prev.unsqueeze(-1)
            beta_t = beta_t.unsqueeze(-1)
            sqrt_one_minus_alpha_cumprod_t = sqrt_one_minus_alpha_cumprod_t.unsqueeze(-1)
            sqrt_alpha_cumprod_t = sqrt_alpha_cumprod_t.unsqueeze(-1)

        # Compute mean of reverse process
        # x_{t-1}_mean = 1/√(α_t) * (x_t - (1-α_t)/√(1-ᾱ_t) * ε_θ)
        x_t_pred = (1 / torch.sqrt(1 - beta_t)) * (
            x_t - (beta_t / sqrt_one_minus_alpha_cumprod_t) * noise_pred
        )

        # Add noise for all steps except the last one
        noise = torch.randn_like(x_t)

        # Mask for which samples are at t > 0
        # If t == 0, don't add noise
        t_cpu = t.cpu()
        nonzero_mask = (t_cpu > 0).float().view(-1, *([1] * (len(x_t.shape) - 1))).to(x_t.device)

        # Add noise: x_{t-1} = mean + √(β_t) * z
        x_t_prev = x_t_pred + nonzero_mask * torch.sqrt(beta_t) * noise

        return x_t_prev
