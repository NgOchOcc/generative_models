"""Loss functions for diffusion models."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionLoss(nn.Module):
    """Base class for diffusion model losses."""

    def __init__(self, loss_type='mse'):
        """
        Args:
            loss_type: Type of loss ('mse', 'l1', 'huber')
        """
        super().__init__()
        self.loss_type = loss_type
        self.mse = nn.MSELoss(reduction='none')
        self.l1 = nn.L1Loss(reduction='none')

    def forward(self, prediction, target):
        """
        Compute loss.

        Args:
            prediction: Model prediction (same shape as target)
            target: Target (typically noise or mean)

        Returns:
            Loss scalar (averaged over batch and features)
        """
        if self.loss_type == 'mse':
            loss = self.mse(prediction, target)
        elif self.loss_type == 'l1':
            loss = self.l1(prediction, target)
        elif self.loss_type == 'huber':
            loss = F.smooth_l1_loss(prediction, target, reduction='none')
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        # Reduce to scalar
        return loss.mean()


class NoisePredictionLoss(DiffusionLoss):
    """
    Loss for noise prediction objective (MSE between predicted and true noise).

    This is the primary loss used in DDPM training. The model learns to predict
    the Gaussian noise that was added to the data.
    """

    def forward(self, predicted_noise, target_noise):
        """
        Compute noise prediction loss.

        Args:
            predicted_noise: Predicted noise from model (batch_size, channels, height, width)
            target_noise: Target noise (batch_size, channels, height, width)

        Returns:
            Loss scalar
        """
        # Simple MSE loss between predicted and target noise
        # Both tensors should have the same shape
        if self.loss_type == 'mse':
            loss = F.mse_loss(predicted_noise, target_noise, reduction='mean')
        elif self.loss_type == 'l1':
            loss = F.l1_loss(predicted_noise, target_noise, reduction='mean')
        elif self.loss_type == 'huber':
            loss = F.smooth_l1_loss(predicted_noise, target_noise, reduction='mean')
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        return loss


class VarianceWeightedLoss(DiffusionLoss):
    """
    Variance-weighted loss (weighted by 1 - alpha_cumprod).

    This loss weights the MSE loss at each timestep by the noise level.
    Early timesteps (high signal) are weighted less, while late timesteps
    (high noise) are weighted more. This helps the model focus on harder predictions.
    """

    def __init__(self, scheduler, loss_type='mse'):
        """
        Args:
            scheduler: Noise scheduler instance (contains alpha_cumprod)
            loss_type: Type of base loss ('mse', 'l1', 'huber')
        """
        super().__init__(loss_type)
        self.scheduler = scheduler

    def forward(self, predicted_noise, target_noise, t):
        """
        Compute variance-weighted loss.

        Args:
            predicted_noise: Predicted noise from model (batch_size, channels, height, width)
            target_noise: Target noise (batch_size, channels, height, width)
            t: Timesteps (batch_size,) - indices into scheduler

        Returns:
            Variance-weighted loss scalar
        """
        # Compute base loss (element-wise, not reduced)
        if self.loss_type == 'mse':
            loss = F.mse_loss(predicted_noise, target_noise, reduction='none')
        elif self.loss_type == 'l1':
            loss = F.l1_loss(predicted_noise, target_noise, reduction='none')
        elif self.loss_type == 'huber':
            loss = F.smooth_l1_loss(predicted_noise, target_noise, reduction='none')
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        # Get variance weights: 1 - ᾱ_t
        # This weights higher noise levels more heavily
        t_np = t.cpu().numpy() if isinstance(t, torch.Tensor) else t
        weights = 1.0 - self.scheduler.alpha_cumprod_t[t_np]
        weights = torch.from_numpy(weights).float().to(loss.device)

        # Reshape weights for broadcasting
        # Loss shape: (batch, channels, height, width)
        # Weights shape: (batch,) -> needs to become (batch, 1, 1, 1)
        while len(weights.shape) < len(loss.shape):
            weights = weights.unsqueeze(-1)

        # Apply variance weighting
        weighted_loss = loss * weights

        # Return mean
        return weighted_loss.mean()


class VLBLoss(DiffusionLoss):
    """
    Variational Lower Bound (VLB) loss - more principled but more complex.

    The VLB loss accounts for the KL divergence between the model's predicted
    posterior and the true posterior, plus the reconstruction error.

    This is a more theoretically grounded loss but harder to implement correctly.
    For now, we keep it as a TODO since the NoisePredictionLoss works very well in practice.
    """

    def __init__(self, scheduler, loss_type='mse'):
        super().__init__(loss_type)
        self.scheduler = scheduler

    def forward(self, model_output, x0, x_t, t):
        """
        Compute VLB loss.

        Args:
            model_output: Model prediction (noise or mean)
            x0: Clean data
            x_t: Noisy data
            t: Timesteps

        Returns:
            VLB loss scalar
        """
        # TODO: Implement full VLB loss
        # This requires:
        # 1. Computing posterior mean and variance
        # 2. Computing KL divergence between model posterior and true posterior
        # 3. Adding reconstruction loss for t=1
        #
        # For now, return MSE loss as a placeholder
        # In practice, the NoisePredictionLoss is sufficient
        return F.mse_loss(model_output, x0)
