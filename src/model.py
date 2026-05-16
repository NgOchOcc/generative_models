"""
Model initialization and setup for diffusion training.
Uses pretrained UNet from diffusers library.
"""
from typing import Tuple

import torch
from diffusers import DDPMScheduler, UNet2DModel, DiffusionPipeline
from torch import nn


class DiffusionModel:
    """
    Wrapper for diffusion model components.
    Manages UNet, noise scheduler, and related operations.
    """

    def __init__(self, model_name: str = "google/ddpm-cifar10-32"):
        """
        Initialize diffusion model components.

        Args:
            model_name: Pretrained model identifier from diffusers
        """
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load pretrained model
        self.unet = UNet2DModel.from_pretrained(model_name).to(self.device)
        self.noise_scheduler = DDPMScheduler.from_pretrained(model_name)

        print(f"Loaded model: {model_name}")
        print(f"Device: {self.device}")
        print(f"UNet parameters: {self._count_parameters():,}")

    def _count_parameters(self) -> int:
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.unet.parameters() if p.requires_grad)

    def get_unet(self) -> nn.Module:
        """Get UNet model for training"""
        return self.unet

    def get_scheduler(self) -> DDPMScheduler:
        """Get noise scheduler"""
        return self.noise_scheduler

    def get_device(self) -> torch.device:
        """Get device for model"""
        return self.device

    def add_noise(
        self,
        images: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Add noise to images according to noise schedule.

        Args:
            images: Batch of images [B, C, H, W]
            timesteps: Timestep indices [B]

        Returns:
            Tuple of (noisy_images, noise)
        """
        noise = torch.randn_like(images)
        noisy_images = self.noise_scheduler.add_noise(images, noise, timesteps)
        return noisy_images, noise


def create_model(model_name: str = "google/ddpm-cifar10-32") -> DiffusionModel:
    """
    Create and initialize diffusion model.

    Args:
        model_name: Pretrained model identifier

    Returns:
        DiffusionModel instance
    """
    return DiffusionModel(model_name)
