"""
Generic diffusion model wrapper supporting multiple scheduler types.
Works with any diffusers scheduler (DDPM, DDIM, PNDM, etc).
"""
from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import torch
from diffusers import (
    DDPMScheduler,
    DDIMScheduler,
    PNDMScheduler,
    UnCLIPImageNormalizer,
    UNet2DModel,
)
from torch import nn


class DiffusionScheduler(ABC):
    """Abstract base class for diffusion schedulers"""

    @abstractmethod
    def add_noise(
        self, original: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        """Add noise to original signal at given timesteps"""
        pass

    @abstractmethod
    def scale_model_input(
        self, sample: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        """Scale model input (identity for most schedulers)"""
        pass

    @abstractmethod
    def get_timesteps(self, device: torch.device) -> torch.Tensor:
        """Get all available timesteps"""
        pass

    @abstractmethod
    def __len__(self) -> int:
        """Number of diffusion steps"""
        pass


class DDPMWrapper(DiffusionScheduler):
    """DDPM (Denoising Diffusion Probabilistic Models) scheduler"""

    def __init__(self):
        self.scheduler = DDPMScheduler()

    def add_noise(
        self, original: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        return self.scheduler.add_noise(original, noise, timesteps)

    def scale_model_input(
        self, sample: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        return sample

    def get_timesteps(self, device: torch.device) -> torch.Tensor:
        return torch.arange(len(self.scheduler), device=device)

    def __len__(self) -> int:
        return self.scheduler.config.num_train_timesteps


class DDIMWrapper(DiffusionScheduler):
    """DDIM (Denoising Diffusion Implicit Models) scheduler"""

    def __init__(self):
        self.scheduler = DDIMScheduler()

    def add_noise(
        self, original: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        return self.scheduler.add_noise(original, noise, timesteps)

    def scale_model_input(
        self, sample: torch.Tensor, timesteps: torch.Tensor
    ) -> torch.Tensor:
        return sample

    def get_timesteps(self, device: torch.device) -> torch.Tensor:
        return torch.arange(len(self.scheduler), device=device)

    def __len__(self) -> int:
        return self.scheduler.config.num_train_timesteps


class DiffusionModel:
    """
    Generic diffusion model wrapper.
    Supports multiple scheduler types and configurations.
    """

    # Supported schedulers
    SCHEDULERS = {
        "ddpm": DDPMWrapper,
        "ddim": DDIMWrapper,
    }

    def __init__(
        self,
        model_name: str = "google/ddpm-cifar10-32",
        scheduler_type: str = "ddpm",
    ):
        """
        Initialize diffusion model.

        Args:
            model_name: Pretrained UNet model identifier from diffusers
            scheduler_type: Type of scheduler ("ddpm", "ddim", etc)
        """
        self.model_name = model_name
        self.scheduler_type = scheduler_type.lower()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Validate scheduler type
        if self.scheduler_type not in self.SCHEDULERS:
            raise ValueError(
                f"Unknown scheduler: {scheduler_type}. "
                f"Supported: {list(self.SCHEDULERS.keys())}"
            )

        # Load UNet
        self.unet = UNet2DModel.from_pretrained(model_name).to(self.device)

        # Load scheduler
        scheduler_class = self.SCHEDULERS[self.scheduler_type]
        self.scheduler = scheduler_class()

        print(f"Loaded model: {model_name}")
        print(f"Scheduler: {self.scheduler_type.upper()}")
        print(f"Device: {self.device}")
        print(f"UNet parameters: {self._count_parameters():,}")

    def _count_parameters(self) -> int:
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.unet.parameters() if p.requires_grad)

    def get_unet(self) -> nn.Module:
        """Get UNet model for training"""
        return self.unet

    def get_scheduler(self) -> DiffusionScheduler:
        """Get scheduler"""
        return self.scheduler

    def get_device(self) -> torch.device:
        """Get device"""
        return self.device

    def add_noise(
        self,
        images: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Add noise to images.

        Args:
            images: Batch of images [B, C, H, W]
            timesteps: Timestep indices [B]

        Returns:
            Tuple of (noisy_images, noise)
        """
        noise = torch.randn_like(images)
        noisy_images = self.scheduler.add_noise(images, noise, timesteps)
        return noisy_images, noise


def create_model(
    model_name: str = "google/ddpm-cifar10-32",
    scheduler_type: str = "ddpm",
) -> DiffusionModel:
    """
    Create diffusion model.

    Args:
        model_name: Pretrained model identifier
        scheduler_type: Scheduler type ("ddpm", "ddim")

    Returns:
        DiffusionModel instance
    """
    return DiffusionModel(model_name, scheduler_type)
