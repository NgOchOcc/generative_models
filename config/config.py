"""
Configuration for diffusion model training.
Keep this simple and easy to modify.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    """Training configuration"""

    # Dataset
    dataset_name: str = "huggan/smithsonian_butterflies_subset"
    split: str = "train"
    image_size: int = 64

    # Model
    model_name: str = "google/ddpm-cifar10-32"

    # Training
    batch_size: int = 16
    num_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 0.0

    # Hardware
    device: str = "cuda"
    num_workers: int = 4
    mixed_precision: str = "no"  # Options: "no", "fp16", "bf16"

    # Checkpointing
    save_every_n_steps: int = 500
    checkpoint_dir: str = "./checkpoints"

    # Logging
    log_dir: str = "./logs"
    log_every_n_steps: int = 100

    # Reproducibility
    seed: int = 42

    def __post_init__(self):
        """Validate configuration"""
        assert self.image_size > 0, "image_size must be positive"
        assert self.batch_size > 0, "batch_size must be positive"
        assert self.learning_rate > 0, "learning_rate must be positive"


def get_config() -> Config:
    """Get configuration instance"""
    return Config()
