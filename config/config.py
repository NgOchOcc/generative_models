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
    test_split: str = "validation"  # Split for evaluation
    image_size: int = 64
    test_size: float = 0.1  # Fraction of data to use for testing (if no split available)

    # Model
    model_name: str = "google/ddpm-cifar10-32"
    scheduler_type: str = "ddpm"  # Options: "ddpm", "ddim", etc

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

    # Evaluation
    eval_every_n_steps: int = 1000  # Run evaluation every N steps
    num_eval_samples: int = 100  # Number of samples to generate for evaluation
    eval_dir: str = "./evaluations"

    # Reproducibility
    seed: int = 42

    def __post_init__(self):
        """Validate configuration"""
        assert self.image_size > 0, "image_size must be positive"
        assert self.batch_size > 0, "batch_size must be positive"
        assert self.learning_rate > 0, "learning_rate must be positive"
        assert 0 < self.test_size < 1, "test_size must be between 0 and 1"


def get_config() -> Config:
    """Get configuration instance"""
    return Config()
