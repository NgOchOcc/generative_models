"""
Generic training loop for diffusion models.
Supports any diffusion model type with evaluation.
"""
import os
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.model import DiffusionModel


class Trainer:
    """
    Generic trainer for diffusion models.
    Supports multiple model types, checkpointing, and evaluation.
    """

    def __init__(
        self,
        model: DiffusionModel,
        train_dataloader: DataLoader,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.0,
        checkpoint_dir: str = "./checkpoints",
        eval_callback: Optional[Callable] = None,
    ):
        """
        Initialize trainer.

        Args:
            model: DiffusionModel instance
            train_dataloader: Training dataloader
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for regularization
            checkpoint_dir: Directory to save checkpoints
            eval_callback: Optional callback for evaluation
        """
        self.model = model
        self.train_dataloader = train_dataloader
        self.device = model.get_device()
        self.unet = model.get_unet()
        self.noise_scheduler = model.get_scheduler()
        self.eval_callback = eval_callback

        # Optimizer
        self.optimizer = AdamW(
            self.unet.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        # Directories
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # State
        self.global_step = 0
        self.epoch = 0

        print(f"Trainer initialized for {model.scheduler_type.upper()}")
        print(f"Checkpoint dir: {self.checkpoint_dir}")

    def train_step(self, batch: dict) -> float:
        """
        Single training step.

        Args:
            batch: Batch of images

        Returns:
            Loss value
        """
        images = batch["images"].to(self.device)

        # Sample random timesteps
        batch_size = images.shape[0]
        timesteps = torch.randint(
            0,
            len(self.noise_scheduler),
            (batch_size,),
            device=self.device,
        )

        # Add noise to images
        noisy_images, noise = self.model.add_noise(images, timesteps)

        # Forward pass
        model_output = self.unet(noisy_images, timesteps).sample

        # Calculate loss (predict noise)
        loss = F.mse_loss(model_output, noise)

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.unet.parameters(), 1.0)
        self.optimizer.step()

        return loss.item()

    def train(
        self,
        num_epochs: int,
        save_every_n_steps: int = 500,
        log_every_n_steps: int = 100,
        eval_every_n_steps: int = 1000,
    ):
        """
        Full training loop with optional evaluation.

        Args:
            num_epochs: Number of training epochs
            save_every_n_steps: Save checkpoint every N steps
            log_every_n_steps: Log metrics every N steps
            eval_every_n_steps: Run evaluation every N steps
        """
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Model: {self.model.scheduler_type.upper()}")

        self.unet.train()

        for epoch in range(num_epochs):
            self.epoch = epoch
            epoch_loss = 0.0
            num_batches = 0

            progress_bar = tqdm(
                self.train_dataloader,
                desc=f"Epoch {epoch + 1}/{num_epochs}",
            )

            for batch in progress_bar:
                loss = self.train_step(batch)
                epoch_loss += loss
                num_batches += 1
                self.global_step += 1

                # Logging
                if self.global_step % log_every_n_steps == 0:
                    avg_loss = epoch_loss / num_batches
                    progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"})

                # Evaluation callback
                if self.eval_callback and self.global_step % eval_every_n_steps == 0:
                    print(f"\nRunning evaluation at step {self.global_step}...")
                    self.eval_callback(self.global_step)

                # Save checkpoint
                if self.global_step % save_every_n_steps == 0:
                    self.save_checkpoint()

            # Epoch summary
            avg_epoch_loss = epoch_loss / num_batches
            print(f"Epoch {epoch + 1} - Loss: {avg_epoch_loss:.4f}")

        print("Training completed!")

    def save_checkpoint(self, filename: Optional[str] = None):
        """
        Save model checkpoint.

        Args:
            filename: Custom filename (optional)
        """
        if filename is None:
            filename = f"checkpoint_step_{self.global_step}.pt"

        filepath = self.checkpoint_dir / filename

        checkpoint = {
            "global_step": self.global_step,
            "epoch": self.epoch,
            "model_state_dict": self.unet.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }

        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved: {filepath}")

    def load_checkpoint(self, filepath: str):
        """
        Load checkpoint and resume training.

        Args:
            filepath: Path to checkpoint file
        """
        checkpoint = torch.load(filepath, map_location=self.device)

        self.unet.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.epoch = checkpoint["epoch"]

        print(f"Checkpoint loaded from {filepath}")
        print(f"Resuming from step {self.global_step}, epoch {self.epoch}")
