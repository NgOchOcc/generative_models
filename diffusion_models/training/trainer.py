"""Training loop for diffusion models."""
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm
import logging
import os
from pathlib import Path
import numpy as np


class Trainer:
    """
    Trainer for diffusion models.

    Orchestrates the training process:
    1. Takes noisy data at random timesteps
    2. Predicts the noise with the model
    3. Computes loss between predicted and true noise
    4. Optimizes the model parameters
    """

    def __init__(
        self,
        model,
        scheduler,
        forward_diffusion,
        loss_fn,
        config,
    ):
        """
        Initialize trainer.

        Args:
            model: Diffusion model to train (DDPM, DDIM, etc.)
            scheduler: Noise scheduler instance
            forward_diffusion: Forward diffusion process instance
            loss_fn: Loss function instance
            config: Training configuration dictionary with keys:
                - 'device': 'cuda' or 'cpu'
                - 'training': dict with 'learning_rate', 'weight_decay', 'num_epochs'
                - 'logging': dict with 'log_dir', 'save_interval'
        """
        self.model = model
        self.scheduler = scheduler
        self.forward_diffusion = forward_diffusion
        self.loss_fn = loss_fn
        self.config = config

        # Device
        self.device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.loss_fn.to(self.device)

        # Training config
        train_config = config.get('training', {})
        learning_rate = train_config.get('learning_rate', 1e-4)
        weight_decay = train_config.get('weight_decay', 0.0)

        # Optimizer
        self.optimizer = Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Logging config
        log_config = config.get('logging', {})
        self.log_dir = Path(log_config.get('log_dir', './logs'))
        self.save_interval = log_config.get('save_interval', 10)
        self.checkpoint_dir = Path(log_config.get('checkpoint_dir', './checkpoints'))

        # Create directories
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Setup logging
        self.logger = self._setup_logger()

        # Metrics tracking
        self.train_losses = []
        self.val_losses = []

        self.logger.info("Trainer initialized successfully")

    def _setup_logger(self):
        """Setup logging."""
        logger = logging.getLogger('DiffusionTrainer')
        logger.setLevel(logging.INFO)

        # File handler
        log_file = self.log_dir / 'training.log'
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.INFO)

        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)

        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)

        # Add handlers
        if not logger.handlers:  # Avoid duplicate handlers
            logger.addHandler(fh)
            logger.addHandler(ch)

        return logger

    def train_epoch(self, dataloader):
        """
        Train for one epoch.

        Training process:
        1. Sample random timesteps t for each sample in batch
        2. Add noise to clean data: x_t = √(ᾱ_t)*x + √(1-ᾱ_t)*ε
        3. Predict noise: ε_pred = model(x_t, t)
        4. Compute loss: L = ||ε - ε_pred||²
        5. Backprop and optimize

        Args:
            dataloader: Data loader yielding batches

        Returns:
            Average loss for epoch
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        # Use tqdm for progress bar
        progress_bar = tqdm(dataloader, desc="Training")

        for batch in progress_bar:
            # Move batch to device
            if isinstance(batch, torch.Tensor):
                x0 = batch.to(self.device)
            else:
                # Handle case where dataloader returns dict or tuple
                if isinstance(batch, dict):
                    x0 = batch['image'].to(self.device)
                else:
                    x0 = batch[0].to(self.device)

            batch_size = x0.shape[0]

            # Sample random timesteps for each sample in batch
            t = torch.randint(
                0, self.scheduler.num_timesteps,
                (batch_size,),
                device=self.device
            )

            # Add noise to data
            x_t, noise = self.forward_diffusion.add_noise(x0, t.cpu().numpy())
            x_t = x_t.to(self.device)
            noise = noise.to(self.device)

            # Forward pass: predict noise
            noise_pred = self.model(x_t, t)

            # Compute loss
            loss = self.loss_fn(noise_pred, noise)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Optional: gradient clipping to prevent exploding gradients
            max_grad_norm = self.config.get('training', {}).get('gradient_clip', 1.0)
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)

            # Optimization step
            self.optimizer.step()

            # Track metrics
            total_loss += loss.item()
            num_batches += 1

            # Update progress bar
            progress_bar.set_postfix({'loss': loss.item()})

        # Return average loss
        avg_loss = total_loss / num_batches
        return avg_loss

    def train(self, train_dataloader, num_epochs, val_dataloader=None):
        """
        Full training loop.

        Args:
            train_dataloader: Training data loader
            num_epochs: Number of epochs to train
            val_dataloader: Optional validation dataloader

        Returns:
            Training history dict with keys 'train_loss' and 'val_loss'
        """
        self.logger.info(f"Starting training for {num_epochs} epochs")
        self.logger.info(f"Device: {self.device}")

        history = {'train_loss': [], 'val_loss': []}

        for epoch in range(num_epochs):
            # Train epoch
            train_loss = self.train_epoch(train_dataloader)
            history['train_loss'].append(train_loss)
            self.train_losses.append(train_loss)

            # Validation
            if val_dataloader is not None:
                val_loss = self.evaluate(val_dataloader)
                history['val_loss'].append(val_loss)
                self.val_losses.append(val_loss)
                self.logger.info(
                    f"Epoch {epoch+1}/{num_epochs} - "
                    f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}"
                )
            else:
                self.logger.info(
                    f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.6f}"
                )

            # Save checkpoint
            if (epoch + 1) % self.save_interval == 0:
                self.save_checkpoint(epoch + 1)
                self.logger.info(f"Checkpoint saved at epoch {epoch + 1}")

        self.logger.info("Training completed")
        return history

    @torch.no_grad()
    def evaluate(self, dataloader):
        """
        Evaluate model on validation set.

        Args:
            dataloader: Validation dataloader

        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(dataloader, desc="Validating")

        for batch in progress_bar:
            # Move batch to device
            if isinstance(batch, torch.Tensor):
                x0 = batch.to(self.device)
            else:
                if isinstance(batch, dict):
                    x0 = batch['image'].to(self.device)
                else:
                    x0 = batch[0].to(self.device)

            batch_size = x0.shape[0]

            # Sample random timesteps
            t = torch.randint(
                0, self.scheduler.num_timesteps,
                (batch_size,),
                device=self.device
            )

            # Add noise
            x_t, noise = self.forward_diffusion.add_noise(x0, t.cpu().numpy())
            x_t = x_t.to(self.device)
            noise = noise.to(self.device)

            # Predict noise
            noise_pred = self.model(x_t, t)

            # Compute loss
            loss = self.loss_fn(noise_pred, noise)

            total_loss += loss.item()
            num_batches += 1

            progress_bar.set_postfix({'val_loss': loss.item()})

        avg_loss = total_loss / num_batches
        return avg_loss

    def save_checkpoint(self, epoch):
        """
        Save model checkpoint.

        Args:
            epoch: Current epoch number
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
        }

        checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch:04d}.pt'
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Checkpoint saved to {checkpoint_path}")

    def load_checkpoint(self, path):
        """
        Load model checkpoint.

        Args:
            path: Path to checkpoint file
        """
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])

        self.logger.info(f"Checkpoint loaded from {path}")
        return checkpoint['epoch']
