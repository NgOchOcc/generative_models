"""
Evaluation metrics and utilities for diffusion models.
Includes: image quality assessment, generation metrics, etc.
"""
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


class DiffusionEvaluator:
    """
    Evaluates diffusion model quality using various metrics.
    """

    def __init__(
        self,
        device: torch.device,
        eval_dir: str = "./evaluations",
    ):
        """
        Initialize evaluator.

        Args:
            device: Device for computation
            eval_dir: Directory to save evaluation results
        """
        self.device = device
        self.eval_dir = Path(eval_dir)
        self.eval_dir.mkdir(parents=True, exist_ok=True)

    def compute_denoise_loss(
        self,
        model,
        noise_scheduler,
        test_dataloader: DataLoader,
        num_batches: Optional[int] = None,
    ) -> dict:
        """
        Compute denoising loss on test set.
        Measures how well model predicts noise.

        Args:
            model: UNet model to evaluate
            noise_scheduler: Noise scheduler
            test_dataloader: Test dataset loader
            num_batches: Number of batches to evaluate (None = all)

        Returns:
            Dictionary with metrics
        """
        model.eval()
        total_loss = 0.0
        total_batches = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(test_dataloader):
                if num_batches is not None and batch_idx >= num_batches:
                    break

                images = batch["images"].to(self.device)

                # Sample random timesteps
                batch_size = images.shape[0]
                timesteps = torch.randint(
                    0,
                    len(noise_scheduler),
                    (batch_size,),
                    device=self.device,
                )

                # Add noise
                noise = torch.randn_like(images)
                noisy_images = noise_scheduler.add_noise(images, noise, timesteps)

                # Model prediction
                model_output = model(noisy_images, timesteps).sample

                # Loss
                loss = F.mse_loss(model_output, noise)
                total_loss += loss.item()
                total_batches += 1

        model.train()

        avg_loss = total_loss / total_batches if total_batches > 0 else 0.0

        return {
            "denoise_loss": avg_loss,
            "num_batches_evaluated": total_batches,
        }

    def compute_timestep_loss(
        self,
        model,
        noise_scheduler,
        test_dataloader: DataLoader,
    ) -> dict:
        """
        Compute denoising loss for each timestep.
        Identifies which timesteps are hardest to denoise.

        Args:
            model: UNet model
            noise_scheduler: Noise scheduler
            test_dataloader: Test data

        Returns:
            Dictionary with per-timestep metrics
        """
        model.eval()
        num_timesteps = len(noise_scheduler)
        timestep_losses = {}

        with torch.no_grad():
            for batch in test_dataloader:
                images = batch["images"].to(self.device)

                # For each timestep, compute loss
                for t in range(num_timesteps):
                    timesteps = torch.full(
                        (images.shape[0],), t, dtype=torch.long, device=self.device
                    )

                    noise = torch.randn_like(images)
                    noisy_images = noise_scheduler.add_noise(images, noise, timesteps)

                    model_output = model(noisy_images, timesteps).sample
                    loss = F.mse_loss(model_output, noise)

                    if t not in timestep_losses:
                        timestep_losses[t] = []
                    timestep_losses[t].append(loss.item())

        # Average per timestep
        timestep_means = {t: sum(losses) / len(losses) for t, losses in timestep_losses.items()}

        model.train()

        return {"timestep_losses": timestep_means}

    def save_evaluation_report(
        self,
        metrics: dict,
        checkpoint_name: str,
    ):
        """
        Save evaluation metrics to file.

        Args:
            metrics: Dictionary of metrics
            checkpoint_name: Name of checkpoint being evaluated
        """
        report_path = self.eval_dir / f"report_{checkpoint_name}.txt"

        with open(report_path, "w") as f:
            f.write("=" * 50 + "\n")
            f.write(f"Evaluation Report: {checkpoint_name}\n")
            f.write("=" * 50 + "\n\n")

            for key, value in metrics.items():
                if isinstance(value, dict):
                    f.write(f"{key}:\n")
                    for k, v in value.items():
                        f.write(f"  {k}: {v:.6f}\n")
                elif isinstance(value, (int, float)):
                    f.write(f"{key}: {value:.6f}\n")
                else:
                    f.write(f"{key}: {value}\n")

        print(f"Evaluation report saved: {report_path}")

    def print_metrics(self, metrics: dict):
        """Print metrics to console"""
        print("\n" + "=" * 50)
        print("Evaluation Metrics")
        print("=" * 50)

        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"{key}: {value:.6f}")
            elif isinstance(value, dict):
                print(f"{key}:")
                for k, v in value.items():
                    if isinstance(v, float):
                        print(f"  {k}: {v:.6f}")
                    else:
                        print(f"  {k}: {v}")
            else:
                print(f"{key}: {value}")
        print("=" * 50 + "\n")


def evaluate_model(
    model,
    noise_scheduler,
    test_dataloader: DataLoader,
    device: torch.device,
    eval_dir: str = "./evaluations",
    num_batches: Optional[int] = None,
) -> dict:
    """
    Run full evaluation on test set.

    Args:
        model: UNet model
        noise_scheduler: Noise scheduler
        test_dataloader: Test data
        device: Device for computation
        eval_dir: Directory for evaluation outputs
        num_batches: Number of batches to evaluate

    Returns:
        Dictionary with all metrics
    """
    evaluator = DiffusionEvaluator(device, eval_dir)

    metrics = {}

    # Denoise loss
    print("Computing denoise loss...")
    denoise_metrics = evaluator.compute_denoise_loss(
        model, noise_scheduler, test_dataloader, num_batches
    )
    metrics.update(denoise_metrics)

    # Timestep loss (optional - can be slow)
    # print("Computing per-timestep losses...")
    # timestep_metrics = evaluator.compute_timestep_loss(
    #     model, noise_scheduler, test_dataloader
    # )
    # metrics.update(timestep_metrics)

    evaluator.print_metrics(metrics)

    return metrics
