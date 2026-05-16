"""
Evaluation script for trained diffusion models.
Run after training to evaluate model quality on test set.
"""
import os
from pathlib import Path

import torch

from config.config import get_config
from src.dataset import create_test_dataloader
from src.evaluator import evaluate_model
from src.model import create_model
from src.utils import set_seed, print_system_info


def evaluate_checkpoint(
    checkpoint_path: str,
    config=None,
):
    """
    Evaluate a trained model checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        config: Configuration (uses default if None)
    """
    if config is None:
        config = get_config()

    print_system_info()
    set_seed(config.seed)

    print(f"\nEvaluating checkpoint: {checkpoint_path}")
    print(f"Dataset: {config.dataset_name}")
    print(f"Model: {config.model_name}")
    print(f"Scheduler: {config.scheduler_type}")

    # Create model
    model = create_model(config.model_name, config.scheduler_type)
    device = model.get_device()

    # Load checkpoint
    if not os.path.exists(checkpoint_path):
        print(f"ERROR: Checkpoint not found at {checkpoint_path}")
        return

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.get_unet().load_state_dict(checkpoint["model_state_dict"])

    print(f"Loaded checkpoint from step {checkpoint['global_step']}")

    # Create test dataloader
    print(f"\nLoading test dataset...")
    test_dataloader = create_test_dataloader(
        dataset_name=config.dataset_name,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        image_size=config.image_size,
        test_split=config.test_split,
    )

    # Evaluate
    print(f"\nRunning evaluation...")
    metrics = evaluate_model(
        model=model.get_unet(),
        noise_scheduler=model.get_scheduler(),
        test_dataloader=test_dataloader,
        device=device,
        eval_dir=config.eval_dir,
        num_batches=10,  # Evaluate on 10 batches for speed
    )

    # Save report
    checkpoint_name = Path(checkpoint_path).stem
    from src.evaluator import DiffusionEvaluator

    evaluator = DiffusionEvaluator(device, config.eval_dir)
    evaluator.save_evaluation_report(metrics, checkpoint_name)

    print("\nEvaluation complete!")
    print(f"Results saved to {config.eval_dir}")


def evaluate_all_checkpoints(config=None):
    """
    Evaluate all checkpoints in checkpoint directory.

    Args:
        config: Configuration
    """
    if config is None:
        config = get_config()

    checkpoint_dir = Path(config.checkpoint_dir)

    if not checkpoint_dir.exists():
        print(f"Checkpoint directory not found: {checkpoint_dir}")
        return

    checkpoints = sorted(checkpoint_dir.glob("checkpoint_*.pt"))

    if not checkpoints:
        print(f"No checkpoints found in {checkpoint_dir}")
        return

    print(f"Found {len(checkpoints)} checkpoints")
    print("=" * 50)

    for checkpoint_path in checkpoints:
        print(f"\nEvaluating: {checkpoint_path.name}")
        evaluate_checkpoint(str(checkpoint_path), config)
        print("=" * 50)


if __name__ == "__main__":
    import sys

    config = get_config()

    if len(sys.argv) > 1:
        # Evaluate specific checkpoint
        checkpoint_path = sys.argv[1]
        evaluate_checkpoint(checkpoint_path, config)
    else:
        # Evaluate all checkpoints
        print("Usage:")
        print("  python evaluate.py <checkpoint_path>  # Evaluate specific checkpoint")
        print("  python evaluate.py --all              # Evaluate all checkpoints")
        print()

        if len(sys.argv) > 1 and sys.argv[1] == "--all":
            evaluate_all_checkpoints(config)
        else:
            # Default: evaluate latest checkpoint
            latest_checkpoint = max(
                Path(config.checkpoint_dir).glob("checkpoint_*.pt"),
                default=None,
            )
            if latest_checkpoint:
                evaluate_checkpoint(str(latest_checkpoint), config)
            else:
                print("No checkpoints found!")
