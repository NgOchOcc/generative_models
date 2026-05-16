"""
Main training script for diffusion models.
Supports multiple model types and includes evaluation.
"""
from pathlib import Path
from typing import Optional

from config.config import get_config
from src.dataset import create_dataloader, create_test_dataloader
from src.evaluator import evaluate_model
from src.model import create_model
from src.trainer import Trainer
from src.utils import set_seed, print_system_info


def create_eval_callback(config):
    """
    Create evaluation callback for training.

    Args:
        config: Configuration object

    Returns:
        Callback function
    """

    def eval_callback(step: int):
        """Run evaluation at given step"""
        try:
            # Load test data
            test_dataloader = create_test_dataloader(
                dataset_name=config.dataset_name,
                batch_size=config.batch_size,
                num_workers=config.num_workers,
                image_size=config.image_size,
                test_split=config.test_split,
            )

            # Evaluate
            metrics = evaluate_model(
                model=trainer.unet,
                noise_scheduler=trainer.noise_scheduler,
                test_dataloader=test_dataloader,
                device=trainer.device,
                eval_dir=config.eval_dir,
                num_batches=5,  # Use fewer batches during training
            )

            # Save report
            from src.evaluator import DiffusionEvaluator

            evaluator = DiffusionEvaluator(trainer.device, config.eval_dir)
            evaluator.save_evaluation_report(metrics, f"step_{step}")

        except Exception as e:
            print(f"Evaluation failed: {e}")

    return eval_callback


def main():
    """Main training function"""
    # Get configuration
    config = get_config()

    # Print system info
    print_system_info()

    # Set seed for reproducibility
    set_seed(config.seed)

    # Create training dataloader
    print(f"Loading training dataset: {config.dataset_name}")
    train_dataloader = create_dataloader(
        dataset_name=config.dataset_name,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        image_size=config.image_size,
        split=config.split,
    )

    # Create model
    print(f"Loading model: {config.model_name}")
    print(f"Scheduler type: {config.scheduler_type}")
    model = create_model(config.model_name, config.scheduler_type)

    # Create evaluation callback
    eval_callback = None
    try:
        eval_callback = create_eval_callback(config)
    except Exception as e:
        print(f"Warning: Could not create evaluation callback: {e}")

    # Create trainer
    trainer = Trainer(
        model=model,
        train_dataloader=train_dataloader,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        checkpoint_dir=config.checkpoint_dir,
        eval_callback=eval_callback,
    )

    # Train
    trainer.train(
        num_epochs=config.num_epochs,
        save_every_n_steps=config.save_every_n_steps,
        log_every_n_steps=config.log_every_n_steps,
        eval_every_n_steps=config.eval_every_n_steps,
    )

    print("\n" + "=" * 50)
    print("Training Complete!")
    print("=" * 50)
    print(f"Checkpoints saved to: {config.checkpoint_dir}")
    print(f"Evaluations saved to: {config.eval_dir}")
    print(f"\nRun evaluation with: python evaluate.py <checkpoint_path>")


if __name__ == "__main__":
    main()
