"""
Main training script for diffusion models.
Simple entry point - just run: python train.py
"""
from config.config import get_config
from src.dataset import create_dataloader
from src.model import create_model
from src.trainer import Trainer
from src.utils import set_seed, print_system_info


def main():
    """Main training function"""
    # Get configuration
    config = get_config()

    # Print system info
    print_system_info()

    # Set seed for reproducibility
    set_seed(config.seed)

    # Create dataloader
    print(f"Loading dataset: {config.dataset_name}")
    dataloader = create_dataloader(
        dataset_name=config.dataset_name,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        image_size=config.image_size,
        split=config.split,
    )

    # Create model
    print(f"Loading model: {config.model_name}")
    model = create_model(config.model_name)

    # Create trainer
    trainer = Trainer(
        model=model,
        dataloader=dataloader,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        checkpoint_dir=config.checkpoint_dir,
        log_dir=config.log_dir,
    )

    # Train
    trainer.train(
        num_epochs=config.num_epochs,
        save_every_n_steps=config.save_every_n_steps,
        log_every_n_steps=config.log_every_n_steps,
    )


if __name__ == "__main__":
    main()
