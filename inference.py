"""
Example inference script for generating images with trained model.
"""
import torch
from diffusers import DDPMPipeline
from config.config import get_config
from src.utils import set_seed, print_system_info


def generate_images(
    checkpoint_path: str,
    num_images: int = 4,
    output_dir: str = "./generated_images",
):
    """
    Generate images using a trained diffusion model.

    Args:
        checkpoint_path: Path to checkpoint file
        num_images: Number of images to generate
        output_dir: Directory to save generated images
    """
    import os

    config = get_config()
    print_system_info()
    set_seed(config.seed)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load model and checkpoint
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path)

    # Create pipeline
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = DDPMPipeline.from_pretrained(config.model_name).to(device)

    # Load checkpoint weights
    pipeline.unet.load_state_dict(checkpoint["model_state_dict"])

    print(f"Generating {num_images} images...")

    # Generate images
    images = pipeline(
        batch_size=num_images,
        num_inference_steps=1000,
    ).images

    # Save images
    for i, image in enumerate(images):
        filepath = os.path.join(output_dir, f"generated_{i}.png")
        image.save(filepath)
        print(f"Saved: {filepath}")

    print(f"Images saved to {output_dir}")


if __name__ == "__main__":
    # Example usage
    checkpoint_path = "./checkpoints/checkpoint_step_1000.pt"
    generate_images(checkpoint_path, num_images=4)
