"""
Dataset loading and preprocessing for diffusion model training.
"""
from typing import Callable, Optional

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, IterableDataset
from torchvision import transforms


class DiffusionDataset(IterableDataset):
    """
    Wrapper around HuggingFace datasets for diffusion training.
    Handles image preprocessing and normalization.
    """

    def __init__(
        self,
        dataset_name: str,
        split: str = "train",
        image_size: int = 64,
    ):
        """
        Args:
            dataset_name: HuggingFace dataset identifier
            split: Dataset split to use (e.g., "train", "validation")
            image_size: Target image size (images resized to this)
        """
        self.dataset = load_dataset(dataset_name, split=split, trust_remote_code=True)
        self.image_size = image_size
        self.transform = self._get_transforms()

    def _get_transforms(self) -> Callable:
        """Define image preprocessing pipeline"""
        return transforms.Compose(
            [
                transforms.Resize(self.image_size),
                transforms.CenterCrop(self.image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def __iter__(self):
        """Iterate through dataset"""
        for sample in self.dataset:
            image = sample["image"]

            # Handle different image formats
            if isinstance(image, str):
                from PIL import Image

                image = Image.open(image).convert("RGB")
            elif not isinstance(image, Image.Image):
                image = Image.fromarray(image).convert("RGB")

            # Apply transforms
            image = self.transform(image)
            yield {"images": image}

    def __len__(self) -> int:
        return len(self.dataset)


def create_dataloader(
    dataset_name: str,
    batch_size: int = 16,
    num_workers: int = 4,
    image_size: int = 64,
    split: str = "train",
) -> DataLoader:
    """
    Create a dataloader for training.

    Args:
        dataset_name: HuggingFace dataset identifier
        batch_size: Batch size for training
        num_workers: Number of worker processes
        image_size: Target image size
        split: Dataset split to use

    Returns:
        DataLoader instance
    """
    dataset = DiffusionDataset(
        dataset_name=dataset_name,
        split=split,
        image_size=image_size,
    )

    # Note: IterableDataset with DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    return dataloader
