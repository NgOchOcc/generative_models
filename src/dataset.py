"""
Dataset loading and preprocessing for diffusion model training.
Supports train/test splits and various dataset types.
"""
from typing import Callable, Optional, Tuple

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, IterableDataset, Subset, random_split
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
        self.dataset = load_dataset(
            dataset_name, split=split, trust_remote_code=True
        )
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

    def _process_image(self, image):
        """Convert different image formats to PIL Image"""
        from PIL import Image

        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif not isinstance(image, Image.Image):
            image = Image.fromarray(image).convert("RGB")
        return image

    def __iter__(self):
        """Iterate through dataset"""
        for sample in self.dataset:
            image = sample["image"]
            image = self._process_image(image)
            image = self.transform(image)
            yield {"images": image}

    def __len__(self) -> int:
        return len(self.dataset)


def load_and_split_dataset(
    dataset_name: str,
    split: str = "train",
    test_size: float = 0.1,
    image_size: int = 64,
) -> Tuple[DataLoader, DataLoader]:
    """
    Load dataset and split into train/test.
    Useful when dataset doesn't have predefined test split.

    Args:
        dataset_name: HuggingFace dataset identifier
        split: Dataset split to use
        test_size: Fraction for test set
        image_size: Target image size

    Returns:
        Tuple of (train_dataloader, test_dataloader)
    """
    # Load full dataset
    full_dataset = load_dataset(
        dataset_name, split=split, trust_remote_code=True
    )

    # Split dataset
    test_count = int(len(full_dataset) * test_size)
    train_count = len(full_dataset) - test_count
    train_indices, test_indices = random_split(
        full_dataset, [train_count, test_count]
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_indices, batch_size=32, shuffle=True, collate_fn=_collate_fn
    )
    test_loader = DataLoader(
        test_indices, batch_size=32, collate_fn=_collate_fn
    )

    return train_loader, test_loader


def _collate_fn(batch):
    """Custom collate function for datasets"""
    from PIL import Image

    transform = transforms.Compose(
        [
            transforms.Resize(64),
            transforms.CenterCrop(64),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    images = []
    for sample in batch:
        image = sample["image"]

        # Convert to PIL Image if needed
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif not isinstance(image, Image.Image):
            image = Image.fromarray(image).convert("RGB")

        image = transform(image)
        images.append(image)

    return {"images": torch.stack(images)}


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


def create_test_dataloader(
    dataset_name: str,
    batch_size: int = 16,
    num_workers: int = 4,
    image_size: int = 64,
    test_split: str = "validation",
) -> DataLoader:
    """
    Create dataloader for test/validation set.

    Args:
        dataset_name: HuggingFace dataset identifier
        batch_size: Batch size
        num_workers: Number of worker processes
        image_size: Target image size
        test_split: Which split to use for testing

    Returns:
        DataLoader instance
    """
    return create_dataloader(
        dataset_name=dataset_name,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        split=test_split,
    )
