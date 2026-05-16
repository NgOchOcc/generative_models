"""Sample data preparation scripts for quick testing."""
import numpy as np
import torch


def create_toy_2d_data(dataset_type='gaussian', num_samples=1000):
    """
    Create toy 2D data for quick testing.

    Args:
        dataset_type: Type of data ('gaussian', 'moons', 'spirals', 'circles')
        num_samples: Number of samples

    Returns:
        Data tensor (num_samples, 2)
    """
    # TODO: Implement different 2D toy datasets
    # - gaussian: 2D Gaussian mixture
    # - moons: Two moons (sklearn style)
    # - spirals: Two intertwined spirals
    # - circles: Concentric circles
    pass


def create_dummy_image_batch(batch_size=32, img_size=32, channels=3):
    """
    Create dummy image batch for testing.

    Args:
        batch_size: Batch size
        img_size: Image size (img_size x img_size)
        channels: Number of channels

    Returns:
        Tensor (batch_size, channels, img_size, img_size) with values in [-1, 1]
    """
    # TODO: Create random dummy images
    # Steps:
    # 1. Create random tensor
    # 2. Normalize to [-1, 1]
    # 3. Return
    pass


def create_simple_mnist_batch(batch_size=32):
    """
    Create simple MNIST-like batch.

    Args:
        batch_size: Batch size

    Returns:
        Tensor (batch_size, 1, 28, 28) with values in [-1, 1]
    """
    # TODO: Create random MNIST-like images
    # Single channel, 28x28 size
    pass


class SyntheticDataLoader:
    """Quick data loader for testing without real data."""

    def __init__(self, batch_size=32, num_batches=10, data_type='images', **kwargs):
        """
        Args:
            batch_size: Batch size
            num_batches: Number of batches to generate
            data_type: 'images' or '2d'
            **kwargs: Additional arguments for specific data types
        """
        # TODO: Initialize synthetic data loader
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.data_type = data_type

    def __iter__(self):
        """Iterate over batches."""
        # TODO: Implement iteration
        # Generate random batches on-the-fly
        pass

    def __len__(self):
        """Number of batches."""
        # TODO: Return number of batches
        pass


# Quick utility functions for testing

def normalize_to_minus_one_one(x):
    """Normalize tensor/array to [-1, 1] range."""
    # TODO: Implement normalization
    # min-max scaling to [-1, 1]
    pass


def denormalize_from_minus_one_one(x):
    """Denormalize from [-1, 1] range."""
    # TODO: Implement denormalization
    # Reverse of normalize_to_minus_one_one
    pass


def show_sample_data(data, title="Sample Data"):
    """Visualize sample data."""
    # TODO: Quick visualization for testing
    # Should work with 2D and image data
    pass
