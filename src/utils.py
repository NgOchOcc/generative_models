"""
Utility functions for training.
"""
import random

import numpy as np
import torch


def set_seed(seed: int):
    """
    Set random seed for reproducibility.

    Args:
        seed: Random seed value
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Get device (cuda or cpu)"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_system_info():
    """Print system and environment information"""
    print("\n" + "=" * 50)
    print("System Information")
    print("=" * 50)
    print(f"Device: {get_device()}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    print(f"PyTorch Version: {torch.__version__}")
    print("=" * 50 + "\n")
