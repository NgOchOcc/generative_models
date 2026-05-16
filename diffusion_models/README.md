# Diffusion Models from Scratch

A comprehensive framework for implementing diffusion models and their variants from scratch.

## Project Structure

```
diffusion_models/
├── configs/                      # Configuration files
│   └── config_default.yaml      # Default configuration
├── data/                         # Data utilities
│   ├── datasets.py              # Dataset classes
│   ├── dataloader.py            # DataLoader utilities
│   └── __init__.py
├── models/                       # Model implementations
│   ├── base.py                  # Base DiffusionModel class
│   ├── unet.py                  # UNet architecture with components
│   ├── variants/                # Diffusion model variants
│   │   ├── ddpm.py              # Denoising Diffusion Probabilistic Models
│   │   ├── ddim.py              # DDIM (faster sampling)
│   │   ├── edm.py               # Elucidating Diffusion Models
│   │   └── __init__.py
│   └── __init__.py
├── diffusion/                    # Core diffusion logic
│   ├── schedulers.py            # Noise schedules (linear, cosine, sqrt)
│   ├── forward.py               # Forward diffusion process
│   ├── losses.py                # Loss functions
│   └── __init__.py
├── training/                     # Training utilities
│   ├── trainer.py               # Training loop
│   ├── callbacks.py             # Training callbacks
│   └── __init__.py
├── utils/                        # Utility functions
│   ├── visualization.py         # Plotting and visualization
│   ├── metrics.py               # Evaluation metrics
│   └── __init__.py
├── main.py                       # Entry point
├── requirements.txt              # Dependencies
└── README.md                     # This file
```

## Module Descriptions

### Models (`models/`)
- **base.py**: Abstract base class defining the interface for all diffusion models
- **unet.py**: UNet architecture with:
  - TimeEmbedding: Sinusoidal positional encoding for timesteps
  - ResidualBlock: Residual blocks with time conditioning
  - AttentionBlock: Multi-head self-attention for feature refinement
  - UNet: Full U-shaped architecture with skip connections

- **variants/ddpm.py**: Classic DDPM implementation
- **variants/ddim.py**: Faster sampling with DDIM
- **variants/edm.py**: Continuous-time formulation with improved design

### Diffusion (`diffusion/`)
- **schedulers.py**: Implements noise schedules:
  - NoiseScheduler: Base class
  - LinearScheduler: Linear interpolation between beta_min and beta_max
  - CosineScheduler: Cosine-based schedule (often better)
  - SqrtScheduler: Square root schedule

- **forward.py**: Forward diffusion process
  - Adds noise progressively to clean data
  - Implements: x_t = sqrt(alpha_cumprod_t) * x0 + sqrt(1 - alpha_cumprod_t) * noise

- **losses.py**: Training objectives
  - NoisePredictionLoss: Predicting noise (most common)
  - VarianceWeightedLoss: Weighting by 1 - alpha_cumprod
  - VLBLoss: Variational lower bound (more principled but complex)

### Data (`data/`)
- **datasets.py**: Dataset classes:
  - SimpleDataset: In-memory tensor data
  - ImageDataset: Load images from directory
  - GaussianDataset: Synthetic 2D Gaussian mixture
  - SwissRollDataset: Classic manifold learning dataset

- **dataloader.py**: Data loading utilities:
  - create_dataloader: Wrapper for PyTorch DataLoader
  - infinite_dataloader: Endless iteration for training
  - normalize_data/denormalize_data: Data normalization

### Training (`training/`)
- **trainer.py**: Training loop
  - Handles forward/backward passes
  - Manages checkpointing and metrics
  - Supports validation

### Utils (`utils/`)
- **visualization.py**: Plotting functions for:
  - Generated samples
  - Diffusion process progression
  - Training curves

- **metrics.py**: Evaluation metrics:
  - FID (Fréchet Inception Distance)
  - Precision and Recall
  - MMD (Maximum Mean Discrepancy)
  - Sample diversity

## Key Implementation Tasks

Each file contains `TODO` comments marking what you need to implement:

### High Priority (Core Functionality)
1. **Noise Schedulers** (`diffusion/schedulers.py`)
   - Compute alpha and beta schedules
   - Compute cumulative products

2. **Forward Diffusion** (`diffusion/forward.py`)
   - Add noise to data at any timestep
   - Implement the q(x_t|x_0) process

3. **UNet Backbone** (`models/unet.py`)
   - TimeEmbedding layer
   - ResidualBlock with time conditioning
   - Full UNet architecture

4. **DDPM Model** (`models/variants/ddpm.py`)
   - Forward pass (noise prediction)
   - Reverse sampling process

5. **Training Loop** (`training/trainer.py`)
   - Epoch training with batch processing
   - Loss computation and backprop

### Medium Priority (Extensions)
1. **DDIM** (`models/variants/ddim.py`)
   - Accelerated sampling
   - Image editing capabilities

2. **Losses** (`diffusion/losses.py`)
   - Variance-weighted loss
   - VLB loss (optional)

3. **Data Utilities** (`data/`)
   - Different dataset types
   - Data normalization

### Lower Priority (Polish)
1. **Visualization** (`utils/visualization.py`)
2. **Metrics** (`utils/metrics.py`)
3. **Callbacks** (`training/callbacks.py`)

## Configuration

The `configs/config_default.yaml` contains all hyperparameters:
- Model architecture (channels, dimensions, attention)
- Diffusion schedule (linear/cosine, num_timesteps)
- Training (learning rate, batch size, epochs)
- Data (dataset type, normalization)
- Sampling (steps, eta for DDIM)

## Usage Examples

### Training
```bash
python main.py --config configs/config_default.yaml --mode train
```

### Sampling
```bash
python main.py --config configs/config_default.yaml --mode sample --model-path path/to/model.pt
```

### Quick Testing with Synthetic Data
Create a simple training script using GaussianDataset:
1. Load config
2. Create GaussianDataset
3. Initialize model, scheduler, loss
4. Create trainer
5. Train and visualize with plot_2d_samples

## Dependencies

See `requirements.txt` for full list. Main dependencies:
- PyTorch >= 2.0.0
- torchvision
- numpy
- matplotlib
- tqdm
- PyYAML

## Learning Path

1. Start with simple 2D datasets (Gaussian, Swiss Roll)
2. Implement schedulers first (they're fundamental)
3. Implement forward diffusion process
4. Build UNet gradually (blocks → full architecture)
5. Implement DDPM training
6. Test with visualization
7. Extend to image datasets (MNIST, CIFAR-10)
8. Implement DDIM for faster sampling
9. Explore EDM (continuous formulation)

## References

- **DDPM**: Ho et al. "Denoising Diffusion Probabilistic Models" (NeurIPS 2020)
- **DDIM**: Song et al. "Denoising Diffusion Implicit Models" (ICLR 2021)
- **EDM**: Karras et al. "Elucidating the Design Space of Diffusion-Based Generative Models" (NeurIPS 2022)

## Notes

- Use deterministic seedsfor reproducibility
- Start with small models and datasets for faster iteration
- Use synthetic data for debugging before moving to real images
- Tensorboard integration recommended for monitoring training
