# Diffusion Model Training

A clean, simple codebase for training diffusion models using pretrained UNet from diffusers library.

## Project Structure

```
diffusion_models/
├── config/                  # Configuration module
│   └── config.py           # Training configuration
├── src/                     # Source code
│   ├── dataset.py          # Dataset loading and preprocessing
│   ├── model.py            # Model initialization
│   ├── trainer.py          # Training loop
│   └── utils.py            # Utility functions
├── train.py                # Main training script
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure training (optional)
Edit `config/config.py` to customize:
- Dataset name and size
- Model architecture
- Batch size, learning rate, epochs
- Device settings

### 3. Run training
```bash
python train.py
```

## Configuration

All training parameters are in `config/config.py`:

- **Dataset**: `dataset_name`, `image_size`, `split`
- **Model**: `model_name` (pretrained model from diffusers)
- **Training**: `batch_size`, `num_epochs`, `learning_rate`
- **Hardware**: `device`, `num_workers`, `mixed_precision`
- **Checkpointing**: `save_every_n_steps`, `checkpoint_dir`

## What Each Module Does

### config/config.py
Defines all hyperparameters and settings. Modify this to change training behavior.

### src/dataset.py
Loads images from HuggingFace datasets, resizes to target size, normalizes.

### src/model.py
Initializes pretrained UNet and noise scheduler from diffusers.

### src/trainer.py
Implements the training loop:
1. Add noise to images (forward diffusion)
2. Model predicts noise
3. Calculate MSE loss
4. Update weights

### src/utils.py
Helper functions for reproducibility and system info.

## Example Datasets

The code works with any HuggingFace image dataset:
- `huggan/smithsonian_butterflies_subset` (butterflies)
- `cifar10` (CIFAR-10)
- `imagenet-1k` (ImageNet)

## Key Features

- ✅ Clean, readable code structure
- ✅ Pretrained UNet from diffusers
- ✅ HuggingFace dataset integration
- ✅ Checkpoint saving and resuming
- ✅ Gradient clipping and AdamW optimizer
- ✅ Progress tracking with tqdm

## Checkpoints

Checkpoints are saved automatically to `./checkpoints/` directory.

To resume training from a checkpoint, modify `trainer.py`:
```python
trainer.load_checkpoint("checkpoints/checkpoint_step_1000.pt")
trainer.train(num_epochs=...)
```
