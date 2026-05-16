# Quick Reference Guide

## How to Use

### Basic Training

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run training**
   ```bash
   python train.py
   ```

That's it! The code uses default configuration.

## Customizing Training

Edit `config/config.py`:

```python
config.batch_size = 32          # Larger batch = more memory
config.num_epochs = 50          # Reduce for quick testing
config.learning_rate = 1e-5     # Lower for fine-tuning
config.image_size = 128         # Larger images = more memory
```

## Common Scenarios

### Train on different dataset
```python
# config/config.py
config.dataset_name = "cifar10"  # Switch to CIFAR-10
```

### Use CPU only
```python
# config/config.py
config.device = "cpu"
```

### Save checkpoints more frequently
```python
# config/config.py
config.save_every_n_steps = 100  # Save every 100 steps instead of 500
```

### Resume from checkpoint
```python
# In train.py, add after trainer creation:
trainer.load_checkpoint("checkpoints/checkpoint_step_1000.pt")
trainer.train(num_epochs=10)
```

## File Purpose Summary

| File | Purpose |
|------|---------|
| `config/config.py` | All hyperparameters - edit this to change behavior |
| `src/dataset.py` | Loads and preprocesses images from HuggingFace |
| `src/model.py` | Wraps pretrained UNet and noise scheduler |
| `src/trainer.py` | Training loop - forward pass, loss, backward pass |
| `src/utils.py` | Helpers for seeds, device, system info |
| `train.py` | Entry point - orchestrates everything |
| `inference.py` | Generate images from trained model |

## Understanding the Training Loop

The training process is simple:

1. **Load image** from dataset
2. **Add noise** to image (forward diffusion)
3. **Feed to model** with timestep
4. **Model predicts** the noise
5. **Compare** predicted noise vs actual noise (MSE loss)
6. **Update weights** via backprop

This repeats for all images and epochs.

## Default Configuration

| Parameter | Value |
|-----------|-------|
| Dataset | smithsonian butterflies |
| Image size | 64x64 |
| Batch size | 16 |
| Epochs | 100 |
| Learning rate | 1e-4 |
| Optimizer | AdamW |
| Save checkpoint | Every 500 steps |

## Tips

- Start with `batch_size=16` and small `num_epochs=5` for testing
- Use `image_size=64` to train quickly
- Monitor loss - should decrease over time
- Save checkpoints before training long
- Use GPU if available - CPU training is very slow

## Troubleshooting

**Out of memory?**
- Reduce `batch_size` in config
- Reduce `image_size`
- Use CPU mixed precision: `config.mixed_precision = "fp16"`

**Training too slow?**
- Check `num_workers` - increase if data loading is bottleneck
- Reduce `image_size` or `batch_size`
- Use GPU instead of CPU

**Model not learning (loss not decreasing)?**
- Check `learning_rate` - might be too small
- Verify data is loading correctly
- Check GPU has enough memory

## Next Steps

1. Run training with default settings
2. Watch loss decrease
3. Save checkpoint after training
4. Use `inference.py` to generate images
5. Modify config and experiment!
