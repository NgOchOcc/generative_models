# Quick Start Guide

## Project Overview

You have a complete skeleton for implementing diffusion models from scratch. This project contains:

- **27 Python files** with skeleton code and detailed TODO comments
- **3 configuration files** (config, readme, implementation guide)
- **Well-organized structure** following ML best practices
- **Multiple model variants** (DDPM, DDIM, EDM)
- **Data generation utilities** for testing

## What's Already Set Up

✓ Project structure and organization
✓ Base classes and interfaces
✓ Configuration system (YAML-based)
✓ Data loading framework
✓ Placeholder implementations with detailed TODOs
✓ Testing skeleton
✓ Comprehensive documentation

## What You Need to Implement

Each file contains `TODO` comments. Start with these in order:

### Phase 1: Core Diffusion (Priority: HIGH)

1. **`diffusion/schedulers.py`**
   - Implement noise schedules (linear, cosine)
   - Compute β_t, α_t, and cumulative products
   - ~100-150 lines total

2. **`diffusion/forward.py`**
   - Implement forward diffusion: `x_t = √(ᾱ_t)*x + √(1-ᾱ_t)*ε`
   - Helper methods for noise/signal levels
   - ~50 lines

3. **`models/unet.py`**
   - TimeEmbedding (sinusoidal encoding)
   - ResidualBlock (with time conditioning)
   - AttentionBlock (optional, for better quality)
   - Full UNet architecture
   - ~300-400 lines

4. **`models/variants/ddpm.py`**
   - Forward pass (noise prediction)
   - Reverse sampling process
   - ~100-150 lines

### Phase 2: Training (Priority: HIGH)

5. **`diffusion/losses.py`**
   - Implement MSE/L1 loss functions
   - Optional: variance-weighted loss
   - ~50-100 lines

6. **`training/trainer.py`**
   - Training loop with batching
   - Checkpoint saving/loading
   - Metric tracking
   - ~150-200 lines

### Phase 3: Data (Priority: MEDIUM)

7. **`data/datasets.py`**
   - Simple in-memory dataset
   - Gaussian mixture for testing
   - Swiss roll dataset
   - ~100-150 lines

8. **`data/generate_datasets.py`**
   - Synthetic data generation
   - Save/load utilities
   - ~100 lines

### Phase 4: Extensions (Priority: MEDIUM/LOW)

9. **`models/variants/ddim.py`**
   - Faster sampling with deterministic option
   - Image editing capabilities
   - ~100 lines

10. **`utils/visualization.py`**
    - Plot functions for samples
    - Diffusion process visualization
    - ~100 lines

11. **`utils/metrics.py`** (Optional)
    - FID, MMD scores
    - Precision/recall metrics
    - ~150 lines

## Implementation Path

### Day 1: Foundations
```
1. Implement LinearScheduler
2. Test scheduler (plot alpha_cumprod)
3. Implement ForwardDiffusion.add_noise()
4. Test on dummy data (visualize progression)
```

### Day 2: Model Architecture
```
1. Implement TimeEmbedding
2. Implement ResidualBlock
3. Implement UNet (simple version with 2-3 blocks)
4. Test forward pass shape
```

### Day 3: DDPM
```
1. Implement DDPM.forward()
2. Implement DDPM.sample()
3. Implement loss function
4. Test on 2D Gaussian data
```

### Day 4-5: Training
```
1. Implement Trainer.train_epoch()
2. Implement Trainer.train()
3. Train on 2D data for 50 epochs
4. Visualize generated samples
5. Debug and fix issues
```

### Day 6+: Polish & Extensions
```
1. CosineScheduler
2. AttentionBlock in UNet
3. DDIM for faster sampling
4. Visualization utilities
5. Metrics
6. Train on MNIST/CIFAR10
```

## File Locations

```
/Users/luungoc/Project/generative_model/diffusion_models/
├── configs/
│   └── config_default.yaml          ← Hyperparameters
├── data/
│   ├── datasets.py                  ← TODO: Implement datasets
│   ├── dataloader.py                ← TODO: Implement dataloader
│   ├── generate_datasets.py         ← TODO: Synthetic data generation
│   └── sample_data.py               ← TODO: Quick test data
├── diffusion/
│   ├── schedulers.py                ← TODO: PRIORITY 1 - Noise schedules
│   ├── forward.py                   ← TODO: PRIORITY 2 - Add noise
│   └── losses.py                    ← TODO: Loss functions
├── models/
│   ├── base.py                      ← Base class (done)
│   ├── unet.py                      ← TODO: PRIORITY 3 - UNet
│   └── variants/
│       ├── ddpm.py                  ← TODO: PRIORITY 4 - DDPM
│       ├── ddim.py                  ← TODO: DDIM (optional)
│       └── edm.py                   ← TODO: EDM (advanced)
├── training/
│   └── trainer.py                   ← TODO: PRIORITY 5 - Training loop
├── utils/
│   ├── visualization.py             ← TODO: Plotting
│   └── metrics.py                   ← TODO: Evaluation
├── main.py                          ← Entry point (needs imports)
├── test_skeleton.py                 ← Testing template
├── README.md                        ← Project overview
├── IMPLEMENTATION_GUIDE.md          ← Detailed guide (READ THIS FIRST!)
├── QUICKSTART.md                    ← This file
└── requirements.txt                 ← Dependencies
```

## Quick Testing

Once you've implemented the basics, test your code:

```bash
cd /Users/luungoc/Project/generative_model/diffusion_models

# Install dependencies
pip install -r requirements.txt

# Run tests as you implement
python test_skeleton.py
```

## Key Implementation Details

### Noise Schedule
```python
# LinearScheduler
beta = np.linspace(beta_min, beta_max, num_timesteps)
alpha = 1 - beta
alpha_cumprod = np.cumprod(alpha)
```

### Forward Diffusion
```python
def add_noise(x0, t, noise):
    sqrt_alpha_cumprod = self.scheduler.sqrt_alpha_cumprod[t]
    sqrt_one_minus_alpha_cumprod = self.scheduler.sqrt_one_minus_alpha_cumprod[t]
    return sqrt_alpha_cumprod * x0 + sqrt_one_minus_alpha_cumprod * noise
```

### DDPM Sampling
```python
for t from T down to 1:
    noise_pred = model(x_t, t)
    alpha_t = alpha[t]
    alpha_cumprod_t = alpha_cumprod[t]
    mean = (1/sqrt(alpha_t)) * (x_t - (1-alpha_t)/sqrt(1-alpha_cumprod_t) * noise_pred)
    if t > 1:
        z = torch.randn_like(x_t)
        x_t = mean + sqrt(beta[t]) * z
    else:
        x_t = mean
```

## Common Issues & Solutions

| Issue | Solution |
|-------|----------|
| Loss is NaN | Check if data is normalized to [-1, 1] |
| Loss doesn't decrease | Lower learning rate or check scheduler |
| Generated samples are noise | Model may not be trained enough |
| Slow training | Use smaller images (16x16) or fewer steps |
| Memory issues | Reduce batch size or image size |
| Shape mismatches | Carefully check tensor dimensions in UNet |

## Debugging Tips

1. **Start with 2D data** - Trains instantly, easy to visualize
2. **Print shapes** - Add print statements to verify tensor shapes
3. **Check scheduler** - Visualize alpha_cumprod, should be smooth
4. **Incremental implementation** - Don't implement everything at once
5. **Unit tests** - Test each component before combining
6. **Visualize results** - Plot samples regularly to see progress

## Next Steps After Basics

Once you have DDPM working on 2D data:

1. Train on MNIST (28x28, single channel)
2. Train on CIFAR-10 (32x32, RGB)
3. Implement DDIM (much faster sampling)
4. Add guidance (conditional generation)
5. Implement EDM (more advanced)
6. Train on larger images

## Resources

- **IMPLEMENTATION_GUIDE.md** - Detailed step-by-step guide
- **README.md** - Full project overview
- **configs/config_default.yaml** - Hyperparameter reference
- Original papers:
  - DDPM: https://arxiv.org/abs/2006.11239
  - DDIM: https://arxiv.org/abs/2010.02502
  - EDM: https://arxiv.org/abs/2206.00364

## IDE Tips

The file structure is ready to use with your IDE:
- Each module has clear separation of concerns
- Type hints are in the skeleton (add more as you implement)
- Comments explain what each TODO should do
- Configuration is centralized in YAML

## Support

As you implement:
1. Check IMPLEMENTATION_GUIDE.md for specific algorithms
2. Read code comments carefully (they explain formulas)
3. Test incrementally
4. Use visualization to debug
5. Refer to papers when stuck

Good luck! Start with Phase 1 (schedulers) - it's foundational and relatively straightforward.
