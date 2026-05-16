# Implementation Guide for Diffusion Models

This guide walks you through implementing diffusion models step-by-step, starting from the fundamentals.

## Phase 1: Foundations (Weeks 1-2)

### 1.1 Noise Schedules (`diffusion/schedulers.py`)

Start with the scheduler - it's the backbone of everything.

**What it does:**
- Defines how much noise to add at each timestep t (from 0 to T)
- Computes β_t (noise variance), α_t = 1 - β_t, and ᾱ_t (cumulative product)

**Implementation order:**
1. `LinearScheduler`: Simple linear interpolation from β_min to β_max
   - β_t = β_min + (t/T) * (β_max - β_min)

2. `CosineScheduler`: Better empirically, prevents collapse to variance
   - Uses cosine curve for smoother schedule

3. Helper methods:
   - `get_betas()`: Return array of β_t
   - `get_alphas()`: Return 1 - β_t
   - `get_alpha_cumprods()`: Return cumulative product of alphas

**Testing:**
- Plot the schedules to visualize noise levels
- Verify α_cumprod starts at 1 and decreases to ~0

---

### 1.2 Forward Diffusion (`diffusion/forward.py`)

This implements the forward process: adding noise to clean data.

**Key equation:**
```
x_t = √(ᾱ_t) * x₀ + √(1 - ᾱ_t) * ε
```

**Implementation:**
1. `add_noise(x0, t, noise=None)`:
   - Takes clean data x₀ and timestep t
   - Returns noisy data x_t
   - If noise not provided, sample from N(0, I)

2. Helper methods:
   - `get_noise_level(t)`: Return √(1 - ᾱ_t)
   - `get_signal_level(t)`: Return √(ᾱ_t)

**Testing:**
- Verify that at t=0, output ≈ x₀
- Verify that at t=T, output ≈ pure noise
- Visualize diffusion process on sample images

---

## Phase 2: Model Architecture (Weeks 2-3)

### 2.1 UNet Components (`models/unet.py`)

Build UNet piece by piece.

**TimeEmbedding:**
- Sinusoidal positional encoding for timesteps
- Similar to Transformer positional encoding
- Formula: `PE(t, 2i) = sin(t / 10000^(2i/d))`

**ResidualBlock:**
- Input: (batch, in_channels, H, W)
- Time embedding: (batch, time_emb_dim)
- Process:
  1. Conv(in_channels → out_channels)
  2. Add time embedding via linear projection + bias
  3. Conv(out_channels → out_channels)
  4. Skip connection: if in_channels != out_channels, project input
- Output: (batch, out_channels, H, W)

**AttentionBlock:**
- Self-attention on spatial features
- Reshape (B, C, H, W) → (B, H*W, C)
- Multi-head attention
- Reshape back

**Full UNet:**
- Encoder path (downsampling)
- Bottleneck
- Decoder path (upsampling)
- Skip connections from encoder to decoder

---

### 2.2 Basic Time Embedding Layer

```python
def create_sinusoidal_embedding(t, d_model):
    # t: (batch_size,)
    # Create sine/cosine embeddings
    # Return: (batch_size, d_model)
```

---

## Phase 3: Core Model (Weeks 3-4)

### 3.1 DDPM Model (`models/variants/ddpm.py`)

The classic denoising diffusion probabilistic model.

**Forward pass:**
```python
def forward(self, x_t, t):
    # Input: noisy data x_t, timestep t
    # UNet predicts the noise ε that was added
    # Output: predicted noise ε
```

**Sampling (reverse process):**
```
for t from T to 1:
    z ~ N(0, I)  # Random noise (except t=1)
    x_{t-1} = (1/√α_t) * (x_t - (1-α_t)/√(1-ᾱ_t) * ε_θ(x_t, t)) + √β_t * z
```

**Key formulas:**
- Mean: `μ_t = (1/√α_t) * (x_t - (1-α_t)/√(1-ᾱ_t) * ε_pred)`
- Variance: `β_t` (from scheduler)
- Add noise: `x_{t-1} = μ_t + √β_t * z`

---

## Phase 4: Training (Weeks 4-5)

### 4.1 Loss Functions (`diffusion/losses.py`)

**NoisePredictionLoss (most important):**
```python
def forward(self, predicted_noise, target_noise):
    return MSE(predicted_noise, target_noise)
```

**VarianceWeightedLoss (optional):**
```python
# Weight MSE by (1 - ᾱ_t) to emphasize harder timesteps
loss = MSE(predicted_noise, target_noise)
weights = 1 - alpha_cumprod
return (loss * weights).mean()
```

---

### 4.2 Training Loop (`training/trainer.py`)

**Each training step:**
1. Sample batch from data
2. Sample random timesteps t for each sample
3. Add noise: `x_t = √(ᾱ_t) * x + √(1-ᾱ_t) * ε`
4. Predict noise: `ε_pred = model(x_t, t)`
5. Compute loss: `L = ||ε - ε_pred||²`
6. Backprop and optimize

**Pseudo-code:**
```python
for epoch in range(num_epochs):
    for batch in dataloader:
        # Random timesteps
        t = torch.randint(0, num_timesteps, (batch_size,))

        # Random noise
        noise = torch.randn_like(batch)

        # Add noise to data
        x_t = forward_diffusion.add_noise(batch, t, noise)

        # Predict noise
        noise_pred = model(x_t, t)

        # Compute loss
        loss = loss_fn(noise_pred, noise)

        # Backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

---

## Phase 5: Testing & Debugging (Week 5)

### 5.1 Start with 2D Data

Use synthetic 2D datasets first:
- **Gaussian mixture**: Multiple Gaussians in 2D
- **Swiss roll**: 2D manifold in 3D space
- **Two moons**: Non-convex shapes
- **Spirals**: Challenging topology

**Why 2D?**
- Fast to train (100 epochs in seconds)
- Easy to visualize with scatter plots
- Debug convergence issues quickly

### 5.2 Debugging Checklist

```
✓ Scheduler
  - α_cumprod should start at 1, decrease to ~0
  - β_t should be small (1e-4 to 2e-2)

✓ Forward diffusion
  - At t=0: x_t ≈ x₀
  - At t=T: x_t ≈ pure noise
  - Interpolation should be smooth

✓ Model
  - Forward pass runs without errors
  - Output shape matches input shape
  - Time embedding affects output

✓ Training
  - Loss decreases over time
  - Loss at different timesteps has reasonable values
  - Model parameters are updating

✓ Sampling
  - Generated samples are not all the same
  - Samples should gradually denoise (noise → structure)
  - Final samples should match data distribution
```

---

## Phase 6: Extensions (Weeks 6+)

### 6.1 DDIM (`models/variants/ddim.py`)
- Faster sampling by skipping timesteps
- Deterministic sampling with η=0
- Much fewer iterations needed (~50 instead of 1000)

### 6.2 Guided Diffusion
- Conditional generation
- Classifier guidance or unconditional guidance
- Text-to-image (requires CLIP)

### 6.3 Image Editing
- DDIM inversion + editing
- Paint and inpaint

### 6.4 EDM (`models/variants/edm.py`)
- Continuous sigma parameterization
- Improved ODE solver (Heun's method)
- Better theoretical properties

---

## Implementation Tips

### 1. Start Simple
- Begin with small images (16x16 or 2D data)
- Small batch sizes (16-32)
- Few UNet blocks (2-3 per level)

### 2. Incremental Testing
- Test each component independently
- Don't train end-to-end until confident in pieces
- Use simple data (Gaussian) first

### 3. Hyperparameter Defaults
```python
# Good starting values
batch_size = 32
learning_rate = 1e-4
num_timesteps = 1000
num_epochs = 50  # for 2D data; 100+ for images
schedule = 'cosine'
```

### 4. Monitoring Training
```python
# Log these metrics
loss_per_step  # Should decrease
loss_by_timestep  # Different timesteps have different losses
sample_quality  # Visual inspection

# Use tensorboard or wandb
tensorboard --logdir logs/
```

### 5. Common Mistakes
- ❌ Forget to scale timestep embeddings
- ❌ Mix up sin/cos in positional encoding
- ❌ Incorrect α_cumprod indexing
- ❌ Not normalizing data to [-1, 1]
- ❌ Wrong order: model(x_t, t) not model(t, x_t)

---

## File Structure for Development

```
Start implementing:
1. diffusion/schedulers.py - LinearScheduler only first
2. diffusion/forward.py - add_noise only
3. models/unet.py - TimeEmbedding + ResidualBlock
4. models/variants/ddpm.py - forward + sample_step
5. training/trainer.py - train_epoch
6. Test on 2D Gaussian data

Then extend:
7. diffusion/schedulers.py - CosineScheduler
8. models/unet.py - AttentionBlock, full UNet
9. diffusion/losses.py - VarianceWeightedLoss
10. models/variants/ddim.py
```

---

## Resources & References

### Papers
- DDPM: https://arxiv.org/abs/2006.11239
- DDIM: https://arxiv.org/abs/2010.02502
- EDM: https://arxiv.org/abs/2206.00364
- Score-based models: https://arxiv.org/abs/1907.05600

### Implementations to Reference
- Diffusers (HuggingFace)
- OpenAI's guided-diffusion
- lucidrains/denoising-diffusion-pytorch

### Key Concepts to Review
- VAE basics (similar architecture)
- Transformer attention
- Positional encodings
- Noise scheduling in vision

---

## Common Questions

**Q: Why do we need noise schedules?**
A: Too much noise too fast destroys information. Schedules gradually add noise so the model can learn to reverse it.

**Q: Why predict noise instead of data?**
A: It's mathematically cleaner and empirically works better. Equivalent to predicting the score (gradient of log prob).

**Q: How many steps do we need for good samples?**
A: DDPM: 1000. DDIM: 20-50. EDM: 18-50. Fewer steps = faster but lower quality.

**Q: Can I use pre-trained encoders?**
A: For high-quality images, yes. But from scratch means training everything.

**Q: How long does training take?**
A: 2D data: seconds to minutes. CIFAR-10 (32x32): hours to days. ImageNet (256x256): days to weeks.

---

## Next Steps

1. Clone/create this structure
2. Implement Phase 1 (schedulers + forward diffusion)
3. Test on synthetic 2D data
4. Implement Phase 2 (UNet)
5. Implement Phase 3 (DDPM)
6. Train on 2D data and visualize
7. Validate on toy image datasets
8. Iterate and extend

Good luck!
