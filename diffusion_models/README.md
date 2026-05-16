# Diffusion Models from Scratch


```bash
python main.py --config configs/config_default.yaml --mode train
```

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

