# Diffusion Model Training Framework

A clean, extensible framework for training multiple types of diffusion models (DDPM, DDIM) with automatic test data evaluation.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure (edit config/config.py if needed)

# 3. Train
./scripts/train.sh

# 4. Evaluate
./scripts/evaluate.sh
```

## Project Structure

```
diffusion_models/
├── config/config.py          ← All settings
├── src/
│   ├── model.py              ← Scheduler implementations
│   ├── dataset.py            ← Data loading
│   ├── trainer.py            ← Training loop
│   ├── evaluator.py          ← Evaluation metrics
│   └── utils.py              ← Helpers
├── scripts/
│   ├── train.sh              ← Training script
│   ├── evaluate.sh           ← Evaluation script
│   └── clean.sh              ← Cleanup script
└── README.md                 ← This file
```

## Configuration

All settings in `config/config.py`:

```python
# Model
config.model_name = "google/ddpm-cifar10-32"
config.scheduler_type = "ddpm"  # or "ddim"

# Data
config.dataset_name = "huggan/smithsonian_butterflies_subset"
config.image_size = 64
config.test_split = "validation"

# Training
config.batch_size = 16
config.num_epochs = 100
config.learning_rate = 1e-4

# Evaluation
config.eval_every_n_steps = 1000
```

## Usage Examples

### Default Training
```bash
./scripts/train.sh
```

### Train with DDIM
```bash
# Edit config/config.py
config.scheduler_type = "ddim"
./scripts/train.sh
```

### Evaluate
```bash
./scripts/evaluate.sh                    # Latest checkpoint
./scripts/evaluate.sh checkpoint_step_5000.pt  # Specific checkpoint
```

### Clean Up
```bash
./scripts/clean.sh  # Remove checkpoints and evaluations
```

## Features

✅ Multiple schedulers (DDPM, DDIM)
✅ Train/test split support
✅ Automatic evaluation during training
✅ Evaluation reports saved to `evaluations/`
✅ Clean, extensible architecture
✅ Easy configuration

## Output

### Checkpoints
Saved to `checkpoints/` directory with format: `checkpoint_step_*.pt`

### Evaluation Reports
Saved to `evaluations/` directory with format: `report_*.txt`

## Extending

### Add New Scheduler
1. Create wrapper in `src/model.py`
2. Register in `DiffusionModel.SCHEDULERS`
3. Use in config: `config.scheduler_type = "new"`

### Add Custom Metrics
1. Add method to `DiffusionEvaluator` in `src/evaluator.py`
2. Call in `evaluate_model()` function
