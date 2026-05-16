#!/bin/bash

set -e

GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Diffusion Model Training${NC}"
echo -e "${BLUE}========================================${NC}\n"

EPOCHS=${1:-}
BATCH_SIZE=${2:-}

echo -e "${GREEN}Configuration:${NC}"
python -c "from config.config import get_config; c = get_config(); print(f'  Model: {c.model_name}'); print(f'  Scheduler: {c.scheduler_type}'); print(f'  Dataset: {c.dataset_name}'); print(f'  Image Size: {c.image_size}'); print(f'  Batch Size: {c.batch_size}'); print(f'  Epochs: {c.num_epochs}'); print(f'  Learning Rate: {c.learning_rate}')"

if [ ! -z "$EPOCHS" ]; then
    echo -e "${YELLOW}Overriding epochs to: $EPOCHS${NC}"
fi
if [ ! -z "$BATCH_SIZE" ]; then
    echo -e "${YELLOW}Overriding batch_size to: $BATCH_SIZE${NC}"
fi

echo -e "${GREEN}Starting training...${NC}\n"

python train.py

echo -e "${GREEN}Training finished!${NC}"
