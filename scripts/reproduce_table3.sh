#!/bin/bash
# Reproduce Table III (SAC+H-EARS vs SAC baseline), 5 seeds, Ant-v5 and Hopper-v5
set -e
SEEDS=(12345 22345 32345 42345 52345)
for seed in "${SEEDS[@]}"; do
    echo "=== SAC  Ant-v5  seed=$seed ==="
    python train.py --env ant --algo sac --seed $seed
    echo "=== SAC  Hopper-v5  seed=$seed ==="
    python train.py --env hopper --algo sac --seed $seed
done
echo "All runs complete. View results with: tensorboard --logdir logs/"
