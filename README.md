# CIFAR-100 JAX Training

This repository includes a JAX/Flax training script for CIFAR-100 with a **self-attention layer** in the model backbone.

## Run

```bash
python train_cifar100_jax.py --epochs 3 --batch-size 128 --train-samples 50000
```

The script downloads CIFAR-100, trains the model, and prints epoch-wise and final test accuracy.
