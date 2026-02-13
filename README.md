# CIFAR Evaluation Utilities

## Generate augmented CIFAR-100 data

Use `augment_cifar100.py` to apply data augmentation to the CIFAR-100 training split
and save the augmented tensors for later use.

```bash
python augment_cifar100.py \
  --data-root data \
  --output artifacts/cifar100_train_augmented.pt \
  --repeats 2
```

The output `.pt` file stores:
- `images`: tensor of shape `(N, 3, 32, 32)`
- `labels`: tensor of shape `(N,)`
- `meta`: dataset metadata (repeats, seed, sample count, shape)
# CIFAR-100 JAX Training

This repository includes a JAX/Flax training script for CIFAR-100 with a **self-attention layer** in the model backbone.

## Run

```bash
python train_cifar100_jax.py --epochs 3 --batch-size 128 --train-samples 50000
```

The script downloads CIFAR-100, trains the model, and prints epoch-wise and final test accuracy.
