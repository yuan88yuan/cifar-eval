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
