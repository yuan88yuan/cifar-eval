"""Generate and persist an augmented CIFAR-100 dataset for later reuse.

This script downloads CIFAR-100 training data, applies standard image augmentations,
and saves the augmented tensors + labels as a .pt artifact.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def build_transform() -> transforms.Compose:
    """Return the augmentation pipeline used for CIFAR-100."""
    return transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
        ]
    )


def generate_augmented_dataset(
    data_root: Path,
    output_path: Path,
    repeats: int,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> None:
    """Create augmented samples and save them to disk.

    Each original image is transformed `repeats` times to create a larger augmented
    training set.
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")

    torch.manual_seed(seed)

    dataset = datasets.CIFAR100(
        root=str(data_root),
        train=True,
        download=True,
        transform=build_transform(),
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    images_parts: list[torch.Tensor] = []
    labels_parts: list[torch.Tensor] = []

    for _ in range(repeats):
        for images, labels in loader:
            images_parts.append(images)
            labels_parts.append(labels)

    images_tensor = torch.cat(images_parts, dim=0)
    labels_tensor = torch.cat(labels_parts, dim=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "images": images_tensor,
            "labels": labels_tensor,
            "meta": {
                "dataset": "CIFAR100",
                "split": "train",
                "repeats": repeats,
                "seed": seed,
                "num_samples": int(labels_tensor.shape[0]),
                "shape": tuple(images_tensor.shape),
            },
        },
        output_path,
    )

    print(f"Saved augmented CIFAR-100 dataset to: {output_path}")
    print(f"Images shape: {tuple(images_tensor.shape)}")
    print(f"Labels shape: {tuple(labels_tensor.shape)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/cifar100_train_augmented.pt"),
        help="Path to save augmented dataset artifact.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="How many augmented versions to generate per source image.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_augmented_dataset(
        data_root=args.data_root,
        output_path=args.output,
        repeats=args.repeats,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
