#!/usr/bin/env python3
"""Train a JAX/Flax model with a self-attention layer on CIFAR-100."""

from __future__ import annotations

import argparse
import pickle
import tarfile
import urllib.request
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from flax.training import train_state
from flax.core import FrozenDict

CIFAR100_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"


class ConvAttentionNet(nn.Module):
    num_classes: int = 100

    @nn.compact
    def __call__(self, x: jnp.ndarray, train: bool = True) -> jnp.ndarray:
        x = nn.Conv(features=64, kernel_size=(3, 3), strides=(1, 1), padding="SAME")(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))

        x = nn.Conv(features=128, kernel_size=(3, 3), strides=(1, 1), padding="SAME")(x)
        x = nn.BatchNorm(use_running_average=not train)(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))

        # Self-attention over spatial tokens.
        b, h, w, c = x.shape
        tokens = jnp.reshape(x, (b, h * w, c))
        residual = tokens
        tokens = nn.LayerNorm()(tokens)
        tokens = nn.SelfAttention(num_heads=4, qkv_features=c, out_features=c)(tokens)
        tokens = tokens + residual
        x = jnp.reshape(tokens, (b, h, w, c))

        x = jnp.mean(x, axis=(1, 2))
        x = nn.Dense(features=256)(x)
        x = nn.relu(x)
        x = nn.Dropout(rate=0.3)(x, deterministic=not train)
        x = nn.Dense(features=self.num_classes)(x)
        return x


def download_and_load_cifar100(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / "cifar-100-python.tar.gz"
    extracted_dir = data_dir / "cifar-100-python"

    if not archive_path.exists():
        print("Downloading CIFAR-100...")
        urllib.request.urlretrieve(CIFAR100_URL, archive_path)

    if not extracted_dir.exists():
        print("Extracting CIFAR-100...")
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=data_dir)

    def _load_pickle(path: Path):
        with path.open("rb") as f:
            return pickle.load(f, encoding="bytes")

    train_dict = _load_pickle(extracted_dir / "train")
    test_dict = _load_pickle(extracted_dir / "test")

    x_train = train_dict[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    y_train = np.array(train_dict[b"fine_labels"], dtype=np.int32)
    x_test = test_dict[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    y_test = np.array(test_dict[b"fine_labels"], dtype=np.int32)

    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    mean = x_train.mean(axis=(0, 1, 2), keepdims=True)
    std = x_train.std(axis=(0, 1, 2), keepdims=True) + 1e-6
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std
    return x_train, y_train, x_test, y_test


class TrainState(train_state.TrainState):
    batch_stats: FrozenDict


def create_state(rng, learning_rate: float, image_shape: tuple[int, int, int, int]) -> TrainState:
    model = ConvAttentionNet()
    params_rng, dropout_rng = jax.random.split(rng)
    variables = model.init({"params": params_rng, "dropout": dropout_rng}, jnp.ones(image_shape), train=True)
    tx = optax.adamw(learning_rate=learning_rate, weight_decay=1e-4)
    return TrainState.create(
        apply_fn=model.apply,
        params=variables["params"],
        tx=tx,
        batch_stats=variables["batch_stats"],
    )


@jax.jit
def train_step(state, images, labels, rng):
    def loss_fn(params):
        variables = {"params": params, "batch_stats": state.batch_stats}
        logits, updates = state.apply_fn(
            variables,
            images,
            train=True,
            rngs={"dropout": rng},
            mutable=["batch_stats"],
        )
        labels_one_hot = jax.nn.one_hot(labels, 100)
        loss = optax.softmax_cross_entropy(logits=logits, labels=labels_one_hot).mean()
        return loss, (logits, updates)

    (loss, (logits, updates)), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grads)
    state = state.replace(batch_stats=updates["batch_stats"])
    acc = jnp.mean(jnp.argmax(logits, axis=-1) == labels)
    return state, loss, acc


@jax.jit
def eval_step(state, images, labels):
    logits = state.apply_fn(
        {"params": state.params, "batch_stats": state.batch_stats},
        images,
        train=False,
    )
    acc = jnp.mean(jnp.argmax(logits, axis=-1) == labels)
    return acc


def iterate_minibatches(x, y, batch_size, shuffle=True, rng=None):
    n = x.shape[0]
    idx = np.arange(n)
    if shuffle:
        assert rng is not None
        rng.shuffle(idx)
    for start in range(0, n - batch_size + 1, batch_size):
        excerpt = idx[start : start + batch_size]
        yield x[excerpt], y[excerpt]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-samples", type=int, default=50000, help="Use smaller subset for quick runs")
    args = parser.parse_args()

    np_rng = np.random.default_rng(args.seed)
    x_train, y_train, x_test, y_test = download_and_load_cifar100(Path("data"))

    if args.train_samples < x_train.shape[0]:
        x_train = x_train[: args.train_samples]
        y_train = y_train[: args.train_samples]

    rng = jax.random.PRNGKey(args.seed)
    state = create_state(rng, args.learning_rate, (1, 32, 32, 3))

    for epoch in range(1, args.epochs + 1):
        losses = []
        accs = []
        for images, labels in iterate_minibatches(x_train, y_train, args.batch_size, shuffle=True, rng=np_rng):
            rng, step_rng = jax.random.split(rng)
            state, loss, acc = train_step(state, images, labels, step_rng)
            losses.append(float(loss))
            accs.append(float(acc))

        test_accs = []
        for images, labels in iterate_minibatches(x_test, y_test, args.batch_size, shuffle=False):
            test_accs.append(float(eval_step(state, images, labels)))

        print(
            f"Epoch {epoch}/{args.epochs} - train_loss: {np.mean(losses):.4f} "
            f"train_acc: {np.mean(accs):.4f} test_acc: {np.mean(test_accs):.4f}"
        )

    final_test_acc = np.mean(
        [float(eval_step(state, images, labels)) for images, labels in iterate_minibatches(x_test, y_test, args.batch_size, shuffle=False)]
    )
    print(f"Final Test Accuracy: {final_test_acc * 100:.2f}%")


if __name__ == "__main__":
    main()
