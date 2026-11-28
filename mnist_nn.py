"""A small classical neural network (multilayer perceptron) for MNIST, in pure NumPy.

Default architecture: 784 -> 128 (ReLU) -> 10 (softmax), trained with
mini-batch SGD + momentum on softmax cross-entropy loss.

Usage:
    python mnist_nn.py                       # train with defaults
    python mnist_nn.py --epochs 5 --hidden 256 128 --lr 0.05

The MNIST files (~11 MB) are downloaded once into ./data and reused afterwards.
Trained weights are saved to mnist_mlp.npz.
"""
import argparse
import gzip
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


# ----------------------------------------------------------------------------- data

def download(filename: str) -> Path:
    """Fetch one MNIST file into DATA_DIR (skipped if already present)."""
    path = DATA_DIR / filename
    if path.exists():
        return path
    DATA_DIR.mkdir(exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    for base in MIRRORS:
        try:
            print(f"Downloading {base}{filename}")
            with urllib.request.urlopen(base + filename, timeout=60) as resp:
                tmp.write_bytes(resp.read())
            tmp.replace(path)  # only a complete download gets the real name
            return path
        except OSError as err:
            print(f"  failed: {err}")
    raise RuntimeError(f"Could not download {filename} from any mirror")


def read_idx(path: Path, expected_magic: int) -> np.ndarray:
    """Parse a gzipped IDX file (the MNIST binary format) into a uint8 array."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic = int.from_bytes(raw[:4], "big")
    if magic != expected_magic:
        raise ValueError(f"{path.name}: bad magic number {magic:#x}")
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist():
    """Return (x_train, y_train, x_test, y_test); images flattened to 784 floats in [0, 1]."""
    paths = {key: download(name) for key, name in FILES.items()}
    x_train = read_idx(paths["train_images"], 0x803).reshape(-1, 784).astype(np.float32) / 255.0
    y_train = read_idx(paths["train_labels"], 0x801).astype(np.int64)
    x_test = read_idx(paths["test_images"], 0x803).reshape(-1, 784).astype(np.float32) / 255.0
    y_test = read_idx(paths["test_labels"], 0x801).astype(np.int64)
    return x_train, y_train, x_test, y_test


# ---------------------------------------------------------------------------- model

class MLP:
    """Fully connected network: ReLU on every hidden layer, raw logits on the output."""

    def __init__(self, sizes, rng):
        # He initialisation keeps activations at a stable scale through ReLU layers.
        self.W = [(rng.standard_normal((m, n)) * np.sqrt(2.0 / m)).astype(np.float32)
                  for m, n in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(n, dtype=np.float32) for n in sizes[1:]]

    def params(self):
        return self.W + self.b

    def forward(self, x):
        """Return the activations of every layer; the last entry holds the logits."""
        acts = [x]
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            acts.append(z if i == last else np.maximum(z, 0.0))
        return acts

    def backward(self, acts, dlogits):
        """Backpropagate dLoss/dlogits; returns gradients in the same order as params()."""
        n_layers = len(self.W)
        dW, db = [None] * n_layers, [None] * n_layers
        delta = dlogits
        for i in reversed(range(n_layers)):
            dW[i] = acts[i].T @ delta
            db[i] = delta.sum(axis=0)
            if i > 0:  # through the weights, then through the previous layer's ReLU
                delta = (delta @ self.W[i].T) * (acts[i] > 0)
        return dW + db

    def predict(self, x, batch_size=2048):
        return np.concatenate([self.forward(x[i:i + batch_size])[-1].argmax(axis=1)
                               for i in range(0, len(x), batch_size)])


def softmax_cross_entropy(logits, labels):
    """Mean cross-entropy loss and its gradient with respect to the logits."""
    shifted = logits - logits.max(axis=1, keepdims=True)  # numerical stability
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    n = len(labels)
    loss = -log_probs[np.arange(n), labels].mean()
    grad = np.exp(log_probs)
    grad[np.arange(n), labels] -= 1.0
    return loss, grad / n


def accuracy(model, x, y):
    return float((model.predict(x) == y).mean())


# ------------------------------------------------------------------------- training

def train(args):
    rng = np.random.default_rng(args.seed)
    x_train, y_train, x_test, y_test = load_mnist()

    # Hold out the last 5,000 training images for validation; the test set is used once.
    x_val, y_val = x_train[-5000:], y_train[-5000:]
    x_train, y_train = x_train[:-5000], y_train[:-5000]

    sizes = [784, *args.hidden, 10]
    model = MLP(sizes, rng)
    velocity = [np.zeros_like(p) for p in model.params()]
    n_params = sum(p.size for p in model.params())
    print(f"Network {' -> '.join(map(str, sizes))}  ({n_params:,} parameters)")
    print(f"Train {len(x_train):,} | val {len(x_val):,} | test {len(x_test):,}\n")

    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        perm = rng.permutation(len(x_train))
        total_loss, total_correct = 0.0, 0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb, yb = x_train[idx], y_train[idx]

            acts = model.forward(xb)
            loss, dlogits = softmax_cross_entropy(acts[-1], yb)
            grads = model.backward(acts, dlogits)

            for p, g, v in zip(model.params(), grads, velocity):  # SGD with momentum
                v *= args.momentum
                v -= args.lr * g
                p += v

            total_loss += loss * len(idx)
            total_correct += int((acts[-1].argmax(axis=1) == yb).sum())

        print(f"epoch {epoch:2d}  loss {total_loss / len(x_train):.4f}  "
              f"train acc {total_correct / len(x_train):.4f}  "
              f"val acc {accuracy(model, x_val, y_val):.4f}  "
              f"({time.perf_counter() - start:.1f}s)")

    print(f"\nTest accuracy: {accuracy(model, x_test, y_test):.4f}")
    out = ROOT / "mnist_mlp.npz"
    np.savez(out, sizes=np.array(sizes),
             **{f"W{i}": W for i, W in enumerate(model.W)},
             **{f"b{i}": b for i, b in enumerate(model.b)})
    print(f"Saved weights to {out.name}")


def main():
    parser = argparse.ArgumentParser(description="Train a small MLP on MNIST with NumPy.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--hidden", type=int, nargs="+", default=[128],
                        help="hidden layer sizes, e.g. --hidden 256 128")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
