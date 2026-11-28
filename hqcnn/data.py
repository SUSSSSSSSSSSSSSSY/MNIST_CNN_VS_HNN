"""MNIST loading, stratified splits, standardisation and the hardware evaluation subset (Section 2)."""
import gzip
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from .config import resolve_path

MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", 0x803),
    "train_labels": ("train-labels-idx1-ubyte.gz", 0x801),
    "test_images": ("t10k-images-idx3-ubyte.gz", 0x803),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", 0x801),
}


def _download(data_dir: Path, filename: str) -> Path:
    path = data_dir / filename
    if path.exists():
        return path
    data_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    for base in MIRRORS:
        try:
            print(f"Downloading {base}{filename}")
            with urllib.request.urlopen(base + filename, timeout=60) as resp:
                tmp.write_bytes(resp.read())
            tmp.replace(path)
            return path
        except OSError as err:
            print(f"  failed: {err}")
    raise RuntimeError(f"Could not download {filename} from any mirror")


def _read_idx(path: Path, expected_magic: int) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic = int.from_bytes(raw[:4], "big")
    if magic != expected_magic:
        raise ValueError(f"{path.name}: bad magic number {magic:#x}")
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist_arrays(data_dir):
    """Return (x_train, y_train, x_test, y_test): uint8 images (N, 28, 28), int64 labels."""
    data_dir = resolve_path(data_dir)
    arrays = {key: _read_idx(_download(data_dir, name), magic) for key, (name, magic) in FILES.items()}
    return (arrays["train_images"], arrays["train_labels"].astype(np.int64),
            arrays["test_images"], arrays["test_labels"].astype(np.int64))


def stratified_counts(labels, n: int, n_classes: int = 10) -> np.ndarray:
    """Per-class counts summing to n, by largest remainder (ties go to the lower class)."""
    share = np.bincount(np.asarray(labels), minlength=n_classes) / len(labels)
    quota = n * share
    counts = np.floor(quota).astype(int)
    order = np.argsort(-(quota - counts), kind="stable")
    counts[order[: n - counts.sum()]] += 1
    return counts


def stratified_sample(labels, n: int, seed: int) -> np.ndarray:
    """Sorted indices of a class-stratified random sample of size n."""
    labels = np.asarray(labels)
    counts = stratified_counts(labels, n)
    rng = np.random.default_rng(seed)
    picks = [rng.permutation(np.flatnonzero(labels == c))[:counts[c]] for c in range(len(counts))]
    return np.sort(np.concatenate(picks))


def stratified_split(labels, val_size: int, seed: int):
    """(train_idx, val_idx), both sorted; validation is a stratified sample."""
    val = stratified_sample(labels, val_size, seed)
    train = np.setdiff1d(np.arange(len(labels)), val)
    return train, val


def norm_stats(x_uint8) -> tuple:
    x = np.asarray(x_uint8, dtype=np.float64) / 255.0
    return float(x.mean()), float(x.std())


def hardware_subset(labels, per_class: int, seed: int) -> np.ndarray:
    """per_class test images of every digit, interleaved so that position k has class k % 10."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    picks = [rng.choice(np.flatnonzero(labels == c), size=per_class, replace=False) for c in range(10)]
    return np.stack(picks, axis=1).reshape(-1)


def _tensors(x_uint8, y, mean, std):
    x = (torch.from_numpy(np.asarray(x_uint8, dtype=np.float32)) / 255.0 - mean) / std
    return TensorDataset(x.unsqueeze(1).contiguous(), torch.from_numpy(np.asarray(y, dtype=np.int64)))


def build_datasets(cfg: dict) -> dict:
    d = cfg["data"]
    xtr, ytr, xte, yte = load_mnist_arrays(d["dir"])
    tr, va = stratified_split(ytr, d["val_size"], d["split_seed"])
    if d["train_limit"] is not None:
        tr = tr[stratified_sample(ytr[tr], d["train_limit"], d["split_seed"])]
    if d["val_limit"] is not None:
        va = va[stratified_sample(ytr[va], d["val_limit"], d["split_seed"])]
    te = np.arange(len(yte))
    if d["test_limit"] is not None:
        te = stratified_sample(yte, d["test_limit"], d["split_seed"])
    hw = hardware_subset(yte, d["hw_subset_per_class"], d["hw_subset_seed"])
    mean, std = norm_stats(xtr[tr])
    return {
        "train": _tensors(xtr[tr], ytr[tr], mean, std),
        "val": _tensors(xtr[va], ytr[va], mean, std),
        "test": _tensors(xte[te], yte[te], mean, std),
        "test_hw": _tensors(xte[hw], yte[hw], mean, std),
        "hw_indices": hw,
        "train_indices": tr,
        "val_indices": va,
        "test_indices": te,
        "mean": mean,
        "std": std,
    }
