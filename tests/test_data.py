import numpy as np
import torch

VAL_PER_CLASS = [592, 674, 596, 613, 584, 542, 592, 627, 585, 595]


def test_arrays(mnist_arrays):
    xtr, ytr, xte, yte = mnist_arrays
    assert xtr.shape == (60000, 28, 28) and xtr.dtype == np.uint8
    assert xte.shape == (10000, 28, 28) and yte.shape == (10000,)
    assert ytr.dtype == np.int64 and yte.dtype == np.int64


def test_stratified_counts_largest_remainder(mnist_arrays):
    from hqcnn.data import stratified_counts

    ytr = mnist_arrays[1]
    assert stratified_counts(ytr, 6000).tolist() == VAL_PER_CLASS
    assert stratified_counts(np.array([0, 0, 0, 1, 1, 2]), 3, n_classes=3).tolist() == [2, 1, 0]


def test_stratified_split(mnist_arrays):
    from hqcnn.data import stratified_split

    ytr = mnist_arrays[1]
    tr, va = stratified_split(ytr, 6000, seed=0)
    assert len(tr) == 54000 and len(va) == 6000
    assert np.all(np.diff(tr) > 0) and np.all(np.diff(va) > 0)
    assert len(np.intersect1d(tr, va)) == 0
    assert np.bincount(ytr[va], minlength=10).tolist() == VAL_PER_CLASS
    tr2, va2 = stratified_split(ytr, 6000, seed=0)
    assert np.array_equal(va, va2) and np.array_equal(tr, tr2)
    _, va3 = stratified_split(ytr, 6000, seed=1)
    assert not np.array_equal(va, va3)


def test_norm_stats(mnist_arrays):
    from hqcnn.data import norm_stats, stratified_split

    assert norm_stats(np.array([[0, 255]], dtype=np.uint8)) == (0.5, 0.5)
    xtr, ytr = mnist_arrays[0], mnist_arrays[1]
    tr, _ = stratified_split(ytr, 6000, seed=0)
    mean, std = norm_stats(xtr[tr])
    assert abs(mean - 0.1307) < 1e-3 and abs(std - 0.3081) < 1e-3
    assert isinstance(mean, float) and isinstance(std, float)


def test_hardware_subset(mnist_arrays):
    from hqcnn.data import hardware_subset

    yte = mnist_arrays[3]
    idx = hardware_subset(yte, 100, seed=1234)
    assert len(idx) == 1000 and len(np.unique(idx)) == 1000
    assert all(int(yte[i]) == k % 10 for k, i in enumerate(idx))
    assert np.bincount(yte[idx[:20]], minlength=10).tolist() == [2] * 10
    assert np.array_equal(idx, hardware_subset(yte, 100, seed=1234))
    assert not np.array_equal(idx, hardware_subset(yte, 100, seed=1))


def test_build_datasets(tiny_cfg):
    from hqcnn.data import build_datasets

    ds = build_datasets(tiny_cfg)
    assert len(ds["train"]) == 256 and len(ds["val"]) == 128 and len(ds["test"]) == 128
    assert len(ds["test_hw"]) == 1000 and len(ds["hw_indices"]) == 1000
    x, y = ds["train"].tensors
    assert x.shape == (256, 1, 28, 28) and x.dtype == torch.float32 and y.dtype == torch.int64
    assert abs(float(x.mean())) < 1e-4 and abs(float(x.std(unbiased=False)) - 1.0) < 1e-3
    assert np.bincount(y.numpy(), minlength=10).min() >= 20
    assert len(np.intersect1d(ds["train_indices"], ds["val_indices"])) == 0
    xh, yh = ds["test_hw"].tensors
    assert [int(v) for v in yh[:10]] == list(range(10))
    xt, _ = ds["test"].tensors
    assert abs(float(xt.mean())) < 0.2
