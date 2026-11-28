import math

import numpy as np
import pytest

Z = 1.959963984540054


def test_accuracy_confusion_f1_per_class():
    from hqcnn import metrics as m

    yt = np.array([0, 0, 1, 1, 2, 2, 2, 3])
    yp = np.array([0, 1, 1, 1, 2, 0, 2, 2])
    assert m.accuracy(yt, yp) == pytest.approx(0.625)
    cm = m.confusion_matrix(yt, yp, n_classes=4)
    assert cm.tolist() == [[1, 1, 0, 0], [0, 2, 0, 0], [1, 0, 2, 0], [0, 0, 1, 0]]
    assert m.macro_f1(yt, yp, n_classes=4) == pytest.approx(0.4916666666666667)
    pc = m.per_class_accuracy(yt, yp, n_classes=5)
    assert pc[:4] == pytest.approx([0.5, 1.0, 2 / 3, 0.0]) and math.isnan(pc[4])
    assert m.macro_f1(yt, yp, n_classes=10) == pytest.approx(0.4916666666666667)


def test_nll_and_ece():
    from hqcnn import metrics as m

    p = np.array([[0.9, 0.1], [0.62, 0.38], [0.3, 0.7], [0.55, 0.45]])
    y = np.array([0, 1, 1, 0])
    assert m.nll(p, y) == pytest.approx(-(math.log(0.9) + math.log(0.38) + math.log(0.7) + math.log(0.55)) / 4)
    assert m.ece(p, y, n_bins=15) == pytest.approx(0.3675)
    assert m.ece(np.array([[1.0, 0.0]]), np.array([0])) == pytest.approx(0.0)
    assert m.nll(np.array([[1.0, 0.0]]), np.array([1])) == pytest.approx(-math.log(1e-12))


def test_wilson_interval():
    from hqcnn import metrics as m

    lo, hi = m.wilson_interval(90, 100)
    assert (lo, hi) == pytest.approx((0.8256343384950865, 0.9447708629393249))
    assert m.wilson_interval(0, 10) == pytest.approx((0.0, 0.2775327998628892))
    assert m.wilson_interval(10, 10)[1] == pytest.approx(1.0)


def test_mcnemar():
    from hqcnn import metrics as m

    y = np.zeros(14, dtype=int)
    a = np.array([0] * 10 + [1] * 2 + [0, 1])   # a correct where 0
    b = np.array([1] * 10 + [0] * 2 + [0, 1])
    r = m.mcnemar(y, a, b)
    assert (r["b"], r["c"]) == (10, 2)
    assert r["p_value"] == pytest.approx(0.03857421875)
    assert m.mcnemar(y, a, a)["p_value"] == 1.0


def test_paired_diff_ci():
    from hqcnn import metrics as m

    ca = np.array([1, 1, 1, 0, 0, 0, 1, 0, 1, 1], dtype=bool)
    cb = np.array([1, 1, 1, 1, 1, 1, 0, 0, 1, 1], dtype=bool)
    diff, lo, hi = m.paired_diff_ci(ca, cb)
    half = Z * math.sqrt(4 - 4 / 10) / 10
    assert diff == pytest.approx(0.2)
    assert (lo, hi) == pytest.approx((0.2 - half, 0.2 + half))
