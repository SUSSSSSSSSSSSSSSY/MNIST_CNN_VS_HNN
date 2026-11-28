"""Harness check: proves the test helpers agree with PennyLane before any hqcnn code exists.

Run from the project root:  .venv/Scripts/python.exe tests/harness_check.py
"""
import math
import pathlib
import sys
import warnings

import numpy as np
import pennylane as qml
import scipy.stats as st

warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import refsim  # noqa: E402


def pl_expvals(phi, w, n, L, ent, reupload):
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def c():
        for i in range(n):
            qml.RY(phi[i], wires=i)
        for layer in range(L):
            if reupload and layer > 0:
                for i in range(n):
                    qml.RY(phi[i], wires=i)
            for i in range(n):
                qml.Rot(*w[layer, i], wires=i)
            for a, b in refsim.pairs(n, ent):
                qml.CNOT(wires=[a, b])
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    return np.array(c())


rng = np.random.default_rng(0)
for ent in ("chain", "ring", "all"):
    for reupload in (False, True):
        n, L = 3, 2
        phi = rng.uniform(-3, 3, n)
        w = rng.uniform(-np.pi, np.pi, (L, n, 3))
        a = refsim.expvals(phi, w, n, L, ent, reupload)
        b = pl_expvals(phi, w, n, L, ent, reupload)
        assert np.allclose(a, b, atol=1e-10), (ent, reupload, a, b)

# counts bit order: wire 0 is the leftmost character
dev = qml.device("default.mixed", wires=3, seed=1)


@qml.set_shots(20)
@qml.qnode(dev)
def flip0():
    qml.PauliX(0)
    return qml.counts(wires=range(3))


assert dict(flip0()) == {"100": 20}, flip0()

# statistics reference values used by tests/test_metrics.py
z = st.norm.ppf(0.975)
assert abs(z - 1.959963984540054) < 1e-12
assert abs(st.binomtest(2, 12, 0.5).pvalue - 0.03857421875) < 1e-12
assert abs(st.binomtest(3, 3, 0.5).pvalue - 0.25) < 1e-12
p, n = 0.9, 100
d = 1 + z * z / n
centre = (p + z * z / (2 * n)) / d
half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
assert abs(centre - half - 0.8256343384950865) < 1e-12 and abs(centre + half - 0.9447708629393249) < 1e-12

# MNIST files used by the tests are present
root = pathlib.Path(__file__).resolve().parents[1]
for f in ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"):
    assert (root / "data" / f).exists(), f
print("harness ok")
