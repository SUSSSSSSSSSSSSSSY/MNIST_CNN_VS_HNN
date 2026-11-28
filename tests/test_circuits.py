import numpy as np
import pennylane as qml
import pytest
import torch

import refsim


def test_entangler_pairs():
    from hqcnn.circuits import entangler_pairs

    assert entangler_pairs(4, "chain") == [(0, 1), (1, 2), (2, 3)]
    assert entangler_pairs(4, "ring") == [(0, 1), (1, 2), (2, 3), (3, 0)]
    assert entangler_pairs(4, "all") == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    assert entangler_pairs(2, "ring") == [(0, 1)]


def test_z_matrix_wire0_is_most_significant():
    from hqcnn.circuits import z_matrix

    assert np.array_equal(z_matrix(2), np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]))
    assert z_matrix(8).shape == (256, 8)


@pytest.mark.parametrize("entangler,reupload,ry,cnot", [
    ("chain", False, 8, 21), ("ring", False, 8, 24), ("all", False, 8, 84), ("chain", True, 24, 21),
])
def test_circuit_metrics(entangler, reupload, ry, cnot):
    from hqcnn.circuits import circuit_metrics

    m = circuit_metrics(8, 3, entangler, reupload)
    assert m["gate_counts"] == {"RY": ry, "Rot": 24, "CNOT": cnot}
    assert m["n_1q"] == ry + 24 and m["n_2q"] == cnot
    assert m["n_measurements"] == 8 and m["n_params"] == 72
    if entangler == "chain" and not reupload:
        assert m["depth"] == 15


@pytest.mark.parametrize("entangler", ["chain", "ring", "all"])
@pytest.mark.parametrize("reupload", [False, True])
def test_qnode_matches_reference(entangler, reupload):
    from hqcnn.circuits import make_qnode, z_matrix

    n, L = 3, 2
    rng = np.random.default_rng(5)
    phi = rng.uniform(-3, 3, (2, n))
    w = rng.uniform(-np.pi, np.pi, (L, n, 3))
    q = make_qnode(qml.device("default.qubit", wires=n), n, L, entangler, reupload, diff_method="backprop")
    probs = np.asarray(q(torch.tensor(phi), torch.tensor(w)))
    assert probs.shape == (2, 2 ** n)
    z = probs @ z_matrix(n)
    for b in range(2):
        assert np.allclose(z[b], refsim.expvals(phi[b], w, n, L, entangler, reupload), atol=1e-6)


def test_qasm_export():
    from hqcnn.circuits import to_qasm

    rng = np.random.default_rng(0)
    q = to_qasm(rng.uniform(-1, 1, 8), rng.uniform(-0.1, 0.1, (3, 8, 3)), 8, 3, "chain", False)
    assert q.startswith("OPENQASM 2.0;")
    assert sum(line.startswith("cx ") for line in q.splitlines()) == 21
