import itertools

import numpy as np
import pennylane as qml
import pytest
import torch
import yaml

import refsim
from conftest import ROOT

CAL_A = ROOT / "configs" / "calibration" / "synthetic_a.yaml"


@pytest.fixture
def cal():
    from hqcnn.noise import load_calibration

    return load_calibration(CAL_A)


def _ro(c, q):
    return (c["qubits"][q]["readout_p01"] + c["qubits"][q]["readout_p10"]) / 2


def _e2(c, a, b):
    for e in c["edges"]:
        if sorted(e["qubits"]) == sorted([a, b]):
            return e["error_2q"]
    return None


def test_load_calibration_and_validation(cal, tmp_path):
    from hqcnn.noise import load_calibration

    assert cal["n_qubits"] == 12 and len(cal["qubits"]) == 12 and len(cal["edges"]) == 11 and cal["synthetic"] is True
    bad = yaml.safe_load(CAL_A.read_text())
    bad["qubits"][0]["t2"] = 3 * bad["qubits"][0]["t1"]
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError):
        load_calibration(p)


@pytest.mark.parametrize("n,first,cost", [(8, (0, 1, 2, 3, 4, 5, 6, 7), 0.27524), (4, (5, 6, 7, 8), 0.116655)])
def test_layouts(cal, n, first, cost):
    from hqcnn.noise import candidate_layouts, choose_layout, layout_cost

    lays = candidate_layouts(cal, n)
    assert len(lays) == 12 - n + 1
    assert lays[0] == first and choose_layout(cal, n) == first
    assert layout_cost(cal, first) == pytest.approx(cost, abs=1e-6)
    brute = sorted((sum(_e2(cal, l[i], l[i + 1]) for i in range(n - 1)) + sum(_ro(cal, q) for q in l), l)
                   for l in (tuple(range(s, s + n)) for s in range(12 - n + 1)))
    assert [l for _, l in brute] == lays
    assert all(isinstance(l, tuple) for l in lays)


def test_swaps_needed(cal):
    from hqcnn.noise import swaps_needed

    lay = tuple(range(8))
    assert swaps_needed(cal, lay, "chain") == 0
    assert swaps_needed(cal, lay, "ring") == 1
    assert swaps_needed(cal, lay, "all") == 21


@pytest.mark.parametrize("reupload", [False, True])
def test_esp(cal, reupload):
    from hqcnn.noise import esp

    lay = tuple(range(8))
    n_ry = 3 if reupload else 1
    expected = 1.0
    for q in lay:
        expected *= (1 - cal["qubits"][q]["error_1q"]) ** (n_ry + 3) * (1 - _ro(cal, q))
    for i in range(7):
        expected *= (1 - _e2(cal, i, i + 1)) ** 3
    assert esp(cal, lay, 3, "chain", reupload) == pytest.approx(expected, rel=1e-12)


def test_readout_errors_and_mitigation(cal):
    from hqcnn.noise import mitigate_readout, readout_errors

    lay = (5, 6, 7)
    e = readout_errors(cal, lay)
    assert e.shape == (3, 2)
    assert e[0].tolist() == [cal["qubits"][5]["readout_p01"], cal["qubits"][5]["readout_p10"]]
    z = np.array([[0.3, -0.7, 0.9]])
    zm = (e[:, 1] - e[:, 0]) + z * (1 - e[:, 0] - e[:, 1])
    assert np.allclose(mitigate_readout(zm, e), z)
    assert torch.allclose(mitigate_readout(torch.tensor(zm), e), torch.tensor(z))


def test_expvals_from_counts():
    from hqcnn.noise import expvals_from_counts

    assert expvals_from_counts({"10": 3, "00": 1}, 2).tolist() == [-0.5, 1.0]


def _setup(n=3, L=2, seed=3):
    rng = np.random.default_rng(seed)
    return rng.uniform(-3, 3, (2, n)), rng.uniform(-np.pi, np.pi, (L, n, 3))


def _ideal(phi, w, n, L):
    return np.array([refsim.expvals(p, w, n, L) for p in phi])


def test_no_channels_equals_ideal_and_readout_is_affine(cal):
    from hqcnn.evaluate import expectations
    from hqcnn.noise import noisy_device, readout_errors

    lay = (5, 6, 7)
    phi, w = _setup()
    ideal = _ideal(phi, w, 3, 2)
    kw = dict(n_qubits=3, n_layers=2, entangler="chain", reupload=False)
    clean = expectations(phi, w, device=noisy_device(cal, lay, []), mode="M0", **kw)
    assert np.allclose(clean, ideal, atol=1e-8)
    e = readout_errors(cal, lay)
    ro = expectations(phi, w, device=noisy_device(cal, lay, ["readout"]), mode="M0", **kw)
    assert np.allclose(ro, (e[:, 1] - e[:, 0]) + ideal * (1 - e[:, 0] - e[:, 1]), atol=1e-8)
    m1 = expectations(phi, w, device=noisy_device(cal, lay, ["readout"]), mode="M1", readout_errors=e, **kw)
    assert np.allclose(m1, ideal, atol=1e-8)


def test_zne_reduces_error(cal):
    from hqcnn.evaluate import expectations
    from hqcnn.noise import noisy_device, readout_errors

    lay = (2, 3, 4)  # includes the poor 2-3 link
    phi, w = _setup(seed=4)
    ideal = _ideal(phi, w, 3, 2)
    dev = noisy_device(cal, lay, ["readout", "depol_1q", "depol_2q", "thermal"])
    kw = dict(n_qubits=3, n_layers=2, entangler="chain", reupload=False, readout_errors=readout_errors(cal, lay))
    m0 = expectations(phi, w, device=dev, mode="M0", **kw)
    m2 = expectations(phi, w, device=dev, mode="M2", scale_factors=(1, 3, 5), **kw)
    assert np.abs(m0 - ideal).mean() > 0.01
    assert np.abs(m2 - ideal).mean() < 0.5 * np.abs(m0 - ideal).mean()


def test_shots_estimates_are_close(cal):
    from hqcnn.evaluate import expectations
    from hqcnn.noise import noisy_device

    phi, w = _setup()
    kw = dict(n_qubits=3, n_layers=2, entangler="chain", reupload=False, mode="M0")
    exact = expectations(phi, w, device=noisy_device(cal, (5, 6, 7), ["depol_2q"]), **kw)
    est = expectations(phi, w, device=noisy_device(cal, (5, 6, 7), ["depol_2q"], seed=0), shots=20000, **kw)
    assert np.abs(est - exact).max() < 0.05 and not np.allclose(est, exact, atol=1e-6)


def _device_ops(dev, phi, w, n, L):
    from hqcnn.circuits import make_qnode

    q = make_qnode(dev, n, L, "chain", False, diff_method=None)
    tape = qml.workflow.construct_batch(q, level="device")(phi[0], w)[0][0]
    return [op.name for op in tape.operations]


def test_channel_placement(cal):
    from hqcnn.noise import noisy_device

    n, L = 3, 2
    phi, w = _setup()
    ops = _device_ops(noisy_device(cal, (5, 6, 7), ["depol_2q"]), phi, w, n, L)
    assert ops.count("DepolarizingChannel") == 2 * 2 * L
    ops = _device_ops(noisy_device(cal, (5, 6, 7), ["depol_1q", "thermal"]), phi, w, n, L)
    n1q = n + n * L
    assert ops.count("DepolarizingChannel") == n1q and ops.count("ThermalRelaxationError") == n1q + 2 * 2 * L
    ops = _device_ops(noisy_device(cal, (5, 6, 7), [], extra_cnot={1: 0.02}), phi, w, n, L)
    assert ops.count("DepolarizingChannel") == 2 * L
    ops = _device_ops(noisy_device(cal, (5, 6, 7), ["readout"]), phi, w, n, L)
    assert ops.count("QubitChannel") == n


def test_non_adjacent_cnot_raises(cal):
    from hqcnn.circuits import make_qnode
    from hqcnn.noise import noisy_device

    phi, w = _setup()
    q = make_qnode(noisy_device(cal, (5, 6, 7), ["depol_2q"]), 3, 2, "ring", False, diff_method=None)
    with pytest.raises(ValueError):
        q(phi[0], w)
