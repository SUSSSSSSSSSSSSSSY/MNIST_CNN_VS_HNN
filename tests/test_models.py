import math

import numpy as np
import pennylane as qml
import pytest
import torch

import refsim
from conftest import TINY

FULL_COUNTS = {
    "hybrid": {"total": 26794, "classical": 26722, "quantum": 72, "trainable": 26794},
    "B0": {"total": 26794, "classical": 26794, "quantum": 0, "trainable": 26794},
    "B1": {"total": 26794, "classical": 26722, "quantum": 72, "trainable": 26722},
    "B2": {"total": 26722, "classical": 26722, "quantum": 0, "trainable": 26722},
}


def _cfg(**over):
    from hqcnn.config import load_config

    return load_config(None, overrides=over)


@pytest.mark.parametrize("variant", ["hybrid", "B0", "B1", "B2"])
def test_parameter_counts_section_3_2(variant):
    from hqcnn.models import build_model, count_parameters

    torch.manual_seed(0)
    model = build_model(_cfg(), variant)
    assert count_parameters(model) == FULL_COUNTS[variant]
    n = lambda mod: sum(p.numel() for p in mod.parameters())
    e = model.encoder
    assert (n(e.conv1), n(e.conv2), n(e.fc1), n(e.fc2), n(model.head)) == (80, 1168, 25120, 264, 90)
    x = torch.randn(3, 1, 28, 28)
    model.eval()
    out = model(x)
    assert out.shape == (3, 10) and torch.isfinite(out).all()
    f = model.features(x)
    assert f.shape == (3, 8) and f.dtype == torch.float32 and float(f.abs().max()) <= 1.0 + 1e-6


def test_tiny_counts_follow_n_qubits():
    from hqcnn.config import load_config
    from hqcnn.models import build_model, count_parameters

    model = build_model(load_config(TINY), "hybrid")
    assert count_parameters(model) == {"total": 26562, "classical": 26550, "quantum": 12, "trainable": 26562}


def test_quantum_init_ranges_and_b1_frozen():
    from hqcnn.models import build_model

    torch.manual_seed(0)
    small = build_model(_cfg(), "hybrid").middle.weights
    assert small.shape == (3, 8, 3) and float(small.abs().max()) <= 0.1 and small.requires_grad
    uni = build_model(_cfg(**{"model.quantum_init": "uniform"}), "hybrid").middle.weights
    assert float(uni.min()) >= 0.0 and float(uni.max()) <= 2 * math.pi and float(uni.max()) > 1.0
    b1 = build_model(_cfg(), "B1")
    assert not b1.middle.weights.requires_grad and float(b1.middle.weights.max()) > 1.0
    assert b1.quantum_parameters() == []
    hy = build_model(_cfg(), "hybrid")
    assert len(hy.quantum_parameters()) == 1 and hy.quantum_parameters()[0] is hy.middle.weights
    ids = {id(p) for p in hy.classical_parameters()}
    assert id(hy.middle.weights) not in ids and len(ids) == len(list(hy.parameters())) - 1


def test_hybrid_gradients_reach_encoder_and_circuit():
    from hqcnn.models import build_model

    torch.manual_seed(0)
    model = build_model(_cfg(), "hybrid")
    x = torch.randn(4, 1, 28, 28)
    loss = torch.nn.functional.cross_entropy(model(x), torch.tensor([0, 1, 2, 3]))
    loss.backward()
    assert float(model.encoder.fc2.weight.grad.abs().sum()) > 0
    assert float(model.middle.weights.grad.abs().sum()) > 0


def test_features_match_reference_path():
    from hqcnn.models import angle_map, build_model

    torch.manual_seed(1)
    model = build_model(_cfg(**{"model.n_qubits": 3, "model.n_layers": 2, "model.quantum_init": "uniform"}), "hybrid")
    model.eval()
    x = torch.randn(2, 1, 28, 28)
    with torch.no_grad():
        phi = angle_map(model.encoder(x))
        assert torch.allclose(phi, math.pi * torch.tanh(model.encoder(x)))
        f = model.features(x).double().numpy()
    w = model.middle.weights.detach().double().numpy()
    for b in range(2):
        assert np.allclose(f[b], refsim.expvals(phi[b].double().numpy(), w, 3, 2), atol=1e-5)


def test_b2_and_b0_middles():
    from hqcnn.models import build_model

    torch.manual_seed(0)
    x = torch.randn(2, 1, 28, 28)
    b2 = build_model(_cfg(), "B2").eval()
    with torch.no_grad():
        assert torch.allclose(b2.features(x), torch.tanh(b2.encoder(x)))
    b0 = build_model(_cfg(), "B0").eval()
    lin = [m for m in b0.middle.modules() if isinstance(m, torch.nn.Linear)]
    assert len(lin) == 1 and (lin[0].in_features, lin[0].out_features) == (8, 8)


def test_parameter_shift_backend_matches_backprop():
    from hqcnn.models import QuantumLayer

    torch.manual_seed(0)
    layer = QuantumLayer(3, 2, "chain", False, "uniform")
    phi = torch.rand(2, 3) * 2 - 1
    with torch.no_grad():
        ref = layer(phi).clone()
    layer.set_backend(qml.device("default.mixed", wires=3), "parameter-shift")
    out = layer(phi.clone().requires_grad_(True))
    assert out.shape == (2, 3) and out.dtype == torch.float32
    assert torch.allclose(out.detach(), ref, atol=1e-5)
    out.sum().backward()
    assert float(layer.weights.grad.abs().sum()) > 0
    assert layer.probs(phi).shape == (2, 8)
