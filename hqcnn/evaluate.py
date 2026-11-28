"""Quantum feature evaluation on (noisy) simulators: M0 raw, M1 readout-mitigated, M2 = M1 + ZNE."""
import numpy as np
import pennylane as qml
import torch

from .circuits import make_qnode, z_matrix
from .noise import mitigate_readout


def _np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def expectations(phi, weights, *, n_qubits, n_layers, entangler, reupload, device, mode="M0",
                 readout_errors=None, shots=None, scale_factors=(1, 3, 5)) -> np.ndarray:
    """<Z_i> for every row of phi, shape (B, n_qubits)."""
    if mode not in ("M0", "M1", "M2"):
        raise ValueError(f"unknown mode {mode!r}")
    if mode in ("M1", "M2") and readout_errors is None:
        raise ValueError(f"{mode} needs readout_errors")
    phi = np.atleast_2d(_np(phi))
    w = _np(weights)
    qnode = make_qnode(device, n_qubits, n_layers, entangler, reupload, diff_method=None, shots=shots)
    if mode == "M2":
        qnode = qml.noise.mitigate_with_zne(qnode, scale_factors=list(scale_factors),
                                            folding=qml.noise.fold_global,
                                            extrapolate=qml.noise.richardson_extrapolate)
    if mode != "M2" and shots is None and len(phi) > 1:
        probs = np.asarray(qnode(phi, w)).reshape(len(phi), -1)
    else:
        probs = np.stack([np.asarray(qnode(p, w)).reshape(-1) for p in phi])
    z = probs @ z_matrix(n_qubits)
    if mode in ("M1", "M2"):
        z = mitigate_readout(z, readout_errors)
    return z


def sample_counts(phi, weights, *, n_qubits, n_layers, entangler, reupload, device, shots) -> list:
    """Raw measurement counts (bitstring -> count) for every row of phi."""
    phi = np.atleast_2d(_np(phi))
    w = _np(weights)
    qnode = make_qnode(device, n_qubits, n_layers, entangler, reupload, diff_method=None, shots=shots,
                       measurement="counts")
    return [{str(k): int(v) for k, v in dict(qnode(p, w)).items()} for p in phi]
