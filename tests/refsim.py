"""Independent NumPy statevector reference for the HQCNN circuit (Section 3.3).

Conventions (PennyLane's): wire 0 is the most significant bit of a basis index,
Rot(a, b, c) = RZ(c) @ RY(b) @ RZ(a), RY(t) = [[cos t/2, -sin t/2], [sin t/2, cos t/2]].
"""
import numpy as np


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(t):
    return np.array([[np.exp(-0.5j * t), 0], [0, np.exp(0.5j * t)]], dtype=complex)


def rot(a, b, c):
    return rz(c) @ ry(b) @ rz(a)


def pairs(n, entangler):
    chain = [(i, i + 1) for i in range(n - 1)]
    if entangler == "chain":
        return chain
    if entangler == "ring":
        return chain + ([(n - 1, 0)] if n > 2 else [])
    if entangler == "all":
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    raise ValueError(entangler)


def _apply_1q(state, u, wire, n):
    psi = state.reshape([2] * n)
    psi = np.moveaxis(np.tensordot(u, psi, axes=([1], [wire])), 0, wire)
    return psi.reshape(-1)


def _apply_cnot(state, control, target, n):
    idx = np.arange(2 ** n)
    cbit = (idx >> (n - 1 - control)) & 1
    src = np.where(cbit == 1, idx ^ (1 << (n - 1 - target)), idx)
    return state[src]


def expvals(phi, weights, n, n_layers, entangler="chain", reupload=False):
    """<Z_i> for one input vector phi (n,) and weights (n_layers, n, 3)."""
    state = np.zeros(2 ** n, dtype=complex)
    state[0] = 1.0

    def encode(s):
        for i in range(n):
            s = _apply_1q(s, ry(phi[i]), i, n)
        return s

    state = encode(state)
    for layer in range(n_layers):
        if reupload and layer > 0:
            state = encode(state)
        for i in range(n):
            state = _apply_1q(state, rot(*weights[layer, i]), i, n)
        for a, b in pairs(n, entangler):
            state = _apply_cnot(state, a, b, n)
    probs = np.abs(state) ** 2
    idx = np.arange(2 ** n)
    return np.array([np.sum(probs * (1 - 2 * ((idx >> (n - 1 - i)) & 1))) for i in range(n)])
