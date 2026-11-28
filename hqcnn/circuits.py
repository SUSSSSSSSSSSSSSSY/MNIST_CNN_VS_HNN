"""The parameterised quantum circuit U(phi, w) of Section 3.3.

Encoding: RY(phi_i) on every qubit. Then n_layers variational layers, each a Rot on every
qubit followed by CNOTs (chain, ring or all-to-all). With re-uploading, the RY encoding is
repeated before every layer after the first. Every circuit measures the joint probability
distribution of all qubits; <Z_i> = probs @ z_matrix(n).
"""
import numpy as np
import pennylane as qml


def entangler_pairs(n_qubits: int, entangler: str) -> list:
    """Ordered (control, target) pairs of one entangling layer."""
    chain = [(i, i + 1) for i in range(n_qubits - 1)]
    if entangler == "chain":
        return chain
    if entangler == "ring":
        return chain + ([(n_qubits - 1, 0)] if n_qubits > 2 else [])
    if entangler == "all":
        return [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]
    raise ValueError(f"unknown entangler {entangler!r}")


def apply_circuit(phi, weights, n_qubits: int, n_layers: int, entangler: str, reupload: bool) -> None:
    """Queue the gates. phi has shape (..., n_qubits); a leading batch axis is broadcast."""
    pairs = entangler_pairs(n_qubits, entangler)

    def encode():
        for i in range(n_qubits):
            qml.RY(phi[..., i], wires=i)

    encode()
    for layer in range(n_layers):
        if reupload and layer > 0:
            encode()
        for i in range(n_qubits):
            qml.Rot(weights[layer, i, 0], weights[layer, i, 1], weights[layer, i, 2], wires=i)
        for a, b in pairs:
            qml.CNOT(wires=[a, b])


def z_matrix(n_qubits: int) -> np.ndarray:
    """(2**n, n) matrix of Z eigenvalues; wire 0 is the most significant bit."""
    idx = np.arange(2 ** n_qubits)[:, None]
    bits = (idx >> (n_qubits - 1 - np.arange(n_qubits))[None, :]) & 1
    return (1 - 2 * bits).astype(np.int64)


def make_qnode(device, n_qubits: int, n_layers: int, entangler: str, reupload: bool,
               diff_method="backprop", shots=None, measurement: str = "probs"):
    """QNode (inputs, weights) -> probs over all wires, or a counts dict."""
    wires = list(range(n_qubits))

    def circuit(inputs, weights):
        apply_circuit(inputs, weights, n_qubits, n_layers, entangler, reupload)
        if measurement == "counts":
            return qml.counts(wires=wires)
        return qml.probs(wires=wires)

    qnode = qml.QNode(circuit, device, interface="auto", diff_method=diff_method)
    if shots is not None:
        qnode = qml.set_shots(qnode, shots=shots)
    return qnode


def _reference_qnode(n_qubits, n_layers, entangler, reupload):
    return make_qnode(qml.device("default.qubit", wires=n_qubits), n_qubits, n_layers, entangler,
                      reupload, diff_method=None)


def circuit_metrics(n_qubits: int, n_layers: int, entangler: str, reupload: bool) -> dict:
    """Logical gate counts and depth from qml.specs."""
    qnode = _reference_qnode(n_qubits, n_layers, entangler, reupload)
    res = qml.specs(qnode)(np.zeros(n_qubits), np.zeros((n_layers, n_qubits, 3))).resources
    counts = {name: int(res.gate_types.get(name, 0)) for name in ("RY", "Rot", "CNOT")}
    return {
        "gate_counts": counts,
        "n_1q": counts["RY"] + counts["Rot"],
        "n_2q": counts["CNOT"],
        "depth": int(res.depth),
        "n_measurements": n_qubits,
        "n_params": 3 * n_layers * n_qubits,
    }


def to_qasm(phi, weights, n_qubits: int, n_layers: int, entangler: str, reupload: bool) -> str:
    """OpenQASM 2.0 text of the circuit for one input vector."""
    qnode = _reference_qnode(n_qubits, n_layers, entangler, reupload)
    return qml.to_openqasm(qnode)(np.asarray(phi, dtype=float), np.asarray(weights, dtype=float))
