"""Calibration snapshots, qubit layouts, the PennyLane noise model and readout mitigation (Sections 7 and 9).

A layout maps logical wire i to physical qubit layout[i]. Noise parameters come from the
physical qubit (or physical link for a CNOT); the simulator itself only has len(layout) wires.
"""
import numpy as np
import pennylane as qml
import torch
import yaml

from .circuits import entangler_pairs
from .config import resolve_path

QUBIT_KEYS = ("t1", "t2", "error_1q", "readout_p01", "readout_p10")


def load_calibration(path) -> dict:
    with open(resolve_path(path), encoding="utf-8") as f:
        calib = yaml.safe_load(f)
    qubits = calib.get("qubits", [])
    if len(qubits) != calib.get("n_qubits"):
        raise ValueError("calibration: len(qubits) != n_qubits")
    for i, q in enumerate(qubits):
        missing = [k for k in QUBIT_KEYS if k not in q]
        if missing:
            raise ValueError(f"calibration: qubit {i} lacks {missing}")
        if q["t2"] > 2 * q["t1"]:
            raise ValueError(f"calibration: qubit {i} has t2 > 2*t1, which is unphysical")
    for e in calib.get("edges", []):
        if "qubits" not in e or "error_2q" not in e:
            raise ValueError("calibration: every edge needs 'qubits' and 'error_2q'")
    return calib


def edge_error(calib: dict, a: int, b: int):
    for e in calib["edges"]:
        if sorted(e["qubits"]) == sorted([a, b]):
            return float(e["error_2q"])
    return None


def readout_errors(calib: dict, layout) -> np.ndarray:
    """(n, 2) rows [P(read 1 | 0), P(read 0 | 1)] for the layout's qubits."""
    q = calib["qubits"]
    return np.array([[q[p]["readout_p01"], q[p]["readout_p10"]] for p in layout], dtype=float)


def _readout_mean(calib, p):
    q = calib["qubits"][p]
    return (q["readout_p01"] + q["readout_p10"]) / 2


def layout_cost(calib: dict, layout) -> float:
    """Combined 2q error along the path plus mean readout error of its qubits."""
    links = sum(edge_error(calib, layout[i], layout[i + 1]) for i in range(len(layout) - 1))
    return float(links + sum(_readout_mean(calib, p) for p in layout))


def candidate_layouts(calib: dict, n_qubits: int) -> list:
    """Every simple path of n_qubits physical qubits, once each, sorted by (cost, path)."""
    adj = {i: set() for i in range(calib["n_qubits"])}
    for e in calib["edges"]:
        a, b = e["qubits"]
        adj[a].add(b)
        adj[b].add(a)
    paths = []

    def extend(path):
        if len(path) == n_qubits:
            if path[0] < path[-1]:
                paths.append(tuple(path))
            return
        for nxt in sorted(adj[path[-1]]):
            if nxt not in path:
                extend(path + [nxt])

    for start in sorted(adj):
        extend([start])
    return sorted(paths, key=lambda p: (layout_cost(calib, p), p))


def choose_layout(calib: dict, n_qubits: int) -> tuple:
    layouts = candidate_layouts(calib, n_qubits)
    if not layouts:
        raise ValueError(f"the coupling map has no path of {n_qubits} connected qubits")
    return layouts[0]


def swaps_needed(calib: dict, layout, entangler: str) -> int:
    """Logical CNOT pairs whose physical qubits are not coupled (each would need SWAPs)."""
    return sum(edge_error(calib, layout[a], layout[b]) is None
               for a, b in entangler_pairs(len(layout), entangler))


def esp(calib: dict, layout, n_layers: int, entangler: str, reupload: bool) -> float:
    """Estimated success probability: product of (1 - error) over gates and measurements."""
    q = calib["qubits"]
    n = len(layout)
    n_encodings = n_layers if reupload else 1
    value = 1.0
    for p in layout:
        value *= (1 - q[p]["error_1q"]) ** (n_encodings + n_layers)  # RY gates + Rot gates
        value *= 1 - _readout_mean(calib, p)
    for a, b in entangler_pairs(n, entangler):
        e = edge_error(calib, layout[a], layout[b])
        if e is None:
            raise ValueError("ESP undefined: the entangler needs SWAPs on this layout")
        value *= (1 - e) ** n_layers
    return float(value)


def _readout_kraus(e0: float, e1: float) -> list:
    return [np.sqrt(1 - e0) * np.array([[1, 0], [0, 0]]), np.sqrt(e0) * np.array([[0, 0], [1, 0]]),
            np.sqrt(1 - e1) * np.array([[0, 0], [0, 1]]), np.sqrt(e1) * np.array([[0, 1], [0, 0]])]


def build_noise_model(calib: dict, layout, channels, extra_cnot=None) -> qml.NoiseModel:
    channels = set(channels)
    extra = dict(extra_cnot or {})
    q = calib["qubits"]
    tg1, tg2 = calib["gate_time_1q"], calib["gate_time_2q"]

    def one_qubit_noise(op, **kwargs):
        for w in op.wires:
            p = q[layout[int(w)]]
            if "depol_1q" in channels:
                qml.DepolarizingChannel(p["error_1q"], wires=w)
            if "thermal" in channels:
                qml.ThermalRelaxationError(0.0, p["t1"], p["t2"], tg1, wires=w)

    def cnot_noise(op, **kwargs):
        a, b = (int(w) for w in op.wires)
        err = edge_error(calib, layout[a], layout[b])
        if err is None:
            raise ValueError(f"CNOT between physical qubits {layout[a]} and {layout[b]} is not on the "
                             "coupling map; it would need SWAPs (Section 7.2)")
        extra_p = next((p for k, p in extra.items() if {a, b} == {k, k + 1}), None)
        for w in op.wires:
            p = q[layout[int(w)]]
            if "depol_2q" in channels:
                qml.DepolarizingChannel(err, wires=w)
            if "thermal" in channels:
                qml.ThermalRelaxationError(0.0, p["t1"], p["t2"], tg2, wires=w)
            if extra_p is not None:
                qml.DepolarizingChannel(extra_p, wires=w)

    def readout_noise(mp, **kwargs):
        for w in mp.wires:
            p = q[layout[int(w)]]
            qml.QubitChannel(_readout_kraus(p["readout_p01"], p["readout_p10"]), wires=w)

    model_map = {qml.noise.op_eq(qml.CNOT): cnot_noise}
    if channels & {"depol_1q", "thermal"}:
        model_map[qml.noise.op_in([qml.RY, qml.Rot])] = one_qubit_noise
    meas_map = None
    if "readout" in channels:
        meas_map = {qml.noise.meas_eq(qml.probs) | qml.noise.meas_eq(qml.counts): readout_noise}
    return qml.NoiseModel(model_map, meas_map=meas_map)


def noisy_device(calib: dict, layout, channels, extra_cnot=None, seed=None):
    """default.mixed with the calibration's noise attached (noise after any gate folding)."""
    dev = qml.device("default.mixed", wires=len(layout), seed=seed)
    if not channels and not extra_cnot:
        return dev
    return qml.add_noise(dev, build_noise_model(calib, layout, channels, extra_cnot))


def mitigate_readout(z, errors):
    """Invert <Z>_meas = (e1 - e0) + <Z> (1 - e0 - e1) per qubit (M1)."""
    e = np.asarray(errors, dtype=float)
    offset, scale = e[:, 1] - e[:, 0], 1 - e[:, 0] - e[:, 1]
    if isinstance(z, torch.Tensor):
        return (z - torch.as_tensor(offset, dtype=z.dtype)) / torch.as_tensor(scale, dtype=z.dtype)
    return (np.asarray(z) - offset) / scale


def expvals_from_counts(counts: dict, n_qubits: int) -> np.ndarray:
    total = sum(counts.values())
    z = np.zeros(n_qubits)
    for key, c in counts.items():
        z += c * np.array([1 - 2 * int(ch) for ch in str(key)])
    return z / total
