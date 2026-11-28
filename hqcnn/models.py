"""Encoder, quantum layer, hybrid network and the classical baselines B0-B2 (Sections 3 and 6)."""
import math

import pennylane as qml
import torch
from torch import nn

from .circuits import make_qnode, z_matrix


class Encoder(nn.Module):
    """Conv(1->8) - pool - Conv(8->16) - pool - Linear(784->hidden) - Linear(hidden->n_out)."""

    def __init__(self, n_out: int, hidden: int = 32, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.fc1 = nn.Linear(16 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, n_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = nn.functional.max_pool2d(torch.relu(self.conv1(x)), 2)
        x = nn.functional.max_pool2d(torch.relu(self.conv2(x)), 2)
        x = self.dropout(torch.relu(self.fc1(x.flatten(1))))
        return self.fc2(x)


def angle_map(z):
    """Bounded rotation angles phi = pi * tanh(z)."""
    return math.pi * torch.tanh(z)


class QuantumLayer(nn.Module):
    """PQC returning <Z_i> for every qubit, computed from the joint probabilities."""

    def __init__(self, n_qubits: int, n_layers: int, entangler: str = "chain", reupload: bool = False,
                 init: str = "small", device_name: str = "default.qubit", diff_method="backprop"):
        super().__init__()
        self.n_qubits, self.n_layers = n_qubits, n_layers
        self.entangler, self.reupload = entangler, reupload
        w = torch.rand(n_layers, n_qubits, 3)
        w = w * 0.2 - 0.1 if init == "small" else w * (2 * math.pi)
        self.weights = nn.Parameter(w)
        self.register_buffer("zmat", torch.tensor(z_matrix(n_qubits), dtype=torch.float32), persistent=False)
        self.set_backend(qml.device(device_name, wires=n_qubits), diff_method)

    def set_backend(self, device, diff_method, shots=None) -> None:
        """Switch simulator, differentiation method and shots; the weights are kept."""
        self.diff_method, self.shots = diff_method, shots
        self.qnode = make_qnode(device, self.n_qubits, self.n_layers, self.entangler, self.reupload,
                                diff_method=diff_method, shots=shots)
        # parameter-shift cannot differentiate broadcast tapes, and shots are sampled per image
        self._broadcast = diff_method in ("backprop", "adjoint", None) and shots is None

    def probs(self, phi):
        phi = phi.unsqueeze(0) if phi.dim() == 1 else phi
        if self._broadcast and phi.shape[0] > 1:
            out = self.qnode(phi, self.weights)
        else:
            out = torch.stack([torch.as_tensor(self.qnode(p, self.weights)) for p in phi])
        return out.reshape(phi.shape[0], -1)

    def forward(self, phi):
        return self.probs(phi).to(torch.float32) @ self.zmat


class HybridNet(nn.Module):
    """encoder -> (angle map -> middle) -> head; the middle block depends on the variant."""

    def __init__(self, model_cfg: dict, quantum_cfg: dict, variant: str):
        super().__init__()
        n = model_cfg["n_qubits"]
        self.variant = variant
        self.encoder = Encoder(n, model_cfg["encoder_hidden"], model_cfg["dropout"])
        if variant in ("hybrid", "B1"):
            init = "uniform" if variant == "B1" else model_cfg["quantum_init"]
            self.middle = QuantumLayer(n, model_cfg["n_layers"], model_cfg["entangler"], model_cfg["reupload"],
                                       init, quantum_cfg["device"], quantum_cfg["diff_method"])
            if variant == "B1":
                self.middle.weights.requires_grad_(False)
        elif variant == "B0":
            self.middle = nn.Sequential(nn.Linear(n, n), nn.Tanh())
        elif variant == "B2":
            self.middle = nn.Tanh()
        else:
            raise ValueError(f"unknown variant {variant!r}")
        self.head = nn.Linear(n, 10)

    @property
    def is_quantum(self) -> bool:
        return isinstance(self.middle, QuantumLayer)

    def angles(self, x):
        return angle_map(self.encoder(x))

    def features(self, x):
        if self.variant == "B2":
            return torch.tanh(self.encoder(x))
        return self.middle(self.angles(x))

    def forward(self, x):
        return self.head(self.features(x))

    def quantum_parameters(self) -> list:
        if self.is_quantum and self.middle.weights.requires_grad:
            return [self.middle.weights]
        return []

    def classical_parameters(self) -> list:
        skip = id(self.middle.weights) if self.is_quantum else None
        return [p for p in self.parameters() if id(p) != skip]


def build_model(cfg: dict, variant: str) -> HybridNet:
    return HybridNet(cfg["model"], cfg["quantum"], variant)


def count_parameters(model: HybridNet) -> dict:
    total = sum(p.numel() for p in model.parameters())
    quantum = model.middle.weights.numel() if model.is_quantum else 0
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "classical": total - quantum, "quantum": quantum, "trainable": trainable}
