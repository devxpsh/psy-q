"""
PennyLane Parameterized Quantum Circuits for Mental Health Severity Classification.

Features:
  - Supports ZZFeatureMap (entangling non-linear phase interactions) and ZFeatureMap (separable ablation).
  - Implements Data Re-uploading across L variational layers.
  - Variational Ansatz: StronglyEntanglingLayers with universal single-qubit rotations and entanglers.
  - Quantum Observables: Local Pauli-Z expectations ⟨Z_i⟩ and two-body entanglement correlations ⟨Z_i Z_j⟩.
"""

import logging
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import pennylane as qml

logger = logging.getLogger(__name__)


def create_qnode(n_qubits=4, n_layers=3, feature_map_type="zz", device_name="default.qubit"):
    """
    Constructs and returns a PennyLane QNode supporting batched PyTorch backprop differentiation.
    
    Args:
        n_qubits (int): Number of qubits (wires).
        n_layers (int): Number of variational layers (with data re-uploading).
        feature_map_type (str): 'zz' (entangled) or 'z' (separable ablation).
        device_name (str): PennyLane simulator backend ('default.qubit').
    """
    dev = qml.device(device_name, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        # inputs shape: (batch_size, n_qubits)
        # weights shape: (n_layers, 1, n_qubits, 3)
        for l in range(n_layers):
            # Data Re-uploading: Amplitude rotation on [0, pi]
            for i in range(n_qubits):
                qml.RY(inputs[..., i], wires=i)

            if feature_map_type == "zz":
                # Entangling phase interactions between adjacent qubits
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                    phase = inputs[..., i] * inputs[..., i + 1]
                    qml.RZ(phase, wires=i + 1)
                    qml.CNOT(wires=[i, i + 1])
            elif feature_map_type == "z":
                # Purely separable single-qubit phase rotation (Phase 5 ablation)
                for i in range(n_qubits):
                    qml.RZ(inputs[..., i], wires=i)

            # Variational unitary layer
            qml.StronglyEntanglingLayers(weights[l:l + 1], wires=range(n_qubits))

        # Quantum Observables:
        # 1. Single-qubit Pauli-Z expectations (n_qubits values)
        obs = [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        # 2. Two-qubit correlation observables (n_qubits * (n_qubits - 1) / 2 values)
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                obs.append(qml.expval(qml.PauliZ(i) @ qml.PauliZ(j)))

        return obs

    return circuit


def save_circuit_diagram(n_qubits=4, feature_map_type="zz", save_path=None):
    """Draws and exports a publication-grade circuit diagram using matplotlib."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def single_pass(x, w):
        for i in range(n_qubits):
            qml.RY(x[i], wires=i)
        if feature_map_type == "zz":
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
                qml.RZ(x[i] * x[i + 1], wires=i + 1)
                qml.CNOT(wires=[i, i + 1])
        qml.StronglyEntanglingLayers(w, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    fig, ax = qml.draw_mpl(single_pass)(torch.zeros(n_qubits), torch.zeros((1, n_qubits, 3)))
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close()
        logger.info(f"Saved quantum circuit diagram to: {save_path}")
