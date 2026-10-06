"""
PyTorch Modules integrating PennyLane Variational Quantum Circuits:
  1. PureQuantumVQC: Pure quantum model (0 skip connections, linear readout head).
  2. HybridResidualHQNN: Hybrid quantum-classical model with residual feature fusion.
"""

import torch
import torch.nn as nn
from src.qml_circuit import create_qnode


class PureQuantumVQC(nn.Module):
    """
    Pure Quantum Classifier:
    Forces the classification decision to be learned entirely in the quantum Hilbert space.
    Architecture:
      Input (4) -> Quantum Circuit (10 observables) -> Linear Readout (10 -> 4) -> Softmax
    Parameters: 36 quantum + 44 linear readout = 80 total parameters.
    """
    def __init__(self, n_qubits=4, n_layers=3, num_classes=4, feature_map_type="zz", device_name="default.qubit"):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.num_classes = num_classes
        self.circuit = create_qnode(
            n_qubits=n_qubits,
            n_layers=n_layers,
            feature_map_type=feature_map_type,
            device_name=device_name
        )
        
        # 36 trainable rotation parameters (L=3, 4 qubits, 3 angles)
        self.quantum_weights = nn.Parameter(
            torch.randn(n_layers, 1, n_qubits, 3, dtype=torch.float32) * 0.1
        )
        
        # 4 single-qubit + 6 two-qubit correlations = 10 observables
        self.n_quantum_features = n_qubits + (n_qubits * (n_qubits - 1)) // 2
        
        # Linear projection directly from quantum expectation values to class logits
        self.readout = nn.Linear(self.n_quantum_features, num_classes)

    def forward(self, x):
        q_raw = self.circuit(x, self.quantum_weights)
        q_out = torch.stack(q_raw, dim=-1).float()
        logits = self.readout(q_out)
        return logits


class HybridResidualHQNN(nn.Module):
    """
    Hybrid Quantum-Classical Neural Network (HQNN):
    Fuses classical representation coordinates with quantum entanglement observables.
    Architecture:
      Input (4) -> [Input (4) || Quantum Observables (10)] -> MLP (14 -> 16 -> 4) -> Softmax
    Parameters: 36 quantum + 308 classical head = 344 total parameters.
    """
    def __init__(self, n_qubits=4, n_layers=3, num_classes=4, feature_map_type="zz", device_name="default.qubit"):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.num_classes = num_classes
        self.circuit = create_qnode(
            n_qubits=n_qubits,
            n_layers=n_layers,
            feature_map_type=feature_map_type,
            device_name=device_name
        )
        
        self.quantum_weights = nn.Parameter(
            torch.randn(n_layers, 1, n_qubits, 3, dtype=torch.float32) * 0.1
        )
        
        self.n_quantum_features = n_qubits + (n_qubits * (n_qubits - 1)) // 2
        hybrid_in_features = n_qubits + self.n_quantum_features  # 4 + 10 = 14
        
        self.head = nn.Sequential(
            nn.Linear(hybrid_in_features, 16),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(16, num_classes)
        )

    def forward(self, x):
        q_raw = self.circuit(x, self.quantum_weights)
        q_out = torch.stack(q_raw, dim=-1).float()
        
        # Residual fusion
        hybrid_features = torch.cat([x, q_out], dim=-1)
        logits = self.head(hybrid_features)
        return logits
