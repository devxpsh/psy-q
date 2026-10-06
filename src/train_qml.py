"""
Training and Evaluation Pipeline for Quantum Models (Pure VQC & Hybrid HQNN).

Tracks:
  - Loss convergence (Train vs. Val Cross-Entropy)
  - Validation Accuracy & Macro-F1
  - Barren Plateau Gradient Variance: Var[∇_θ L] across quantum weights per epoch
  - Test set generalization, confusion matrices, and latency

Outputs:
  - models/pure_quantum_vqc_best.pt
  - models/hybrid_qml_best.pt
  - results/figures/qml_loss_and_gradient_variance.png
  - results/figures/confusion_matrix_pure_qml.png
  - results/figures/confusion_matrix_qml.png
  - results/figures/quantum_circuit.png
  - results/qml_vqc_metrics.json
"""

import time
import json
import logging
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from src.config import (
    DATA_PROCESSED_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    ID2LABEL_4CLASS
)
from src.qml_circuit import save_circuit_diagram
from src.hybrid_model import PureQuantumVQC, HybridResidualHQNN

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def compute_metrics(y_true, y_pred):
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    per_class_p, per_class_r, per_class_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p), 4),
        "macro_recall": round(float(r), 4),
        "macro_f1": round(float(f1), 4),
        "per_class_f1": [round(float(s), 4) for s in per_class_f1],
        "confusion_matrix": cm
    }


def train_single_model(model, model_name, train_loader, val_loader, epochs=15, lr=0.03):
    """Trains a quantum model while recording loss, validation F1, and quantum gradient variance."""
    logger.info(f"--- Training {model_name} ({epochs} epochs, lr={lr}) ---")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.001)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_f1": [],
        "val_acc": [],
        "grad_variance": []  # Tracks Var[∇_θ L] on quantum variational parameters
    }

    best_val_f1 = 0.0
    best_weights = None
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        batch_grad_vars = []

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()

            # Record gradient variance across quantum parameter tensors
            if model.quantum_weights.grad is not None:
                g_var = torch.var(model.quantum_weights.grad).item()
                batch_grad_vars.append(g_var)

            optimizer.step()
            running_loss += loss.item() * len(batch_y)

        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)
        avg_grad_var = float(np.mean(batch_grad_vars)) if batch_grad_vars else 0.0

        # Validation
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                val_loss += loss.item() * len(batch_y)
                preds = torch.argmax(logits, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(batch_y.numpy())

        val_loss /= len(val_loader.dataset)
        val_acc = accuracy_score(val_targets, val_preds)
        _, _, val_f1, _ = precision_recall_fscore_support(val_targets, val_preds, average="macro", zero_division=0)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_f1"].append(round(val_f1, 4))
        history["val_acc"].append(round(val_acc, 4))
        history["grad_variance"].append(avg_grad_var)

        epoch_time = time.time() - epoch_start
        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} ({epoch_time:.2f}s) | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val F1: {val_f1:.4f} | Grad Var: {avg_grad_var:.6f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    total_time = time.time() - start_time
    logger.info(f"Training for {model_name} completed in {total_time:.2f}s (Best Val F1: {best_val_f1:.4f}).")
    model.load_state_dict(best_weights)
    return model, history, total_time


def evaluate_model(model, test_loader):
    """Evaluates model on test loader and records latency."""
    model.eval()
    test_preds, test_targets = [], []
    t0 = time.time()
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            logits = model(batch_x)
            preds = torch.argmax(logits, dim=1)
            test_preds.extend(preds.cpu().numpy())
            test_targets.extend(batch_y.numpy())
    latency_ms = ((time.time() - t0) / len(test_targets)) * 1000.0
    metrics = compute_metrics(test_targets, test_preds)
    metrics["inference_latency_ms"] = round(latency_ms, 4)
    return metrics, test_preds, test_targets


def run_quantum_pipeline():
    logger.info("Initializing Phase 4 Quantum Pipeline (Pure VQC & Hybrid Residual HQNN)...")
    data = np.load(DATA_PROCESSED_DIR / "features_pca4.npz")
    
    # Feature range: [0, pi]
    X_train = torch.tensor(data["X_train_scaled"], dtype=torch.float32)
    y_train = torch.tensor(data["y_train"], dtype=torch.long)
    X_val = torch.tensor(data["X_val_scaled"], dtype=torch.float32)
    y_val = torch.tensor(data["y_val"], dtype=torch.long)
    X_test = torch.tensor(data["X_test_scaled"], dtype=torch.float32)
    y_test = torch.tensor(data["y_test"], dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=64, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=64, shuffle=False)

    class_names = [ID2LABEL_4CLASS[i] for i in range(len(ID2LABEL_4CLASS))]

    # 1. Train Pure Quantum VQC (Zero skip-connections, linear readout)
    pure_model = PureQuantumVQC(n_qubits=4, n_layers=3, num_classes=4, feature_map_type="zz")
    pure_q_params = pure_model.quantum_weights.numel()
    pure_c_params = sum(p.numel() for p in pure_model.readout.parameters())
    pure_total_params = pure_q_params + pure_c_params
    logger.info(f"PureQuantumVQC: {pure_q_params} quantum + {pure_c_params} linear = {pure_total_params} total params.")

    pure_model, pure_hist, pure_train_time = train_single_model(
        pure_model, "PureQuantumVQC", train_loader, val_loader, epochs=15, lr=0.03
    )
    pure_test_metrics, pure_test_preds, _ = evaluate_model(pure_model, test_loader)
    pure_test_metrics.update({
        "model_name": "Pure Quantum VQC (4 Qubits, 0 Skip-Connections)",
        "quantum_parameters": pure_q_params,
        "classical_parameters": pure_c_params,
        "parameters": pure_total_params,
        "train_time_sec": round(pure_train_time, 2),
        "history": pure_hist
    })
    torch.save(pure_model.state_dict(), MODELS_DIR / "pure_quantum_vqc_best.pt")

    # 2. Train Hybrid Residual HQNN (Classical + Quantum Fusion)
    hybrid_model = HybridResidualHQNN(n_qubits=4, n_layers=3, num_classes=4, feature_map_type="zz")
    hyb_q_params = hybrid_model.quantum_weights.numel()
    hyb_c_params = sum(p.numel() for p in hybrid_model.head.parameters())
    hyb_total_params = hyb_q_params + hyb_c_params
    logger.info(f"HybridResidualHQNN: {hyb_q_params} quantum + {hyb_c_params} classical = {hyb_total_params} total params.")

    hybrid_model, hyb_hist, hyb_train_time = train_single_model(
        hybrid_model, "HybridResidualHQNN", train_loader, val_loader, epochs=20, lr=0.02
    )
    hyb_test_metrics, hyb_test_preds, _ = evaluate_model(hybrid_model, test_loader)
    hyb_test_metrics.update({
        "model_name": "Hybrid Residual HQNN (4 Qubits, Residual Fusion)",
        "quantum_parameters": hyb_q_params,
        "classical_parameters": hyb_c_params,
        "parameters": hyb_total_params,
        "train_time_sec": round(hyb_train_time, 2),
        "history": hyb_hist
    })
    torch.save(hybrid_model.state_dict(), MODELS_DIR / "hybrid_qml_best.pt")

    # 3. Generate Deliverable Plot: Loss and Gradient Variance (Step 4.4)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 4.8), dpi=300)

    # Subplot A: Loss Convergence
    ax1.plot(range(1, 16), pure_hist["train_loss"], label="Pure VQC (Train)", color="#1f77b4", linewidth=1.8)
    ax1.plot(range(1, 16), pure_hist["val_loss"], label="Pure VQC (Val)", color="#1f77b4", linestyle="--", linewidth=1.8)
    ax1.plot(range(1, 21), hyb_hist["train_loss"], label="Hybrid HQNN (Train)", color="#d62728", linewidth=1.8)
    ax1.plot(range(1, 21), hyb_hist["val_loss"], label="Hybrid HQNN (Val)", color="#d62728", linestyle="--", linewidth=1.8)
    ax1.set_title("Cross-Entropy Loss Convergence", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Loss", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(frameon=True, fontsize=8.5)

    # Subplot B: Barren Plateau Gradient Variance Verification
    ax2.plot(range(1, 16), pure_hist["grad_variance"], label="Pure VQC Var[∇_θ L]", color="#2ca02c", marker="o", linewidth=1.8)
    ax2.plot(range(1, 21), hyb_hist["grad_variance"], label="Hybrid HQNN Var[∇_θ L]", color="#9467bd", marker="s", linewidth=1.8)
    ax2.set_title("Barren Plateau Check: Quantum Grad Variance", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Var[∇_θ L] (Stable Curvature)", fontsize=10)
    ax2.set_yscale("log")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(frameon=True, fontsize=8.5)

    # Subplot C: Validation Macro-F1
    ax2_f1 = ax3
    ax2_f1.plot(range(1, 16), pure_hist["val_f1"], label="Pure VQC Val F1", color="#1f77b4", linewidth=2.0)
    ax2_f1.plot(range(1, 21), hyb_hist["val_f1"], label="Hybrid HQNN Val F1", color="#d62728", linewidth=2.0)
    ax2_f1.set_title("Validation Macro-F1 Score", fontsize=11, fontweight="bold")
    ax2_f1.set_xlabel("Epoch", fontsize=10)
    ax2_f1.set_ylabel("Macro-F1", fontsize=10)
    ax2_f1.grid(True, linestyle=":", alpha=0.6)
    ax2_f1.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    loss_grad_path = FIGURES_DIR / "qml_loss_and_gradient_variance.png"
    plt.savefig(loss_grad_path)
    plt.close()
    logger.info(f"Loss and Gradient Variance plot saved to: {loss_grad_path}")

    # 4. Generate Confusion Matrices
    # Pure Quantum CM
    pure_cm_norm = np.array(pure_test_metrics["confusion_matrix"], dtype=float)
    pure_cm_norm = pure_cm_norm / pure_cm_norm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(6, 5), dpi=300)
    sns.heatmap(pure_cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Pure Quantum VQC (80 Params): CM (F1: {pure_test_metrics['macro_f1']:.4f})", fontsize=11, fontweight="bold")
    plt.xlabel("Predicted Tier", fontsize=10)
    plt.ylabel("True Tier", fontsize=10)
    plt.tight_layout()
    pure_cm_path = FIGURES_DIR / "confusion_matrix_pure_qml.png"
    plt.savefig(pure_cm_path)
    plt.close()

    # Hybrid HQNN CM
    hyb_cm_norm = np.array(hyb_test_metrics["confusion_matrix"], dtype=float)
    hyb_cm_norm = hyb_cm_norm / hyb_cm_norm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(6, 5), dpi=300)
    sns.heatmap(hyb_cm_norm, annot=True, fmt=".2f", cmap="magma", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Hybrid Residual HQNN (344 Params): CM (F1: {hyb_test_metrics['macro_f1']:.4f})", fontsize=11, fontweight="bold")
    plt.xlabel("Predicted Tier", fontsize=10)
    plt.ylabel("True Tier", fontsize=10)
    plt.tight_layout()
    hyb_cm_path = FIGURES_DIR / "confusion_matrix_qml.png"
    plt.savefig(hyb_cm_path)
    plt.close()

    # 5. Save Circuit Diagram
    circuit_plot_path = FIGURES_DIR / "quantum_circuit.png"
    save_circuit_diagram(n_qubits=4, feature_map_type="zz", save_path=circuit_plot_path)

    # 6. Save Combined Metrics JSON
    all_qml_results = {
        "pure_quantum_vqc": pure_test_metrics,
        "hybrid_residual_hqnn": hyb_test_metrics
    }
    metrics_path = RESULTS_DIR / "qml_vqc_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(all_qml_results, f, indent=4)
    logger.info(f"Saved all QML test metrics to: {metrics_path}")

    # 7. Print Comparative Table
    print_master_benchmark(pure_test_metrics, hyb_test_metrics)


def print_master_benchmark(pure_m, hyb_m):
    classical_path = RESULTS_DIR / "classical_baseline_metrics.json"
    c_metrics = {}
    if classical_path.exists():
        with open(classical_path, "r") as f:
            c_metrics = json.load(f)

    print("\n" + "=" * 96)
    print("MASTER RESEARCH BENCHMARK: CLASSICAL BASELINES VS. QUANTUM ARCHITECTURES")
    print("=" * 96)
    print(f"{'Model Architecture':<42} | {'Accuracy':<8} | {'Macro-F1':<8} | {'Params':<12} | {'Latency (ms)':<12}")
    print("-" * 96)

    for key in ["tfidf_logistic_regression", "tfidf_linearsvc", "distilbert_base", "classical_mlp_pca4"]:
        if key in c_metrics:
            m = c_metrics[key]
            print(f"{m['model_name']:<42} | {m['accuracy']:<8.4f} | {m['macro_f1']:<8.4f} | {m['parameters']:<12,d} | {m['inference_latency_ms']:<12.3f}")

    print("-" * 96)
    print(f"{pure_m['model_name']:<42} | {pure_m['accuracy']:<8.4f} | {pure_m['macro_f1']:<8.4f} | {pure_m['parameters']:<12,d} | {pure_m['inference_latency_ms']:<12.3f}")
    print(f"{hyb_m['model_name']:<42} | {hyb_m['accuracy']:<8.4f} | {hyb_m['macro_f1']:<8.4f} | {hyb_m['parameters']:<12,d} | {hyb_m['inference_latency_ms']:<12.3f}")
    print("=" * 96 + "\n")


def main():
    run_quantum_pipeline()


if __name__ == "__main__":
    main()
