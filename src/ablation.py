"""
Phase 5: Ablation Studies, Trade-Off Frontier & Comprehensive Evaluation.

Ablations Conducted:
  1. Feature Map Entanglement: ZZFeatureMap (entangled) vs. ZFeatureMap (separable).
  2. Qubit Register Scaling: 4 Qubits (22.6% PCA variance) vs. 6 Qubits (28.1% PCA variance).
  3. Variational Circuit Depth: L=1 (12 params) vs. L=2 (24 params) vs. L=3 (36 params).

Deliverables Generated:
  - results/ablation_metrics.json
  - results/metrics_summary.csv
  - results/figures/ablation_study.png
  - results/figures/parameter_efficiency_frontier.png
  - results/figures/confusion_matrix_all_models.png
"""

import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.config import (
    DATA_PROCESSED_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    RANDOM_SEED,
    ID2LABEL_4CLASS
)
from src.hybrid_model import PureQuantumVQC, HybridResidualHQNN
from src.train_qml import train_single_model, evaluate_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def load_dataset_loaders(k=4, batch_size=64):
    """Loads scaled features and targets for k dimensions."""
    data = np.load(DATA_PROCESSED_DIR / f"features_pca{k}.npz")
    X_train = torch.tensor(data["X_train_scaled"], dtype=torch.float32)
    y_train = torch.tensor(data["y_train"], dtype=torch.long)
    X_val = torch.tensor(data["X_val_scaled"], dtype=torch.float32)
    y_val = torch.tensor(data["y_val"], dtype=torch.long)
    X_test = torch.tensor(data["X_test_scaled"], dtype=torch.float32)
    y_test = torch.tensor(data["y_test"], dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def run_ablation_experiments():
    logger.info("Starting Phase 5 Ablation Study Pipeline...")
    ablation_results = {}

    train_loader_4, val_loader_4, test_loader_4 = load_dataset_loaders(k=4)
    train_loader_6, val_loader_6, test_loader_6 = load_dataset_loaders(k=6)

    # -------------------------------------------------------------
    # 1. Baseline Model: PureQuantumVQC (4 Qubits, ZZFeatureMap, L=3)
    # -------------------------------------------------------------
    logger.info("Evaluating Reference Model: Pure Quantum VQC (4 Qubits, ZZFeatureMap, L=3)...")
    model_ref = PureQuantumVQC(n_qubits=4, n_layers=3, num_classes=4, feature_map_type="zz")
    model_ref, hist_ref, time_ref = train_single_model(
        model_ref, "Reference_ZZ_L3_4Q", train_loader_4, val_loader_4, epochs=15, lr=0.03
    )
    m_ref, _, _ = evaluate_model(model_ref, test_loader_4)
    m_ref["parameters"] = model_ref.quantum_weights.numel() + sum(p.numel() for p in model_ref.readout.parameters())
    ablation_results["pure_vqc_zz_l3_4q"] = m_ref

    # -------------------------------------------------------------
    # Ablation 1: Feature Map Entanglement (Z vs. ZZ)
    # -------------------------------------------------------------
    logger.info("Ablation 1: Testing ZFeatureMap (Separable Encoding)...")
    model_z = PureQuantumVQC(n_qubits=4, n_layers=3, num_classes=4, feature_map_type="z")
    model_z, hist_z, time_z = train_single_model(
        model_z, "Ablation_ZMap_L3_4Q", train_loader_4, val_loader_4, epochs=15, lr=0.03
    )
    m_z, _, _ = evaluate_model(model_z, test_loader_4)
    m_z["parameters"] = model_z.quantum_weights.numel() + sum(p.numel() for p in model_z.readout.parameters())
    ablation_results["pure_vqc_z_l3_4q"] = m_z

    # -------------------------------------------------------------
    # Ablation 2: Qubit Register Scaling (4 Qubits vs. 6 Qubits)
    # -------------------------------------------------------------
    logger.info("Ablation 2: Testing 6 Qubits (features_pca6.npz, 21 observables)...")
    model_6q = PureQuantumVQC(n_qubits=6, n_layers=3, num_classes=4, feature_map_type="zz")
    model_6q, hist_6q, time_6q = train_single_model(
        model_6q, "Ablation_ZZ_L3_6Q", train_loader_6, val_loader_6, epochs=15, lr=0.03
    )
    m_6q, _, _ = evaluate_model(model_6q, test_loader_6)
    m_6q["parameters"] = model_6q.quantum_weights.numel() + sum(p.numel() for p in model_6q.readout.parameters())
    ablation_results["pure_vqc_zz_l3_6q"] = m_6q

    # -------------------------------------------------------------
    # Ablation 3: Variational Layer Depth (L=1, L=2, L=3)
    # -------------------------------------------------------------
    logger.info("Ablation 3a: Testing Circuit Depth L=1...")
    model_l1 = PureQuantumVQC(n_qubits=4, n_layers=1, num_classes=4, feature_map_type="zz")
    model_l1, hist_l1, time_l1 = train_single_model(
        model_l1, "Ablation_ZZ_L1_4Q", train_loader_4, val_loader_4, epochs=15, lr=0.03
    )
    m_l1, _, _ = evaluate_model(model_l1, test_loader_4)
    m_l1["parameters"] = model_l1.quantum_weights.numel() + sum(p.numel() for p in model_l1.readout.parameters())
    ablation_results["pure_vqc_zz_l1_4q"] = m_l1

    logger.info("Ablation 3b: Testing Circuit Depth L=2...")
    model_l2 = PureQuantumVQC(n_qubits=4, n_layers=2, num_classes=4, feature_map_type="zz")
    model_l2, hist_l2, time_l2 = train_single_model(
        model_l2, "Ablation_ZZ_L2_4Q", train_loader_4, val_loader_4, epochs=15, lr=0.03
    )
    m_l2, _, _ = evaluate_model(model_l2, test_loader_4)
    m_l2["parameters"] = model_l2.quantum_weights.numel() + sum(p.numel() for p in model_l2.readout.parameters())
    ablation_results["pure_vqc_zz_l2_4q"] = m_l2

    # Save ablation metrics
    ablation_json_path = RESULTS_DIR / "ablation_metrics.json"
    with open(ablation_json_path, "w") as f:
        json.dump(ablation_results, f, indent=4)
    logger.info(f"Saved ablation metrics to: {ablation_json_path}")

    # Generate Publication Plots
    plot_ablation_comparisons(ablation_results)
    build_master_metrics_summary(ablation_results)
    plot_parameter_efficiency_frontier()
    plot_all_confusion_matrices()

    return ablation_results


def plot_ablation_comparisons(ablation):
    """Renders 3-panel bar chart highlighting the empirical impact of each architectural dimension."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5.0), dpi=300)

    # Panel 1: Feature Map Entanglement
    fmap_labels = ["ZZFeatureMap\n(Entangled)", "ZFeatureMap\n(Separable)"]
    fmap_f1s = [ablation["pure_vqc_zz_l3_4q"]["macro_f1"] * 100, ablation["pure_vqc_z_l3_4q"]["macro_f1"] * 100]
    bars1 = ax1.bar(fmap_labels, fmap_f1s, color=["#1f77b4", "#aec7e8"], width=0.55, edgecolor="black", linewidth=0.8)
    ax1.set_title("1. Feature Map Entanglement", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Macro-F1 Score (%)", fontsize=10, fontweight="bold")
    ax1.set_ylim(60, 80)
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.4, f"{yval:.2f}%", ha="center", va="bottom", fontweight="bold")

    # Panel 2: Qubit Register Scaling
    qubit_labels = ["4 Qubits\n(22.6% PCA Var)", "6 Qubits\n(28.1% PCA Var)"]
    qubit_f1s = [ablation["pure_vqc_zz_l3_4q"]["macro_f1"] * 100, ablation["pure_vqc_zz_l3_6q"]["macro_f1"] * 100]
    bars2 = ax2.bar(qubit_labels, qubit_f1s, color=["#2ca02c", "#98df8a"], width=0.55, edgecolor="black", linewidth=0.8)
    ax2.set_title("2. Qubit Register Scaling", fontsize=11, fontweight="bold")
    ax2.set_ylim(60, 80)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.4, f"{yval:.2f}%", ha="center", va="bottom", fontweight="bold")

    # Panel 3: Variational Depth (L=1, L=2, L=3)
    layer_labels = ["L = 1 Layer\n(12 params)", "L = 2 Layers\n(24 params)", "L = 3 Layers\n(36 params)"]
    layer_f1s = [
        ablation["pure_vqc_zz_l1_4q"]["macro_f1"] * 100,
        ablation["pure_vqc_zz_l2_4q"]["macro_f1"] * 100,
        ablation["pure_vqc_zz_l3_4q"]["macro_f1"] * 100
    ]
    bars3 = ax3.bar(layer_labels, layer_f1s, color=["#ffbb78", "#ff7f0e", "#d62728"], width=0.6, edgecolor="black", linewidth=0.8)
    ax3.set_title("3. Variational Circuit Depth (Ansatz)", fontsize=11, fontweight="bold")
    ax3.set_ylim(60, 80)
    ax3.grid(axis="y", linestyle=":", alpha=0.6)
    for bar in bars3:
        yval = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.4, f"{yval:.2f}%", ha="center", va="bottom", fontweight="bold")

    plt.suptitle("Quantum Architecture Ablation Study: Psy-Q Research Suite", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plot_path = FIGURES_DIR / "ablation_study.png"
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved ablation study plot to: {plot_path}")


def build_master_metrics_summary(ablation):
    """Compiles all classical, control, quantum, and ablation models into results/metrics_summary.csv."""
    classical_path = RESULTS_DIR / "classical_baseline_metrics.json"
    qml_path = RESULTS_DIR / "qml_vqc_metrics.json"

    with open(classical_path, "r") as f:
        c_metrics = json.load(f)
    with open(qml_path, "r") as f:
        q_metrics = json.load(f)

    rows = []

    # 1. Classical Baselines
    rows.append({
        "Category": "Classical NLP",
        "Model": "TF-IDF + Logistic Regression",
        "Accuracy": c_metrics["tfidf_logistic_regression"]["accuracy"],
        "Macro-Precision": c_metrics["tfidf_logistic_regression"]["macro_precision"],
        "Macro-Recall": c_metrics["tfidf_logistic_regression"]["macro_recall"],
        "Macro-F1": c_metrics["tfidf_logistic_regression"]["macro_f1"],
        "Parameters": c_metrics["tfidf_logistic_regression"]["parameters"],
        "Latency_ms": c_metrics["tfidf_logistic_regression"]["inference_latency_ms"]
    })
    rows.append({
        "Category": "Classical NLP",
        "Model": "TF-IDF + LinearSVC",
        "Accuracy": c_metrics["tfidf_linearsvc"]["accuracy"],
        "Macro-Precision": c_metrics["tfidf_linearsvc"]["macro_precision"],
        "Macro-Recall": c_metrics["tfidf_linearsvc"]["macro_recall"],
        "Macro-F1": c_metrics["tfidf_linearsvc"]["macro_f1"],
        "Parameters": c_metrics["tfidf_linearsvc"]["parameters"],
        "Latency_ms": c_metrics["tfidf_linearsvc"]["inference_latency_ms"]
    })
    rows.append({
        "Category": "Classical Deep Learning",
        "Model": "DistilBERT (Fine-Tuned)",
        "Accuracy": c_metrics["distilbert_base"]["accuracy"],
        "Macro-Precision": c_metrics["distilbert_base"]["macro_precision"],
        "Macro-Recall": c_metrics["distilbert_base"]["macro_recall"],
        "Macro-F1": c_metrics["distilbert_base"]["macro_f1"],
        "Parameters": c_metrics["distilbert_base"]["parameters"],
        "Latency_ms": c_metrics["distilbert_base"]["inference_latency_ms"]
    })
    rows.append({
        "Category": "Classical Control Baseline",
        "Model": "Classical MLP (4 PCA Features)",
        "Accuracy": c_metrics["classical_mlp_pca4"]["accuracy"],
        "Macro-Precision": c_metrics["classical_mlp_pca4"]["macro_precision"],
        "Macro-Recall": c_metrics["classical_mlp_pca4"]["macro_recall"],
        "Macro-F1": c_metrics["classical_mlp_pca4"]["macro_f1"],
        "Parameters": c_metrics["classical_mlp_pca4"]["parameters"],
        "Latency_ms": c_metrics["classical_mlp_pca4"]["inference_latency_ms"]
    })

    # 2. Main Quantum Architectures
    rows.append({
        "Category": "Quantum Machine Learning",
        "Model": "Pure Quantum VQC (4 Qubits, ZZ, L=3)",
        "Accuracy": q_metrics["pure_quantum_vqc"]["accuracy"],
        "Macro-Precision": q_metrics["pure_quantum_vqc"]["macro_precision"],
        "Macro-Recall": q_metrics["pure_quantum_vqc"]["macro_recall"],
        "Macro-F1": q_metrics["pure_quantum_vqc"]["macro_f1"],
        "Parameters": q_metrics["pure_quantum_vqc"]["parameters"],
        "Latency_ms": q_metrics["pure_quantum_vqc"]["inference_latency_ms"]
    })
    rows.append({
        "Category": "Quantum Machine Learning",
        "Model": "Hybrid Residual HQNN (4 Qubits, ZZ, L=3)",
        "Accuracy": q_metrics["hybrid_residual_hqnn"]["accuracy"],
        "Macro-Precision": q_metrics["hybrid_residual_hqnn"]["macro_precision"],
        "Macro-Recall": q_metrics["hybrid_residual_hqnn"]["macro_recall"],
        "Macro-F1": q_metrics["hybrid_residual_hqnn"]["macro_f1"],
        "Parameters": q_metrics["hybrid_residual_hqnn"]["parameters"],
        "Latency_ms": q_metrics["hybrid_residual_hqnn"]["inference_latency_ms"]
    })

    # 3. Ablations
    rows.append({
        "Category": "Quantum Ablation",
        "Model": "Pure VQC (ZFeatureMap Separable)",
        "Accuracy": ablation["pure_vqc_z_l3_4q"]["accuracy"],
        "Macro-Precision": ablation["pure_vqc_z_l3_4q"]["macro_precision"],
        "Macro-Recall": ablation["pure_vqc_z_l3_4q"]["macro_recall"],
        "Macro-F1": ablation["pure_vqc_z_l3_4q"]["macro_f1"],
        "Parameters": ablation["pure_vqc_z_l3_4q"]["parameters"],
        "Latency_ms": ablation["pure_vqc_z_l3_4q"]["inference_latency_ms"]
    })
    rows.append({
        "Category": "Quantum Ablation",
        "Model": "Pure VQC (6 Qubits, 28% Variance)",
        "Accuracy": ablation["pure_vqc_zz_l3_6q"]["accuracy"],
        "Macro-Precision": ablation["pure_vqc_zz_l3_6q"]["macro_precision"],
        "Macro-Recall": ablation["pure_vqc_zz_l3_6q"]["macro_recall"],
        "Macro-F1": ablation["pure_vqc_zz_l3_6q"]["macro_f1"],
        "Parameters": ablation["pure_vqc_zz_l3_6q"]["parameters"],
        "Latency_ms": ablation["pure_vqc_zz_l3_6q"]["inference_latency_ms"]
    })
    rows.append({
        "Category": "Quantum Ablation",
        "Model": "Pure VQC (L=1 Layer)",
        "Accuracy": ablation["pure_vqc_zz_l1_4q"]["accuracy"],
        "Macro-Precision": ablation["pure_vqc_zz_l1_4q"]["macro_precision"],
        "Macro-Recall": ablation["pure_vqc_zz_l1_4q"]["macro_recall"],
        "Macro-F1": ablation["pure_vqc_zz_l1_4q"]["macro_f1"],
        "Parameters": ablation["pure_vqc_zz_l1_4q"]["parameters"],
        "Latency_ms": ablation["pure_vqc_zz_l1_4q"]["inference_latency_ms"]
    })
    rows.append({
        "Category": "Quantum Ablation",
        "Model": "Pure VQC (L=2 Layers)",
        "Accuracy": ablation["pure_vqc_zz_l2_4q"]["accuracy"],
        "Macro-Precision": ablation["pure_vqc_zz_l2_4q"]["macro_precision"],
        "Macro-Recall": ablation["pure_vqc_zz_l2_4q"]["macro_recall"],
        "Macro-F1": ablation["pure_vqc_zz_l2_4q"]["macro_f1"],
        "Parameters": ablation["pure_vqc_zz_l2_4q"]["parameters"],
        "Latency_ms": ablation["pure_vqc_zz_l2_4q"]["inference_latency_ms"]
    })

    df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / "metrics_summary.csv"
    df.to_csv(csv_path, index=False)
    logger.info(f"Master metrics summary saved to: {csv_path}")


def plot_parameter_efficiency_frontier():
    """Generates the Pareto efficiency scatter plot: Macro-F1 vs log10(Parameters)."""
    csv_path = RESULTS_DIR / "metrics_summary.csv"
    df = pd.read_csv(csv_path)

    # Filter to main benchmark models
    main_models = [
        "DistilBERT (Fine-Tuned)",
        "TF-IDF + LinearSVC",
        "TF-IDF + Logistic Regression",
        "Classical MLP (4 PCA Features)",
        "Hybrid Residual HQNN (4 Qubits, ZZ, L=3)",
        "Pure Quantum VQC (4 Qubits, ZZ, L=3)"
    ]
    df_main = df[df["Model"].isin(main_models)].copy()

    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=300)

    color_map = {
        "DistilBERT (Fine-Tuned)": "#e41a1c",
        "TF-IDF + LinearSVC": "#377eb8",
        "TF-IDF + Logistic Regression": "#4daf4a",
        "Classical MLP (4 PCA Features)": "#984ea3",
        "Hybrid Residual HQNN (4 Qubits, ZZ, L=3)": "#ff7f0e",
        "Pure Quantum VQC (4 Qubits, ZZ, L=3)": "#17becf"
    }

    for _, row in df_main.iterrows():
        name = row["Model"]
        params = row["Parameters"]
        f1 = row["Macro-F1"] * 100.0
        color = color_map.get(name, "#333333")
        
        ax.scatter(
            params,
            f1,
            s=220,
            color=color,
            alpha=0.9,
            edgecolors="black",
            linewidth=1.2,
            label=f"{name} ({params:,} params)"
        )
        
        # Smart annotation offsets
        offset_x = 1.3
        offset_y = 0.4
        if "DistilBERT" in name:
            offset_x = 0.35
            offset_y = -1.2
        elif "LinearSVC" in name:
            offset_y = 0.8
        elif "Logistic" in name:
            offset_y = -1.2
        elif "Pure Quantum" in name:
            offset_y = -1.3

        ax.annotate(
            f"{name}\n(F1: {f1:.1f}%)",
            xy=(params, f1),
            xytext=(params * offset_x, f1 + offset_y),
            fontsize=8.5,
            fontweight="bold",
            color=color,
            arrowprops=dict(arrowstyle="->", color=color, lw=1.0)
        )

    ax.set_xscale("log")
    ax.set_xlabel("Total Model Parameters (Log Scale)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Held-Out Test Macro-F1 (%)", fontsize=11, fontweight="bold")
    ax.set_title("Pareto Parameter Efficiency Frontier: Macro-F1 vs. Model Size", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylim(65, 92)
    ax.set_xlim(30, 2e8)
    ax.grid(True, linestyle=":", alpha=0.6, which="both")

    # Annotate Pareto Frontier Region
    ax.axvspan(50, 500, color="#2ca02c", alpha=0.08, label="Quantum / Ultra-Compact Regime (< 500 params)")

    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    plt.tight_layout()
    frontier_path = FIGURES_DIR / "parameter_efficiency_frontier.png"
    plt.savefig(frontier_path, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved parameter efficiency frontier plot to: {frontier_path}")


def plot_all_confusion_matrices():
    """Generates a composite 2x3 grid of normalized confusion matrices for all evaluated models."""
    classical_path = RESULTS_DIR / "classical_baseline_metrics.json"
    qml_path = RESULTS_DIR / "qml_vqc_metrics.json"

    with open(classical_path, "r") as f:
        c_m = json.load(f)
    with open(qml_path, "r") as f:
        q_m = json.load(f)

    models_info = [
        ("TF-IDF + Logistic Regression", c_m["tfidf_logistic_regression"]["confusion_matrix"], c_m["tfidf_logistic_regression"]["macro_f1"], "Blues"),
        ("TF-IDF + LinearSVC", c_m["tfidf_linearsvc"]["confusion_matrix"], c_m["tfidf_linearsvc"]["macro_f1"], "Blues"),
        ("DistilBERT (Fine-Tuned)", c_m["distilbert_base"]["confusion_matrix"], c_m["distilbert_base"]["macro_f1"], "Purples"),
        ("Classical MLP (4 PCA Features)", c_m["classical_mlp_pca4"]["confusion_matrix"], c_m["classical_mlp_pca4"]["macro_f1"], "Greens"),
        ("Pure Quantum VQC (80 Params)", q_m["pure_quantum_vqc"]["confusion_matrix"], q_m["pure_quantum_vqc"]["macro_f1"], "Blues"),
        ("Hybrid Residual HQNN (344 Params)", q_m["hybrid_residual_hqnn"]["confusion_matrix"], q_m["hybrid_residual_hqnn"]["macro_f1"], "magma")
    ]

    labels = [ID2LABEL_4CLASS[i] for i in range(4)]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=300)
    axes = axes.flatten()

    for idx, (title, cm_raw, f1_score, cmap) in enumerate(models_info):
        ax = axes[idx]
        cm_norm = np.array(cm_raw, dtype=float)
        cm_norm = cm_norm / cm_norm.sum(axis=1, keepdims=True)
        sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap=cmap, xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
        ax.set_title(f"{title}\n(Macro-F1: {f1_score:.4f})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted Tier", fontsize=8.5)
        ax.set_ylabel("True Tier", fontsize=8.5)

    plt.suptitle("Comparative Evaluation: Normalized Confusion Matrices Across All Models", fontsize=13, fontweight="bold", y=1.00)
    plt.tight_layout()
    cm_path = FIGURES_DIR / "confusion_matrix_all_models.png"
    plt.savefig(cm_path, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved all confusion matrices plot to: {cm_path}")


def main():
    run_ablation_experiments()


if __name__ == "__main__":
    main()
