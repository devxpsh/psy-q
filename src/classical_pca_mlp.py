"""
Baseline 3: The Critical Control Experiment — Classical MLP on 4 PCA Features.

Isolates whether performance bottlenecks stem from PCA dimensionality compression 
versus quantum circuit expressivity. Trains a 148-parameter 2-layer MLP directly 
on the exact same 4-dimensional semantic features as the QML model.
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
    ID2LABEL_4CLASS,
    DEVICE
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


class ClassicalPcaMLP(nn.Module):
    """2-layer MLP matching the parameter scale of the hybrid QML circuit."""
    def __init__(self, in_features=4, hidden_dim=16, num_classes=4, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.net(x)


def compute_metrics(y_true, y_pred):
    """Computes comprehensive evaluation metrics."""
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
        "per_class_f1": [round(float(score), 4) for score in per_class_f1],
        "confusion_matrix": cm
    }


def train_and_eval_pca_mlp(epochs=40, batch_size=32, lr=0.005):
    """Trains and evaluates the classical MLP on 4 PCA features."""
    feature_path = DATA_PROCESSED_DIR / "features_pca4.npz"
    if not feature_path.exists():
        raise FileNotFoundError(f"Missing {feature_path}. Run src.embeddings first.")
        
    data = np.load(feature_path)
    X_train = torch.tensor(data["X_train"], dtype=torch.float32)
    y_train = torch.tensor(data["y_train"], dtype=torch.long)
    X_val = torch.tensor(data["X_val"], dtype=torch.float32)
    y_val = torch.tensor(data["y_val"], dtype=torch.long)
    X_test = torch.tensor(data["X_test"], dtype=torch.float32)
    y_test = torch.tensor(data["y_test"], dtype=torch.long)
    
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    
    model = ClassicalPcaMLP(in_features=4, hidden_dim=16, num_classes=4).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Initialized ClassicalPcaMLP: {total_params} trainable parameters.")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    best_val_f1 = 0.0
    best_model_path = MODELS_DIR / "pca_mlp_best.pt"
    
    t0_train = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        # Validation
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(DEVICE)
                preds = torch.argmax(model(batch_x), dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(batch_y.numpy())
                
        _, _, val_f1, _ = precision_recall_fscore_support(val_targets, val_preds, average="macro", zero_division=0)
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            
    train_time = time.time() - t0_train
    logger.info(f"Training finished in {train_time:.2f}s | Best Val Macro-F1: {best_val_f1:.4f}")
    
    # Final Test Evaluation
    model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
    model.eval()
    
    test_preds = []
    t0_eval = time.time()
    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(DEVICE)
            preds = torch.argmax(model(batch_x), dim=1)
            test_preds.extend(preds.cpu().numpy())
    inference_latency_ms = ((time.time() - t0_eval) / len(y_test)) * 1000.0
    
    metrics = compute_metrics(y_test.numpy(), test_preds)
    metrics.update({
        "model_name": "Classical MLP (4 PCA Features)",
        "parameters": total_params,
        "trainable_parameters": total_params,
        "train_time_sec": round(train_time, 2),
        "inference_latency_ms": round(inference_latency_ms, 4)
    })
    
    logger.info(f"Classical PCA-MLP Test -> Accuracy: {metrics['accuracy']:.4f}, Macro-F1: {metrics['macro_f1']:.4f}")
    
    # Save confusion matrix plot
    class_names = [ID2LABEL_4CLASS[i] for i in range(len(ID2LABEL_4CLASS))]
    cm_norm = np.array(metrics["confusion_matrix"], dtype=float)
    cm_norm = cm_norm / cm_norm.sum(axis=1, keepdims=True)
    
    plt.figure(figsize=(6, 5), dpi=300)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Purples", xticklabels=class_names, yticklabels=class_names)
    plt.title("Baseline 3 (Control): Classical MLP on 4 PCA Features", fontsize=11, fontweight="bold", pad=10)
    plt.xlabel("Predicted Tier", fontsize=10)
    plt.ylabel("True Tier", fontsize=10)
    plt.tight_layout()
    cm_plot_path = FIGURES_DIR / "confusion_matrix_pca_mlp.png"
    plt.savefig(cm_plot_path)
    plt.close()
    logger.info(f"Saved PCA-MLP confusion matrix to: {cm_plot_path}")
    
    # Update classical_baseline_metrics.json
    metrics_file = RESULTS_DIR / "classical_baseline_metrics.json"
    if metrics_file.exists():
        with open(metrics_file, "r") as f:
            all_metrics = json.load(f)
    else:
        all_metrics = {}
        
    all_metrics["classical_mlp_pca4"] = metrics
    with open(metrics_file, "w") as f:
        json.dump(all_metrics, f, indent=4)
    logger.info(f"Updated {metrics_file} with classical_mlp_pca4")
    
    return metrics


if __name__ == "__main__":
    train_and_eval_pca_mlp()
