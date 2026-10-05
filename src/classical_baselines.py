"""
Classical NLP Baselines for Mental Health Crisis Severity Detection.
Implements:
  - Baseline 1A: TF-IDF + Logistic Regression
  - Baseline 1B: TF-IDF + Linear Support Vector Classifier (LinearSVC)
  - Baseline 2: Fine-Tuned DistilBERT (distilbert-base-uncased)

Logs accuracy, macro precision/recall/F1, parameter counts, and inference latency.
Generates side-by-side normalized confusion matrices.
"""

import time
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW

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

# Set random seeds for exact reproducibility
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


class TextClassificationDataset(Dataset):
    """PyTorch Dataset wrapper for tokenized text inputs."""
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long)
        }


def compute_metrics(y_true, y_pred):
    """Computes standard evaluation metrics."""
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


def run_tfidf_baselines(train_df, val_df, test_df):
    """Trains and evaluates TF-IDF with Logistic Regression and LinearSVC."""
    logger.info("Evaluating Baseline 1: TF-IDF + Linear Models...")
    
    # 1. Feature Extraction: TF-IDF
    vectorizer = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True
    )
    
    X_train = vectorizer.fit_transform(train_df["clean_text"])
    X_val = vectorizer.transform(val_df["clean_text"])
    X_test = vectorizer.transform(test_df["clean_text"])
    
    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values
    
    vocab_size = len(vectorizer.vocabulary_)
    n_classes = len(np.unique(y_train))
    n_params = vocab_size * n_classes + n_classes  # Weights + biases
    
    # --- Model 1A: Logistic Regression ---
    lr_start_time = time.time()
    lr_model = LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_SEED)
    lr_model.fit(X_train, y_train)
    lr_train_time = time.time() - lr_start_time
    
    # Inference latency
    t0 = time.time()
    lr_preds = lr_model.predict(X_test)
    lr_inference_latency_ms = ((time.time() - t0) / len(y_test)) * 1000.0
    
    lr_metrics = compute_metrics(y_test, lr_preds)
    lr_metrics.update({
        "model_name": "TF-IDF + Logistic Regression",
        "parameters": n_params,
        "trainable_parameters": n_params,
        "train_time_sec": round(lr_train_time, 2),
        "inference_latency_ms": round(lr_inference_latency_ms, 3)
    })
    logger.info(f"TF-IDF + Logistic Regression -> Accuracy: {lr_metrics['accuracy']:.4f}, Macro-F1: {lr_metrics['macro_f1']:.4f}")
    
    # --- Model 1B: LinearSVC ---
    svc_start_time = time.time()
    svc_model = LinearSVC(C=1.0, random_state=RANDOM_SEED, dual="auto")
    svc_model.fit(X_train, y_train)
    svc_train_time = time.time() - svc_start_time
    
    t0 = time.time()
    svc_preds = svc_model.predict(X_test)
    svc_inference_latency_ms = ((time.time() - t0) / len(y_test)) * 1000.0
    
    svc_metrics = compute_metrics(y_test, svc_preds)
    svc_metrics.update({
        "model_name": "TF-IDF + LinearSVC",
        "parameters": n_params,
        "trainable_parameters": n_params,
        "train_time_sec": round(svc_train_time, 2),
        "inference_latency_ms": round(svc_inference_latency_ms, 3)
    })
    logger.info(f"TF-IDF + LinearSVC -> Accuracy: {svc_metrics['accuracy']:.4f}, Macro-F1: {svc_metrics['macro_f1']:.4f}")
    
    return lr_metrics, svc_metrics, lr_preds, svc_preds


def train_distilbert_baseline(train_df, val_df, test_df, epochs=3, batch_size=16, lr=2e-5):
    """Fine-tunes DistilBERT for sequence classification."""
    logger.info(f"Evaluating Baseline 2: Fine-Tuning DistilBERT on {DEVICE}...")
    
    model_name = "distilbert-base-uncased"
    tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
    model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=4)
    model.to(DEVICE)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"DistilBERT Total Parameters: {total_params:,} (Trainable: {trainable_params:,})")
    
    train_dataset = TextClassificationDataset(train_df["clean_text"], train_df["label"], tokenizer)
    val_dataset = TextClassificationDataset(val_df["clean_text"], val_df["label"], tokenizer)
    test_dataset = TextClassificationDataset(test_df["clean_text"], test_df["label"], tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )
    
    best_val_f1 = 0.0
    best_model_path = MODELS_DIR / "distilbert_best.pt"
    
    start_train_time = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        
        for batch in train_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["label"].to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            total_train_loss += loss.item()
            
        avg_train_loss = total_train_loss / len(train_loader)
        
        # Validation evaluation
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["label"].to(DEVICE)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=1)
                
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(labels.cpu().numpy())
                
        _, _, val_f1, _ = precision_recall_fscore_support(val_targets, val_preds, average="macro", zero_division=0)
        logger.info(f"Epoch {epoch}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Macro-F1: {val_f1:.4f}")
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            logger.info(f"--> Saved best DistilBERT checkpoint with Val Macro-F1: {best_val_f1:.4f}")
            
    total_train_time = time.time() - start_train_time
    
    # Load best checkpoint for final test evaluation
    model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
    model.eval()
    
    test_preds, test_targets = [], []
    t0 = time.time()
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)
            test_preds.extend(preds.cpu().numpy())
            test_targets.extend(batch["label"].numpy())
            
    inference_latency_ms = ((time.time() - t0) / len(test_targets)) * 1000.0
    
    test_metrics = compute_metrics(test_targets, test_preds)
    test_metrics.update({
        "model_name": "DistilBERT (Fine-Tuned)",
        "parameters": total_params,
        "trainable_parameters": trainable_params,
        "train_time_sec": round(total_train_time, 2),
        "inference_latency_ms": round(inference_latency_ms, 3)
    })
    logger.info(f"DistilBERT Test -> Accuracy: {test_metrics['accuracy']:.4f}, Macro-F1: {test_metrics['macro_f1']:.4f}")
    
    return test_metrics, test_preds


def plot_side_by_side_confusion_matrices(lr_cm, distilbert_cm, class_names, save_path):
    """Renders normalized confusion matrices side-by-side for publication."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
    # Normalize rows (true classes)
    lr_cm_norm = np.array(lr_cm, dtype=float)
    lr_cm_norm = lr_cm_norm / lr_cm_norm.sum(axis=1, keepdims=True)
    
    dbert_cm_norm = np.array(distilbert_cm, dtype=float)
    dbert_cm_norm = dbert_cm_norm / dbert_cm_norm.sum(axis=1, keepdims=True)
    
    # Subplot 1: TF-IDF + Logistic Regression
    sns.heatmap(
        lr_cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=axes[0]
    )
    axes[0].set_title("Baseline 1: TF-IDF + Logistic Regression", fontsize=12, weight="bold", pad=10)
    axes[0].set_xlabel("Predicted Tier", fontsize=11)
    axes[0].set_ylabel("True Tier", fontsize=11)
    
    # Subplot 2: DistilBERT
    sns.heatmap(
        dbert_cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=axes[1]
    )
    axes[1].set_title("Baseline 2: Fine-Tuned DistilBERT (66M params)", fontsize=12, weight="bold", pad=10)
    axes[1].set_xlabel("Predicted Tier", fontsize=11)
    axes[1].set_ylabel("True Tier", fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved side-by-side confusion matrix figure to: {save_path}")


def main():
    """Runs all Phase 2 classical baselines and exports unified benchmark metrics."""
    train_path = DATA_PROCESSED_DIR / "train.csv"
    val_path = DATA_PROCESSED_DIR / "val.csv"
    test_path = DATA_PROCESSED_DIR / "test.csv"
    
    if not (train_path.exists() and val_path.exists() and test_path.exists()):
        raise FileNotFoundError(f"Processed splits not found in {DATA_PROCESSED_DIR}. Run Phase 1 first.")
        
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    logger.info(f"Loaded splits: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    
    # 1. TF-IDF Baselines
    lr_metrics, svc_metrics, lr_preds, svc_preds = run_tfidf_baselines(train_df, val_df, test_df)
    
    # 2. DistilBERT Baseline
    dbert_metrics, dbert_preds = train_distilbert_baseline(train_df, val_df, test_df, epochs=3, batch_size=16)
    
    # 3. Save side-by-side confusion matrices
    class_names = [ID2LABEL_4CLASS[i] for i in range(len(ID2LABEL_4CLASS))]
    cm_path = FIGURES_DIR / "confusion_matrix_classical.png"
    plot_side_by_side_confusion_matrices(lr_metrics["confusion_matrix"], dbert_metrics["confusion_matrix"], class_names, cm_path)
    
    # 4. Save JSON metrics
    all_metrics = {
        "tfidf_logistic_regression": lr_metrics,
        "tfidf_linearsvc": svc_metrics,
        "distilbert_base": dbert_metrics
    }
    
    json_path = RESULTS_DIR / "classical_baseline_metrics.json"
    with open(json_path, "w") as f:
        json.dump(all_metrics, f, indent=4)
    logger.info(f"Saved classical metrics summary to: {json_path}")
    
    # Print formatted summary table
    print("\n" + "=" * 80)
    print("PHASE 2 CLASSICAL BASELINES: BENCHMARK SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Model Architecture':<32} | {'Accuracy':<8} | {'Macro-F1':<8} | {'Params':<12} | {'Latency (ms)':<12}")
    print("-" * 80)
    for k, m in all_metrics.items():
        print(f"{m['model_name']:<32} | {m['accuracy']:<8.4f} | {m['macro_f1']:<8.4f} | {m['parameters']:<12,d} | {m['inference_latency_ms']:<12.2f}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
