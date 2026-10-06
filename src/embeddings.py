"""
Semantic Feature Extraction & PCA Dimensionality Reduction Pipeline.
1. Extracts 384-dimensional dense semantic embeddings using all-MiniLM-L6-v2.
2. Fits PCA on training embeddings to compress features to 4 and 6 dimensions (for 4 and 6 qubits).
3. Normalizes quantum features to [-pi, pi] for angle embedding.
4. Generates a publication-grade variance-explained (scree) plot.
5. Saves all feature arrays and fitted PCA models.
"""

import time
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sentence_transformers import SentenceTransformer

from src.config import (
    DATA_PROCESSED_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    DEVICE
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def extract_embeddings(train_df, val_df, test_df, model_name="all-MiniLM-L6-v2"):
    """Extracts 384-dimensional dense embeddings using SentenceTransformer."""
    logger.info(f"Loading SentenceTransformer model: {model_name} on {DEVICE}...")
    embedder = SentenceTransformer(model_name, device=DEVICE)
    
    logger.info("Generating embeddings for training split (N=2,240)...")
    t0 = time.time()
    X_train_384 = embedder.encode(
        train_df["clean_text"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True
    )
    logger.info(f"Train embeddings extracted in {time.time() - t0:.2f}s | Shape: {X_train_384.shape}")
    
    logger.info("Generating embeddings for validation split (N=480)...")
    X_val_384 = embedder.encode(
        val_df["clean_text"].tolist(),
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True
    )
    
    logger.info("Generating embeddings for test split (N=480)...")
    X_test_384 = embedder.encode(
        test_df["clean_text"].tolist(),
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True
    )
    
    # Save 384-dim embeddings
    emb_save_path = DATA_PROCESSED_DIR / "embeddings_384.npz"
    np.savez_compressed(
        emb_save_path,
        X_train=X_train_384,
        y_train=train_df["label"].values,
        X_val=X_val_384,
        y_val=val_df["label"].values,
        X_test=X_test_384,
        y_test=test_df["label"].values
    )
    logger.info(f"Full 384-dim embeddings saved to: {emb_save_path}")
    
    return X_train_384, X_val_384, X_test_384


def fit_pca_and_plot_variance(X_train_384, n_components=16):
    """Fits PCA on train embeddings and generates the publication variance-explained plot."""
    logger.info(f"Fitting PCA with {n_components} components on training data...")
    pca_full = PCA(n_components=n_components, random_state=RANDOM_SEED)
    pca_full.fit(X_train_384)
    
    var_exp = pca_full.explained_variance_ratio_
    cum_var_exp = np.cumsum(var_exp)
    
    var_4 = cum_var_exp[3] * 100.0  # 4 components (0-indexed index 3)
    var_6 = cum_var_exp[5] * 100.0  # 6 components (0-indexed index 5)
    var_8 = cum_var_exp[7] * 100.0  # 8 components
    
    logger.info(f"Variance Explained: 4 components = {var_4:.2f}% | 6 components = {var_6:.2f}% | 8 components = {var_8:.2f}%")
    
    # Render Scree & Cumulative Variance Plot
    fig, ax1 = plt.subplots(figsize=(10, 5.5), dpi=300)
    
    components = np.arange(1, n_components + 1)
    
    # Bar plot for individual variance
    bars = ax1.bar(
        components,
        var_exp * 100.0,
        alpha=0.65,
        color="#2b5c8f",
        label="Individual Component Variance (%)"
    )
    ax1.set_xlabel("Principal Component Index", fontsize=12, fontweight="bold", labelpad=8)
    ax1.set_ylabel("Individual Variance Explained (%)", fontsize=12, color="#2b5c8f", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#2b5c8f")
    ax1.set_xticks(components)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    
    # Twin axis for cumulative variance
    ax2 = ax1.twinx()
    line = ax2.plot(
        components,
        cum_var_exp * 100.0,
        color="#d95f02",
        marker="o",
        linewidth=2.2,
        label="Cumulative Variance (%)"
    )
    ax2.set_ylabel("Cumulative Variance Explained (%)", fontsize=12, color="#d95f02", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#d95f02")
    
    # Mark 4-qubit and 6-qubit thresholds
    ax2.axvline(x=4, color="#e7298a", linestyle=":", linewidth=2.0, alpha=0.9)
    ax2.annotate(
        f"4 Qubits: {var_4:.1f}%",
        xy=(4, var_4),
        xytext=(4.3, var_4 - 4.5),
        arrowprops=dict(facecolor="#e7298a", shrink=0.08, width=1.2, headwidth=6),
        fontweight="bold",
        color="#e7298a",
        fontsize=10
    )
    
    ax2.axvline(x=6, color="#7570b3", linestyle=":", linewidth=2.0, alpha=0.9)
    ax2.annotate(
        f"6 Qubits: {var_6:.1f}%",
        xy=(6, var_6),
        xytext=(6.3, var_6 - 4.5),
        arrowprops=dict(facecolor="#7570b3", shrink=0.08, width=1.2, headwidth=6),
        fontweight="bold",
        color="#7570b3",
        fontsize=10
    )
    
    plt.title(
        "Semantic Embedding Compression: PCA Scree & Cumulative Variance",
        fontsize=13,
        fontweight="bold",
        pad=14
    )
    
    # Unified legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", frameon=True)
    
    plt.tight_layout()
    plot_path = FIGURES_DIR / "pca_variance_explained.png"
    plt.savefig(plot_path)
    plt.close()
    logger.info(f"Variance explained plot saved to: {plot_path}")
    
    return pca_full


def compress_and_scale_features(X_train_384, X_val_384, X_test_384, y_train, y_val, y_test, k=4):
    """Compresses embeddings to k dimensions via PCA and scales to [-pi, pi] for quantum rotation gates."""
    logger.info(f"Fitting PCA(n_components={k}) for quantum feature mapping...")
    pca = PCA(n_components=k, random_state=RANDOM_SEED)
    X_train_pca = pca.fit_transform(X_train_384)
    X_val_pca = pca.transform(X_val_384)
    X_test_pca = pca.transform(X_test_384)
    
    # Save fitted PCA model
    pca_model_path = MODELS_DIR / f"pca_{k}.joblib"
    joblib.dump(pca, pca_model_path)
    logger.info(f"Fitted PCA ({k} dims) model saved to: {pca_model_path}")
    
    # Scale to [0, pi] for angle embedding in quantum circuits (Step 3.4 of roadmap)
    scaler = MinMaxScaler(feature_range=(0.0, np.pi))
    X_train_scaled = scaler.fit_transform(X_train_pca)
    X_val_scaled = scaler.transform(X_val_pca)
    X_test_scaled = scaler.transform(X_test_pca)
    
    # Also save symmetric [-pi, pi] scaler for reference/ablation
    scaler_sym = MinMaxScaler(feature_range=(-np.pi, np.pi))
    X_train_scaled_sym = scaler_sym.fit_transform(X_train_pca)
    X_val_scaled_sym = scaler_sym.transform(X_val_pca)
    X_test_scaled_sym = scaler_sym.transform(X_test_pca)
    
    scaler_path = MODELS_DIR / f"minmax_scaler_{k}.joblib"
    joblib.dump(scaler, scaler_path)
    
    # Save compressed feature bundle
    save_path = DATA_PROCESSED_DIR / f"features_pca{k}.npz"
    np.savez_compressed(
        save_path,
        X_train=X_train_pca,
        X_train_scaled=X_train_scaled,
        X_train_scaled_sym=X_train_scaled_sym,
        y_train=y_train,
        X_val=X_val_pca,
        X_val_scaled=X_val_scaled,
        X_val_scaled_sym=X_val_scaled_sym,
        y_val=y_val,
        X_test=X_test_pca,
        X_test_scaled=X_test_scaled,
        X_test_scaled_sym=X_test_scaled_sym,
        y_test=y_test
    )
    logger.info(f"Compressed {k}-dim features (raw, [0, pi], and [-pi, pi]) saved to: {save_path}")
    
    return X_train_pca, X_train_scaled


def main():
    """Runs the full Phase 3 embedding and compression pipeline."""
    train_path = DATA_PROCESSED_DIR / "train.csv"
    val_path = DATA_PROCESSED_DIR / "val.csv"
    test_path = DATA_PROCESSED_DIR / "test.csv"
    
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values
    
    # 1. Extract 384-dimensional dense embeddings
    X_train_384, X_val_384, X_test_384 = extract_embeddings(train_df, val_df, test_df)
    
    # 2. Fit PCA on 16 components and render publication variance scree plot
    fit_pca_and_plot_variance(X_train_384, n_components=16)
    
    # 3. Compress to 4 dimensions (primary 4-qubit configuration)
    compress_and_scale_features(X_train_384, X_val_384, X_test_384, y_train, y_val, y_test, k=4)
    
    # 4. Compress to 6 dimensions (for 6-qubit scalability ablation)
    compress_and_scale_features(X_train_384, X_val_384, X_test_384, y_train, y_val, y_test, k=6)
    
    logger.info("Phase 3 embedding and dimensionality reduction pipeline complete!")


if __name__ == "__main__":
    main()
