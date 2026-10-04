"""
Configuration module for Mental Health Crisis Severity Detection (Hybrid QML).
Contains global paths, random seed, label mappings, and pipeline hyperparameters.
"""

from pathlib import Path
import torch

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
DOCS_DIR = PROJECT_ROOT / "docs"

# Ensure runtime directories exist
for p in [DATA_RAW_DIR, DATA_PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR, MODELS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Random Seed for Reproducibility
RANDOM_SEED = 42

# Label Mappings: 4-Tier Severity Scheme
LABEL2ID_4CLASS = {
    "Normal": 0,
    "Mild": 1,
    "Moderate": 2,
    "Crisis": 3,
}
ID2LABEL_4CLASS = {v: k for k, v in LABEL2ID_4CLASS.items()}

# Fallback: 3-Tier Severity Scheme
LABEL2ID_3CLASS = {
    "Low": 0,
    "Moderate": 1,
    "Crisis": 2,
}
ID2LABEL_3CLASS = {v: k for k, v in LABEL2ID_3CLASS.items()}

# Text Processing Parameters
MIN_WORD_COUNT = 15
MAX_WORD_COUNT = 350

# Dataset Balancing Target (samples per class for fast, reproducible local training)
SAMPLES_PER_CLASS = 800
TOTAL_TARGET_SAMPLES = SAMPLES_PER_CLASS * len(LABEL2ID_4CLASS)  # ~3,200 samples

# Stratified Split Ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Hardware Detection
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
