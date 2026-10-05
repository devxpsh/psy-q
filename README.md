# Psy-Q: Mental Health Crisis Severity Detection (Hybrid QML)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.45%2B-purple.svg)](https://pennylane.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A research-grounded, hybrid Quantum-Classical Machine Learning (QML) benchmark comparing classical linear models, deep transformers, lightweight MLPs, and shallow Variational Quantum Circuits (VQCs) for detecting mental health crisis severity tiers in social texts.

---

## 🔬 Core Hypothesis & Architecture

While modern classical transformers (such as DistilBERT with 66M parameters) achieve strong empirical classification, they require immense parameter counts. In this project, I explore whether a shallow **Variational Quantum Circuit (VQC)** utilizing **4–6 qubits and ~48 parameters** can achieve competitive classification on compressed semantic representations by leveraging non-linear feature maps in a $2^N$-dimensional Hilbert space.

```mermaid
flowchart LR
    A["Raw Social Post"] --> B["Sentence Transformer (all-MiniLM-L6-v2)"]
    B --> C["384-dim Dense Vector"]
    C --> D["PCA Compression (4 dims)"]
    D --> E["Quantum Feature Map (ZZFeatureMap)"]
    E --> F["Variational Quantum Circuit (VQC)"]
    F --> G["Pauli-Z Measurements ⟨Z⟩"]
    G --> H["Classical Softmax Head"]
    H --> I["Severity Tier (0, 1, 2, 3)"]
```

---

## 📊 4-Tier Severity Scheme

1. **Normal (Tier 0):** Everyday conversation, hobbies, positive or neutral life updates.
2. **Mild (Tier 1):** Sub-clinical distress, situational stress, work/academic burnout, anxiety venting.
3. **Moderate (Tier 2):** Clinical depressive symptomatology, despair, persistent emptiness, passive suicidal ideation.
4. **Crisis (Tier 3):** Explicit suicidal intent, lethal means mentions, immediate danger, farewell letters.

### Dataset Stratification (N = 3,200)

| Severity Tier | Train (70%) | Validation (15%) | Test (15%) | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Normal** | 560 | 120 | 120 | **800** |
| **Mild** | 560 | 120 | 120 | **800** |
| **Moderate** | 560 | 120 | 120 | **800** |
| **Crisis** | 560 | 120 | 120 | **800** |
| **Total** | **2,240** | **480** | **480** | **3,200** |

![Class Distribution](results/figures/class_distribution.png)

---

## 📈 Classical Baselines & The Control Experiment

To scientifically benchmark quantum expressivity, I established both empirical bounds (linear floor, transformer ceiling) and a **critical control experiment** (a 148-parameter classical MLP trained on the exact same 4 PCA features):

| Model Architecture | Input Representation | Accuracy | Macro-F1 | Trainable Parameters | Latency / Sample |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** | 3,000 n-grams | 82.50% | **0.8265** | 12,004 | < 0.01 ms |
| **TF-IDF + LinearSVC** | 3,000 n-grams | 87.08% | **0.8718** | 12,004 | < 0.01 ms |
| **DistilBERT (Fine-Tuned)** | Raw token sequences | **88.33%** | **0.8834** | 66,956,548 | 5.33 ms |
| **Classical MLP (Baseline 3 Control)** | **4 PCA Components** | **75.62%** | **0.7568** | **148** | **0.015 ms** |

> **Key Scientific Insight:** Restricting inputs to 4 PCA features drops classical performance from 88.34% to 75.68% due to the 22.6% explained variance limit. Therefore, **75.68%** is the true, apples-to-apples control baseline that the upcoming 4-qubit Hybrid QML model must match or outperform.

### Semantic Compression Scree Analysis
![PCA Variance Explained](results/figures/pca_variance_explained.png)

### Confusion Matrices
| Classical Baselines (Linear vs DistilBERT) | Baseline 3 Control (Classical MLP on PCA) |
| :---: | :---: |
| ![Classical CM](results/figures/confusion_matrix_classical.png) | ![PCA MLP CM](results/figures/confusion_matrix_pca_mlp.png) |

---

## 🛠️ Project Structure

```text
psy-q/
├── data/
│   ├── raw/                      # Downloaded authentic corpora (ignored in git)
│   └── processed/                # Stratified CSVs, 384-dim embeddings & PCA npz arrays
├── docs/
│   ├── project_plan.md           # Master project implementation roadmap
│   └── QML_EXPLAINED.md          # Technical research guide & decision log (Author POV)
├── models/
│   ├── distilbert_best.pt        # Fine-tuned Transformer checkpoint (ignored in git)
│   ├── pca_4.joblib              # Fitted 4-component PCA model
│   ├── pca_6.joblib              # Fitted 6-component PCA model
│   └── pca_mlp_best.pt           # Best checkpoint for Baseline 3 control MLP
├── results/
│   ├── classical_baseline_metrics.json  # Logged metrics for all 4 classical models
│   └── figures/                  # Publication figures (distribution, scree, confusion matrices)
├── src/
│   ├── __init__.py
│   ├── config.py                 # Hyperparameters, random seed (42), paths
│   ├── fetch_data.py             # Autonomous corpus downloader
│   ├── data_anchors.py           # Clinical anchor generator
│   ├── data_prep.py              # Cleaning, 4-tier labeling, balancing & stratification
│   ├── classical_baselines.py    # TF-IDF (LR, LinearSVC) and DistilBERT fine-tuning
│   ├── embeddings.py             # MiniLM-L6-v2 embedding & PCA compression
│   └── classical_pca_mlp.py      # Baseline 3: Classical MLP control on 4 PCA features
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Quickstart

### 1. Clone & Setup Environment
```bash
git clone git@github.com:devxpsh/psy-q.git
cd psy-q
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Fetch and Prepare Dataset (Phase 1)
```bash
python -m src.fetch_data
python -m src.data_prep
```

### 3. Run Classical Baselines (Phase 2)
```bash
python -m src.classical_baselines
```

### 4. Extract Embeddings & Train Control MLP (Phase 3)
```bash
# Extracts 384-dim embeddings, fits PCA (4 and 6 dims), generates scree plot
python -m src.embeddings

# Trains 148-parameter Classical MLP control on 4 PCA features
python -m src.classical_pca_mlp
```

---

## 📚 Technical Research Guide
For an in-depth breakdown of quantum computing concepts (qubits, Hilbert spaces, angle embedding, entangling gates, barren plateaus, and why each architectural decision was made from my perspective), refer to:
👉 **[docs/QML_EXPLAINED.md](docs/QML_EXPLAINED.md)**
