# Psy-Q: Mental Health Crisis Severity Detection (Hybrid QML)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.45%2B-purple.svg)](https://pennylane.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A research-grounded, hybrid Quantum-Classical Machine Learning (QML) benchmark comparing classical linear models, deep transformers, and shallow Variational Quantum Circuits (VQCs) for detecting mental health crisis severity tiers in social texts.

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

## 📈 Empirical Classical Baselines (Phase 2 Benchmarks)

Before training the quantum variational circuits, I established the empirical lower and upper bounds using classical NLP architectures on the held-out test split ($N = 480$):

| Model Architecture | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Parameters | Inference Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** | 82.50% | 0.8530 | 0.8250 | **0.8265** | 12,004 | < 0.01 ms / sample |
| **TF-IDF + LinearSVC** | 87.08% | 0.8790 | 0.8708 | **0.8718** | 12,004 | < 0.01 ms / sample |
| **DistilBERT (Fine-Tuned)** | **88.33%** | **0.8839** | **0.8833** | **0.8834** | 66,956,548 | 5.33 ms / sample |

### Normalized Confusion Matrices (Linear vs Deep Transformer)
![Classical Confusion Matrices](results/figures/confusion_matrix_classical.png)

---

## 🛠️ Project Structure

```text
psy-q/
├── data/
│   ├── raw/                      # Downloaded authentic corpora (ignored in git)
│   └── processed/                # Cleaned, labeled CSVs and stratified splits
├── docs/
│   ├── project_plan.md           # Master project implementation roadmap
│   └── QML_EXPLAINED.md          # Technical research guide & decision log (Author POV)
├── models/
│   └── distilbert_best.pt        # Fine-tuned Transformer checkpoint (ignored in git)
├── results/
│   ├── classical_baseline_metrics.json  # Logged metrics for all baselines
│   └── figures/                  # Publication figures (distribution, confusion matrices)
├── src/
│   ├── __init__.py
│   ├── config.py                 # Hyperparameters, random seed (42), paths
│   ├── fetch_data.py             # Autonomous corpus downloader
│   ├── data_anchors.py           # Clinical anchor generator
│   ├── data_prep.py              # Cleaning, 4-tier labeling, balancing & stratification
│   └── classical_baselines.py    # TF-IDF (LR, LinearSVC) and DistilBERT fine-tuning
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
# Downloads authentic corpora from Reddit Suicide Detection & emotion benchmarks
python -m src.fetch_data

# Cleans, labels into 4 tiers, balances (800/class), and stratifies into train/val/test
python -m src.data_prep
```

### 3. Run Classical Baselines (Phase 2)
```bash
# Trains TF-IDF + Logistic Regression, LinearSVC, and fine-tunes DistilBERT
python -m src.classical_baselines
```

---

## 📚 Documentation & Conceptual Guide
For an in-depth breakdown of all quantum computing concepts (qubits, Hilbert spaces, angle embedding, entangling gates, barren plateaus, and why each architectural decision was made from my perspective), refer to:
👉 **[docs/QML_EXPLAINED.md](docs/QML_EXPLAINED.md)**
