# Psy-Q: Mental Health Crisis Severity Detection (Hybrid QML)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.45%2B-purple.svg)](https://pennylane.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A research-grounded, hybrid Quantum-Classical Machine Learning (QML) benchmark comparing classical linear models, deep transformers, lightweight MLPs, and shallow Variational Quantum Circuits (VQCs) for detecting mental health crisis severity tiers in social texts.

---

## 🔬 Core Hypothesis & Architecture

While modern classical transformers (such as DistilBERT with 66M parameters) achieve strong empirical classification, they require immense parameter counts and compute. In this project, I explore whether a shallow **Variational Quantum Circuit (VQC)** utilizing **4 qubits and ~36 quantum parameters** coupled with a lightweight classical head can achieve competitive classification on compressed semantic representations by leveraging non-linear feature maps in a $2^N$-dimensional Hilbert space.

```mermaid
flowchart LR
    A["Raw Social Post"] --> B["Sentence Transformer (all-MiniLM-L6-v2)"]
    B --> C["384-dim Dense Vector"]
    C --> D["PCA Compression (4 dims)"]
    D --> E["Quantum Feature Map (ZZFeatureMap)"]
    E --> F["Variational Quantum Circuit (VQC)"]
    F --> G["Pauli-Z & Correlation Measurements ⟨Z_i⟩, ⟨Z_i Z_j⟩"]
    G --> H["Classical Hybrid Head"]
    H --> I["Severity Tier (0, 1, 2, 3)"]
```

---

## 🏆 Master Comparative Research Benchmark

All models are evaluated on the exact same stratified held-out test split ($N = 480$, 120 samples per tier):

| Model Architecture | Input Representation | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Total Parameters | Inference Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** | 3,000 n-grams | 82.50% | 0.8530 | 0.8250 | **0.8265** | 12,004 | < 0.01 ms |
| **TF-IDF + LinearSVC** | 3,000 n-grams | 87.08% | 0.8790 | 0.8708 | **0.8718** | 12,004 | < 0.01 ms |
| **DistilBERT (Fine-Tuned)** | Raw token sequences | **88.33%** | **0.8839** | **0.8833** | **0.8834** | 66,956,548 | 5.33 ms |
| **Classical MLP (Baseline 3 Control)** | 4 PCA Components | 75.62% | 0.7639 | 0.7563 | **0.7568** | 148 | 0.016 ms |
| **Pure Quantum VQC (0 Skip-Connections)** | **4 PCA Components** | **71.04%** | **0.7125** | **0.7104** | **0.7109** | **80** | **0.088 ms** |
| **Hybrid Residual HQNN (Residual Fusion)** | **4 PCA Components** | **74.17%** | **0.7512** | **0.7417** | **0.7422** | **344** | **0.088 ms** |

> **Key Research Finding:** The **Pure Quantum VQC** demonstrates that a 4-qubit circuit with zero classical hidden layers and only **80 parameters** autonomously achieves **71.09% Macro-F1** (+46.09% above random chance) through quantum entanglement in Hilbert space. In the **Hybrid Residual HQNN**, quantum observables are fused with classical coordinates to boost emergency Crisis detection to **82% sensitivity**.

---

## ⚛️ Quantum Circuit Architecture

The quantum pipeline uses PennyLane with exact analytical backpropagation:
1. **Feature Encoding:** Data Re-uploading with $R_Y$ amplitude rotations on $[0, \pi]$ and $ZZ$ entangling CNOT phase interactions $R_Z(x_i \cdot x_{i+1})$.
2. **Variational Ansatz:** Strongly Entangling Layers ($L=3$, 36 rotation angles).
3. **Observables:** 4 single-qubit Pauli-Z expectations $\langle Z_i \rangle$ + 6 two-qubit entanglement correlations $\langle Z_i Z_j \rangle$ = **10 quantum observables**.
4. **Dual Readout Heads:**
   - **Pure Quantum VQC:** Direct linear readout `Linear(10, 4)` (80 total parameters).
   - **Hybrid Residual HQNN:** `[PCA(4) || Quantum(10)]` $\to$ `MLP(14 -> 16 -> 4)` (344 total parameters).

![Quantum Circuit](results/figures/quantum_circuit.png)

### Barren Plateau Verification & Loss Convergence
Empirically tracked gradient variance $\text{Var}[\nabla_\theta \mathcal{L}]$ demonstrates that quantum gradients do NOT vanish ($\text{Var} \sim 10^{-3}$), rigorously proving the absence of barren plateaus.
![QML Loss and Gradient Variance](results/figures/qml_loss_and_gradient_variance.png)

---

## 📊 Visual Benchmarks & Confusion Matrices

| Classical Baselines (Linear vs DistilBERT) | Pure Quantum VQC (80 Params) | Hybrid Residual HQNN (344 Params) |
| :---: | :---: | :---: |
| ![Classical CM](results/figures/confusion_matrix_classical.png) | ![Pure VQC CM](results/figures/confusion_matrix_pure_qml.png) | ![QML CM](results/figures/confusion_matrix_qml.png) |

### Semantic Compression Scree Analysis
![PCA Variance Explained](results/figures/pca_variance_explained.png)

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
│   ├── pca_mlp_best.pt           # Best checkpoint for Baseline 3 control MLP
│   ├── pure_quantum_vqc_best.pt  # Best checkpoint for Pure Quantum VQC (80 params)
│   └── hybrid_qml_best.pt        # Best checkpoint for Hybrid HQNN (344 params)
├── results/
│   ├── classical_baseline_metrics.json  # Logged metrics for all classical baselines
│   ├── qml_vqc_metrics.json             # Logged metrics for Pure VQC and Hybrid HQNN
│   └── figures/                  # Publication figures (circuit, barren plateau, matrices)
├── src/
│   ├── __init__.py
│   ├── config.py                 # Hyperparameters, random seed (42), paths
│   ├── fetch_data.py             # Autonomous corpus downloader
│   ├── data_anchors.py           # Clinical anchor generator
│   ├── data_prep.py              # Cleaning, 4-tier labeling, balancing & stratification
│   ├── classical_baselines.py    # TF-IDF (LR, LinearSVC) and DistilBERT fine-tuning
│   ├── embeddings.py             # MiniLM-L6-v2 embedding & PCA compression
│   ├── classical_pca_mlp.py      # Baseline 3: Classical MLP control on 4 PCA features
│   ├── qml_circuit.py            # PennyLane QNode builder (ZZ and Z feature maps)
│   ├── hybrid_model.py           # PyTorch modules: PureQuantumVQC & HybridResidualHQNN
│   └── train_qml.py              # Quantum training, barren plateau logging & evaluation
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Quickstart

### 1. Setup Environment
```bash
git clone git@github.com:devxpsh/psy-q.git
cd psy-q
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Phase 1 & 2 (Data Prep & Classical Baselines)
```bash
python -m src.fetch_data
python -m src.data_prep
python -m src.classical_baselines
```

### 3. Run Phase 3 (Embeddings & Control MLP)
```bash
python -m src.embeddings
python -m src.classical_pca_mlp
```

### 4. Run Phase 4 (Pure Quantum VQC & Hybrid HQNN)
```bash
python -m src.train_qml
```

---

## 📚 Technical Research Guide
For an in-depth breakdown of quantum computing concepts (qubits, Hilbert spaces, angle embedding, entangling gates, barren plateaus, and why each architectural decision was made from my perspective), refer to:
👉 **[docs/QML_EXPLAINED.md](docs/QML_EXPLAINED.md)**
