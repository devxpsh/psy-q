# Implementation Plan: Mental Health Crisis Severity Detection (Hybrid QML)

## 1. Project Overview & Scientific Framing

* **Objective:** Benchmark a hybrid Quantum-Classical Machine Learning (QML) model against classical linear and deep NLP baselines for detecting mental health crisis severity tiers in social text.
* **Core Hypothesis:** While classical deep transformers achieve higher absolute accuracy due to massive parameter counts (~66M–110M), a shallow Variational Quantum Circuit (VQC) with 4–6 qubits and ~50–100 variational parameters can achieve competitive classification performance on compressed semantic embeddings through non-linear Hilbert space mappings.
* **The Control Safeguard (Addressing Examiner Critique):** Squeezing text embeddings down to 4 PCA components discards some semantic information. To prove whether any performance drop is due to PCA loss or the quantum circuit itself, we include an **intermediate control baseline: a Classical MLP trained on the exact same 4 PCA features**.
* **Living QML Primer:** We will maintain a dedicated plain-English document (`docs/QML_EXPLAINED.md`) explaining every quantum concept (qubits, Bloch sphere, angle embedding, entangling gates, Pauli measurements, barren plateaus) and why each architectural decision was made.

---

## 2. Locked-In Project Parameters

| Parameter | Decision | Rationale |
| :--- | :--- | :--- |
| **Data Acquisition** | **Autonomous Fetch** | Downloaded programmatically via Hugging Face / public Reddit mental health corpora (`suicide_watch`, depression, casual conversation dumps). |
| **Classes** | **4 Tiers (with 3-tier fallback)** | `0 - Normal`, `1 - Mild`, `2 - Moderate`, `3 - Crisis`. If validation shows heavy ambiguity between Mild and Moderate, we automatically provide the 3-tier fallback (`Low`, `Moderate`, `Crisis`). |
| **Compute** | **100% Local (Apple Silicon)** | Curated balanced sample size of $N \approx 3,200$ (~800 samples per class). This ensures all classical models and PennyLane simulations train locally within 15–30 minutes without locking your machine. |
| **Ablation Study** | **$Z\text{FeatureMap}$ vs. $ZZ\text{FeatureMap}$** | Isolates the exact role of **quantum entanglement**. Compares non-entangled single-qubit rotations against two-qubit entangling interactions. |
| **Documentation** | **Beginner-Friendly QML Guide** | Complete conceptual explanations written alongside code to prepare you for your evaluation/viva. |

---

## 3. Repository Architecture

```text
psy-q/
├── data/
│   ├── raw/                      # Downloaded raw text corpus (unmodified)
│   └── processed/                # Cleaned, labeled CSVs and stratified .npy splits
├── docs/
│   ├── project_plan.md           # This master implementation plan
│   └── QML_EXPLAINED.md          # Beginner-friendly QML guide & decision log
├── src/
│   ├── __init__.py
│   ├── config.py                 # Paths, random seeds (42), hyperparameters
│   ├── fetch_data.py             # Script to pull public text corpora autonomously
│   ├── data_prep.py              # Cleaning, regex, heuristic labeling, stratification
│   ├── classical_baselines.py    # Baseline 1: TF-IDF + LR/SVM; Baseline 2: DistilBERT
│   ├── classical_pca_mlp.py      # Baseline 3 (Control): Classical MLP on PCA features
│   ├── embeddings.py             # MiniLM-L6-v2 extraction & PCA dimensionality reduction
│   ├── qml_circuit.py            # PennyLane circuits (Z vs ZZ FeatureMap, VQC ansatz)
│   ├── hybrid_model.py           # PyTorch TorchLayer integration & forward pass
│   ├── train_qml.py              # Hybrid training loop with barren-plateau gradient logging
│   └── evaluate.py               # Unified evaluation suite (metrics, tables, confusion matrix)
├── results/
│   ├── figures/                  # Publication-ready plots (PNG/PDF)
│   └── metrics_summary.csv       # Side-by-side benchmark table
├── reports/
│   ├── final_report.md           # Comprehensive academic report
│   └── presentation_slides.md    # 10-slide defense presentation deck
├── requirements.txt
└── README.md
```

---

## 4. Phase-by-Phase Roadmap

### Phase 1: Environment Setup, Data Acquisition & Severity Labeling
* **Step 1.1:** Setup Python virtual environment and configure `requirements.txt` (`pennylane>=0.35`, `torch`, `transformers`, `sentence-transformers`, `scikit-learn`, `datasets`, `pandas`, `seaborn`, `matplotlib`).
* **Step 1.2:** Write `src/fetch_data.py` to autonomously pull public mental health post datasets (e.g., Reddit mental health / depression / suicidewatch corpora).
* **Step 1.3:** Text cleaning: remove URLs, user handles, markdown tags, and filter text to standard post lengths ($20 \le \text{words} \le 300$).
* **Step 1.4:** Apply 4-tier labeling heuristic:
  * `0 - Normal`: Everyday conversation, casual posts, positive/neutral tone.
  * `1 - Mild`: Stress, burnout, mild anxiety, venting without self-harm intent.
  * `2 - Moderate`: Severe distress, hopelessness, passive suicidal ideation.
  * `3 - Crisis`: Explicit suicidal intent, immediate danger, lethal means mentions.
* **Step 1.5:** Balance classes (~800 samples per class, $N \approx 3,200$ total) and stratify into 70% Train, 15% Validation, and 15% Test splits (seed `42`).
* **Deliverables:** `data/processed/dataset_stratified.csv`, `results/figures/class_distribution.png`.

---

### Phase 2: Classical Baselines & The Control Experiment
* **Step 2.1 — Baseline 1 (Linear Floor):** TF-IDF vectorizer ($1,000$–$3,000$ n-grams) + Logistic Regression & LinearSVC.
* **Step 2.2 — Baseline 2 (Deep Upper Bound):** Pretrained `distilbert-base-uncased`, fine-tuning the sequence classification head for 3 epochs with AdamW ($lr=2\times 10^{-5}$).
* **Step 2.3 — Baseline 3 (The Critical Control):** A lightweight 2-layer PyTorch MLP ($4 \to 16 \to 4$) trained directly on the 4 PCA features.
* **Step 2.4:** Benchmark and log Accuracy, Macro-Precision, Macro-Recall, Macro-F1, parameter counts, and inference latency per sample.
* **Deliverables:** `results/classical_baseline_metrics.json`, `results/figures/confusion_matrix_classical.png`.

---

### Phase 3: Semantic Embedding & PCA Compression
* **Step 3.1:** Extract 384-dimensional dense semantic vectors using `sentence-transformers/all-MiniLM-L6-v2`.
* **Step 3.2:** Fit PCA to reduce the 384 dimensions to 4 components.
* **Step 3.3:** Plot the cumulative explained variance curve across components to document the compression trade-off scientifically.
* **Step 3.4:** MinMax normalize the 4 components to the range $[0, \pi]$ for valid angle/phase encoding in quantum rotations.
* **Deliverables:** `results/figures/pca_variance_explained.png`, saved feature splits (`X_train_pca4.npy`, etc.).

---

### Phase 4: Hybrid Quantum-Classical Model (PennyLane + PyTorch)
* **Step 4.1:** Initialize PennyLane `default.qubit` simulator on 4 wires (qubits).
* **Step 4.2:** Circuit Architecture:
  * **Feature Encoding:** `ZZFeatureMap` mapping classical features into Hilbert space via single-qubit rotations and pairwise entangling gates $\exp(-i x_j x_k Z_j Z_k)$.
  * **Variational Ansatz:** 2–3 layers of `StronglyEntanglingLayers` (parameterized rotations $R(\alpha, \beta, \gamma)$ on each qubit + cyclical CNOT gates, ~48 variational parameters).
  * **Measurement:** Expectation values $\langle Z_i \rangle$ of Pauli-Z across all 4 qubits.
* **Step 4.3:** Hybrid PyTorch Module (`qml.qnn.TorchLayer`):
  $$\mathbf{x}_{\text{pca}} \xrightarrow{\text{Quantum Layer}} \langle \mathbf{Z} \rangle \xrightarrow{\text{Classical Head (Linear)}} \mathbf{z} \xrightarrow{\text{Softmax}} \mathbf{y}$$
* **Step 4.4:** Train with Adam optimizer ($lr=0.01$) and Cross-Entropy loss. Track gradient variance across epochs to empirically verify barren plateaus are avoided.
* **Deliverables:** `src/qml_circuit.py`, `src/hybrid_model.py`, `models/hybrid_qml_weights.pt`, `results/figures/qml_loss_and_gradient_variance.png`.

---

### Phase 5: Evaluation, Comparison & Ablation Studies
* **Step 5.1:** Evaluate all models on the identical held-out test split and build the final benchmark table:
  1. TF-IDF + Logistic Regression
  2. DistilBERT (66M params)
  3. Classical MLP on PCA-4 (~100 params)
  4. Hybrid QML on PCA-4 (~48 params)
* **Step 5.2 — Ablation Study ($Z$ vs. $ZZ$ FeatureMap):**
  * Train an identical quantum circuit using `ZFeatureMap` (separable, no entanglement).
  * Compare test F1 directly against `ZZFeatureMap` (entangled) to prove whether quantum entanglement produces a superior decision boundary.
* **Step 5.3:** Plot normalized confusion matrices side-by-side and create a Macro-F1 vs. $\log_{10}(\text{Parameters})$ trade-off chart.
* **Deliverables:** `results/metrics_summary.csv`, `results/figures/confusion_matrix_all_models.png`, `results/figures/ablation_study.png`.

---

### Phase 6: Academic Report, Clean Repository, Defense Slides & QML Guide
* **Step 6.1 — Living QML Primer (`docs/QML_EXPLAINED.md`):**
  * Plain-English conceptual explanations of every single quantum component, formula, and design choice so you can master the concepts.
* **Step 6.2 — Repository Packaging:** Clean directory layout, reproducible CLI commands, environment verification, and clean `README.md`.
* **Step 6.3 — Academic Report (`reports/final_report.md`):**
  * Full paper format: Abstract, Related Work, Mathematical Formulation, Methodology, Baseline Controls, Results & Discussion (highlighting parameter efficiency), Limitations, and Future Work.
* **Step 6.4 — Defense Slide Deck (`reports/presentation_slides.md`):**
  * 10-slide outline for your evaluation viva, including a dedicated "Viva Defense FAQ" covering answers to tough examiner questions.
* **Deliverables:** Complete GitHub-ready codebase, `docs/QML_EXPLAINED.md`, `reports/final_report.md`, and `reports/presentation_slides.md`.
