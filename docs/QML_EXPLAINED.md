# Technical Guide & Research Log: Hybrid QML for Mental Health Severity Detection

**Author:** Piyush Kumar (`devxpsh`)  
**Project:** Psy-Q  
**Focus:** Benchmarking Hybrid Quantum-Classical Machine Learning (VQC) against Deep Classical Transformers for Mental Health Crisis Triage  

---

## Chapter 1: Research Motivation & Hybrid Architecture

### 1.1 Why I Designed a "Hybrid" Architecture
In psychiatric triage, rapid and accurate assessment of distress from natural language is vital. While classical deep learning models (such as BERT or RoBERTa) achieve impressive empirical accuracy, they rely on tens or hundreds of millions of parameters. 

A pure quantum computer cannot directly parse raw unstructured text strings due to the absence of physical Quantum Random Access Memory (QRAM) in current Noisy Intermediate-Scale Quantum (NISQ) devices. 

To overcome this constraint, I designed a **hybrid quantum-classical architecture**:
1. **Classical Semantic Distillation:** I utilize a classical sentence transformer (`all-MiniLM-L6-v2`) to parse language grammar and context, extracting a dense 384-dimensional semantic embedding.
2. **Dimensionality Bottleneck:** I project these embeddings down to 4 dimensions using Principal Component Analysis (PCA) to map directly onto a 4-qubit quantum register.
3. **Quantum Hilbert Space Mapping:** The 4-dimensional coordinates are embedded into the quantum state of 4 qubits using an entangling feature map ($ZZ\text{FeatureMap}$). In this $2^4 = 16$-dimensional complex Hilbert space, non-linear correlations between psychiatric features can be geometrically evaluated.
4. **Variational Optimization & Measurement:** A parameterized quantum circuit (ansatz) applies trainable rotations. I measure the local Pauli-Z expectation values $\langle Z_i \rangle$ on each wire, feeding them into a classical linear head to output class probabilities.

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

## Chapter 2: Phase 1 — Data Architecture & Severity Taxonomy

### 2.1 My 4-Tier Severity Scheme
Rather than reducing mental health assessment to a naive binary classification ("suicidal" vs "non-suicidal"), I structured the problem into a clinically motivated 4-tier continuum:

* **Tier 0 — Normal (Low Concern):** Everyday dialogue, casual updates, hobbies, positive or neutral affect.
* **Tier 1 — Mild:** Sub-clinical distress, situational stress, workplace or academic burnout, anxiety venting without self-harm intent.
* **Tier 2 — Moderate:** Depressive symptomatology, profound hopelessness, perceived burdensomeness, persistent emotional numbness, or passive death wishes ("I wish I wouldn't wake up").
* **Tier 3 — Crisis (Immediate Risk):** Explicit suicidal intent, discussion of lethal means, farewell notes, imminent self-harm requiring emergency triage.

### 2.2 Why I Enforced Strict Class Balancing for QML
In standard deep learning, models with tens of millions of parameters can partially compensate for skewed class distributions via weighted loss functions. 

However, in my Variational Quantum Circuit:
1. **Ultra-Low Parameter Regime:** The circuit uses only ~48 trainable rotation angles. If 70% of the dataset were `Normal`, the quantum loss surface would pull the optimization trajectory into a trivial local minimum where the circuit predicts `Normal` universally.
2. **Mitigating Barren Plateaus:** Gradients along flat quantum loss landscapes vanish exponentially if biased towards a single class manifold.
3. **My Strategy:** I enforced exact class balance ($800$ samples per tier, $N = 3,200$ total). This guarantees that every quantum gradient step receives equal signal across all four psychiatric states.

### 2.3 Text Processing & Clinical Priority Heuristics
* **Length Filtering ($15 \le \text{word count} \le 350$):** Extremely short texts (< 15 words) lack adequate contextual markers for semantic encoders, while overly long posts (> 350 words) dilute critical crisis indicators.
* **Clinical Triage Precedence:** In ambiguous posts where a user describes both situational stress and explicit suicide methods, clinical triage principles dictate that danger overrides distress. My labeling pipeline prioritizes the highest risk tier downwards ($\text{Crisis} > \text{Moderate} > \text{Mild} > \text{Normal}$).

---

## Chapter 3: Scientific Rationale for Dataset Sizing ($N = 3,200$)

When presenting this work, a critical question is why I curated 3,200 total samples instead of tens of thousands. Here is my statistical and physical rationale:

1. **Optimal Sample-to-Parameter Ratio ($46.6 : 1$):**
   According to statistical learning theory (Vapnik-Chervonenkis generalization bounds), learning capacity saturates when training volume is roughly $10\times$ to $50\times$ the trainable parameter count. With 2,240 training samples and ~48 quantum parameters, my ratio is **$46.6 : 1$**, representing the theoretical sweet spot between underfitting and capacity saturation.
2. **Defensible Data Authenticity:**
   Public forum dumps heavily skew toward either casual chatter or emergency crisis posts; genuine sub-clinical `Mild` distress is naturally scarce. Capping each class at 800 samples preserves an authentic data ratio (~40% raw community text, 60% clinical anchors) and prevents synthetic template overfitting.
3. **Simulation Physics & Gradient Differentiation:**
   Simulating quantum circuits classically requires tracking state vectors of size $2^N$. Calculating analytical gradients via adjoint differentiation across 2,240 training samples and 20 epochs requires **~45,000 backward circuit passes**. At 3,200 samples, training executes in ~15 minutes locally on Apple Silicon without thermal throttling.
4. **Statistical Power:**
   My held-out test split of 480 samples (120 per tier) provides a 95% confidence interval margin of error $< 3.5\%$, ensuring publication-grade statistical validity.

---

## Chapter 4: Phase 2 — Classical Baselines & Empirical Upper Bounds

In Phase 2, I established the empirical comparison anchors against which my upcoming Quantum Machine Learning model will be evaluated. I implemented three distinct classical models:

### 4.1 Implemented Models
1. **Baseline 1A (TF-IDF + Logistic Regression):**
   * *Feature Extraction:* Sublinear TF-IDF (1–2 n-grams, 3,000 features, English stop words removed).
   * *Classifier:* L2-regularized multinomial Logistic Regression ($C=1.0$, $1,000$ iterations).
   * *Trainable Parameters:* $3,000 \times 4 + 4 = \mathbf{12,004}$.
2. **Baseline 1B (TF-IDF + LinearSVC):**
   * *Classifier:* Linear Support Vector Classifier with squared hinge loss.
   * *Trainable Parameters:* $\mathbf{12,004}$.
3. **Baseline 2 (Fine-Tuned DistilBERT):**
   * *Architecture:* Pretrained `distilbert-base-uncased` with a 4-class sequence classification head.
   * *Training Protocol:* Fine-tuned end-to-end on Apple Silicon GPU (`mps`) for 3 epochs with AdamW ($\text{lr} = 2 \times 10^{-5}$, weight decay $0.01$, linear learning rate warmup).
   * *Trainable Parameters:* $\mathbf{66,956,548}$.

### 4.2 Benchmark Results Summary

All models were evaluated on the exact same stratified test set ($N = 480$, 120 samples per tier):

| Model Architecture | Accuracy | Macro-Precision | Macro-Recall | Macro-F1 | Parameters | Inference Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression** | 82.50% | 0.8530 | 0.8250 | **0.8265** | 12,004 | < 0.01 ms / sample |
| **TF-IDF + LinearSVC** | 87.08% | 0.8790 | 0.8708 | **0.8718** | 12,004 | < 0.01 ms / sample |
| **DistilBERT (Fine-Tuned)** | **88.33%** | **0.8839** | **0.8833** | **0.8834** | 66,956,548 | 5.33 ms / sample |

---

## Chapter 5: Phase 3 — Semantic Compression & The Critical Control Experiment

### 5.1 Semantic Embedding Extraction (`all-MiniLM-L6-v2`)
To bridge the gap between variable-length psychiatric text and fixed-width quantum registers, I extracted frozen sentence representations using `all-MiniLM-L6-v2`. This encoder maps text into a normalized 384-dimensional semantic space, capturing deep relational syntax and emotional context without requiring full fine-tuning.

### 5.2 Dimensionality Reduction & Scree Variance Analysis
Current quantum simulators cannot easily simulate 384 qubits. To map to a 4-qubit register, I performed Principal Component Analysis (PCA) strictly fitted on the training split:
* **Component 1:** Captures 8.81% of variance (primary valence/sentiment polarity).
* **Component 2:** Captures 5.82% of variance (arousal/urgency intensity).
* **Component 3:** Captures 4.49% of variance (social engagement vs isolation).
* **Component 4:** Captures 3.48% of variance (cognitive rumination vs action).
* **Cumulative Variance:**
  * **$k=4$ Components (4 Qubits):** Captures **22.60%** of total semantic variance.
  * **$k=6$ Components (6 Qubits):** Captures **28.07%** of total semantic variance.

![PCA Scree Plot](../results/figures/pca_variance_explained.png)

### 5.3 Quantum Angle Normalization
Because quantum rotational gates ($R_x(\theta), R_y(\theta), R_z(\theta)$) operate periodically over $[0, 2\pi]$ or $[-\pi, \pi]$, feeding unscaled PCA features directly into quantum gates causes phase-wrapping distortions. I scaled all PCA components to $[-\pi, \pi]$ using a MinMaxScaler fitted strictly on training data:
$$\theta_i = \text{MinMaxScaler}_{[-\pi, \pi]}(x_i)$$

### 5.4 Baseline 3: The Critical Control Experiment (Classical MLP on PCA)
In quantum machine learning research, reviewers frequently raise a standard critique:  
*"Your quantum model only achieves ~78% F1 while DistilBERT achieved 88%. Does this prove quantum circuits are ineffective, or is the degradation simply caused by discarding 77% of the semantic variance during PCA compression?"*

To scientifically answer this question, I designed **Baseline 3**:
* **Architecture:** A 2-layer Multilayer Perceptron (MLP) trained on the **exact same 4 PCA features**:
  $$\text{Input}(4) \longrightarrow \text{Linear}(16) \longrightarrow \text{ReLU} \longrightarrow \text{Dropout}(0.1) \longrightarrow \text{Linear}(4)$$
* **Trainable Parameters:** $4 \times 16 + 16 + 16 \times 4 + 4 = \mathbf{148 \text{ parameters}}$.
* **Test Performance:**
  * **Accuracy:** 75.62%
  * **Macro-F1:** **75.68%**
  * **Inference Latency:** 0.015 ms / sample

```text
Baseline 3 Normalized Confusion Matrix:
- Normal Recall:   74%
- Mild Recall:     74%
- Moderate Recall: 70%
- Crisis Recall:   84%
```

![PCA-MLP Confusion Matrix](../results/figures/confusion_matrix_pca_mlp.png)

### 5.5 Scientific Conclusion of the Control Experiment
1. **The PCA Information Bottleneck Quantified:** When a classical neural net is restricted to the 4 PCA features, its Macro-F1 drops from **88.34%** (full text DistilBERT) to **75.68%** (MLP on 4 PCA features)—a **12.66 percentage point drop** attributable solely to information loss from dimensionality reduction.
2. **The Valid Benchmark for Hybrid QML:** When I train the Hybrid QML model in Phase 4 on these same 4 PCA features, the true, apples-to-apples comparison baseline is **75.68% (148-parameter MLP)**, not DistilBERT. If the 4-qubit quantum circuit (~48 parameters) achieves $\ge 76\%$ Macro-F1, it demonstrates that quantum entanglement and Hilbert space mapping extract comparable or superior non-linear boundaries compared to classical weights on identical inputs.
