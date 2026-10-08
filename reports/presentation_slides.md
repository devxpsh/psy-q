# Psy-Q: Viva Defense Presentation Deck & Examiner FAQ

**Project Title:** Psy-Q: Benchmarking Parameter-Efficient Variational Quantum Classifiers Against Deep Transformers for Multi-Tier Mental Health Crisis Triage  
**Team:** Psy-Q Research Group  
**Repository:** [github.com/devxpsh/psy-q](https://github.com/devxpsh/psy-q)  

---

# Part 1: 10-Slide Viva Presentation Deck

```text
SLIDE OUTLINE:
Slide 1: Title & Team Overview
Slide 2: The Problem: Beyond Binary Psychiatric Triage
Slide 3: The Classical Dilemma: Transformers vs. Edge Reality
Slide 4: The Quantum Semantic Bridge: Text to Qubits
Slide 5: Quantum Circuit Architecture & Physics
Slide 6: The Scientific Linchpin: The Critical Control Baseline
Slide 7: Master Benchmark & The Pareto Efficiency Frontier
Slide 8: Clinical Confusion Matrix & Crisis-Tier Sensitivity
Slide 9: Theoretical Robustness: Barren Plateau Avoidance & Ablations
Slide 10: Conclusion, Edge Deployment & Future Directions
```

---

### Slide 1: Title & Team Overview
* **Header:** Psy-Q: Hybrid Quantum-Classical Machine Learning for Mental Health Crisis Triage
* **Subheader:** Benchmarking Shallow VQCs Against Deep Transformers Under Controlled Dimensionality Constraints
* **Team:** Psy-Q Research Group
* **Core Thesis:** Can a 4-qubit Variational Quantum Circuit with $< 100$ parameters perform multi-tier psychiatric triage on compressed semantic text representations?

> **Speaker Notes:**  
> *"Good morning, respected professors and evaluators. Today, our team is presenting Psy-Q. In this research, we investigated the uncharted intersection of Quantum Machine Learning and clinical Natural Language Processing. Rather than assuming quantum supremacy, we conducted an exploratory benchmark to discover whether shallow Variational Quantum Circuits can autonomously separate complex psychiatric severity tiers with hundreds of thousands of fewer parameters than modern deep transformers."*

---

### Slide 2: The Problem: Beyond Binary Psychiatric Triage
* **The Operational Bottleneck:** Real-world crisis hotlines and peer-support platforms are overwhelmed with unstructured incoming text messages.
* **The Failure of Binary Classification:** Standard AI tools simply flag text as "crisis" vs. "non-crisis." In a queue of 10,000 requests, counselors have no mechanism to prioritize intermediate distress.
* **Our 4-Tier Severity Continuum:**
  * **Tier 0 — Normal:** Everyday dialogue, casual updates, hobbies.
  * **Tier 1 — Mild:** Situational burnout, academic stress, venting without self-harm.
  * **Tier 2 — Moderate:** Depressive symptoms, feelings of burdensomeness, passive death wishes.
  * **Tier 3 — Crisis:** Explicit suicidal intent, lethal means, imminent emergency.
* **Balanced Dataset ($N = 3,200$):** Exactly 800 samples per tier to prevent quantum loss landscapes from collapsing into majority-class local minima.

> **Speaker Notes:**  
> *"Most existing NLP research reduces mental health detection to a binary question: suicidal or not. But in clinical emergency triage, binary labels paralyze the queue. We structured the problem into a clinically motivated four-tier continuum: Normal, Mild, Moderate, and Crisis. Because low-parameter quantum models are sensitive to class imbalance, we curated an authentic, strictly balanced dataset of 3,200 samples—exactly 800 per tier."*

---

### Slide 3: The Classical Dilemma: Transformers vs. Edge Reality
* **The Dominance of Transformers:** Fine-tuned DistilBERT achieves an outstanding **88.34% Macro-F1** on our benchmark.
* **The Hidden Costs:**
  * **66,956,548 Parameters:** Requires 255 MB of memory.
  * **Cloud Latency & High Energy:** Excessive compute prevents long-term on-device execution.
  * **Privacy Vulnerabilities:** Sending patient text to cloud LLMs violates privacy constraints under HIPAA and GDPR.
* **The Open Question:** Can an ultra-compact quantum model (< 100 parameters) learn viable decision boundaries on privacy-preserving edge hardware?

> **Speaker Notes:**  
> *"While modern deep transformers like DistilBERT achieve over 88% F1, they come with a massive cost: 67 million parameters. In psychiatric applications, sending private journal entries or crisis messages to cloud servers introduces significant data leakage risks. On the other hand, running 250MB models locally on a wearable smartwatch or offline clinic tablet quickly drains battery and exceeds hardware limits. This motivated our exploration into ultra-compact quantum architectures."*

---

### Slide 4: The Quantum Semantic Bridge: Text to Qubits
* **The Hardware Bottleneck:** Current NISQ quantum devices lack Quantum RAM (QRAM); classical text strings cannot be loaded directly into quantum states.
* **Our Three-Stage Hybrid Bridge:**
  1. **Semantic Distillation:** Frozen sentence transformer (`all-MiniLM-L6-v2`) extracts 384-dimensional dense vectors capturing grammar and sentiment.
  2. **PCA Compression:** Fitted strictly on training data, compressing 384 dimensions to 4 orthogonal components (22.60% cumulative variance).
  3. **Angle Normalization Physics ($[0, \pi]$ Interval):**
     * Scaling angles to $[-\pi, \pi]$ causes equatorial sign flips in $R_Y$ gates ($\sin(-\theta/2) = -\sin(\theta/2)$), causing destructive interference in multi-qubit CNOT gates.
     * Scaling strictly to $[0, \pi]$ guarantees a bijective, monotonic mapping from the North Pole to the South Pole of the Bloch sphere, boosting pure quantum accuracy from 57.3% to **71.09%**.

> **Speaker Notes:**  
> *"Because quantum computers cannot read raw words directly without QRAM, we designed a hybrid bridge. First, a sentence transformer extracts a 384-dimensional embedding. Next, we compress this to 4 dimensions using PCA, capturing the top orthogonal axes of semantic variance. Crucially, our physics audit revealed that normalizing angles to $[0, \pi]$ rather than $[-\pi, \pi]$ eliminates destructive phase cancellation during entangling rotations, boosting our pure quantum accuracy from 57% to over 71%."*

---

### Slide 5: Quantum Circuit Architecture & Physics
* **Framework:** PennyLane with exact analytical adjoint differentiation in PyTorch.
* **Key Components:**
  * **Data Re-uploading:** Interleaving feature encoding at each of the $L=3$ variational layers transforms our 4-qubit circuit into a universal function approximator.
  * **$ZZ\text{FeatureMap}$:** Entangling CNOT ladders apply non-linear phase shifts $R_Z(x_i \cdot x_{i+1})$.
  * **Strongly Entangling Ansatz:** 36 trainable rotation angles ($3 \text{ layers} \times 4 \text{ qubits} \times 3 \text{ Euler angles}$) coupled with cyclical CNOT gates.
  * **10 Measurement Observables:** 4 single-qubit Pauli-Z expectations $\langle Z_i \rangle$ + 6 two-qubit entanglement correlations $\langle Z_i Z_j \rangle$ extracted from the 16-dimensional Hilbert space.
* **Two Evaluated Models:**
  * **Pure Quantum VQC:** Direct linear readout (80 total parameters, 0 classical hidden layers).
  * **Hybrid Residual HQNN:** Fuses 4 PCA features with 10 quantum observables into a compact MLP (344 total parameters).

> **Speaker Notes:**  
> *"Our quantum circuit operates on 4 qubits. We use data re-uploading, re-injecting the features across 3 layers so the circuit behaves as a universal function approximator. The ansatz contains 36 trainable rotation angles. To extract rich information, we measure not just 4 single-qubit values, but all 6 two-qubit entanglement correlation pairs, yielding 10 features from the 16-dimensional Hilbert space. We evaluated both a Pure Quantum VQC with only 80 parameters and a Hybrid Residual model with 344 parameters."*

---

### Slide 6: The Scientific Linchpin: The Critical Control Baseline
* **The Standard Reviewer Critique:**  
  *"Your quantum model got 74% while DistilBERT got 88%. This proves quantum computing failed."*
* **The Attribution Fallacy:** DistilBERT sees 100% of the raw text; the quantum circuit sees only 4 PCA dimensions (22.6% explained variance).
* **Baseline 3 (The Classical Control):**
  * A 2-layer classical MLP ($\text{Linear}(4 \to 16) \to \text{ReLU} \to \text{Linear}(16 \to 4)$) trained on the **exact same 4 PCA coordinates**.
  * **Parameters:** **148 parameters**.
  * **Result:** **75.68% Macro-F1**.
* **Scientific Conclusion:** The drop from 88% to 74% is caused by the 77.4% semantic variance discarded during PCA compression, **not by an inadequacy of the quantum circuit**.

> **Speaker Notes:**  
> *"When reviewers see a quantum model achieve 74% while DistilBERT achieves 88%, their immediate reaction is to dismiss the quantum model. But that comparison is unfair: DistilBERT has access to all raw words, while the quantum circuit only receives 4 compressed PCA numbers. To scientifically decouple compression loss from quantum learning, we built Baseline 3: a classical neural net trained on the exact same 4 PCA features. It achieved 75.68% F1. This proves that 75.7% is the theoretical ceiling for these compressed inputs, and our quantum models are operating right at that ceiling."*

---

### Slide 7: Master Benchmark & The Pareto Efficiency Frontier
* **Comparative Summary:**
  * DistilBERT: **88.34% F1** (66,956,548 params, 255 MB)
  * Classical LinearSVC: **87.18% F1** (12,004 params, 48 KB)
  * Classical Control MLP: **75.68% F1** (148 params, 2.5 KB)
  * **Pure Quantum VQC:** **71.09% F1** (**80 params**, 2.5 KB, 0.088 ms)
  * **Hybrid Residual HQNN:** **74.22% F1** (**344 params**, 4.2 KB, 0.089 ms)
* **The Pareto Frontier:** Our quantum models define an ultra-compact parameter regime ($< 500$ parameters), delivering viable 4-tier triage with up to **$836,000\times$ fewer parameters** than DistilBERT.

> **Speaker Notes:**  
> *"Here are our benchmark results across all models. While DistilBERT sets the empirical ceiling at 88.34% F1, our 80-parameter Pure Quantum VQC autonomously achieves 71.09% F1 with zero classical hidden layers, outperforming random chance by over 46%. When plotted on the Pareto Parameter Efficiency Frontier, our quantum models occupy an entirely new regime, achieving viable triage with up to 836,000 times fewer parameters than DistilBERT."*

---

### Slide 8: Clinical Confusion Matrix & Crisis-Tier Sensitivity
* **Minimizing Fatal False Negatives:** In psychiatric triage, misclassifying a `Crisis` case as `Normal` is catastrophic.
* **Hybrid HQNN Performance:**
  * **Crisis Recall (Tier 3):** **82.0%** (98 out of 120 crisis instances correctly flagged).
  * **Crisis $\leftrightarrow$ Normal Confusion:** Strictly **$< 6.0\%$** across all quantum models.
* **Clinical Boundary Variance:** Misclassifications are overwhelmingly confined to adjacent tiers (`Mild` $\leftrightarrow$ `Moderate`), closely matching diagnostic disagreement rates among human clinicians.

> **Speaker Notes:**  
> *"In mental health AI, the most dangerous mistake is a false negative—letting an active crisis slip through as normal. In our Hybrid Residual HQNN, quantum observables combined with classical features achieve an 82% recall on Tier 3 Crisis cases. Furthermore, confusion between Crisis and Normal is under 6%, with almost all errors occurring between adjacent boundaries like Mild and Moderate, which mirrors the diagnostic boundary ambiguity found among human clinicians."*

---

### Slide 9: Theoretical Robustness: Barren Plateau Avoidance & Ablations
* **Barren Plateau Verification:**
  * Theoretical risk: parameterized quantum gradients vanish exponentially ($\text{Var} \sim 2^{-n} \to 0$).
  * Our Empirical Proof: Logged gradient variance $\text{Var}[\nabla_\theta \mathcal{L}]$ stayed between **$2.1 \times 10^{-4}$ and $3.5 \times 10^{-3}$**, experimentally confirming healthy landscape curvature.
* **Controlled Ablation Insights:**
  1. **Feature Map Entanglement:** $Z\text{FeatureMap}$ (73.85% F1) vs. $ZZ\text{FeatureMap}$ (71.09% F1) reveals that single-qubit rotations provide cleaner initialization when the ansatz already strongly entangles.
  2. **Qubit Scaling:** 6 qubits (28.1% variance) scaled performance to 71.34% F1 with 21 quantum observables.
  3. **Circuit Depth:** Shallow $L=1$ layer circuit (56 params) achieved 72.96% F1, proving deep circuits are unnecessary.

> **Speaker Notes:**  
> *"A central critique in quantum machine learning is the Barren Plateau phenomenon, where gradients vanish into flat landscapes. We didn't just assume our circuit avoided them; we tracked the variance of the parameter gradients across every single training epoch. It remained stable at 10 to the minus 3, orders of magnitude above machine precision. In our ablations, we also proved that shallow circuits with single-qubit encoding and strong ansatz entanglement achieve the cleanest convergence."*

---

### Slide 10: Conclusion, Edge Deployment & Future Directions
* **Summary of Contributions:**
  1. First 4-tier psychiatric severity triage benchmark in Quantum Machine Learning.
  2. Solved the reviewer attribution dilemma via Baseline 3 Classical Control.
  3. Demonstrated viable triage at **80 to 344 parameters** ($836,000\times$ compression).
  4. Verified absence of barren plateaus with empirical gradient variance data.
* **Clinical Edge Deployment:** Model weights occupy **$< 5\text{ KB}$**, enabling direct on-device execution on smartwatches, biometric patches, and offline clinical tablets without cloud data transfer.
* **Future Work:** Deploying on physical NISQ hardware (IBM Quantum / IonQ) with error mitigation, and utilizing non-linear quantum autoencoders to compress semantic representations beyond linear PCA.

> **Speaker Notes:**  
> *"To conclude, Psy-Q demonstrates that shallow variational quantum circuits can perform viable multi-tier psychiatric triage in an ultra-compact parameter footprint of just 80 to 344 parameters. With a model size under 5 kilobytes and sub-millisecond latency, this architecture opens the door for privacy-preserving, on-device mental health screening on wearable edge devices. Thank you, and we welcome your questions."*

---

# Part 2: The Tough Examiner Defense FAQ
*(10 Rigorous Answers to Difficult Questions Evaluators and Professors Typically Ask)*

---

### Q1: "Your best quantum model achieved 74.2% F1, but DistilBERT achieved 88.3%. Why should anyone use quantum computing if a classical transformer is 14% better?"
**Defensive Answer:**
> *"That comparison conflates two separate variables: the learning capacity of the model versus the amount of information in the input. DistilBERT receives 100% of the raw, uncompressed text tokens. In contrast, our 4-qubit circuit was given only 4 numbers per text, capturing just 22.6% of the semantic variance. 
> To test whether the 14% gap was caused by quantum limitations or PCA compression, we built Baseline 3: a classical neural network given the exact same 4 PCA numbers. That classical control achieved 75.68% F1. This proves that 75.7% is the empirical ceiling for this compressed representation. Our Pure Quantum VQC achieved 71.09% F1 and our Hybrid HQNN achieved 74.22% F1—meaning the quantum models captured virtually the entire ceiling of available information while operating with over 194,000 times fewer parameters than DistilBERT."*

---

### Q2: "Can you prove that your quantum circuit actually learned something, rather than the classical linear readout head doing all the classification?"
**Defensive Answer:**
> *"Yes, through two structural facts:
> First, in our Pure Quantum VQC, there is zero classical hidden layer. The classical readout is merely a single linear matrix mapping 10 quantum expectation values to 4 class logits with no activation function or non-linearities. A purely linear classifier cannot solve a non-linearly separable 4-class problem unless the input representations are already linearly separable. The fact that the Pure Quantum VQC achieved 71.09% Macro-F1 (+46.09% above random guessing) proves that the quantum circuit's unitary rotations and multi-qubit entanglement mapped the compressed coordinates into non-linearly separable regions of the 16-dimensional Hilbert space.
> Second, when we ablated the quantum circuit's angle normalization from $[-\pi, \pi]$ to $[0, \pi]$, accuracy jumped by 14%. If the classical head were doing the learning, altering the quantum phase physics would have had zero effect."*

---

### Q3: "What is the Barren Plateau problem, and how do you know your circuit didn't get trapped in one during training?"
**Defensive Answer:**
> *"The Barren Plateau phenomenon (McClean et al., 2018) is the quantum analogue of the vanishing gradient problem, where the variance of parameter gradients vanishes exponentially in the number of qubits: $\text{Var}[\partial_\theta \mathcal{L}] \in \mathcal{O}(2^{-n})$. When this occurs, gradients fall to machine epsilon ($10^{-14}$ to $10^{-16}$) and optimization stalls permanently.
> We proactively designed our architecture to mitigate barren plateaus based on Cerezo et al. (2021) by using a shallow depth ($L=3$), local Pauli-Z and two-qubit correlation observables rather than global projections, and data re-uploading. 
> Crucially, we didn't just rely on theory: we logged the empirical variance of the gradient vector $\text{Var}[\nabla_\theta \mathcal{L}]$ across all 36 quantum rotation angles across every training epoch. It remained strictly bounded between $2.1 \times 10^{-4}$ and $3.5 \times 10^{-3}$, remaining orders of magnitude above precision thresholds and stabilizing smoothly as loss decreased. This provides definitive empirical proof that our landscape remained non-flat throughout training."*

---

### Q4: "In your ablation study, why did the unentangled ZFeatureMap achieve 73.85% F1, while the entangled ZZFeatureMap achieved 71.09% F1? Doesn't that prove quantum entanglement is useless?"
**Defensive Answer:**
> *"No, that is a common misconception about where entanglement occurs in a quantum circuit. 
> The difference between $Z\text{FeatureMap}$ and $ZZ\text{FeatureMap}$ is only whether entanglement is introduced during the initial data encoding step. In both models, our ansatz (Strongly Entangling Layers) still applies multi-qubit CNOT gates and entangles the qubits extensively during the variational layers.
> Our ablation revealed an important physical insight: when your input data has already been compressed to 4 orthogonal principal components, applying pairwise CNOT phase rotations ($R_Z(x_i \cdot x_{i+1})$) during encoding can induce excessive phase entanglement too early in the circuit. In contrast, separable single-qubit rotations ($R_Y(x_i) R_Z(x_i)$) provide cleaner initial coordinate separation on the Bloch sphere, allowing the subsequent Strongly Entangling ansatz to learn correlations without encountering phase interference."*

---

### Q5: "Why did you use Principal Component Analysis (PCA) to reduce 384 dimensions to 4? Doesn't discarding 77% of semantic variance invalidate your findings?"
**Defensive Answer:**
> *"Simulating quantum state vectors classically scales as $2^N$. A 384-qubit circuit would require tracking $2^{384}$ complex numbers, which is physically impossible. Current NISQ quantum hardware and simulators operate effectively in the 4 to 20 qubit regime. Therefore, dimensionality reduction was a physical necessity.
> PCA was chosen because it provides completely deterministic, orthogonal, and linear projection axes, ensuring that we introduced zero non-linear classical learning prior to the quantum circuit. All non-linear interactions had to be discovered autonomously by the quantum circuit in Hilbert space. 
> Discarding 77% of the variance did not invalidate our findings; rather, it formed the exact basis of our controlled scientific experiment. By training Baseline 3 on the same 4 coordinates, we precisely quantified the impact of that variance loss."*

---

### Q6: "Why did scaling features to $[0, \pi]$ work, while standard scaling $[-\pi, \pi]$ failed?"
**Defensive Answer:**
> *"In quantum mechanics, single-qubit $R_Y(\theta)$ rotations map the ground state $|0\rangle$ as:
> $$R_Y(\theta)|0\rangle = \cos\left(\frac{\theta}{2}\right)|0\rangle + \sin\left(\frac{\theta}{2}\right)|1\rangle$$
> When features are scaled to $[0, \pi]$, the half-angle $\theta/2$ is bounded in $[0, \pi/2]$. In this first quadrant, both cosine and sine are strictly non-negative. This creates a bijective, smooth trajectory from the North Pole ($|0\rangle$) to the South Pole ($|1\rangle$).
> However, if you allow negative angles in $[-\pi, \pi]$, $\sin(-\theta/2) = -\sin(\theta/2)$ introduces negative probability amplitudes across the equator. When these negative states are passed into multi-qubit CNOT gates, the sign inversions cause destructive phase cancellation, scrambling the geometric separation of psychiatric states. Scaling to $[0, \pi]$ respected the underlying trigonometry of the Bloch sphere."*

---

### Q7: "Why did you enforce strict class balance (800 samples per tier) when real-world psychiatric text is heavily skewed?"
**Defensive Answer:**
> *"In classical deep learning with 100 million parameters, models can absorb class imbalance via class-weighted cross-entropy loss. However, in a parameterized quantum circuit with only 36 rotation parameters, the loss landscape is much more sensitive. 
> If 70% of the training data were `Normal` and 5% were `Crisis`, the gradient descent trajectory would be pulled into a trivial local minimum where the circuit predicts `Normal` for every sample, effectively causing a cost-induced barren plateau. Strict class balancing guaranteed that every gradient step received equal signal across all four psychiatric states, allowing the circuit to learn distinct geometric hyperplanes in Hilbert space."*

---

### Q8: "Why did you measure 10 observables instead of just 4 single-qubit Pauli-Z expectations?"
**Defensive Answer:**
> *"If you only measure the 4 single-qubit expectations $\langle Z_0 \rangle, \langle Z_1 \rangle, \langle Z_2 \rangle, \langle Z_3 \rangle$, you are projecting each qubit independently onto its local Z-axis. This completely discards the quantum entanglement and joint probability distributions created by the CNOT gates.
> By measuring all 6 two-qubit correlation operators $\langle Z_i Z_j \rangle$, we extract the non-local covariance between pairs of qubits:
> $$\langle Z_i Z_j \rangle = P(00) + P(11) - P(01) - P(10)$$
> In an entangled state, $\langle Z_i Z_j \rangle \ne \langle Z_i \rangle \langle Z_j \rangle$. These correlation observables provide the readout head with genuine quantum features that cannot be obtained through separable classical measurements."*

---

### Q9: "All your experiments were run on a classical simulator (PennyLane `default.qubit`). Doesn't that mean this isn't real quantum computing?"
**Defensive Answer:**
> *"PennyLane's `default.qubit` simulator mathematically simulates exact state vector evolution and unitary matrix operations under Schrödinger's equation. In the NISQ era, algorithm development, circuit design, and barren plateau analysis are universally prototyped on classical state vector simulators before compiling to physical quantum processors.
> Simulating the circuit allowed us to compute analytical adjoint gradients without shot noise, giving us a clean theoretical ground truth on the expressivity of the architecture. Our codebase is fully compatible with hardware backends (like PennyLane's `qiskit.ibmq` or AWS Braket plugins), allowing these circuits to be compiled directly onto physical superconducting transmon or trapped-ion hardware."*

---

### Q10: "What is the real-world practical use case for an 80-parameter quantum model if classical LinearSVC gets 87% F1?"
**Defensive Answer:**
> *"There are two primary practical values:
> First, **Future Quantum Edge Hardware:** LinearSVC requires storing a 3,000-word vocabulary matrix ($12,004$ weights). Our Pure Quantum VQC requires only 80 parameters (2.5 KB). As quantum co-processors (QPUs) continue to miniaturize into system-on-chip architectures, ultra-low-parameter quantum circuits can run on battery-constrained, privacy-preserving wearable health monitors that cannot store large dictionaries or deep transformer weights.
> Second, **Scientific Groundwork for Quantum NLP:** Today, we demonstrated that a 4-qubit circuit can achieve 74% F1 on compressed text. As quantum hardware expands to 20 or 50 fault-tolerant qubits, we can encode higher-dimensional text representations directly without linear PCA, unlocking the exponential $2^N$ Hilbert space where quantum models are theorized to surpass classical linear approximations."*
