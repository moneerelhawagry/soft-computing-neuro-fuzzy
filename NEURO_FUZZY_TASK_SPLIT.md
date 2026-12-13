# Hybrid Soft Computing System (Neuro-Fuzzy) — Engineering Blueprint & Task Split

**Course:** Soft Computing — Cairo University (FCAI, Dept. of Computer Science)  
**Team (5 Members):** Moneer, Ahmed, Mustafa, Yamen, Omar  
**Hybrid Track:** **Neuro-Fuzzy Clinical Decision Support System** (From-Scratch Neural Network + Mamdani Fuzzy Inference System)

---

## 1. System Architecture & Why It Impresses

### Problem & Application
* **Domain:** Medical Risk Triage (e.g., **Heart Disease** or **Diabetes Risk Assessment**).
* **The Limitation of a Standalone NN:** A Neural Network outputs a raw black-box probability (e.g., `0.53`) and makes a rigid binary decision at `0.50` — offering **no explanation** and ignoring clinical nuance on borderline cases.
* **How Neuro-Fuzzy Solves It (Sequential Integration):**
  1. **Stage 1 — From-Scratch Neural Network (`nn_toolbox/`):** Learns complex non-linear patterns across all clinical features and outputs a **Disease Probability** $P_{\text{NN}} \in [0, 1]$.
  2. **Stage 2 — Mamdani Fuzzy Inference System (`hybrid/fuzzy_system.py` via `scikit-fuzzy`):** Combines $P_{\text{NN}}$ with key interpretable patient vitals (e.g., **Age**, **Blood Pressure / Glucose**, **Cholesterol / BMI**) using linguistic membership functions (`Low`, `Moderate`, `High`) and expert IF-THEN rules to produce:
     * **Final Calibrated Risk Score (`0–100`)**
     * **Triage Action:** `Low Risk (Routine)` / `Moderate Risk (Follow-up)` / `High Risk (Urgent Referral)`
     * **Human-Readable Explanation:** Which fuzzy rules activated for that patient.

### Allowed Libraries Check
* **Part 1 (`nn_toolbox/`):** 100% from scratch in Python + `numpy` only (**no** PyTorch, TensorFlow, Keras, or `sklearn.neural_network`).
* **Part 2 (`hybrid/` Fuzzy part only):** `scikit-fuzzy` (`skfuzzy`) is explicitly permitted by the project spec for the fuzzy logic component.

### Repository Structure
```text
project_root/
├── nn_toolbox/
│   ├── __init__.py
│   ├── activations.py          # Yamen: Sigmoid, ReLU, Tanh, Softmax (+ derivatives)
│   ├── losses.py               # Yamen: MSE, BinaryCrossEntropy (+ derivatives)
│   ├── layers.py               # Ahmed: DenseLayer (init, forward, backward, update)
│   ├── persistence.py          # Yamen: JSON save/load for weights, biases, config
│   └── network.py              # Moneer: NeuralNetwork (architecture, fit, predict, evaluate)
├── data/
│   └── loader.py               # Omar: Dataset loading, train-only scaling, train/val/test split
├── hybrid/
│   ├── __init__.py
│   ├── fuzzy_system.py         # Mustafa: Membership functions, Mamdani rules, defuzzification
│   ├── neuro_fuzzy.py          # Mustafa: Sequential NN -> Fuzzy pipeline + rule explanation
│   └── main.py                 # Mustafa: End-to-end runner, Standalone NN vs. Hybrid comparison
├── tests/
│   ├── test_nn.py              # Omar: Unit tests for NN layers, backprop, convergence, save/load
│   └── test_hybrid.py          # Omar: Unit tests for data loader, fuzzy engine, hybrid pipeline
└── report/
    └── Project_Report.pdf      # All members (see Section 5)
```

---

## 2. Shared Interface Contract (Agree Before Coding)

All 5 members build against these exact interfaces so modules plug together cleanly:

* **Activation interface:** `forward(z: np.ndarray) -> np.ndarray` and `backward(z: np.ndarray) -> np.ndarray`.
* **Loss interface:** `compute(y_true, y_pred) -> float` and `gradient(y_true, y_pred) -> np.ndarray`.
* **Layer interface (`DenseLayer`):**
  * `__init__(input_dim: int, output_dim: int, activation: Activation, init_method: str = "xavier")`
  * `forward(x: np.ndarray) -> np.ndarray`
  * `backward(d_out: np.ndarray, learning_rate: float) -> np.ndarray`
  * `get_state() -> dict` / `set_state(state: dict)`
* **Network interface (`NeuralNetwork`):**
  * Configurable architecture (`layer_sizes` / `add_layer`) + hyperparameters (`learning_rate`, `epochs`, `batch_size`, `loss`, `seed`)
  * `fit(X_train, y_train, X_val=None, y_val=None, verbose=True) -> dict`
  * `predict(X) -> np.ndarray` (probabilities) and `predict_classes(X, threshold=0.5) -> np.ndarray`
  * `evaluate(X, y) -> dict`
  * `save(filepath: str)` / `NeuralNetwork.load(filepath: str) -> NeuralNetwork`
* **Fuzzy & Hybrid interface:**
  * `FuzzyRiskSystem.assess(nn_prob: float, age: float, bp_or_glucose: float, chol_or_bmi: float) -> dict` returning `{"risk_score": float, "triage_level": str, "fired_rules": list[str]}`
  * `NeuroFuzzySystem.predict_patient(raw_features, scaled_features) -> dict`

---

## 3. Team Task Assignments

### Member 1: Moneer — *NN Core Engine, Training Loop & System Architecture Lead*
**Owned Files:** `nn_toolbox/network.py`, `nn_toolbox/__init__.py`

**Responsibilities:**
1. **Network Architecture & Hyperparameter Configuration (Part 1 — 1 mark):**
   * Build `NeuralNetwork` supporting flexible multi-layer configuration (input, hidden, output sizes + per-layer activations) and hyperparameters (`learning_rate`, `epochs`, `batch_size`, `loss_fn`, `seed`).
2. **Training Loop (`fit`):**
   * Implement mini-batch gradient descent: shuffle training samples per epoch, run forward pass across layers, compute loss, run backward pass in reverse order, and track training/validation loss & accuracy history.
3. **Inference & Evaluation (`predict`, `predict_classes`, `evaluate`):**
   * Return raw probability outputs (critical because Stage 2 Fuzzy Logic consumes continuous NN probabilities, not just 0/1 labels!) plus loss/accuracy evaluation.
4. **System Architecture Lead:**
   * Draft the initial OOP class diagram & Sequential Neuro-Fuzzy data-flow diagram (for the Report Appendix) and oversee integration between `nn_toolbox` and `hybrid/`.

**Acceptance Criteria:**
* Converges on XOR and achieves strong validation accuracy/loss on the chosen medical dataset.
* Cleanly exposes continuous probability outputs in `[0, 1]` for the Fuzzy stage.

---

### Member 2: Ahmed — *Dense Layer, Weight Initialization & Backpropagation Math*
**Owned Files:** `nn_toolbox/layers.py`

**Responsibilities:**
1. **Layer Representation & Initialization:**
   * Implement `DenseLayer` with weights `W`, biases `b`, and forward caches (`X`, `Z`, `A`).
   * Support `xavier` (for `Sigmoid`/`Tanh`), `he` (for `ReLU`), and `random` weight initialization.
2. **Forward Propagation (Part 1 — 1 mark):**
   * Implement `forward(X)` computing $Z = XW + b$ and $A = \sigma(Z)$.
3. **Backpropagation (Part 1 — 1 mark):**
   * Implement `backward(dA, learning_rate)` via the chain rule:
     * $dZ = dA \odot \sigma'(Z)$
     * $dW = \frac{1}{m} X^T dZ$, $db = \frac{1}{m} \sum dZ$, $dX = dZ W^T$
     * Update $W \leftarrow W - \eta \cdot dW$ and $b \leftarrow b - \eta \cdot db$, and return $dX$.
4. **Serialization Hooks:**
   * Implement `get_state()` and `set_state()` for clean weight/bias/config export and import.

**Acceptance Criteria:**
* Works for any batch size `m` (including single-patient inference `m=1`).
* Verified with shape assertions and convergence tests.

---

### Member 3: Mustafa — *Fuzzy Inference System, Hybrid Pipeline & Experiments*
**Owned Files:** `hybrid/fuzzy_system.py`, `hybrid/neuro_fuzzy.py`, `hybrid/main.py`, `hybrid/__init__.py`

**Responsibilities:**
1. **Fuzzy Inference System (`fuzzy_system.py` — Part 2 — 2 marks):**
   * Using `scikit-fuzzy`, define fuzzy **Antecedents** (`nn_probability`, plus 2–3 raw clinical inputs like `age`, `blood_pressure`/`glucose`, `cholesterol`/`bmi`) and **Consequent** (`final_risk` from `0` to `100`).
   * Define clear Triangular/Trapezoidal membership functions (`Low`, `Moderate`, `High`) and a clinically intuitive **Mamdani Rule Base** (e.g., 10–15 well-justified IF-THEN rules).
   * Implement centroid defuzzification + a helper that reports **which rules fired** and maps the score to a triage label (`Low`, `Moderate`, `High`).
2. **Sequential Hybrid Integration (`neuro_fuzzy.py` — Part 2 — 1 mark):**
   * Connect the trained `NeuralNetwork` (`nn_toolbox`) to `FuzzyRiskSystem`: pass scaled features to NN → get $P_{\text{NN}}$ → pass $P_{\text{NN}}$ + unscaled clinical vitals to Fuzzy System → return final risk score, triage level, and explanation.
3. **Evaluation & Comparison Runner (`main.py` — Part 2 — 1 mark):**
   * Run and compare **Standalone NN** vs. **Hybrid Neuro-Fuzzy** on the unseen test set (accuracy, precision, recall, F1, confusion matrix).
   * Highlight **3–5 concrete borderline patient case studies** showing how Neuro-Fuzzy catches risk and explains *why* where a standalone NN only gives a raw number.
   * Save the trained NN model (`save()`) and demonstrate reloading it (`load()`) to run hybrid inference.

**Acceptance Criteria:**
* `python -m hybrid.main` runs end-to-end, prints comparison metrics + patient case-study explanations, and saves/reloads the trained model.

---

### Member 4: Yamen — *Activations, Loss Functions & Model Persistence (Save/Load)*
**Owned Files:** `nn_toolbox/activations.py`, `nn_toolbox/losses.py`, `nn_toolbox/persistence.py`

**Responsibilities:**
1. **Activation Functions (`activations.py`):**
   * Implement `Activation` base class and `Sigmoid`, `ReLU`, `Tanh`, `Softmax` (or `Linear`), each with `forward(z)` and `backward(z)` (with numerical clipping so `exp` never overflows).
   * Add `get_activation(name: str)` lookup helper.
2. **Loss Functions (`losses.py`):**
   * Implement `Loss` base class and `MSE` + `BinaryCrossEntropy` (with `1e-12` epsilon clipping to prevent `log(0)`), each with `compute(y_true, y_pred)` and `gradient(y_true, y_pred)`.
   * Add `get_loss(name: str)` lookup helper.
3. **Model Saving & Loading (`persistence.py` — Part 1 — 1 mark):**
   * Implement `save_model(network, filepath)` and `load_model(filepath)` using JSON:
     * Store architecture (layer dimensions, activation names), hyperparameters (`learning_rate`, `loss_name`, etc.), and weights/biases.
     * Reconstruct a working `NeuralNetwork` from JSON that gives identical predictions without retraining.

**Acceptance Criteria:**
* `predict(X)` before saving and after loading produces identical outputs (`np.allclose`).
* Numerically stable across extreme positive/negative inputs.

---

### Member 5: Omar — *Dataset Pipeline, Evaluation Metrics & Automated Tests*
**Owned Files:** `data/loader.py`, `tests/test_nn.py`, `tests/test_hybrid.py`

**Responsibilities:**
1. **Dataset Pipeline (`data/loader.py` — Part 2 — 1 mark):**
   * Load and clean the selected clinical dataset (e.g., **Heart Disease** or **Pima Indians Diabetes**), handling any missing values cleanly.
   * Split into **Train / Validation / Test** (e.g., 60% / 20% / 20% stratified).
   * Fit feature scaling (`StandardScaler` / z-score math in `numpy`) **on `X_train` only**, and return **both** scaled features (for NN) and raw unscaled clinical values (for Fuzzy rules!).
2. **Evaluation Metrics:**
   * Implement `compute_metrics(y_true, y_pred_labels)` returning Accuracy, Precision, Recall, F1-score, and Confusion Matrix.
3. **Automated Tests (`tests/test_nn.py`, `tests/test_hybrid.py`):**
   * Write `unittest` tests covering:
     * Activation & loss math/shapes.
     * `DenseLayer` forward/backward shapes.
     * `NeuralNetwork` XOR convergence + save/load round-trip.
     * Data loader shapes, zero-leakage scaling, and no-NaN checks.
     * `FuzzyRiskSystem` boundary tests (low-risk vs. high-risk inputs) and end-to-end hybrid smoke test.

**Acceptance Criteria:**
* `python -m unittest discover tests -v` passes 100% of tests.

---

## 4. Compliance Checklist

- [ ] **From-Scratch NN:** `nn_toolbox/` uses only Python + `numpy` (no PyTorch, TensorFlow, Keras, or `sklearn.neural_network`).
- [ ] **Fuzzy Library Scope:** `scikit-fuzzy` is used strictly inside `hybrid/fuzzy_system.py`.
- [ ] **Incremental AI Usage:** Each member builds and understands their own files, keeping code simple and consistent with lab concepts.
- [ ] **Oral Defense Readiness:** Every member can explain forward/backward propagation, save/load, membership functions, Mamdani rules, and defuzzification, and can modify a rule, activation, or layer live if asked.

---

## 5. Report & Submission Plan (Part 3 — 2 Marks)

1. **Problem & Dataset** *(Omar + Mustafa)*: Clinical problem statement, dataset features, target distribution, train-only normalization.
2. **Justification & Architecture** *(Moneer + Mustafa)*: Why NN + Fuzzy Logic fit together (accuracy + interpretability), Sequential architecture diagram, membership function plots, and fuzzy rule table.
3. **Experiments, Results & Screenshots** *(Mustafa + Omar)*: NN training loss curve, Standalone NN vs. Hybrid Neuro-Fuzzy metrics, borderline patient case studies with fired rules, and terminal screenshots.
4. **Appendix (Mandatory!)** *(All 5 Members)*:
   * **Initial Design (Before AI):** Class diagram & pseudocode created before using AI.
   * **AI Usage Log:** How AI was used incrementally per module + the **exact prompts** used.
5. **Final Submission Zip:**
   * Package `code/` + `report/` into **one `.zip` file** named:  
     `TA’sName_Group_Project_ID1_ID2_ID3_ID4_ID5.zip`
