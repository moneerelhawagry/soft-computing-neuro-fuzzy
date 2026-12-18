# Neuro-Fuzzy Clinical Decision Support System

**Faculty of Computing and Artificial Intelligence, Cairo University**  
*Department of Computer Science — Soft Computing Course (Project)*

---

## 📌 Project Overview
A modular **Hybrid Soft Computing System** built in Python combining:
1. **Part 1 — Artificial Neural Network from Scratch (`nn_toolbox/`):** Object-oriented MLP implemented from scratch using `numpy` only (no PyTorch, TensorFlow, Keras, or `sklearn.neural_network`), supporting architecture configuration, forward propagation, backpropagation, evaluation, prediction, and JSON model persistence.
2. **Part 2 — Neuro-Fuzzy Hybrid System (`hybrid/`):** Sequential integration where the trained Neural Network outputs a continuous disease probability, and a **Mamdani Fuzzy Inference System** (`scikit-fuzzy`) combines it with key clinical vitals to produce a calibrated risk score (`0–100`), triage level, and human-readable rule explanation.

---

## 📁 Repository Structure
```text
soft-computing-neuro-fuzzy/
├── nn_toolbox/
│   ├── __init__.py
│   ├── activations.py      # Sigmoid, ReLU, Tanh, Softmax (+ derivatives)
│   ├── losses.py           # MSE, BinaryCrossEntropy (+ derivatives)
│   ├── layers.py           # DenseLayer (init, forward, backward, state)
│   ├── persistence.py      # JSON save/load for weights, biases, and config
│   └── network.py          # NeuralNetwork (architecture, fit, predict, evaluate)
├── data/
│   ├── __init__.py
│   ├── loader.py           # Dataset loading, train-only scaling, train/val/test split
│   └── pima.csv            # Pima Indians Diabetes dataset (768 rows, 8 features)
├── hybrid/
│   ├── __init__.py
│   ├── fuzzy_system.py     # Membership functions, Mamdani rules, defuzzification
│   ├── generate_figures.py # Generates report plots into report/figures/
│   ├── neuro_fuzzy.py      # Sequential NN -> Fuzzy pipeline + rule trace
│   └── main.py             # End-to-end runner & Standalone NN vs. Hybrid comparison
├── tests/
│   ├── __init__.py
│   ├── test_nn.py          # Unit tests for NN components and persistence
│   └── test_hybrid.py      # Unit tests for data loader, fuzzy FIS, and hybrid flow
├── report/
│   ├── figures/            # Generated architecture, MF, training, metrics & case plots
│   └── trained_nn_model.json # Saved Stage 1 Neural Network weights & config
├── NEURO_FUZZY_TASK_SPLIT.md
├── NEURO_FUZZY_TASK_SPLIT.pdf
├── requirements.txt
└── README.md
```

---

## 👥 Team & Branch Ownership
| Member | Branch | Owned Modules |
|---|---|---|
| **Moneer** *(Team Lead)* | `moneer` | `nn_toolbox/network.py`, `nn_toolbox/__init__.py` |
| **Ahmed** | `ahmed` | `nn_toolbox/layers.py` |
| **Mustafa** | `mustafa` | `hybrid/fuzzy_system.py`, `hybrid/neuro_fuzzy.py`, `hybrid/main.py` |
| **Yamen** | `yamen` | `nn_toolbox/activations.py`, `nn_toolbox/losses.py`, `nn_toolbox/persistence.py` |
| **Omar** | `omar` | `data/loader.py`, `tests/test_nn.py`, `tests/test_hybrid.py` |

See [`NEURO_FUZZY_TASK_SPLIT.md`](./NEURO_FUZZY_TASK_SPLIT.md) for the complete interface contract, acceptance criteria, and report checklist.

---

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Tests
```bash
python -m unittest discover tests -v
```

### 3. Run the Hybrid System
```bash
python -m hybrid.main
```

---

## 🔀 Git Workflow for Team Members
1. Clone the repo and checkout your branch:
   ```bash
   git clone https://github.com/moneerelhawagry/soft-computing-neuro-fuzzy.git
   cd soft-computing-neuro-fuzzy
   git checkout <your-branch-name>
   ```
2. Implement and test your assigned files.
3. Commit and push to your branch, then open a Pull Request to `main`:
   ```bash
   git add .
   git commit -m "feat: implement <your-module>"
   git push -u origin <your-branch-name>
   ```
