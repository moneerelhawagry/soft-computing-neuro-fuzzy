"""End-to-end runner: Standalone NN vs. Hybrid Neuro-Fuzzy comparison (Owner: Mustafa)."""

from __future__ import annotations

import os
import numpy as np

from hybrid.fuzzy_system import FuzzyRiskSystem
from hybrid.neuro_fuzzy import NeuroFuzzySystem


def _print_metrics(title: str, metrics: dict) -> None:
    """Pretty-print evaluation metrics dictionary."""
    print(f"\n=== {title} ===")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1']:.4f}")
    print(f"Confusion Matrix:\n{metrics['confusion_matrix']}")


def _select_borderline_cases(
    results: list[dict], y_true: np.ndarray, max_cases: int = 5
) -> list[tuple[int, int, dict]]:
    """Select up to max_cases borderline patients (NN prob near 0.50)."""
    y_flat = np.asarray(y_true).ravel()
    indexed = [
        (i, int(y_flat[i]), res)
        for i, res in enumerate(results)
        if 0.35 <= res["nn_probability"] <= 0.65
    ]
    if not indexed:
        # Fallback: pick patients closest to 0.50
        indexed = sorted(
            [(i, int(y_flat[i]), res) for i, res in enumerate(results)],
            key=lambda item: abs(item[2]["nn_probability"] - 0.50),
        )
    return indexed[:max_cases]


def main() -> None:
    """Run training, saving/reloading, evaluation, and case-study explanations."""
    try:
        from data.loader import compute_metrics, load_dataset
        from nn_toolbox.network import NeuralNetwork
    except ImportError as exc:
        raise RuntimeError(
            "hybrid.main requires nn_toolbox.network (Member 1) and "
            "data.loader (Member 5) to be implemented."
        ) from exc

    # 1. Load dataset (scaled for NN, raw unscaled for Fuzzy rules)
    dataset = load_dataset()
    X_train = dataset["X_train"]
    y_train = dataset["y_train"]
    X_val = dataset["X_val"]
    y_val = dataset["y_val"]
    X_test_scaled = dataset["X_test"]
    X_test_raw = dataset["X_test_raw"]
    y_test = dataset["y_test"]
    vital_indices = dataset.get("vital_indices", (0, 1, 2))

    # 2. Train Stage 1 Neural Network
    input_dim = X_train.shape[1]
    nn = NeuralNetwork(
        layer_sizes=[input_dim, 16, 8, 1],
        activations=["relu", "relu", "sigmoid"],
        learning_rate=0.01,
        epochs=200,
        batch_size=32,
        loss="bce",
        seed=42,
    )
    print("Training Stage 1 Neural Network...")
    nn.fit(X_train, y_train, X_val=X_val, y_val=y_val, verbose=True)

    # 3. Save and reload trained NN model
    model_path = os.path.join("report", "trained_nn_model.json")
    os.makedirs("report", exist_ok=True)
    nn.save(model_path)
    reloaded_nn = NeuralNetwork.load(model_path)
    assert np.allclose(
        nn.predict(X_test_scaled), reloaded_nn.predict(X_test_scaled)
    ), "Reloaded model predictions do not match original model."
    print(f"\nSaved and reloaded NN model from: {model_path} (predictions match 100%)")

    # 4. Build Hybrid Neuro-Fuzzy System using reloaded NN
    fuzzy = FuzzyRiskSystem()
    hybrid = NeuroFuzzySystem(
        nn_model=reloaded_nn,
        fuzzy_system=fuzzy,
        feature_indices=vital_indices,
        risk_threshold=55.0,
    )

    # 5. Evaluate Standalone NN vs. Hybrid Neuro-Fuzzy on unseen test set
    nn_preds, hybrid_preds, results = hybrid.predict_batch(X_test_raw, X_test_scaled)
    fallback_count = sum(1 for r in results if r.get("used_fallback"))

    nn_metrics = compute_metrics(y_test, nn_preds)
    hybrid_metrics = compute_metrics(y_test, hybrid_preds)

    _print_metrics("Standalone Neural Network (Test Set)", nn_metrics)
    _print_metrics("Hybrid Neuro-Fuzzy System (Test Set)", hybrid_metrics)
    print(
        f"\nFuzzy Rule Coverage: {len(results) - fallback_count}/{len(results)} "
        f"patients (fallbacks: {fallback_count})"
    )

    # 6. Highlight 3-5 borderline patient case studies
    print("\n=== Borderline Patient Case Studies ===")
    cases = _select_borderline_cases(results, y_test, max_cases=5)
    for idx, true_label, res in cases:
        print(f"\nPatient #{idx} (True Label: {true_label}):")
        print(f"  {res['explanation']}")
        print(
            f"  Standalone NN Pred: {res['nn_prediction']} | "
            f"Hybrid Pred: {res['hybrid_prediction']}"
        )
        for rule in res["fired_rules"]:
            print(f"    - {rule}")


if __name__ == "__main__":
    main()
