"""Generate publication-quality report figures into report/figures/."""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from data.loader import compute_metrics, load_dataset
from hybrid.fuzzy_system import FuzzyRiskSystem
from hybrid.neuro_fuzzy import NeuroFuzzySystem
from nn_toolbox import NeuralNetwork


OUT_DIR = os.path.join("report", "figures")


def _style_box(ax, x, y, w, h, title, subtitle, fc, ec="#1e3a8a"):
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.8,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=8.3, color="#334155")


def plot_architecture(path: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.92,
        "Sequential Neuro-Fuzzy Clinical Decision Support Architecture",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
    )

    _style_box(ax, 0.03, 0.34, 0.19, 0.38, "Data Pipeline", "Pima Diabetes (768x8)\nTrain-only Median & Z-Score\nStratified 60/20/20", "#dbeafe", "#2563eb")
    _style_box(ax, 0.28, 0.45, 0.20, 0.32, "Stage 1: NN\n(From Scratch)", "Dense [8→16→8→1]\nReLU, ReLU, Sigmoid\nBCE Loss, 200 Epochs", "#dcfce7", "#16a34a")
    _style_box(ax, 0.28, 0.14, 0.20, 0.22, "Raw Clinical Vitals", "Unscaled Real Units:\nAge, Glucose, BMI", "#fef9c3", "#ca8a04")
    _style_box(ax, 0.55, 0.34, 0.21, 0.38, "Stage 2: Mamdani FIS", "scikit-fuzzy (22 Rules)\nTriangular MFs\nCentroid Defuzzification", "#ede9fe", "#7c3aed")
    _style_box(ax, 0.82, 0.34, 0.15, 0.38, "Decision Output", "Risk Score (0–100)\nTriage Level\nFired Rules Trace", "#fee2e2", "#dc2626")

    arrow_kw = dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=1.8, color="#334155")
    ax.annotate("", xy=(0.28, 0.61), xytext=(0.22, 0.56), arrowprops=arrow_kw)
    ax.text(0.25, 0.65, "X_scaled", ha="center", fontsize=7.5, color="#475569")

    ax.annotate("", xy=(0.28, 0.25), xytext=(0.22, 0.42), arrowprops=arrow_kw)
    ax.text(0.225, 0.27, "raw", ha="center", fontsize=7.5, color="#475569")

    ax.annotate("", xy=(0.55, 0.57), xytext=(0.48, 0.61), arrowprops=arrow_kw)
    ax.text(0.515, 0.64, "P_NN ∈ [0,1]", ha="center", fontsize=7.5, color="#166534", fontweight="bold")

    ax.annotate("", xy=(0.55, 0.44), xytext=(0.48, 0.25), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.82, 0.53), xytext=(0.76, 0.53), arrowprops=arrow_kw)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history: dict, path: str) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    ax1.plot(epochs, history["train_loss"], label="Train Loss (BCE)", color="#2563eb", lw=2.0)
    ax1.plot(epochs, history["val_loss"], label="Validation Loss (BCE)", color="#dc2626", lw=2.0, linestyle="--")
    ax1.set_title("Loss Convergence (200 Epochs)", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Binary Cross-Entropy Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="Train Accuracy", color="#16a34a", lw=2.0)
    ax2.plot(epochs, history["val_acc"], label="Validation Accuracy", color="#ea580c", lw=2.0, linestyle="--")
    ax2.set_title("Accuracy Progression (200 Epochs)", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.4, 0.9)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle("Stage 1 Neural Network Training Curves (Pima Indians Diabetes)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_membership_functions(fuzzy: FuzzyRiskSystem, path: str) -> None:
    vars_info = [
        (fuzzy.nn_prob, "NN Probability (P_NN)", "Probability"),
        (fuzzy.age, "Patient Age", "Years"),
        (fuzzy.bp_or_glucose, "Glucose (or BP)", "mg/dL (or mmHg)"),
        (fuzzy.chol_or_bmi, "BMI (Mapped to Chol. Scale)", "Mapped Value [100–400]"),
        (fuzzy.final_risk, "Output: Final Risk Score", "Risk Score [0–100]"),
    ]
    colors = {"low": "#16a34a", "moderate": "#f59e0b", "high": "#dc2626"}

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    axes_flat = axes.ravel()
    for ax, (var, title, xlabel) in zip(axes_flat, vars_info):
        for term in ("low", "moderate", "high"):
            ax.plot(var.universe, var[term].mf, label=term.capitalize(), color=colors[term], lw=2.0)
            ax.fill_between(var.universe, var[term].mf, alpha=0.12, color=colors[term])
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("Membership (μ)", fontsize=9)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    axes_flat[-1].axis("off")
    axes_flat[-1].text(
        0.5,
        0.55,
        "Mamdani FIS Summary\n\n"
        "• 4 Antecedents (3 terms each)\n"
        "• 1 Consequent (Final Risk 0–100)\n"
        "• 22 Clinical IF-THEN Rules\n"
        "• Centroid Defuzzification\n"
        "• 0 Fallbacks on Val & Test Sets",
        ha="center",
        va="center",
        fontsize=10.5,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#64748b", lw=1.2),
    )

    fig.suptitle("Mamdani Fuzzy Membership Functions (scikit-fuzzy)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_and_confusion(nn_metrics: dict, hybrid_metrics: dict, path: str) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.4))

    labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    nn_vals = [nn_metrics["accuracy"], nn_metrics["precision"], nn_metrics["recall"], nn_metrics["f1"]]
    hy_vals = [hybrid_metrics["accuracy"], hybrid_metrics["precision"], hybrid_metrics["recall"], hybrid_metrics["f1"]]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, nn_vals, w, label="Standalone NN", color="#2563eb")
    b2 = ax1.bar(x + w / 2, hy_vals, w, label="Hybrid Neuro-Fuzzy", color="#7c3aed")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("Score")
    ax1.set_title("Test Set Metrics Comparison", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    for ax, cm, title, cmap in [
        (ax2, nn_metrics["confusion_matrix"], "Standalone NN\nConfusion Matrix", "Blues"),
        (ax3, hybrid_metrics["confusion_matrix"], "Hybrid Neuro-Fuzzy\nConfusion Matrix", "Purples"),
    ]:
        ax.imshow(cm, cmap=cmap, vmin=0)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])
        ax.set_title(title, fontweight="bold")
        for r in range(2):
            for c in range(2):
                color = "white" if cm[r, c] > cm.max() * 0.55 else "#0f172a"
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=14, fontweight="bold", color=color)

    fig.suptitle("Unseen Test Set Evaluation (N = 153, Risk Threshold = 55)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_borderline_cases(results: list[dict], y_test: np.ndarray, path: str) -> None:
    y_flat = np.asarray(y_test).ravel().astype(int)
    borderline = [
        (i, y_flat[i], r)
        for i, r in enumerate(results)
        if 0.35 <= r["nn_probability"] <= 0.65
    ][:8]

    names = [f"Pt #{i}\n(True={y})" for i, y, _ in borderline]
    nn_scores = [r["nn_probability"] * 100.0 for _, _, r in borderline]
    hy_scores = [r["risk_score"] for _, _, r in borderline]

    x = np.arange(len(borderline))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.axhspan(0, 35, color="#dcfce7", alpha=0.45, label="Low Risk Zone (<35)")
    ax.axhspan(35, 65, color="#fef9c3", alpha=0.45, label="Moderate Risk Zone (35–65)")
    ax.axhspan(65, 100, color="#fee2e2", alpha=0.45, label="High Risk Zone (>65)")

    ax.bar(x - w / 2, nn_scores, w, label="NN Prob × 100", color="#2563eb", edgecolor="#1e3a8a")
    ax.bar(x + w / 2, hy_scores, w, label="Fuzzy Risk Score", color="#7c3aed", edgecolor="#4c1d95")
    ax.axhline(55, color="#dc2626", linestyle="--", lw=1.5, label="Hybrid Threshold (55)")
    ax.axhline(50, color="#1e40af", linestyle=":", lw=1.3, label="NN Threshold (50)")

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Risk Score / Scaled Probability (0–100)")
    ax.set_title("Borderline Test Patients: Standalone NN vs. Calibrated Fuzzy Risk Score", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    d = load_dataset(seed=42)
    nn = NeuralNetwork(
        layer_sizes=[d["X_train"].shape[1], 16, 8, 1],
        activations=["relu", "relu", "sigmoid"],
        learning_rate=0.01,
        epochs=200,
        batch_size=32,
        loss="bce",
        seed=42,
    )
    history = nn.fit(d["X_train"], d["y_train"], X_val=d["X_val"], y_val=d["y_val"], verbose=False)

    model_path = os.path.join("report", "trained_nn_model.json")
    nn.save(model_path)
    reloaded_nn = NeuralNetwork.load(model_path)

    fuzzy = FuzzyRiskSystem()
    hybrid = NeuroFuzzySystem(
        nn_model=reloaded_nn,
        fuzzy_system=fuzzy,
        feature_indices=d["vital_indices"],
        risk_threshold=55.0,
    )
    nn_preds, hybrid_preds, results = hybrid.predict_batch(d["X_test_raw"], d["X_test"])
    nn_metrics = compute_metrics(d["y_test"], nn_preds)
    hybrid_metrics = compute_metrics(d["y_test"], hybrid_preds)

    plot_architecture(os.path.join(OUT_DIR, "architecture_diagram.png"))
    plot_training_curves(history, os.path.join(OUT_DIR, "training_curves.png"))
    plot_membership_functions(fuzzy, os.path.join(OUT_DIR, "fuzzy_membership_functions.png"))
    plot_metrics_and_confusion(nn_metrics, hybrid_metrics, os.path.join(OUT_DIR, "metrics_and_confusion.png"))
    plot_borderline_cases(results, d["y_test"], os.path.join(OUT_DIR, "borderline_comparison.png"))

    print("Generated 5 figures in:", OUT_DIR)
    for fname in sorted(os.listdir(OUT_DIR)):
        print(" -", os.path.join(OUT_DIR, fname))


if __name__ == "__main__":
    main()
