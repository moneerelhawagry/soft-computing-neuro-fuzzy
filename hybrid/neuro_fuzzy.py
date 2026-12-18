"""Sequential Neuro-Fuzzy hybrid pipeline (Owner: Mustafa)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from hybrid.fuzzy_system import FuzzyRiskSystem


class NeuroFuzzySystem:
    """Sequential hybrid system combining a NeuralNetwork with FuzzyRiskSystem.

    Stage 1: NeuralNetwork predicts continuous disease probability P_NN in [0, 1]
             from scaled clinical features.
    Stage 2: FuzzyRiskSystem combines P_NN with raw unscaled clinical vitals
             (age, blood pressure/glucose, cholesterol/BMI) to produce a calibrated
             risk score (0-100), triage level, and fired rule explanations.
    """

    def __init__(
        self,
        nn_model: Any,
        fuzzy_system: FuzzyRiskSystem | None = None,
        feature_indices: tuple[int, int, int] = (0, 1, 2),
        risk_threshold: float = 50.0,
    ) -> None:
        self.nn_model = nn_model
        self.fuzzy_system = fuzzy_system if fuzzy_system is not None else FuzzyRiskSystem()
        self.feature_indices = feature_indices
        self.risk_threshold = risk_threshold

    @staticmethod
    def _first_present(mapping: Mapping[str, float], *keys: str) -> float:
        """Return the first key present with a non-None value (preserving 0)."""
        for key in keys:
            if key in mapping and mapping[key] is not None:
                return float(mapping[key])
        raise KeyError(f"Missing required vital key; expected one of {keys}.")

    def _extract_vitals(
        self, raw_features: Sequence[float] | np.ndarray | Mapping[str, float]
    ) -> tuple[float, float, float]:
        """Extract (age, bp_or_glucose, chol_or_bmi) from raw_features."""
        if isinstance(raw_features, Mapping):
            age = float(raw_features["age"])
            bp = self._first_present(
                raw_features, "bp_or_glucose", "blood_pressure", "glucose"
            )
            chol = self._first_present(
                raw_features, "chol_or_bmi", "cholesterol", "bmi"
            )
            return age, bp, chol

        arr = np.asarray(raw_features, dtype=float).ravel()
        idx_age, idx_bp, idx_chol = self.feature_indices
        return float(arr[idx_age]), float(arr[idx_bp]), float(arr[idx_chol])

    def predict_patient(
        self,
        raw_features: Sequence[float] | np.ndarray | Mapping[str, float],
        scaled_features: Sequence[float] | np.ndarray,
    ) -> dict[str, Any]:
        """Run sequential Neuro-Fuzzy inference for a single patient.

        Args:
            raw_features: Unscaled clinical features (array-like or dict).
            scaled_features: Scaled feature vector matching NN training distribution.

        Returns:
            Dictionary containing NN probability, calibrated fuzzy risk score,
            triage level, binary predictions, fired rules, and explanation.
        """
        x_scaled = np.asarray(scaled_features, dtype=float)
        if x_scaled.ndim == 1:
            x_scaled = x_scaled.reshape(1, -1)

        nn_prob = float(np.asarray(self.nn_model.predict(x_scaled)).ravel()[0])
        age, bp_or_glucose, chol_or_bmi = self._extract_vitals(raw_features)

        fuzzy_out = self.fuzzy_system.assess(
            nn_prob=nn_prob,
            age=age,
            bp_or_glucose=bp_or_glucose,
            chol_or_bmi=chol_or_bmi,
        )

        risk_score = fuzzy_out["risk_score"]
        triage_level = fuzzy_out["triage_level"]
        fired_rules = fuzzy_out["fired_rules"]
        used_fallback = bool(fuzzy_out.get("used_fallback", False))

        explanation = (
            f"NN Probability={nn_prob:.2f} | "
            f"Vitals(age={age:.0f}, bp/glucose={bp_or_glucose:.1f}, chol/bmi={chol_or_bmi:.1f}) -> "
            f"Risk Score={risk_score:.1f}/100 [{triage_level}]. "
            f"Fired {len(fired_rules)} rule(s)."
        )

        return {
            "nn_probability": round(nn_prob, 4),
            "nn_prediction": int(nn_prob >= 0.5),
            "risk_score": risk_score,
            "triage_level": triage_level,
            "hybrid_prediction": int(risk_score >= self.risk_threshold),
            "fired_rules": fired_rules,
            "used_fallback": used_fallback,
            "explanation": explanation,
        }

    def predict_batch(
        self, X_raw: np.ndarray, X_scaled: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Run sequential Neuro-Fuzzy inference over a batch of patients.

        Returns:
            Tuple of (nn_preds, hybrid_preds, full_results).
        """
        results = [
            self.predict_patient(raw_row, scaled_row)
            for raw_row, scaled_row in zip(X_raw, X_scaled)
        ]
        nn_preds = np.array([r["nn_prediction"] for r in results], dtype=int)
        hybrid_preds = np.array([r["hybrid_prediction"] for r in results], dtype=int)
        return nn_preds, hybrid_preds, results
