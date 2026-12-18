"""Mamdani Fuzzy Inference System using scikit-fuzzy (Owner: Mustafa)."""

from __future__ import annotations

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


class FuzzyRiskSystem:
    """Mamdani Fuzzy Inference System for clinical risk triage.

    Combines Stage 1 Neural Network probability (P_NN) with key interpretable
    patient vitals (age, blood pressure/glucose, cholesterol/BMI) to produce a
    calibrated risk score (0-100), triage level, and fired rule explanations.
    """

    def __init__(self) -> None:
        self._build_system()

    def _build_system(self) -> None:
        """Define fuzzy antecedents, consequent, membership functions, and rules."""
        # Antecedents
        self.nn_prob = ctrl.Antecedent(np.linspace(0.0, 1.0, 101), "nn_probability")
        self.age = ctrl.Antecedent(np.linspace(20.0, 90.0, 71), "age")
        self.bp_or_glucose = ctrl.Antecedent(
            np.linspace(60.0, 220.0, 161), "bp_or_glucose"
        )
        self.chol_or_bmi = ctrl.Antecedent(
            np.linspace(100.0, 400.0, 301), "chol_or_bmi"
        )

        # Consequent
        self.final_risk = ctrl.Consequent(
            np.linspace(0.0, 100.0, 101), "final_risk", defuzzify_method="centroid"
        )

        # Membership functions: NN Probability
        self.nn_prob["low"] = fuzz.trimf(self.nn_prob.universe, [0.0, 0.0, 0.45])
        self.nn_prob["moderate"] = fuzz.trimf(self.nn_prob.universe, [0.30, 0.50, 0.70])
        self.nn_prob["high"] = fuzz.trimf(self.nn_prob.universe, [0.55, 1.0, 1.0])

        # Membership functions: Age (years)
        self.age["low"] = fuzz.trimf(self.age.universe, [20.0, 20.0, 42.0])
        self.age["moderate"] = fuzz.trimf(self.age.universe, [35.0, 50.0, 65.0])
        self.age["high"] = fuzz.trimf(self.age.universe, [58.0, 90.0, 90.0])

        # Membership functions: Blood Pressure (mmHg) or Glucose (mg/dL)
        self.bp_or_glucose["low"] = fuzz.trimf(
            self.bp_or_glucose.universe, [60.0, 60.0, 115.0]
        )
        self.bp_or_glucose["moderate"] = fuzz.trimf(
            self.bp_or_glucose.universe, [105.0, 130.0, 155.0]
        )
        self.bp_or_glucose["high"] = fuzz.trimf(
            self.bp_or_glucose.universe, [145.0, 220.0, 220.0]
        )

        # Membership functions: Cholesterol (mg/dL) or mapped BMI
        self.chol_or_bmi["low"] = fuzz.trimf(
            self.chol_or_bmi.universe, [100.0, 100.0, 200.0]
        )
        self.chol_or_bmi["moderate"] = fuzz.trimf(
            self.chol_or_bmi.universe, [180.0, 220.0, 260.0]
        )
        self.chol_or_bmi["high"] = fuzz.trimf(
            self.chol_or_bmi.universe, [240.0, 400.0, 400.0]
        )

        # Membership functions: Final Risk (0-100)
        self.final_risk["low"] = fuzz.trimf(self.final_risk.universe, [0.0, 0.0, 40.0])
        self.final_risk["moderate"] = fuzz.trimf(
            self.final_risk.universe, [30.0, 50.0, 70.0]
        )
        self.final_risk["high"] = fuzz.trimf(
            self.final_risk.universe, [60.0, 100.0, 100.0]
        )

        # Mamdani Rule Base (22 clinical IF-THEN rules; complete 81/81 coverage)
        self._rule_specs = [
            (
                "R1: IF nn_prob is high AND bp_or_glucose is high THEN final_risk is high",
                ctrl.Rule(
                    self.nn_prob["high"] & self.bp_or_glucose["high"],
                    self.final_risk["high"],
                ),
                lambda m: min(m["nn_prob"]["high"], m["bp_or_glucose"]["high"]),
            ),
            (
                "R2: IF nn_prob is high AND age is high THEN final_risk is high",
                ctrl.Rule(
                    self.nn_prob["high"] & self.age["high"],
                    self.final_risk["high"],
                ),
                lambda m: min(m["nn_prob"]["high"], m["age"]["high"]),
            ),
            (
                "R3: IF nn_prob is high AND chol_or_bmi is high THEN final_risk is high",
                ctrl.Rule(
                    self.nn_prob["high"] & self.chol_or_bmi["high"],
                    self.final_risk["high"],
                ),
                lambda m: min(m["nn_prob"]["high"], m["chol_or_bmi"]["high"]),
            ),
            (
                "R4: IF nn_prob is moderate AND bp_or_glucose is high AND age is high THEN final_risk is high",
                ctrl.Rule(
                    self.nn_prob["moderate"]
                    & self.bp_or_glucose["high"]
                    & self.age["high"],
                    self.final_risk["high"],
                ),
                lambda m: min(
                    m["nn_prob"]["moderate"],
                    m["bp_or_glucose"]["high"],
                    m["age"]["high"],
                ),
            ),
            (
                "R5: IF nn_prob is moderate AND chol_or_bmi is high AND bp_or_glucose is moderate THEN final_risk is high",
                ctrl.Rule(
                    self.nn_prob["moderate"]
                    & self.chol_or_bmi["high"]
                    & self.bp_or_glucose["moderate"],
                    self.final_risk["high"],
                ),
                lambda m: min(
                    m["nn_prob"]["moderate"],
                    m["chol_or_bmi"]["high"],
                    m["bp_or_glucose"]["moderate"],
                ),
            ),
            (
                "R6: IF nn_prob is high AND age is low AND bp_or_glucose is low THEN final_risk is moderate",
                ctrl.Rule(
                    self.nn_prob["high"]
                    & self.age["low"]
                    & self.bp_or_glucose["low"],
                    self.final_risk["moderate"],
                ),
                lambda m: min(
                    m["nn_prob"]["high"],
                    m["age"]["low"],
                    m["bp_or_glucose"]["low"],
                ),
            ),
            (
                "R7: IF nn_prob is moderate AND age is moderate THEN final_risk is moderate",
                ctrl.Rule(
                    self.nn_prob["moderate"] & self.age["moderate"],
                    self.final_risk["moderate"],
                ),
                lambda m: min(m["nn_prob"]["moderate"], m["age"]["moderate"]),
            ),
            (
                "R8: IF nn_prob is moderate AND bp_or_glucose is moderate THEN final_risk is moderate",
                ctrl.Rule(
                    self.nn_prob["moderate"] & self.bp_or_glucose["moderate"],
                    self.final_risk["moderate"],
                ),
                lambda m: min(
                    m["nn_prob"]["moderate"], m["bp_or_glucose"]["moderate"]
                ),
            ),
            (
                "R9: IF nn_prob is low AND bp_or_glucose is high AND chol_or_bmi is high THEN final_risk is moderate",
                ctrl.Rule(
                    self.nn_prob["low"]
                    & self.bp_or_glucose["high"]
                    & self.chol_or_bmi["high"],
                    self.final_risk["moderate"],
                ),
                lambda m: min(
                    m["nn_prob"]["low"],
                    m["bp_or_glucose"]["high"],
                    m["chol_or_bmi"]["high"],
                ),
            ),
            (
                "R10: IF nn_prob is low AND age is high AND bp_or_glucose is moderate THEN final_risk is moderate",
                ctrl.Rule(
                    self.nn_prob["low"]
                    & self.age["high"]
                    & self.bp_or_glucose["moderate"],
                    self.final_risk["moderate"],
                ),
                lambda m: min(
                    m["nn_prob"]["low"],
                    m["age"]["high"],
                    m["bp_or_glucose"]["moderate"],
                ),
            ),
            (
                "R11: IF nn_prob is low AND bp_or_glucose is low AND chol_or_bmi is low THEN final_risk is low",
                ctrl.Rule(
                    self.nn_prob["low"]
                    & self.bp_or_glucose["low"]
                    & self.chol_or_bmi["low"],
                    self.final_risk["low"],
                ),
                lambda m: min(
                    m["nn_prob"]["low"],
                    m["bp_or_glucose"]["low"],
                    m["chol_or_bmi"]["low"],
                ),
            ),
            (
                "R12: IF nn_prob is low AND age is low THEN final_risk is low",
                ctrl.Rule(
                    self.nn_prob["low"] & self.age["low"],
                    self.final_risk["low"],
                ),
                lambda m: min(m["nn_prob"]["low"], m["age"]["low"]),
            ),
            (
                "R13: IF nn_prob is high AND bp_or_glucose is moderate THEN final_risk is high",
                ctrl.Rule(
                    self.nn_prob["high"] & self.bp_or_glucose["moderate"],
                    self.final_risk["high"],
                ),
                lambda m: min(m["nn_prob"]["high"], m["bp_or_glucose"]["moderate"]),
            ),
            (
                "R14: IF nn_prob is low AND chol_or_bmi is high THEN final_risk is moderate",
                ctrl.Rule(
                    self.nn_prob["low"] & self.chol_or_bmi["high"],
                    self.final_risk["moderate"],
                ),
                lambda m: min(m["nn_prob"]["low"], m["chol_or_bmi"]["high"]),
            ),
            (
                "R15: IF nn_prob is low AND bp_or_glucose is low THEN final_risk is low",
                ctrl.Rule(
                    self.nn_prob["low"] & self.bp_or_glucose["low"],
                    self.final_risk["low"],
                ),
                lambda m: min(m["nn_prob"]["low"], m["bp_or_glucose"]["low"]),
            ),
            (
                "R16: IF nn_prob is low AND age is moderate AND bp_or_glucose is moderate THEN final_risk is low",
                ctrl.Rule(
                    self.nn_prob["low"]
                    & self.age["moderate"]
                    & self.bp_or_glucose["moderate"],
                    self.final_risk["low"],
                ),
                lambda m: min(
                    m["nn_prob"]["low"],
                    m["age"]["moderate"],
                    m["bp_or_glucose"]["moderate"],
                ),
            ),
            (
                "R17: IF nn_prob is moderate AND bp_or_glucose is high THEN final_risk is high",
                ctrl.Rule(
                    self.nn_prob["moderate"] & self.bp_or_glucose["high"],
                    self.final_risk["high"],
                ),
                lambda m: min(m["nn_prob"]["moderate"], m["bp_or_glucose"]["high"]),
            ),
            (
                "R18: IF nn_prob is moderate AND age is high AND chol_or_bmi is high THEN final_risk is high",
                ctrl.Rule(
                    self.nn_prob["moderate"]
                    & self.age["high"]
                    & self.chol_or_bmi["high"],
                    self.final_risk["high"],
                ),
                lambda m: min(
                    m["nn_prob"]["moderate"],
                    m["age"]["high"],
                    m["chol_or_bmi"]["high"],
                ),
            ),
            # Coverage rules (R19-R22) so every linguistic combination fires a rule
            (
                "R19: IF nn_prob is low AND bp_or_glucose is high THEN final_risk is moderate",
                ctrl.Rule(
                    self.nn_prob["low"] & self.bp_or_glucose["high"],
                    self.final_risk["moderate"],
                ),
                lambda m: min(m["nn_prob"]["low"], m["bp_or_glucose"]["high"]),
            ),
            (
                "R20: IF nn_prob is moderate AND age is low AND bp_or_glucose is low THEN final_risk is low",
                ctrl.Rule(
                    self.nn_prob["moderate"]
                    & self.age["low"]
                    & self.bp_or_glucose["low"],
                    self.final_risk["low"],
                ),
                lambda m: min(
                    m["nn_prob"]["moderate"],
                    m["age"]["low"],
                    m["bp_or_glucose"]["low"],
                ),
            ),
            (
                "R21: IF nn_prob is moderate AND age is high AND bp_or_glucose is low THEN final_risk is moderate",
                ctrl.Rule(
                    self.nn_prob["moderate"]
                    & self.age["high"]
                    & self.bp_or_glucose["low"],
                    self.final_risk["moderate"],
                ),
                lambda m: min(
                    m["nn_prob"]["moderate"],
                    m["age"]["high"],
                    m["bp_or_glucose"]["low"],
                ),
            ),
            (
                "R22: IF nn_prob is high AND age is moderate AND bp_or_glucose is low THEN final_risk is moderate",
                ctrl.Rule(
                    self.nn_prob["high"]
                    & self.age["moderate"]
                    & self.bp_or_glucose["low"],
                    self.final_risk["moderate"],
                ),
                lambda m: min(
                    m["nn_prob"]["high"],
                    m["age"]["moderate"],
                    m["bp_or_glucose"]["low"],
                ),
            ),
        ]

        rules = [spec[1] for spec in self._rule_specs]
        self._control_system = ctrl.ControlSystem(rules)

    @staticmethod
    def _normalize_chol_or_bmi(value: float) -> float:
        """Map BMI values (<= 70) onto the cholesterol-equivalent universe [100, 400]."""
        if value <= 70.0:
            # Map BMI [15, 50] -> [120, 350]
            mapped = 120.0 + (value - 15.0) * (230.0 / 35.0)
            return float(np.clip(mapped, 100.0, 400.0))
        return float(np.clip(value, 100.0, 400.0))

    def _compute_memberships(
        self, nn_prob: float, age: float, bp_or_glucose: float, chol_or_bmi: float
    ) -> dict[str, dict[str, float]]:
        """Compute membership degrees for each antecedent term."""
        return {
            "nn_prob": {
                term: float(
                    fuzz.interp_membership(
                        self.nn_prob.universe, self.nn_prob[term].mf, nn_prob
                    )
                )
                for term in ("low", "moderate", "high")
            },
            "age": {
                term: float(
                    fuzz.interp_membership(self.age.universe, self.age[term].mf, age)
                )
                for term in ("low", "moderate", "high")
            },
            "bp_or_glucose": {
                term: float(
                    fuzz.interp_membership(
                        self.bp_or_glucose.universe,
                        self.bp_or_glucose[term].mf,
                        bp_or_glucose,
                    )
                )
                for term in ("low", "moderate", "high")
            },
            "chol_or_bmi": {
                term: float(
                    fuzz.interp_membership(
                        self.chol_or_bmi.universe,
                        self.chol_or_bmi[term].mf,
                        chol_or_bmi,
                    )
                )
                for term in ("low", "moderate", "high")
            },
        }

    @staticmethod
    def _score_to_triage(risk_score: float) -> str:
        """Map numeric risk score (0-100) to a clinical triage label."""
        if risk_score < 35.0:
            return "Low Risk (Routine)"
        if risk_score < 65.0:
            return "Moderate Risk (Follow-up)"
        return "High Risk (Urgent Referral)"

    def assess(
        self,
        nn_prob: float,
        age: float,
        bp_or_glucose: float,
        chol_or_bmi: float,
    ) -> dict:
        """Evaluate patient risk using the Mamdani Fuzzy Inference System.

        Args:
            nn_prob: Stage 1 Neural Network probability in [0, 1].
            age: Patient age in years.
            bp_or_glucose: Resting blood pressure (mmHg) or glucose (mg/dL).
            chol_or_bmi: Serum cholesterol (mg/dL) or BMI.

        Returns:
            Dictionary with keys:
                - risk_score (float): Defuzzified risk score in [0, 100].
                - triage_level (str): Clinical triage category.
                - fired_rules (list[str]): Descriptions of rules with non-zero firing strength.
        """
        p_nn = float(np.clip(nn_prob, 0.0, 1.0))
        age_c = float(np.clip(age, 20.0, 90.0))
        bp_c = float(np.clip(bp_or_glucose, 60.0, 220.0))
        chol_c = self._normalize_chol_or_bmi(chol_or_bmi)

        sim = ctrl.ControlSystemSimulation(self._control_system)
        sim.input["nn_probability"] = p_nn
        sim.input["age"] = age_c
        sim.input["bp_or_glucose"] = bp_c
        sim.input["chol_or_bmi"] = chol_c

        used_fallback = False
        try:
            sim.compute()
            risk_score = float(sim.output["final_risk"])
        except Exception:
            # Fallback if no rule fires strongly enough for centroid defuzzification
            used_fallback = True
            risk_score = float(p_nn * 100.0)

        memberships = self._compute_memberships(p_nn, age_c, bp_c, chol_c)
        fired_rules = []
        for desc, _, strength_fn in self._rule_specs:
            strength = strength_fn(memberships)
            if strength > 0.0:
                fired_rules.append(f"{desc} (strength={strength:.2f})")

        return {
            "risk_score": round(risk_score, 2),
            "triage_level": self._score_to_triage(risk_score),
            "fired_rules": fired_rules,
            "used_fallback": used_fallback,
        }
