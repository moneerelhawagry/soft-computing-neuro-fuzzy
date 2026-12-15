"""Loss functions and gradients for the from-scratch neural network.

The shared DenseLayer contract averages parameter gradients over the batch.
Accordingly, gradient() returns per-sample derivatives (not divided by the
number of samples). For multi-output layers it averages across output columns;
DenseLayer performs the batch averaging during backpropagation.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Type

import numpy as np


class Loss(ABC):
    """Common interface for loss functions."""

    name = "loss"

    @abstractmethod
    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Return the mean loss over samples and output values."""

    @abstractmethod
    def gradient(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Return per-sample dL/dy_pred; batch averaging is done by DenseLayer."""

    @staticmethod
    def _validate(y_true, y_pred):
        actual = np.asarray(y_true, dtype=float)
        predicted = np.asarray(y_pred, dtype=float)
        if actual.shape != predicted.shape:
            raise ValueError("y_true and y_pred must have identical shapes.")
        if actual.size == 0:
            raise ValueError("Loss cannot be computed for empty arrays.")
        if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
            raise ValueError("y_true and y_pred must contain only finite values.")
        return actual, predicted

    @staticmethod
    def _output_count(values: np.ndarray) -> int:
        return 1 if values.ndim == 1 else int(values.shape[-1])


class MSE(Loss):
    """Mean Squared Error."""

    name = "mse"

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        actual, predicted = self._validate(y_true, y_pred)
        return float(np.mean((predicted - actual) ** 2))

    def gradient(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        actual, predicted = self._validate(y_true, y_pred)
        return 2.0 * (predicted - actual) / self._output_count(predicted)


class BinaryCrossEntropy(Loss):
    """Binary cross-entropy with epsilon clipping to avoid log(0)."""

    name = "binary_cross_entropy"

    def __init__(self, epsilon: float = 1e-12) -> None:
        if not 0.0 < epsilon < 0.5:
            raise ValueError("epsilon must be greater than 0 and less than 0.5.")
        self.epsilon = float(epsilon)

    def compute(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        actual, predicted = self._validate(y_true, y_pred)
        if not np.isin(actual, [0.0, 1.0]).all():
            raise ValueError("BinaryCrossEntropy targets must contain only 0 and 1.")
        probabilities = np.clip(predicted, self.epsilon, 1.0 - self.epsilon)
        values = -(
            actual * np.log(probabilities)
            + (1.0 - actual) * np.log(1.0 - probabilities)
        )
        return float(np.mean(values))

    def gradient(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        actual, predicted = self._validate(y_true, y_pred)
        if not np.isin(actual, [0.0, 1.0]).all():
            raise ValueError("BinaryCrossEntropy targets must contain only 0 and 1.")
        probabilities = np.clip(predicted, self.epsilon, 1.0 - self.epsilon)
        derivative = -actual / probabilities + (1.0 - actual) / (1.0 - probabilities)
        return derivative / self._output_count(predicted)


_LOSSES: Dict[str, Type[Loss]] = {
    "mse": MSE,
    "mean_squared_error": MSE,
    "meansquarederror": MSE,
    "binary_cross_entropy": BinaryCrossEntropy,
    "binarycrossentropy": BinaryCrossEntropy,
    "bce": BinaryCrossEntropy,
}


def get_loss(name: str) -> Loss:
    """Return a fresh loss instance using a case-insensitive name."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Loss name must be a non-empty string.")
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return _LOSSES[key]()
    except KeyError as exc:
        raise ValueError(
            f"Unknown loss '{name}'. Choose from: MSE, BinaryCrossEntropy."
        ) from exc
