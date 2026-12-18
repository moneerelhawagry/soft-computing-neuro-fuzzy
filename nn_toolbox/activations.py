"""Activation functions and their derivatives for the from-scratch NN."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Type

import numpy as np


class Activation(ABC):
    """Common interface for all activation functions."""

    @abstractmethod
    def forward(self, z: np.ndarray) -> np.ndarray:
        """Apply the activation function."""

    @abstractmethod
    def backward(self, z: np.ndarray) -> np.ndarray:
        """Return the derivative/Jacobian with respect to the pre-activation."""


class Sigmoid(Activation):
    """Numerically stable logistic activation."""

    def forward(self, z: np.ndarray) -> np.ndarray:
        values = np.asarray(z, dtype=float)
        values = np.clip(values, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-values))

    def backward(self, z: np.ndarray) -> np.ndarray:
        activated = self.forward(z)
        return activated * (1.0 - activated)


class ReLU(Activation):
    """Rectified Linear Unit."""

    def forward(self, z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, np.asarray(z, dtype=float))

    def backward(self, z: np.ndarray) -> np.ndarray:
        return (np.asarray(z, dtype=float) > 0.0).astype(float)


class Tanh(Activation):
    """Hyperbolic tangent activation."""

    def forward(self, z: np.ndarray) -> np.ndarray:
        return np.tanh(np.asarray(z, dtype=float))

    def backward(self, z: np.ndarray) -> np.ndarray:
        activated = self.forward(z)
        return 1.0 - activated**2


class Softmax(Activation):
    """Softmax; backward returns a full Jacobian for each input sample."""

    def forward(self, z: np.ndarray) -> np.ndarray:
        values = np.asarray(z, dtype=float)
        if values.ndim not in (1, 2):
            raise ValueError("Softmax expects a 1D vector or a 2D batch matrix.")
        if not np.isfinite(values).all():
            raise ValueError("Softmax input must contain only finite values.")
        shifted = values - np.max(values, axis=-1, keepdims=True)
        exponentials = np.exp(shifted)
        return exponentials / np.sum(exponentials, axis=-1, keepdims=True)

    def backward(self, z: np.ndarray) -> np.ndarray:
        probabilities = self.forward(z)
        if probabilities.ndim == 1:
            return np.diag(probabilities) - np.outer(probabilities, probabilities)
        return np.stack(
            [np.diag(row) - np.outer(row, row) for row in probabilities], axis=0
        )


class Linear(Activation):
    """Identity activation, useful for regression output layers."""

    def forward(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=float)

    def backward(self, z: np.ndarray) -> np.ndarray:
        return np.ones_like(np.asarray(z, dtype=float))


_ACTIVATIONS: Dict[str, Type[Activation]] = {
    "sigmoid": Sigmoid,
    "relu": ReLU,
    "tanh": Tanh,
    "softmax": Softmax,
    "linear": Linear,
    "identity": Linear,
}


def get_activation(name: str) -> Activation:
    """Return a fresh activation instance using a case-insensitive name."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Activation name must be a non-empty string.")
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return _ACTIVATIONS[key]()
    except KeyError as exc:
        available = ", ".join(sorted(k for k in _ACTIVATIONS if k != "identity"))
        raise ValueError(f"Unknown activation '{name}'. Choose from: {available}.") from exc
