"""Dense layer with forward and backward propagation (Owner: Ahmed)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


class DenseLayer:
    """Fully connected neural network layer with configurable initialization.

    Computes ``Z = X @ W + b`` and ``A = activation.forward(Z)`` during forward
    propagation, and applies mini-batch gradient descent updates during
    backpropagation.
    """

    SUPPORTED_INITS = ("xavier", "he", "random")

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        activation: Any,
        init_method: str = "xavier",
        seed: Optional[int] = None,
    ) -> None:
        if input_dim <= 0 or output_dim <= 0:
            raise ValueError(
                f"input_dim and output_dim must be positive, got ({input_dim}, {output_dim})."
            )
        if not (hasattr(activation, "forward") and hasattr(activation, "backward")):
            raise TypeError(
                "activation must provide forward(z) and backward(z) methods."
            )

        method = init_method.lower()
        if method not in self.SUPPORTED_INITS:
            raise ValueError(
                f"Unsupported init_method {init_method!r}. "
                f"Choose from {self.SUPPORTED_INITS}."
            )

        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.activation = activation
        self.init_method = method

        self.W = self._init_weights(self.input_dim, self.output_dim, method, seed)
        self.b = np.zeros((1, self.output_dim), dtype=np.float64)

        self.X: Optional[np.ndarray] = None
        self.Z: Optional[np.ndarray] = None
        self.A: Optional[np.ndarray] = None

    @staticmethod
    def _init_weights(
        input_dim: int,
        output_dim: int,
        method: str,
        seed: Optional[int],
    ) -> np.ndarray:
        """Initialize weight matrix W of shape (input_dim, output_dim)."""
        if method == "xavier":
            std = np.sqrt(2.0 / (input_dim + output_dim))
        elif method == "he":
            std = np.sqrt(2.0 / input_dim)
        else:
            std = 0.01

        if seed is not None:
            rng = np.random.default_rng(seed)
            return rng.normal(0.0, std, size=(input_dim, output_dim)).astype(np.float64)
        return (np.random.randn(input_dim, output_dim) * std).astype(np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Run forward pass: Z = XW + b, A = activation(Z)."""
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        if x_arr.ndim != 2 or x_arr.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected input of shape (m, {self.input_dim}), got {x_arr.shape}."
            )

        self.X = x_arr
        self.Z = x_arr @ self.W + self.b
        self.A = np.asarray(self.activation.forward(self.Z), dtype=np.float64)
        return self.A

    def backward(self, d_out: np.ndarray, learning_rate: float) -> np.ndarray:
        """Run backward pass, update W and b, and return gradient dX."""
        if self.X is None or self.Z is None:
            raise RuntimeError("forward() must be called before backward().")

        d_arr = np.asarray(d_out, dtype=np.float64)
        if d_arr.ndim == 1:
            d_arr = d_arr.reshape(1, -1)
        if d_arr.shape != self.Z.shape:
            raise ValueError(
                f"Expected d_out of shape {self.Z.shape}, got {d_arr.shape}."
            )

        m = self.X.shape[0]
        act_grad = np.asarray(self.activation.backward(self.Z), dtype=np.float64)
        if act_grad.ndim == 3:
            if act_grad.shape != (m, self.output_dim, self.output_dim):
                raise ValueError(
                    f"Expected Jacobian of shape {(m, self.output_dim, self.output_dim)}, "
                    f"got {act_grad.shape}."
                )
            dZ = np.einsum("ij,ijk->ik", d_arr, act_grad)
        else:
            dZ = d_arr * act_grad

        dW = (self.X.T @ dZ) / m
        db = np.sum(dZ, axis=0, keepdims=True) / m
        dX = dZ @ self.W.T

        self.W -= learning_rate * dW
        self.b -= learning_rate * db
        return dX

    def get_state(self) -> dict[str, Any]:
        """Export layer configuration, weights, and biases as a JSON-safe dict."""
        act_name = getattr(self.activation, "name", self.activation.__class__.__name__)
        return {
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "init_method": self.init_method,
            "activation": act_name,
            "W": self.W.tolist(),
            "b": self.b.tolist(),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore weights, biases, and metadata from a state dictionary."""
        W = np.asarray(state["W"], dtype=np.float64)
        b = np.asarray(state["b"], dtype=np.float64)

        input_dim = int(state.get("input_dim", W.shape[0]))
        output_dim = int(state.get("output_dim", W.shape[1]))

        if W.shape != (input_dim, output_dim):
            raise ValueError(
                f"Weight shape {W.shape} does not match ({input_dim}, {output_dim})."
            )
        if b.shape != (1, output_dim):
            raise ValueError(
                f"Bias shape {b.shape} does not match (1, {output_dim})."
            )

        self.input_dim = input_dim
        self.output_dim = output_dim
        if "init_method" in state:
            self.init_method = str(state["init_method"]).lower()
        self.W = W.copy()
        self.b = b.copy()
        self.X = None
        self.Z = None
        self.A = None
