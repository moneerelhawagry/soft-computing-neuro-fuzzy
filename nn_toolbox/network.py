"""Core NeuralNetwork class (Owner: Moneer)."""

from typing import Dict, List, Optional, Sequence, Union
import numpy as np


class NeuralNetwork:
    """
    Modular Feedforward Neural Network (FFNN) built from scratch.

    Supports flexible multi-layer architectures, configurable training
    hyperparameters (stochastic, mini-batch, or full-batch), classification and
    regression tasks, and early stopping when an error threshold is reached.
    """

    def __init__(
        self,
        layer_sizes: Optional[Sequence[int]] = None,
        activations: Optional[Sequence[str]] = None,
        learning_rate: float = 0.01,
        epochs: int = 100,
        batch_size: Optional[int] = 32,
        loss: Union[str, object] = "mse",
        init_method: str = "xavier",
        task: str = "classification",
        error_threshold: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> None:
        """
        Initialize the neural network architecture and hyperparameters.

        Args:
            layer_sizes: Optional sequence of neuron counts [input, h1, ..., output].
                         If omitted, build the network using `add_layer()`.
            activations: Activation names for each non-input layer
                         (length must equal `len(layer_sizes) - 1`).
            learning_rate: Step size (eta) for gradient descent updates.
            epochs: Maximum number of full passes over the training set.
            batch_size: Samples per weight update (1 = stochastic, None = full batch).
            loss: Loss instance or name ("mse", "bce").
            init_method: Weight initialization strategy ("xavier", "he", "random").
            task: Problem type ("classification" or "regression").
            error_threshold: Optional target training loss for early stopping.
            seed: Optional random seed for reproducible training.
        """
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if epochs <= 0:
            raise ValueError("epochs must be positive.")
        if batch_size is not None and batch_size <= 0:
            raise ValueError("batch_size must be a positive integer or None.")
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'.")
        if error_threshold is not None and error_threshold < 0:
            raise ValueError("error_threshold cannot be negative.")

        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.batch_size = batch_size
        self.init_method = init_method
        self.task = task
        self.error_threshold = error_threshold
        self.seed = seed

        self.loss_name = (
            loss
            if isinstance(loss, str)
            else getattr(loss, "name", type(loss).__name__.lower())
        )
        self.loss = self._resolve_loss(loss)
        self.layers: List[object] = []

        if layer_sizes is not None:
            self._build_from_sizes(layer_sizes, activations, init_method)

    def _resolve_loss(self, loss: Union[str, object]) -> object:
        """Return a Loss object from either a string name or an existing instance."""
        if not isinstance(loss, str):
            return loss
        from nn_toolbox.losses import get_loss

        return get_loss(loss)

    def _build_from_sizes(
        self,
        layer_sizes: Sequence[int],
        activations: Optional[Sequence[str]],
        init_method: str,
    ) -> None:
        """Construct DenseLayer instances from a list of layer dimensions."""
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must include at least input and output sizes.")

        num_transitions = len(layer_sizes) - 1
        if activations is None:
            activations = ["sigmoid"] * num_transitions
        if len(activations) != num_transitions:
            raise ValueError(
                f"Expected {num_transitions} activations, got {len(activations)}."
            )

        from nn_toolbox.activations import get_activation
        from nn_toolbox.layers import DenseLayer

        for i in range(num_transitions):
            act = get_activation(activations[i])
            layer_seed = None if self.seed is None else self.seed + i
            layer = DenseLayer(
                input_dim=layer_sizes[i],
                output_dim=layer_sizes[i + 1],
                activation=act,
                init_method=init_method,
                seed=layer_seed,
            )
            self.add_layer(layer)

    def add_layer(self, layer: object) -> "NeuralNetwork":
        """Append a layer (must expose `forward` and `backward`) and return self."""
        if not (hasattr(layer, "forward") and hasattr(layer, "backward")):
            raise TypeError("Layer must implement `forward()` and `backward()`.")
        self.layers.append(layer)
        return self

    def get_config(self) -> dict:
        """Return a dictionary describing hyperparameters and layer architecture."""
        architecture = []
        for layer in self.layers:
            if hasattr(layer, "get_state"):
                state = layer.get_state()
                architecture.append(
                    {
                        "input_dim": state.get("input_dim"),
                        "output_dim": state.get("output_dim"),
                        "activation": state.get("activation"),
                    }
                )
            else:
                architecture.append({"type": type(layer).__name__})

        return {
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "loss": self.loss_name,
            "init_method": self.init_method,
            "task": self.task,
            "error_threshold": self.error_threshold,
            "seed": self.seed,
            "layers": architecture,
        }

    def _prepare_inputs(self, X: np.ndarray) -> np.ndarray:
        """Convert input features to a finite 2D float NumPy array."""
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if not np.isfinite(arr).all():
            raise ValueError("Input features contain NaN or infinite values.")
        return arr

    def _prepare_targets(self, y: np.ndarray) -> np.ndarray:
        """Convert target values to a 2D float NumPy array to prevent broadcasting bugs."""
        arr = np.asarray(y, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Run forward propagation sequentially through all layers."""
        if not self.layers:
            raise ValueError("Cannot run forward pass on a network with no layers.")

        output = self._prepare_inputs(X)
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def backward(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """
        Run backpropagation from the output loss backwards through all layers.

        Contract: `loss.gradient()` returns unaveraged dL/dy_pred, and each
        `layer.backward()` handles averaging by batch size (1/m) during updates.
        """
        if not self.layers:
            raise ValueError("Cannot run backward pass on a network with no layers.")

        grad = self.loss.gradient(y_true, y_pred)
        for layer in reversed(self.layers):
            grad = layer.backward(grad, self.learning_rate)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """
        Train the neural network using gradient descent.

        Supports stochastic (batch_size=1), mini-batch, and full-batch (batch_size=None)
        updates, plus optional early stopping via `error_threshold`.
        """
        if not self.layers:
            raise ValueError("Add at least one layer before calling fit().")

        rng = np.random.default_rng(self.seed)
        X_tr = self._prepare_inputs(X_train)
        y_tr = self._prepare_targets(y_train)
        n_samples = X_tr.shape[0]
        effective_batch = (
            n_samples if self.batch_size is None else min(self.batch_size, n_samples)
        )

        history: Dict[str, List[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

        log_every = max(1, self.epochs // 10)
        has_val = X_val is not None and y_val is not None

        for epoch in range(1, self.epochs + 1):
            indices = rng.permutation(n_samples)
            X_shuffled = X_tr[indices]
            y_shuffled = y_tr[indices]

            for start in range(0, n_samples, effective_batch):
                X_batch = X_shuffled[start : start + effective_batch]
                y_batch = y_shuffled[start : start + effective_batch]
                y_pred_batch = self.forward(X_batch)
                self.backward(y_batch, y_pred_batch)

            train_metrics = self.evaluate(X_tr, y_tr)
            history["train_loss"].append(train_metrics["loss"])
            if train_metrics["accuracy"] is not None:
                history["train_acc"].append(train_metrics["accuracy"])

            val_msg = ""
            if has_val:
                val_metrics = self.evaluate(X_val, y_val)
                history["val_loss"].append(val_metrics["loss"])
                if val_metrics["accuracy"] is not None:
                    history["val_acc"].append(val_metrics["accuracy"])
                    val_msg = (
                        f" | val_loss: {val_metrics['loss']:.4f}"
                        f" | val_acc: {val_metrics['accuracy']:.4f}"
                    )
                else:
                    val_msg = f" | val_loss: {val_metrics['loss']:.4f}"

            if verbose and (epoch == 1 or epoch % log_every == 0 or epoch == self.epochs):
                acc_msg = (
                    f" - acc: {train_metrics['accuracy']:.4f}"
                    if train_metrics["accuracy"] is not None
                    else ""
                )
                print(
                    f"Epoch {epoch:4d}/{self.epochs} - "
                    f"loss: {train_metrics['loss']:.4f}{acc_msg}{val_msg}"
                )

            if (
                self.error_threshold is not None
                and train_metrics["loss"] <= self.error_threshold
            ):
                if verbose:
                    print(
                        f"Early stopping at epoch {epoch}: "
                        f"loss {train_metrics['loss']:.6f} <= {self.error_threshold}"
                    )
                break

        return history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict continuous output values (probabilities for classification)."""
        return self.forward(X)

    def predict_classes(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict discrete class labels from network outputs."""
        probs = self.predict(X)
        if probs.shape[1] == 1:
            return (probs >= threshold).astype(int)
        return np.argmax(probs, axis=1)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Optional[float]]:
        """Evaluate loss (and accuracy for classification) without updating weights."""
        X_arr = self._prepare_inputs(X)
        y_arr = self._prepare_targets(y)
        y_pred = self.forward(X_arr)
        loss_val = float(self.loss.compute(y_arr, y_pred))
        acc_val = (
            self._compute_accuracy(y_arr, y_pred)
            if self.task == "classification"
            else None
        )
        return {"loss": loss_val, "accuracy": acc_val}

    def _compute_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute accuracy for binary, one-hot multi-class, or integer-label targets."""
        if y_pred.shape[1] == 1:
            preds = (y_pred >= 0.5).astype(int)
            targets = (y_true >= 0.5).astype(int)
            return float(np.mean(preds == targets))
        pred_classes = np.argmax(y_pred, axis=1)
        if y_true.shape[1] == 1:
            true_classes = y_true.ravel().astype(int)
        else:
            true_classes = np.argmax(y_true, axis=1)
        return float(np.mean(pred_classes == true_classes))

    def save(self, filepath: str) -> None:
        """Save the trained network architecture, hyperparameters, and weights."""
        from nn_toolbox.persistence import save_model

        save_model(self, filepath)

    @classmethod
    def load(cls, filepath: str) -> "NeuralNetwork":
        """Load a trained NeuralNetwork from a saved file."""
        from nn_toolbox.persistence import load_model

        return load_model(filepath)
