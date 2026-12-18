"""JSON save/load utilities for the repository's modular NeuralNetwork."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


_FORMAT_VERSION = 1
_MODEL_TYPE = "nn_toolbox.NeuralNetwork"


def _to_json_compatible(value: Any) -> Any:
    """Convert NumPy values and activation instances to JSON-compatible data."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _to_json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_compatible(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if value.__class__.__module__ == "nn_toolbox.activations":
        return value.__class__.__name__.lower()
    if isinstance(getattr(value, "name", None), str):
        return value.name
    raise TypeError(f"Unsupported value in model state: {type(value).__name__}")


def save_model(network, filepath: str | Path) -> None:
    """Save network configuration and every layer state to a JSON file.

    This follows the shared repository interfaces: network.get_config(),
    network.layers, and layer.get_state().
    """
    if not callable(getattr(network, "get_config", None)):
        raise TypeError("network must implement get_config() for model persistence.")
    layers = getattr(network, "layers", None)
    if not isinstance(layers, (list, tuple)) or not layers:
        raise ValueError("Cannot save a network without at least one layer.")

    config = _to_json_compatible(network.get_config())
    layer_states = []
    for index, layer in enumerate(layers):
        get_state = getattr(layer, "get_state", None)
        if not callable(get_state):
            raise TypeError(f"Layer {index} must implement get_state().")
        state = _to_json_compatible(get_state())
        if not isinstance(state, dict):
            raise TypeError(f"Layer {index} get_state() must return a dictionary.")
        layer_states.append(state)

    payload = {
        "format_version": _FORMAT_VERSION,
        "model_type": _MODEL_TYPE,
        "config": config,
        "layers": layer_states,
    }

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    try:
        temporary_path.write_text(
            json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
        )
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _read_layer_metadata(state: dict, config_layer: dict, index: int):
    """Read constructor fields from a serialized DenseLayer state."""
    input_dim = state.get("input_dim", config_layer.get("input_dim"))
    output_dim = state.get("output_dim", config_layer.get("output_dim"))
    activation_name = state.get(
        "activation", state.get("activation_name", config_layer.get("activation"))
    )
    if input_dim is None or output_dim is None or activation_name is None:
        raise ValueError(
            f"Layer {index} state must include input_dim, output_dim, and activation."
        )
    if not isinstance(activation_name, str):
        activation_name = _to_json_compatible(activation_name)
    return int(input_dim), int(output_dim), activation_name


def load_model(filepath: str | Path):
    """Reconstruct a modular NeuralNetwork from a saved JSON file."""
    path = Path(filepath)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read a valid model JSON file: {path}") from exc

    if not isinstance(payload, dict) or payload.get("model_type") != _MODEL_TYPE:
        raise ValueError(
            "Unsupported model file. Expected a JSON file created by the modular "
            "nn_toolbox NeuralNetwork implementation."
        )
    if payload.get("format_version") != _FORMAT_VERSION:
        raise ValueError(
            f"Unsupported model format version: {payload.get('format_version')!r}."
        )

    config = payload.get("config")
    layer_states = payload.get("layers")
    if not isinstance(config, dict) or not isinstance(layer_states, list) or not layer_states:
        raise ValueError("Model JSON is missing its network configuration or layer states.")

    try:
        from nn_toolbox.activations import get_activation
        from nn_toolbox.layers import DenseLayer
        from nn_toolbox.network import NeuralNetwork

        network = NeuralNetwork(
            learning_rate=float(config.get("learning_rate", 0.01)),
            epochs=int(config.get("epochs", 100)),
            batch_size=config.get("batch_size", 32),
            loss=config.get("loss", config.get("loss_name", "mse")),
            init_method=config.get("init_method", "xavier"),
            task=config.get("task", "classification"),
            error_threshold=config.get("error_threshold"),
            seed=config.get("seed"),
        )

        config_layers = config.get("layers", [])
        previous_output_dim = None
        for index, state in enumerate(layer_states):
            if not isinstance(state, dict):
                raise ValueError(f"Layer {index} state must be a JSON object.")
            config_layer = (
                config_layers[index]
                if isinstance(config_layers, list)
                and index < len(config_layers)
                and isinstance(config_layers[index], dict)
                else {}
            )
            input_dim, output_dim, activation_name = _read_layer_metadata(
                state, config_layer, index
            )
            if previous_output_dim is not None and input_dim != previous_output_dim:
                raise ValueError(
                    f"Layer {index} expects {input_dim} inputs, but the previous layer "
                    f"produces {previous_output_dim}."
                )

            layer = DenseLayer(
                input_dim=input_dim,
                output_dim=output_dim,
                activation=get_activation(activation_name),
                init_method=state.get("init_method", config.get("init_method", "xavier")),
            )
            set_state = getattr(layer, "set_state", None)
            if not callable(set_state):
                raise TypeError("DenseLayer must implement set_state().")
            set_state(state)
            network.add_layer(layer)
            previous_output_dim = output_dim

        return network
    except (ImportError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Model file has an invalid or unsupported structure: {exc}") from exc
