
"""Unit tests for nn_toolbox (Owner: Omar)."""

import os
import tempfile
import unittest

import numpy as np

from nn_toolbox.losses import get_loss
from nn_toolbox.network import NeuralNetwork
from nn_toolbox.layers import DenseLayer
from nn_toolbox.activations import get_activation


class TestNeuralNetwork(unittest.TestCase):

    def setUp(self):
        self.X = np.array([
            [0.1, 0.2],
            [0.3, 0.4],
            [0.5, 0.6],
            [0.7, 0.8],
        ], dtype=float)

        self.y = np.array([[0], [0], [1], [1]], dtype=float)

        self.nn = NeuralNetwork(
            layer_sizes=[2, 4, 1],
            activations=["relu", "sigmoid"],
            learning_rate=0.01,
            epochs=10,
            batch_size=2,
            loss="bce",
            seed=42,
        )

    def test_network_creation(self):
        self.assertEqual(len(self.nn.layers), 2)

    def test_forward_output_shape(self):
        output = self.nn.forward(self.X)
        self.assertEqual(output.shape, (4, 1))

    def test_forward_probabilities_range(self):
        output = self.nn.forward(self.X)
        self.assertTrue(np.all(output >= 0))
        self.assertTrue(np.all(output <= 1))

    def test_predict_output_shape(self):
        predictions = self.nn.predict(self.X)
        self.assertEqual(predictions.shape, (4, 1))

    def test_predict_probabilities_range(self):
        predictions = self.nn.predict(self.X)
        self.assertTrue(np.all(predictions >= 0))
        self.assertTrue(np.all(predictions <= 1))

    def test_fit_returns_history(self):
        history = self.nn.fit(
            self.X,
            self.y,
            verbose=False
        )
        self.assertIsInstance(history, dict)
        self.assertTrue(len(history) > 0)

    def test_fit_updates_predictions(self):
        before = self.nn.predict(self.X).copy()

        self.nn.fit(self.X, self.y, verbose=False)

        after = self.nn.predict(self.X)

        self.assertFalse(np.allclose(before, after))

    def test_training_improves_loss(self):
        nn = NeuralNetwork(
            layer_sizes=[2, 4, 1],
            activations=["relu", "sigmoid"],
            learning_rate=0.01,
            epochs=200,
            batch_size=2,
            loss="bce",
            seed=42,
        )

        history = nn.fit(self.X, self.y, verbose=False)

        self.assertTrue(len(history["train_loss"]) > 0)

        self.assertTrue(
            all(np.isfinite(loss) for loss in history["train_loss"])
        )

        self.assertLess(
            history["train_loss"][-1],
            history["train_loss"][0]
        )

    def test_xor_convergence(self):
        X_xor = np.array([
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
        ], dtype=float)

        y_xor = np.array([
            [0],
            [1],
            [1],
            [0],
        ], dtype=float)

        nn = NeuralNetwork(
            layer_sizes=[2, 8, 1],
            activations=["relu", "sigmoid"],
            learning_rate=0.05,
            epochs=5000,
            batch_size=4,
            loss="bce",
            seed=42,
        )

        nn.fit(X_xor, y_xor, verbose=False)

        probabilities = nn.predict(X_xor)
        predictions = (probabilities >= 0.5).astype(int)

        np.testing.assert_array_equal(predictions, y_xor.astype(int))
        
    def test_dense_layer_forward_shape(self):
        layer = DenseLayer(
            input_dim=2,
            output_dim=3,
            activation=get_activation("relu"),
            seed=42,
        )

        output = layer.forward(self.X)

        self.assertEqual(output.shape, (4, 3))

    def test_dense_layer_backward_shapes(self):
        layer = DenseLayer(
            input_dim=2,
            output_dim=3,
            activation=get_activation("relu"),
            seed=42,
        )

        output = layer.forward(self.X)

        d_out = np.ones_like(output)

        dX = layer.backward(
            d_out,
            learning_rate=0.01,
        )

        self.assertEqual(dX.shape, self.X.shape)
        self.assertEqual(layer.W.shape, (2, 3))
        self.assertEqual(layer.b.shape, (1, 3))

        self.assertTrue(np.isfinite(dX).all())
        self.assertTrue(np.isfinite(layer.W).all())
        self.assertTrue(np.isfinite(layer.b).all())


    def test_dense_layer_state(self):
        layer = DenseLayer(
            input_dim=2,
            output_dim=3,
            activation=get_activation("relu"),
            seed=42,
        )

        state = layer.get_state()
        self.assertIsInstance(state, dict)

    def test_save_and_load(self):
        self.nn.fit(self.X, self.y, verbose=False)
        expected = self.nn.predict(self.X)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test_model.json")

            self.nn.save(path)
            loaded = NeuralNetwork.load(path)

            actual = loaded.predict(self.X)

        np.testing.assert_allclose(
            expected,
            actual,
            rtol=1e-6,
            atol=1e-6,
        )
class TestActivationFunctions(unittest.TestCase):

    def setUp(self):
        self.z = np.array([
            [-1.0, 0.0, 1.0],
            [2.0, -2.0, 0.5],
        ])

    def test_sigmoid_math_and_shape(self):
        activation = get_activation("sigmoid")

        output = activation.forward(self.z)
        expected = 1.0 / (1.0 + np.exp(-self.z))

        np.testing.assert_allclose(output, expected)
        self.assertEqual(output.shape, self.z.shape)

        gradient = activation.backward(self.z)
        self.assertEqual(gradient.shape, self.z.shape)

    def test_relu_math_and_shape(self):
        activation = get_activation("relu")

        output = activation.forward(self.z)
        expected = np.maximum(0.0, self.z)

        np.testing.assert_array_equal(output, expected)
        self.assertEqual(output.shape, self.z.shape)

        gradient = activation.backward(self.z)
        expected_gradient = (self.z > 0).astype(float)

        np.testing.assert_array_equal(
            gradient,
            expected_gradient,
        )

    def test_tanh_math_and_shape(self):
        activation = get_activation("tanh")

        output = activation.forward(self.z)

        np.testing.assert_allclose(
            output,
            np.tanh(self.z),
        )

        self.assertEqual(output.shape, self.z.shape)

        gradient = activation.backward(self.z)

        np.testing.assert_allclose(
            gradient,
            1.0 - np.tanh(self.z) ** 2,
        )

    def test_softmax_shape_and_probabilities(self):
        activation = get_activation("softmax")

        output = activation.forward(self.z)

        self.assertEqual(output.shape, self.z.shape)

        np.testing.assert_allclose(
            np.sum(output, axis=1),
            np.ones(self.z.shape[0]),
        )

        self.assertTrue(np.all(output >= 0))
        self.assertTrue(np.all(output <= 1))

        gradient = activation.backward(self.z)

        self.assertEqual(
            gradient.shape,
            (2, 3, 3),
        )

    def test_linear_math_and_shape(self):
        activation = get_activation("linear")

        output = activation.forward(self.z)

        np.testing.assert_array_equal(output, self.z)
        self.assertEqual(output.shape, self.z.shape)

        gradient = activation.backward(self.z)

        np.testing.assert_array_equal(
            gradient,
            np.ones_like(self.z),
        )
class TestLossFunctions(unittest.TestCase):

    def setUp(self):
        self.y_true = np.array([
            [1.0],
            [0.0],
        ])

        self.y_pred = np.array([
            [0.8],
            [0.3],
        ])

    def test_mse_math_and_shape(self):
        loss = get_loss("mse")

        expected = np.mean(
            (self.y_pred - self.y_true) ** 2
        )

        actual = loss.compute(
            self.y_true,
            self.y_pred,
        )

        self.assertAlmostEqual(actual, expected)

        gradient = loss.gradient(
            self.y_true,
            self.y_pred,
        )

        expected_gradient = 2.0 * (
            self.y_pred - self.y_true
        )

        np.testing.assert_allclose(
            gradient,
            expected_gradient,
        )

        self.assertEqual(
            gradient.shape,
            self.y_true.shape,
        )

    def test_bce_math_and_shape(self):
        loss = get_loss("bce")

        expected = -np.mean(
            self.y_true * np.log(self.y_pred)
            + (1.0 - self.y_true)
            * np.log(1.0 - self.y_pred)
        )

        actual = loss.compute(
            self.y_true,
            self.y_pred,
        )

        self.assertAlmostEqual(actual, expected)

        gradient = loss.gradient(
            self.y_true,
            self.y_pred,
        )

        self.assertEqual(
            gradient.shape,
            self.y_true.shape,
        )

        self.assertTrue(
            np.isfinite(gradient).all()
        )
if __name__ == "__main__":
    unittest.main()
