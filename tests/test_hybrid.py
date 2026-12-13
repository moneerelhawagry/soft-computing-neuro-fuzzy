"""Unit tests for data loader, fuzzy system, and hybrid pipeline (Owner: Omar)."""

import unittest

import numpy as np

from data.loader import (
    compute_metrics,
    load_data,
    load_raw_data,
    stratified_split,
)

# column positions in feature_names order
GLUCOSE, BMI = 1, 5


class TestDataLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load_data(seed=42)

    def test_shapes(self):
        d = self.d
        self.assertEqual(d["X_train"].shape, (461, 8))
        self.assertEqual(d["X_val"].shape, (154, 8))
        self.assertEqual(d["X_test"].shape, (153, 8))
        for name in ["raw_train", "raw_val", "raw_test"]:
            self.assertEqual(d[name].shape, d["X" + name[3:]].shape)
        self.assertEqual(d["y_train"].shape, (461, 1))
        self.assertEqual(len(d["feature_names"]), 8)

    def test_no_nan(self):
        for key in ["X_train", "X_val", "X_test",
                    "raw_train", "raw_val", "raw_test"]:
            self.assertFalse(np.isnan(self.d[key]).any(), key)

    def test_labels_are_binary_column(self):
        for key in ["y_train", "y_val", "y_test"]:
            y = self.d[key]
            self.assertEqual(y.shape[1], 1)
            self.assertTrue(set(np.unique(y)).issubset({0.0, 1.0}))

    def test_split_sizes_sum_and_no_overlap(self):
        _, y, _ = load_raw_data()
        tr, va, te = stratified_split(y, seed=42)
        self.assertEqual(len(tr) + len(va) + len(te), 768)
        self.assertEqual(len(set(tr) & set(va)), 0)
        self.assertEqual(len(set(tr) & set(te)), 0)
        self.assertEqual(len(set(va) & set(te)), 0)

    def test_stratification(self):
        overall = 268 / 768
        for key in ["y_train", "y_val", "y_test"]:
            self.assertAlmostEqual(self.d[key].mean(), overall, delta=0.01)

    def test_split_is_reproducible(self):
        again = load_data(seed=42)
        self.assertTrue(np.array_equal(self.d["X_test"], again["X_test"]))
        self.assertTrue(np.array_equal(self.d["y_test"], again["y_test"]))

    def test_scaler_fitted_on_train_only(self):
        d = self.d
        scaler = d["scaler"]
        all_raw = np.vstack([d["raw_train"], d["raw_val"], d["raw_test"]])
        # scaler statistics equal the TRAIN statistics ...
        self.assertTrue(np.allclose(scaler.mean_, d["raw_train"].mean(axis=0)))
        # ... and are NOT the statistics of the whole dataset (no leakage)
        self.assertFalse(np.allclose(scaler.mean_, all_raw.mean(axis=0)))

    def test_train_scaled_mean_zero_std_one(self):
        X = self.d["X_train"]
        self.assertTrue(np.allclose(X.mean(axis=0), 0.0, atol=1e-8))
        self.assertTrue(np.allclose(X.std(axis=0), 1.0, atol=1e-8))

    def test_validation_mean_is_not_exactly_zero(self):
        # exact zero would mean val data was used to fit the scaler
        self.assertFalse(np.allclose(self.d["X_val"].mean(axis=0), 0.0,
                                     atol=1e-8))

    def test_medians_come_from_train_only(self):
        X, y, _ = load_raw_data()
        tr, _, _ = stratified_split(y, seed=42)
        expected = np.nanmedian(X[tr], axis=0)
        self.assertTrue(np.allclose(self.d["medians"], expected))

    def test_raw_features_are_unscaled_and_valid(self):
        raw = self.d["raw_train"]
        self.assertGreater(raw[:, GLUCOSE].min(), 0)   # no impossible zeros
        self.assertGreater(raw[:, BMI].min(), 0)
        self.assertGreater(raw[:, GLUCOSE].mean(), 50)  # real units, not z-scores


class TestMetrics(unittest.TestCase):
    def test_known_example(self):
        m = compute_metrics([1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(m["accuracy"], 0.875)
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 0.75)
        self.assertAlmostEqual(m["f1"], 6 / 7)
        self.assertTrue(np.array_equal(m["confusion_matrix"],
                                       np.array([[4, 0], [1, 3]])))

    def test_perfect_prediction(self):
        m = compute_metrics([0, 1, 1, 0], [0, 1, 1, 0])
        self.assertEqual(m["accuracy"], 1.0)
        self.assertEqual(m["f1"], 1.0)

    def test_no_positive_predictions_does_not_crash(self):
        m = compute_metrics([1, 1, 0, 0], [0, 0, 0, 0])
        self.assertEqual(m["precision"], 0.0)   # 0/0 handled
        self.assertEqual(m["recall"], 0.0)
        self.assertEqual(m["f1"], 0.0)

    def test_accepts_column_vectors(self):
        m = compute_metrics(np.array([[1], [0]]), np.array([[1], [0]]))
        self.assertEqual(m["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()