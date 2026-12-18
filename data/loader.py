"""Dataset loader, train-only normalization, and metrics (Owner: Omar)."""

import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
TARGET_NAME = "Outcome"

# These columns cannot physically be 0, so a 0 means "missing value".
ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_raw_data(path="data/pima.csv"):
    """Read the CSV and mark impossible zeros as NaN.

    Returns:
        X: float array of shape (768, 8), may contain NaN
        y: float array of shape (768, 1) with values 0/1
        feature_names: list of 8 column names
    """
    df = pd.read_csv(path)

    for col in ZERO_IS_MISSING:
        df[col] = df[col].replace(0, np.nan)

    X = df[FEATURE_NAMES].to_numpy(dtype=float)
    y = df[TARGET_NAME].to_numpy(dtype=float).reshape(-1, 1)
    return X, y, list(FEATURE_NAMES)

def stratified_split(y, train_frac=0.6, val_frac=0.2, seed=42):
    """Split sample indices into train/val/test, keeping class ratios.

    Each class is shuffled and cut separately, so every split has
    (about) the same percentage of positive cases.

    Returns:
        train_idx, val_idx, test_idx: integer index arrays
    """
    rng = np.random.default_rng(seed)
    labels = y.ravel()

    train_idx, val_idx, test_idx = [], [], []
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)

        n_train = int(round(len(idx) * train_frac))
        n_val = int(round(len(idx) * val_frac))

        train_idx.extend(idx[:n_train])
        val_idx.extend(idx[n_train:n_train + n_val])
        test_idx.extend(idx[n_train + n_val:])

    # shuffle so classes are not grouped together
    train_idx = rng.permutation(train_idx)
    val_idx = rng.permutation(val_idx)
    test_idx = rng.permutation(test_idx)
    return train_idx, val_idx, test_idx


def fit_medians(X_train):
    """Median of each column, ignoring NaN. Computed on TRAIN only."""
    return np.nanmedian(X_train, axis=0)


def impute(X, medians):
    """Replace every NaN with the median of its column."""
    X = X.copy()
    rows, cols = np.where(np.isnan(X))
    X[rows, cols] = medians[cols]
    return X


class StandardScaler:
    """z-score scaling written with numpy: (x - mean) / std."""

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1.0  # avoid division by zero
        self.std_ = std
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def load_data(path="data/pima.csv", seed=42):
    """Full pipeline: load -> split -> impute -> scale (train statistics only).

    Returns a dict with:
        X_train, X_val, X_test       scaled features   (for the Neural Network)
        raw_train, raw_val, raw_test imputed but UNscaled features (for the Fuzzy rules)
        y_train, y_val, y_test       labels, shape (m, 1)
        feature_names                column order of all X / raw arrays
        scaler, medians              statistics fitted on the train set
    """
    X, y, feature_names = load_raw_data(path)
    train_idx, val_idx, test_idx = stratified_split(y, seed=seed)

    # 1) statistics from TRAIN only
    medians = fit_medians(X[train_idx])

    # 2) impute (raw = real units, e.g. Glucose = 148)
    raw_train = impute(X[train_idx], medians)
    raw_val = impute(X[val_idx], medians)
    raw_test = impute(X[test_idx], medians)

    # 3) scale with TRAIN mean/std
    scaler = StandardScaler().fit(raw_train)

    return {
        "X_train": scaler.transform(raw_train),
        "X_val": scaler.transform(raw_val),
        "X_test": scaler.transform(raw_test),
        "raw_train": raw_train,
        "raw_val": raw_val,
        "raw_test": raw_test,
        "y_train": y[train_idx],
        "y_val": y[val_idx],
        "y_test": y[test_idx],
        "feature_names": feature_names,
        "scaler": scaler,
        "medians": medians,
    }

def load_dataset(path="data/pima.csv", seed=42):
    """Compatibility wrapper for the hybrid pipeline."""
    dataset = load_data(path=path, seed=seed)

    # Mustafa's hybrid pipeline expects this key.
    dataset["X_test_raw"] = dataset["raw_test"]

    # Pima feature indices: Age, Glucose, BMI.
    dataset["vital_indices"] = (7, 1, 5)

    return dataset


def compute_metrics(y_true, y_pred_labels):
    """Accuracy, Precision, Recall, F1 and confusion matrix (numpy only).

    Both inputs hold 0/1 labels, shape (m,) or (m, 1).
    Confusion matrix layout: [[TN, FP],
                              [FN, TP]]
    """
    y_true = np.asarray(y_true).ravel().astype(int)
    y_pred = np.asarray(y_pred_labels).ravel().astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": np.array([[tn, fp], [fn, tp]]),
    }