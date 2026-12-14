"""Shared transaction schema, feature engineering, and inference."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import RobustScaler
from sklearn.utils.validation import check_is_fitted

PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
INPUT_COLUMNS = ["Time", *PCA_COLUMNS, "Amount"]
TARGET = "Class"
MODEL_PATH = Path(__file__).resolve().with_name("fraud_detection_model.pkl")
ARTIFACT_VERSION = 1


def validate_transactions(frame):
    """Return the numeric model inputs in dataset order."""
    if frame.empty:
        raise ValueError("Add at least one transaction.")
    if not frame.columns.is_unique:
        raise ValueError("Column names must be unique.")
    missing = [name for name in INPUT_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))

    numeric = frame[INPUT_COLUMNS].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
    valid = np.isfinite(values) & (np.abs(values) <= np.finfo(np.float32).max)
    if not valid.all():
        row, col = np.argwhere(~valid)[0]
        raise ValueError(f"Data row {row + 1}, {INPUT_COLUMNS[col]} needs a finite number in range.")
    negatives = (numeric[["Time", "Amount"]] < 0).to_numpy()
    if negatives.any():
        row, col = np.argwhere(negatives)[0]
        name = ["Time", "Amount"][col]
        raise ValueError(f"Data row {row + 1}, {name} must be zero or greater.")
    return numeric.astype(np.float64, copy=False)


class TransactionFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, *, engineered=False, elapsed_phase=False):
        self.engineered = engineered
        self.elapsed_phase = elapsed_phase

    def fit(self, X, y=None):
        self.pca_scaler_ = RobustScaler().fit(X[PCA_COLUMNS]) if self.engineered else None
        return self

    def transform(self, X):
        check_is_fitted(self, "pca_scaler_")
        features = X[[*PCA_COLUMNS, "Amount"]].copy()
        if self.engineered:
            amount = features.pop("Amount")
            features["LogAmount"] = np.log1p(amount)
            features["ZeroAmount"] = amount.eq(0).astype(np.int8)

            # Compare component magnitudes in units of their training IQR.
            deviations = np.abs(self.pca_scaler_.transform(X[PCA_COLUMNS])).clip(max=100)
            features["PcaMaxDeviation"] = deviations.max(axis=1)
            features["PcaMeanDeviation"] = deviations.mean(axis=1)
            features["PcaExtremeCount"] = (deviations > 3).sum(axis=1)
        if self.elapsed_phase:
            angle = (X["Time"] % 86400) * (2 * np.pi / 86400)
            features["ElapsedSin"] = np.sin(angle)
            features["ElapsedCos"] = np.cos(angle)
        return features


def load_artifact(path=MODEL_PATH):
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or artifact.get("version") != ARTIFACT_VERSION:
        raise ValueError("Model format is outdated. Run python train.py --data creditcard.csv.")
    return artifact


def score_transactions(artifact, frame):
    inputs = validate_transactions(frame)
    scores = artifact["model"].predict_proba(inputs)[:, 1]
    return pd.DataFrame(
        {"Fraud score": scores, "Flagged": scores >= artifact["threshold"]},
        index=frame.index,
    )
