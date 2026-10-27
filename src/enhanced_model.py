"""Preregistered shape and chiral-Morgan native-CD surrogate estimators.

Structural features must be prepared from the frozen, pre-docking inputs. All
scaling and kernel centering are learned only from the rows passed to ``fit``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from optimized_model import HOSTS, NUMERIC, PairFeatures, build_model

SHAPE = ["radius_of_gyration_mean_A", "npr1_mean", "npr2_mean"]
FINGERPRINT = [f"fp_{index:04d}" for index in range(2048)]


def _validate_frame(X, numeric_columns, *, fingerprint=False):
    if not isinstance(X, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame with named features")
    if X.columns.has_duplicates:
        raise ValueError("Duplicate input columns are ambiguous")
    required = list(numeric_columns) + ["cd_type"]
    if fingerprint:
        required += FINGERPRINT
    missing = [column for column in required if column not in X.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    try:
        values = X[list(numeric_columns)].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Numeric features must contain finite numbers") from exc
    if not np.isfinite(values).all():
        raise ValueError("Numeric features must contain finite numbers")
    if not X["cd_type"].isin(HOSTS).all():
        raise ValueError("Only native alpha/beta/gamma CD supported")
    if fingerprint:
        try:
            bits = X[FINGERPRINT].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Morgan fingerprint features must be binary bits") from exc
        if not np.isfinite(bits).all() or not ((bits == 0) | (bits == 1)).all():
            raise ValueError("Morgan fingerprint features must be binary bits")
        return bits
    return values


def _host_contrasts(X):
    labels = X["cd_type"].to_numpy()
    return np.column_stack([labels == host for host in HOSTS]).astype(float) - 1 / 3


def _tanimoto(left, right):
    """Binary-bit Tanimoto, defining two empty fingerprints as identical."""
    overlap = left @ right.T
    union = left.sum(axis=1)[:, None] + right.sum(axis=1)[None, :] - overlap
    return np.divide(overlap, union, out=np.ones_like(overlap), where=union != 0)


class ShapePairFeatures(TransformerMixin, BaseEstimator):
    """Eleven train-fold-scaled numeric features and centered CD interactions."""

    def fit(self, X, y=None):
        self.columns_ = NUMERIC + SHAPE
        _validate_frame(X, self.columns_)
        self.scaler_ = StandardScaler().fit(X[self.columns_])
        return self

    def transform(self, X):
        check_is_fitted(self, "scaler_")
        _validate_frame(X, self.columns_)
        numeric = self.scaler_.transform(X[self.columns_])
        contrasts = _host_contrasts(X)
        encoded = contrasts + 1 / 3
        interactions = numeric[:, :, None] * contrasts[:, None, :]
        return np.column_stack([numeric, encoded, interactions.reshape(len(X), -1)])


class FingerprintKernelRegressor(RegressorMixin, BaseEstimator):
    """Ridge over descriptor interactions plus a shared/host-specific kernel.

    The second block is chiral-Morgan Tanimoto multiplied by
    ``1 + centered_onehot_CD @ centered_onehot_CD.T``. Its weight is fixed at
    one, and the 2,048 binary bits are never standardized. Centering both blocks
    on the training fold gives an unpenalized intercept with no held-row access.
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        if not np.isscalar(self.alpha) or not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be a positive finite scalar")
        bits = _validate_frame(X, NUMERIC, fingerprint=True)
        target = np.asarray(y, dtype=float)
        if target.ndim != 1 or len(target) != len(X) or not np.isfinite(target).all():
            raise ValueError("Target must be one finite score per training row")
        if len(X) == 0:
            raise ValueError("At least one training row is required")
        self.features_ = PairFeatures("interaction").fit(X)
        descriptor = self.features_.transform(X)
        self.descriptor_mean_ = descriptor.mean(axis=0)
        self.descriptor_train_ = descriptor - self.descriptor_mean_
        self.fingerprint_train_ = bits.copy()
        self.host_train_ = _host_contrasts(X)
        fingerprint_kernel = _tanimoto(bits, bits) * (1 + self.host_train_ @ self.host_train_.T)
        self.fingerprint_column_mean_ = fingerprint_kernel.mean(axis=0)
        self.fingerprint_grand_mean_ = float(fingerprint_kernel.mean())
        centered_fingerprint = (fingerprint_kernel
                                - fingerprint_kernel.mean(axis=1)[:, None]
                                - self.fingerprint_column_mean_[None, :]
                                + self.fingerprint_grand_mean_)
        kernel = self.descriptor_train_ @ self.descriptor_train_.T + centered_fingerprint
        self.target_mean_ = float(target.mean())
        self.dual_coef_ = np.linalg.solve(kernel + float(self.alpha) * np.eye(len(X)),
                                          target - self.target_mean_)
        return self

    def predict(self, X):
        check_is_fitted(self, "dual_coef_")
        bits = _validate_frame(X, NUMERIC, fingerprint=True)
        descriptor = self.features_.transform(X) - self.descriptor_mean_
        fingerprint_kernel = _tanimoto(bits, self.fingerprint_train_) * (
            1 + _host_contrasts(X) @ self.host_train_.T)
        centered_fingerprint = (fingerprint_kernel
                                - fingerprint_kernel.mean(axis=1)[:, None]
                                - self.fingerprint_column_mean_[None, :]
                                + self.fingerprint_grand_mean_)
        kernel = descriptor @ self.descriptor_train_.T + centered_fingerprint
        return kernel @ self.dual_coef_ + self.target_mean_


def build_enhanced_model(family: str, alpha: float | None):
    if family == "shape_interaction":
        return Pipeline([("features", ShapePairFeatures()), ("ridge", Ridge(alpha=alpha))])
    if family == "fingerprint_kernel":
        return FingerprintKernelRegressor(alpha=alpha)
    return build_model(family, alpha)
