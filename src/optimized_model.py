"""Small-data native-CD surrogate estimators. No docking-derived features."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NUMERIC = ["formal_charge", "molecular_weight", "tpsa", "hbd", "hba",
           "rotatable_bonds", "aromatic_rings", "phenolic_oxygen_count"]
HOSTS = ["alpha", "beta", "gamma"]


class PairFeatures(TransformerMixin, BaseEstimator):
    """Train-fold scaling, shared main effects and optional centered CD slopes."""

    def __init__(self, family="additive"):
        self.family = family

    def fit(self, X, y=None):
        if self.family not in {"mw", "additive", "interaction"}:
            raise ValueError("Unknown preregistered family")
        self.columns_ = ["molecular_weight"] if self.family == "mw" else NUMERIC
        self.scaler_ = StandardScaler().fit(X[self.columns_])
        return self

    def transform(self, X):
        numeric = self.scaler_.transform(X[self.columns_])
        host = X["cd_type"].to_numpy()
        if not set(host).issubset(HOSTS):
            raise ValueError("Only native alpha/beta/gamma CD supported")
        encoded = np.column_stack([host == label for label in HOSTS]).astype(float)
        blocks = [numeric, encoded]
        if self.family == "interaction":
            # CD deviations shrink towards a common guest effect. The three
            # contrasts sum to zero; Ridge handles the redundant representation.
            interactions = numeric[:, :, None] * (encoded[:, None, :] - 1 / 3)
            blocks.append(interactions.reshape(len(X), -1))
        return np.column_stack(blocks)


class HostMeanRegressor(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        self.means_ = pd.DataFrame({"host": X["cd_type"].to_numpy(), "y": y}).groupby("host").y.mean().to_dict()
        return self

    def predict(self, X):
        values = X["cd_type"].map(self.means_).to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Unseen host")
        return values


def build_model(family: str, alpha: float | None):
    if family == "host_mean":
        return HostMeanRegressor()
    return Pipeline([("features", PairFeatures(family)), ("ridge", Ridge(alpha=alpha))])
