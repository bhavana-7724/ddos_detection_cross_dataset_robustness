"""
Reusable model wrappers for reproducible serialization and loading across modules.
"""

import numpy as np


class SoftVotingWrapper:
    def __init__(self, models):
        self.models = models

    def predict_proba(self, X):
        ps = np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0)
        return np.column_stack([1.0 - ps, ps])


class ScaledLRWrapper:
    def __init__(self, scaler, lr):
        self.scaler = scaler
        self.lr = lr

    def predict_proba(self, X):
        return self.lr.predict_proba(self.scaler.transform(X))


class IsolationForestScoreWrapper:
    """mode='raw' gives clip(0.5 - s, 0, 1); mode='quantile' uses train P1-P99 min-max scaling."""

    def __init__(self, model, mode="raw", p1=0.0, p99=1.0):
        self.model = model
        self.mode = mode
        self.p1 = float(p1)
        self.p99 = float(p99)

    def predict_proba(self, X):
        raw_s = self.model.decision_function(X)
        if self.mode == "raw":
            p = np.clip(0.5 - raw_s, 0.0, 1.0)
        else:
            p = np.clip((-raw_s - self.p1) / max(self.p99 - self.p1, 1e-8), 0.0, 1.0)
        return np.column_stack([1.0 - p, p])


class BlendWrapper:
    def __init__(self, m1, m2):
        self.m1 = m1
        self.m2 = m2

    def predict_proba(self, X):
        p = 0.5 * self.m1.predict_proba(X)[:, 1] + 0.5 * self.m2.predict_proba(X)[:, 1]
        return np.column_stack([1.0 - p, p])
