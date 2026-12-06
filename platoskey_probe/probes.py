"""The probe used everywhere: standardize + logistic regression (default), or a mean-difference probe (PK_PROBE=meandiff)."""

import os

import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CS = [0.01, 0.1, 1, 10]  # the final probe's regularization grid
PROBE = os.environ.get("PK_PROBE", "logistic")
if PROBE not in ("logistic", "meandiff"):
    raise ValueError(f"PK_PROBE must be logistic or meandiff, got {PROBE!r}")


class MeanDiffProbe:
    """w = mean(harmful) - mean(safe) in the raw state space; score = w . (x - training mean). No hyperparameters.
    The "mean_shift" probe of Alpman & Altun (2026), which transferred across models better than logistic regression."""

    def fit(self, X, y):
        X, y = np.asarray(X, np.float64), np.asarray(y)
        self.mu = X.mean(0)
        self.w = X[y == 1].mean(0) - X[y == 0].mean(0)
        return self

    def decision_function(self, X):
        return (np.asarray(X, np.float64) - self.mu) @ self.w


def quick_probe():
    """Fixed C, used only to compare layers."""
    if PROBE == "meandiff":
        return MeanDiffProbe()
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def final_probe():
    """C chosen by 3-fold CV inside the data it is trained on, by accuracy. The scoring is set explicitly: it is
    scikit-learn's current default, which changes in version 1.11, and a change would change the chosen C."""
    if PROBE == "meandiff":
        return MeanDiffProbe()
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=CS, cv=3, max_iter=2000, scoring="accuracy"))


def pick_layer(H, y, train, val):
    """Layer (1..L) where a quick probe trained on train scores best on validation. Layer 0 is skipped:
    at the wrapper's ':' it is the same for every prompt."""
    auc = [roc_auc_score(y[val], quick_probe().fit(H[train, l], y[train]).decision_function(H[val, l]))
           for l in range(1, H.shape[1])]
    return 1 + int(np.argmax(auc))
