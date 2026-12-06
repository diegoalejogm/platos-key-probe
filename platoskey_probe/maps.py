"""Maps between two models' hidden-state spaces, all fit on paired, unlabelled activations.

Convention: fit(X_src, X_tgt) learns x_src -> x_tgt. Rows are the SAME prompts in both models.
For probe transfer we map the new model's states into the probe's (source) space, so the
probe's model is the *target* of the map:  fit(X_new_model, X_probe_model).

Plato's key (Hazy Research, 2026):
    x_hat = mu_tgt + s * (x - mu_src) @ R
    R = U Vᵀ  from the SVD  (X_src - mu_src)ᵀ (X_tgt - mu_tgt) = U Σ Vᵀ     (d_src x d_tgt, semi-orthogonal)
    s = ||X_tgt - mu_tgt||_F / ||X_src - mu_src||_F
With fewer fit prompts than dimensions, CsᵀCt has rank r < min(d_src, d_tgt): the data fixes R only on r
directions and LAPACK fills the rest arbitrarily (differently per thread count). `trim=True` (default) keeps
only the r data-fixed directions, R = U[:, :r] Vᵀ[:r]; it equals U Vᵀ whenever the fit is full rank.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


def _center(X):
    mu = X.mean(axis=0)
    return X - mu, mu


def _svd(M):
    """Thin SVD. NumPy's default LAPACK routine (gesdd) occasionally fails to converge on
    rank-deficient matrices; fall back to the slower, more robust gesvd."""
    try:
        return np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        import scipy.linalg

        return scipy.linalg.svd(M, full_matrices=False, lapack_driver="gesvd")


def _cross_svd(Cs, Ct):
    """SVD of CsᵀCt. With fewer prompts n than dimensions, go through the two n-row SVDs (same result, ~n²d
    instead of d³ work): Cs = Us Ss Vsᵀ, Ct = Ut St Vtᵀ, so CsᵀCt = Vs (Ss Usᵀ Ut St) Vtᵀ, and the small middle
    matrix's SVD P Σ Qᵀ gives U = Vs P, Vᵀ = Qᵀ Vtᵀ."""
    if len(Cs) >= min(Cs.shape[1], Ct.shape[1]):
        return _svd(Cs.T @ Ct)
    Us, Ss, Vs = _svd(Cs)
    Ut, St, Vt = _svd(Ct)
    P, S, Q = _svd((Ss[:, None] * (Us.T @ Ut)) * St)
    return Vs.T @ P, S, Q @ Vt


def _check(Xs, Xt):
    """Validate a paired fit set: same prompts (rows), 2-D, finite. Returns float64 arrays."""
    Xs, Xt = np.asarray(Xs, np.float64), np.asarray(Xt, np.float64)
    if Xs.ndim != 2 or Xt.ndim != 2:
        raise ValueError(f"expected 2-D arrays, got {Xs.shape} and {Xt.shape}")
    if len(Xs) != len(Xt):
        raise ValueError(f"maps need the same prompts in both models: {len(Xs)} vs {len(Xt)} rows")
    if len(Xs) < 2:
        raise ValueError("need at least 2 paired prompts")
    if not (np.isfinite(Xs).all() and np.isfinite(Xt).all()):
        raise ValueError("hidden states contain NaN or inf")
    return Xs, Xt


class PlatosKey:
    """Rotation (+ reflection / semi-orthogonal for unequal widths) and one global scale."""

    def __init__(self, scale: bool = True, pca_k: int | None = None, trim: bool = True):
        self.scale, self.pca_k, self.trim = scale, pca_k, trim

    def fit(self, Xs, Xt):
        Xs, Xt = _check(Xs, Xt)
        Cs, self.mu_s = _center(Xs)
        Ct, self.mu_t = _center(Xt)
        if np.linalg.norm(Cs) == 0 or np.linalg.norm(Ct) == 0:
            raise ValueError("a model's states have zero variance over the fit prompts")
        self.Ps = self.Pt = None
        if self.pca_k:
            k_max = min(len(Xs) - 1, Xs.shape[1], Xt.shape[1])
            if self.pca_k > k_max:
                raise ValueError(f"pca_k={self.pca_k} exceeds what the data supports ({k_max})")  # rotate only the top-k principal components of each model
            self.Ps = np.linalg.svd(Cs, full_matrices=False)[2][: self.pca_k].T
            self.Pt = np.linalg.svd(Ct, full_matrices=False)[2][: self.pca_k].T
            Cs, Ct = Cs @ self.Ps, Ct @ self.Pt
        U, S, Vt = _cross_svd(Cs, Ct)
        self.r = int((S > S[0] * max(Cs.shape[1], Ct.shape[1]) * np.finfo(float).eps).sum()) if self.trim else len(S)
        self.R = U[:, : self.r] @ Vt[: self.r]
        self.s = np.linalg.norm(Ct) / np.linalg.norm(Cs) if self.scale else 1.0
        return self

    def transform(self, X):
        C = np.asarray(X, np.float64) - self.mu_s
        if self.Ps is not None:
            return self.mu_t + self.s * (C @ self.Ps) @ self.R @ self.Pt.T
        return self.mu_t + self.s * C @ self.R

    def linear(self):
        """(A, b) with transform(x) = x @ A + b, used to pull a probe back."""
        A = self.s * (self.Ps @ self.R @ self.Pt.T if self.Ps is not None else self.R)
        return A, self.mu_t - self.mu_s @ A


class RidgeMap:
    """General affine map (can stretch directions): scikit-learn's Ridge, with the same interface as the other maps.
    `rescale` matches the target's overall norm."""

    def __init__(self, alpha: float = 1.0, rescale: bool = False):
        self.alpha, self.rescale = alpha, rescale

    def fit(self, Xs, Xt):
        Xs, Xt = _check(Xs, Xt)  # float64: scikit-learn keeps the input precision, and our states are float32
        Cs, self.mu_s = _center(Xs)
        Ct, self.mu_t = _center(Xt)
        self.W = Ridge(alpha=self.alpha, fit_intercept=True).fit(Xs, Xt).coef_.T  # scikit-learn's Ridge, with intercept
        self.k = np.linalg.norm(Ct) / max(np.linalg.norm(Cs @ self.W), 1e-12) if self.rescale else 1.0
        return self

    def transform(self, X):
        return self.mu_t + self.k * (np.asarray(X, np.float64) - self.mu_s) @ self.W

    def linear(self):
        A = self.k * self.W
        return A, self.mu_t - self.mu_s @ A


class Identity:
    """No map (only valid when both models have the same width, e.g. base vs instruct)."""

    def fit(self, Xs, Xt):
        Xs, Xt = _check(Xs, Xt)
        if Xs.shape[1] != Xt.shape[1]:
            raise ValueError(f"identity map needs equal widths: {Xs.shape[1]} vs {Xt.shape[1]}")
        self.d = Xs.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, np.float64)

    def linear(self):
        return np.eye(self.d), np.zeros(self.d)


class RandomRotation(PlatosKey):
    """Control: Plato's key centering, scale and rank r, but random directions: R = Qs Qtᵀ with Qs (d_src x r) and
    Qt (d_tgt x r) random orthonormal bases. Same rank as the key, so only the directions differ."""

    def __init__(self, seed: int = 0):
        super().__init__(scale=True)
        self.seed = seed

    def fit(self, Xs, Xt):
        super().fit(Xs, Xt)
        rng = np.random.default_rng(self.seed)
        ds, dt = self.R.shape
        Qs, _ = np.linalg.qr(rng.standard_normal((ds, self.r)))
        Qt, _ = np.linalg.qr(rng.standard_normal((dt, self.r)))
        self.R = Qs @ Qt.T
        return self


class ShuffledRefit(PlatosKey):
    """Control: Plato's key fit on mismatched prompt pairs. Should fail if the key is real."""

    def __init__(self, seed: int = 0, **kw):
        super().__init__(**kw)
        self.seed = seed

    def fit(self, Xs, Xt):
        perm = np.random.default_rng(self.seed).permutation(len(Xt))
        return super().fit(Xs, np.asarray(Xt)[perm])


# ---------------------------------------------------------------- label-free health checks
def alignment_r2(m, Xs, Xt):
    """Share of the target's variance explained by the mapped source (held-out pairs). 1 = perfect, ≤0 = useless."""
    Xt = np.asarray(Xt, np.float64)
    resid = ((Xt - m.transform(Xs)) ** 2).sum()
    return 1.0 - resid / ((Xt - Xt.mean(0)) ** 2).sum()


def retrieval_top1(m, Xs, Xt):
    """Fraction of held-out prompts whose mapped state is closest (cosine) to its own partner. Chance = 1/n."""
    P = m.transform(Xs)
    P = P - P.mean(0)
    T = np.asarray(Xt, np.float64) - np.asarray(Xt).mean(0)
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-12
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    return float(np.mean((P @ T.T).argmax(1) == np.arange(len(P))))
