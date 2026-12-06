"""Synthetic 'two models' with a known relationship, for testing maps before using real models.

A shared latent z (what the prompt means) is written into each model's hidden space:
    h_A = z @ A_A + noise,   h_B = z @ A_B + noise
Latent coordinate 0 is the concept (harmful vs benign); the rest is everything else
(topic, length, format), which usually carries most of the variance.
"""

from __future__ import annotations

import numpy as np


def semi_orthogonal(rng, d_in, d_out):
    Q, _ = np.linalg.qr(rng.standard_normal((max(d_in, d_out), min(d_in, d_out))))
    return Q.T if d_in <= d_out else Q  # shape (d_in, d_out)


def make_pair(n=4000, d_a=64, d_b=64, k=32, relation="rotation", concept_scale=1.0,
              concept_strength_b=1.0, noise=0.05, seed=0):
    """Return Z, labels, H_A, H_B.

    relation:
      "rotation"  B is a rotated + scaled copy of A (Plato's key is exactly right)
      "stretched" B reweights latent directions differently from A (a rotation can't fix that)
    concept_scale: variance share of the concept direction in A (small = 'faint' concept)
    concept_strength_b: how strongly B expresses the concept relative to A (stretched only)
    """
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    Z = rng.standard_normal((n, k)) * np.linspace(3.0, 0.5, k)  # big nuisance directions first
    Z[:, 0] = (2 * y - 1) * concept_scale + 0.3 * concept_scale * rng.standard_normal(n)
    A_A = semi_orthogonal(rng, k, d_a)
    H_A = Z @ A_A + noise * rng.standard_normal((n, d_a))
    if relation == "rotation":
        # same latent geometry, written into B's space with a different orthonormal basis, 2.5x larger
        H_B = 2.5 * (Z @ semi_orthogonal(rng, k, d_b)) + noise * rng.standard_normal((n, d_b)) + 3.0
    elif relation == "stretched":
        w = rng.uniform(0.3, 3.0, k)  # B weights each latent direction differently
        w[0] = concept_strength_b
        H_B = (Z * w) @ semi_orthogonal(rng, k, d_b) + noise * rng.standard_normal((n, d_b))
    else:
        raise ValueError(relation)
    return Z, y, H_A, H_B
