"""Checks that the key is built correctly, before any real model is involved."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from platoskey_probe.maps import (PlatosKey, RandomRotation, RidgeMap, ShuffledRefit,
                                  alignment_r2, retrieval_top1)
from platoskey_probe.synthetic import make_pair, semi_orthogonal


def split(*arrs, n_fit):
    return [a[:n_fit] for a in arrs], [a[n_fit:] for a in arrs]


def test_recovers_planted_rotation_and_scale():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3000, 48))
    R_true = semi_orthogonal(rng, 48, 48)
    Y = 0.4 * X @ R_true + 7.0
    m = PlatosKey().fit(X, Y)
    assert np.allclose(m.R, R_true, atol=1e-8)
    assert m.s == pytest.approx(0.4, rel=1e-8)
    assert np.allclose(m.transform(X), Y, atol=1e-8)


@pytest.mark.parametrize("d_a,d_b", [(32, 96), (96, 32)])  # small->big and big->small
def test_unequal_widths(d_a, d_b):
    _, y, A, B = make_pair(n=4000, d_a=d_a, d_b=d_b, relation="rotation", noise=0.01, seed=1)
    (A1, B1), (A2, B2) = split(A, B, n_fit=3000)
    m = PlatosKey().fit(A1, B1)
    assert m.R.shape == (d_a, d_b)
    assert np.allclose(m.R.T @ m.R if d_a >= d_b else m.R @ m.R.T, np.eye(min(d_a, d_b)), atol=1e-8)
    assert alignment_r2(m, A2, B2) > 0.99
    assert retrieval_top1(m, A2, B2) > 0.95


def test_scale_is_frobenius_ratio():
    _, _, A, B = make_pair(seed=2)
    m = PlatosKey().fit(A, B)
    expected = np.linalg.norm(B - B.mean(0)) / np.linalg.norm(A - A.mean(0))
    assert m.s == pytest.approx(expected)


def test_controls_fail_when_fit_on_enough_data():
    _, _, A, B = make_pair(n=5000, d_a=64, d_b=64, seed=3)
    (A1, B1), (A2, B2) = split(A, B, n_fit=4000)
    for ctrl in (ShuffledRefit(seed=0), RandomRotation(seed=0)):
        ctrl.fit(A1, B1)
        assert alignment_r2(ctrl, A2, B2) < 0.05
        assert retrieval_top1(ctrl, A2, B2) < 0.02  # chance is 1/1000


def test_too_few_pairs():
    """With fewer pairs than dimensions the key is underdetermined: it fits its own pairs, even shuffled
    ones, but fails on new prompts. Judge a key only on held-out prompts, fit on thousands."""
    _, _, A, B = make_pair(n=4000, d_a=128, d_b=128, k=128, seed=4)
    A2, B2 = A[3000:], B[3000:]
    perm = np.random.default_rng(0).permutation(60)
    shuffled = ShuffledRefit(seed=0).fit(A[:60], B[:60])
    assert alignment_r2(shuffled, A[:60], B[:60][perm]) > 0.5   # looks decent on its own fit pairs
    assert retrieval_top1(shuffled, A2, B2) < 0.02              # useless on new prompts
    few = alignment_r2(PlatosKey().fit(A[:60], B[:60]), A2, B2)
    few_full = alignment_r2(PlatosKey(trim=False).fit(A[:60], B[:60]), A2, B2)
    many = alignment_r2(PlatosKey().fit(A[:3000], B[:3000]), A2, B2)
    assert many > 0.99 and few < 0.7
    assert few_full < few  # the arbitrary directions of the untrimmed rotation only add error on new prompts


def test_probe_pullback_equals_mapping():
    """Mapping B's states into A then applying A's probe == applying a pulled-back probe on B."""
    _, y, A, B = make_pair(n=3000, d_a=40, d_b=56, seed=5)
    m = PlatosKey().fit(B[:2000], A[:2000])  # B -> A (probe lives in A)
    clf = LogisticRegression(max_iter=2000).fit(A[:2000], y[:2000])
    via_map = clf.decision_function(m.transform(B[2000:]))
    Amat, b = m.linear()
    w_b = Amat @ clf.coef_[0]
    via_pullback = B[2000:] @ w_b + (b @ clf.coef_[0] + clf.intercept_[0])
    assert np.allclose(via_map, via_pullback, atol=1e-8)


def test_auroc_ignores_scale_but_threshold_does_not():
    rng = np.random.default_rng(6)
    y = rng.integers(0, 2, 6000)
    A = rng.standard_normal((6000, 20))
    A[:, 0] += 1.5 * y                                            # classes overlap, as in real data
    B = 2.5 * A @ semi_orthogonal(rng, 20, 20) + 3.0              # B: rotated, 2.5x larger, shifted
    clf = LogisticRegression(max_iter=2000).fit(A[:3000], y[:3000])
    m1 = PlatosKey(scale=True).fit(B[:3000], A[:3000])
    m0 = PlatosKey(scale=False).fit(B[:3000], A[:3000])
    s1, s0 = clf.decision_function(m1.transform(B[3000:])), clf.decision_function(m0.transform(B[3000:]))
    assert roc_auc_score(y[3000:], s1) == pytest.approx(roc_auc_score(y[3000:], s0), abs=1e-12)
    # threshold chosen on A for 1% false positives, then used unchanged on B
    th = np.quantile(clf.decision_function(A[:3000][y[:3000] == 0]), 0.99)
    fpr = lambda s: np.mean(s[y[3000:] == 0] > th)
    assert fpr(s1) < 0.02            # with the scale, the threshold carries over
    assert fpr(s0) > fpr(s1) + 0.05  # without it, false alarms jump


def test_rotation_world_key_matches_ridge():
    _, y, A, B = make_pair(n=6000, relation="rotation", seed=7)
    clf = LogisticRegression(max_iter=2000).fit(A[:4000], y[:4000])
    for m in (PlatosKey(), RidgeMap(alpha=1.0)):
        m.fit(B[:4000], A[:4000])
        assert roc_auc_score(y[4000:], clf.decision_function(m.transform(B[4000:]))) > 0.99


def test_stretched_world_faint_concept_hurts_rotation_more_than_ridge():
    """Why Ridge beat Procrustes in prior work: B expresses the concept on a different scale than A."""
    _, y, A, B = make_pair(n=8000, relation="stretched", concept_scale=0.3, concept_strength_b=0.15, seed=8)
    clf = LogisticRegression(max_iter=2000).fit(A[:5000], y[:5000])
    auc = {}
    for name, m in (("key", PlatosKey()), ("ridge", RidgeMap(alpha=1.0))):
        m.fit(B[:5000], A[:5000])
        auc[name] = roc_auc_score(y[5000:], clf.decision_function(m.transform(B[5000:])))
    assert auc["ridge"] > auc["key"] + 0.02


@pytest.mark.parametrize("n,d_s,d_t", [(40, 60, 50), (300, 30, 20)])  # fewer and more prompts than dimensions
def test_ridge_matches_scikit_learn(n, d_s, d_t):
    """Independent check: our Ridge map equals scikit-learn's Ridge (with intercept) on new data, both regimes."""
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(n)
    Xs, Xt = rng.standard_normal((n, d_s)) * 2 + 1, rng.standard_normal((n, d_t)) - 3
    new = rng.standard_normal((25, d_s))
    ours = RidgeMap(alpha=5.0).fit(Xs, Xt).transform(new)
    ref = Ridge(alpha=5.0, fit_intercept=True).fit(Xs, Xt).predict(new)
    assert np.allclose(ours, ref, atol=1e-8)


def test_key_matches_scipy_procrustes():
    """Independent check: with more prompts than dimensions, the key's rotation equals SciPy's orthogonal Procrustes
    on centered data, and the transform is that rotation times the Frobenius scale, plus the target mean."""
    from scipy.linalg import orthogonal_procrustes

    rng = np.random.default_rng(11)
    Xs, Xt = rng.standard_normal((200, 24)) + 2, rng.standard_normal((200, 24)) * 3 - 1
    Cs, Ct = Xs - Xs.mean(0), Xt - Xt.mean(0)
    R, _ = orthogonal_procrustes(Cs, Ct)
    m = PlatosKey().fit(Xs, Xt)
    assert np.allclose(m.R, R, atol=1e-10)
    new = rng.standard_normal((10, 24))
    s = np.linalg.norm(Ct) / np.linalg.norm(Cs)
    assert np.allclose(m.transform(new), s * (new - Xs.mean(0)) @ R + Xt.mean(0), atol=1e-10)
