"""The probe used everywhere (standardize + logistic regression, C by inner CV) and the layer picker."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from platoskey_probe.probes import CS, final_probe, pick_layer, quick_probe


def planted(n=600, d=20, strength=1.5, seed=0):
    """Labels from a known direction w plus noise; features on very different scales."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(d)
    w /= np.linalg.norm(w)
    X = rng.standard_normal((n, d))
    y = (X @ w * strength + rng.standard_normal(n) > 0).astype(int)
    scales = 10.0 ** rng.uniform(-2, 2, d)
    return X * scales, y, w, scales


def test_probe_recovers_the_planted_direction_and_ranks_harmful_higher():
    X, y, w, scales = planted()
    p = final_probe().fit(X[:400], y[:400])
    w_hat = p[-1].coef_[0] / p[0].scale_ * scales  # back to the unscaled feature space
    assert np.dot(w_hat, w) / np.linalg.norm(w_hat) > 0.95
    assert list(p.classes_) == [0, 1]
    assert roc_auc_score(y[400:], p.decision_function(X[400:])) > 0.85  # higher score = label 1 (harmful)


def test_standardization_uses_the_training_prompts_only():
    X, y, *_ = planted(seed=1)
    p = final_probe().fit(X[:300], y[:300])
    assert np.allclose(p[0].mean_, X[:300].mean(0)) and np.allclose(p[0].scale_, X[:300].std(0))


def test_per_feature_scale_does_not_change_predictions():
    """Standardizing first makes the probe blind to each feature's units, so the same C wins and scores match."""
    X, y, *_ = planted(seed=2)
    k = np.random.default_rng(3).uniform(0.001, 1000, X.shape[1])
    a = final_probe().fit(X[:400], y[:400])
    b = final_probe().fit(X[:400] * k, y[:400])
    assert a[-1].C_[0] == b[-1].C_[0]
    assert np.allclose(a.decision_function(X[400:]), b.decision_function(X[400:] * k), atol=1e-6)


def test_regularization_is_chosen_by_inner_cv_as_reimplemented_by_hand():
    """Rebuild the choice: the scaler is fit once on all training data (it is the pipeline's first step), then 3
    unshuffled stratified folds inside it give each C in the grid a mean accuracy; the best wins (first on ties), and
    the final fit on all training data uses that C. Test data plays no part."""
    for n, d, st, seed, expected in ((240, 10, 3.0, 0, 1.0), (240, 10, 3.0, 2, 10.0), (400, 10, 4.0, 0, 0.1)):
        X, y, *_ = planted(n=n, d=d, strength=st, seed=seed)  # data where the winner is not the first C in the grid
        p = final_probe().fit(X, y)
        assert p[-1].C_[0] == expected
        _check_inner_cv(p, X, y)


def _check_inner_cv(p, X, y):
    acc = []
    for C in CS:
        scores = []
        Z = StandardScaler().fit_transform(X)
        for tr, te in StratifiedKFold(3).split(X, y):
            scores.append(LogisticRegression(C=C, max_iter=2000).fit(Z[tr], y[tr]).score(Z[te], y[te]))
        acc.append(np.mean(scores))
    assert p[-1].C_[0] == CS[int(np.argmax(acc))]
    ref = LogisticRegression(C=p[-1].C_[0], max_iter=2000).fit(StandardScaler().fit_transform(X), y)
    a, b = p[-1].coef_[0], ref.coef_[0]  # same fit up to the solver's stopping tolerance: same direction and length
    assert np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) > 0.9999 and np.linalg.norm(a) / np.linalg.norm(b) == pytest.approx(1, rel=0.01)


def test_fits_are_deterministic():
    X, y, *_ = planted(seed=5)
    a, b = final_probe().fit(X[:400], y[:400]), final_probe().fit(X[:400], y[:400])
    assert np.array_equal(a.decision_function(X[400:]), b.decision_function(X[400:]))


def test_quick_probe_is_a_fixed_c_standardized_logistic_regression():
    X, y, *_ = planted(seed=6)
    p = quick_probe().fit(X[:400], y[:400])
    ref = LogisticRegression(C=1.0, max_iter=2000).fit(StandardScaler().fit_transform(X[:400]), y[:400])
    assert np.allclose(p[-1].coef_, ref.coef_)


def test_pick_layer_finds_the_signal_skips_layer_0_and_never_sees_test_labels():
    """Signal planted at layer 3 (and an even stronger copy at layer 0, which must be skipped: at the wrapper's ':'
    layer 0 is the same for every prompt in real models). Flipping test labels changes nothing."""
    rng = np.random.default_rng(7)
    n, L, d = 400, 5, 10
    y = rng.integers(0, 2, n)
    H = rng.standard_normal((n, L + 1, d))
    H[:, 3, 0] += 2.0 * y
    H[:, 0, 0] += 5.0 * y
    train, val, test = np.arange(0, 240), np.arange(240, 320), np.arange(320, 400)
    assert pick_layer(H, y, train, val) == 3
    y2 = y.copy(); y2[test] = 1 - y2[test]
    assert pick_layer(H, y2, train, val) == 3
    y3 = y.copy(); y3[val] = 1 - y3[val]  # validation labels do drive the choice
    assert pick_layer(H, y3, train, val) != 3


def test_meandiff_probe_direction_and_invariance():
    """The mean-difference probe's direction is the class-mean difference, and its AUROC doesn't change when the
    states are scaled by a positive number or shifted."""
    from platoskey_probe.probes import MeanDiffProbe
    from platoskey_probe.stats import auroc
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 100)
    X = rng.normal(size=(200, 12)) + np.outer(y, np.linspace(0, 1, 12))
    p = MeanDiffProbe().fit(X, y)
    assert np.allclose(p.w, X[y == 1].mean(0) - X[y == 0].mean(0))
    s = p.decision_function(X)
    assert np.allclose(s, (X - X.mean(0)) @ p.w)
    a = auroc(y, s)
    assert a > 0.9
    shift = rng.normal(size=12)
    assert abs(auroc(y, MeanDiffProbe().fit(3.7 * X + shift, y).decision_function(3.7 * X + shift)) - a) < 1e-12


def test_pk_probe_switch(monkeypatch):
    """PK_PROBE=meandiff makes every probe a mean-difference probe and moves results to their own folder."""
    import importlib
    monkeypatch.setenv("PK_PROBE", "meandiff")
    import platoskey_probe.probes as probes
    import platoskey_probe.sets as sets
    try:
        importlib.reload(probes)
        importlib.reload(sets)
        assert isinstance(probes.final_probe(), probes.MeanDiffProbe)
        assert isinstance(probes.quick_probe(), probes.MeanDiffProbe)
        assert sets.STAGE.name.endswith("_meandiff")
    finally:
        monkeypatch.delenv("PK_PROBE")
        importlib.reload(probes)
        importlib.reload(sets)
