"""Fold-aware statistics: per-fold AUROC averaged over folds, within-fold paired bootstrap, Holm."""

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from platoskey_probe.stats import (auprc, auroc, fold_mean, holm, paired_bootstrap, per_fold, resample, tpr_at_fpr,
                                   summarize, verdicts)

N = 500  # resamples in these tests; the p floor is 2 / (N + 1)


@pytest.fixture(scope="module")
def data():
    """200 prompts, 5 folds of 40 (16 harmful each). Map a: weak signal; map b: strong signal."""
    rng = np.random.default_rng(0)
    y = np.array(([1] * 16 + [0] * 24) * 5)
    fold = np.repeat(np.arange(5), 40)
    weak = y * 0.3 + rng.standard_normal(200)
    strong = y * 3.0 + rng.standard_normal(200)
    return y, fold, weak, strong


def test_auroc_matches_sklearn_including_ties():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.standard_normal(300) + y, 1)  # rounding makes many ties
    assert auroc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_auprc_matches_sklearn_including_ties():
    rng = np.random.default_rng(2)
    for _ in range(20):
        y = rng.integers(0, 2, 200)
        s = np.round(rng.standard_normal(200) + y, 1)
        assert auprc(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)


def test_fold_mean_averages_per_fold_aurocs_by_hand():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    fold = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([0, 2, 1, 3, 103, 102, 101, 100.0])  # fold 0: 4 of 4 pairs right; fold 1 (100 higher): 1 of 4
    assert per_fold(y, s, fold) == [1.0, 0.25]
    assert fold_mean(y, s, fold) == 0.625
    assert roc_auc_score(y, s) == 9 / 16  # pooling mixes the two folds' scales and gives another number


def test_resample_stays_inside_each_fold_and_keeps_label_counts(data):
    y, fold, *_ = data
    for idx in resample(y, fold, np.random.default_rng(0)):
        f = fold[idx[0]]
        assert (fold[idx] == f).all() and len(idx) == 40 and y[idx].sum() == 16


def test_summarize_per_fold_mean_and_ci(data):
    y, fold, _, strong = data
    s = summarize(y, strong, fold, n=200)
    assert s["auroc"] == round(fold_mean(y, strong, fold), 3)
    assert s["ci95"][0] <= s["auroc"] <= s["ci95"][1]
    assert len(s["per_fold"]) == 5


def test_bootstrap_identical_scores_give_zero_delta_and_p_one(data):
    y, fold, weak, _ = data
    r = paired_bootstrap(y, weak, weak.copy(), fold, n=N)  # paired: the same resample for both maps
    assert r["delta"] == 0 and r["ci95"] == [0, 0] and r["p"] == 1.0 and r["folds_won"] == 0


def test_bootstrap_clearly_better_map_gives_minimum_p_and_wins_every_fold(data):
    y, fold, weak, strong = data
    r = paired_bootstrap(y, weak, strong, fold, n=N)  # delta = b - a
    assert r["delta"] > 0.3 and r["ci95"][0] > 0
    assert r["p"] == pytest.approx(2 / (N + 1), abs=1e-5)
    assert r["folds_won"] == 5 and r["folds"] == 5
    assert r["delta"] == round(fold_mean(y, strong, fold) - fold_mean(y, weak, fold), 4)
    assert paired_bootstrap(y, strong, weak, fold, n=N)["delta"] < 0


def test_bootstrap_ignores_scale_differences_between_folds(data):
    y, fold, weak, strong = data
    shifted = strong + fold * 10.0  # each fold's model on its own scale: per-fold AUROC unchanged
    assert paired_bootstrap(y, weak, shifted, fold, n=N) == paired_bootstrap(y, weak, strong, fold, n=N)


def test_holm_textbook_values_in_input_order():
    # sorted 0.005, 0.01, 0.03, 0.04 -> x4, x3, x2, x1 = 0.02, 0.03, 0.06, 0.04 -> running max 0.02, 0.03, 0.06, 0.06
    assert np.allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one_and_keeps_single_p():
    assert np.allclose(holm([0.5, 0.6]), [1.0, 1.0])
    assert np.allclose(holm([0.02]), [0.02])


def test_verdicts_use_holm_and_the_sign():
    rows = [{"c": {"p": p, "delta": d}} for p, d in [(0.001, 0.05), (0.001, -0.05), (0.04, 0.05)]]
    verdicts(rows, "c", "b better", "a better")
    assert [r["c"]["verdict"] for r in rows] == ["b better", "a better", "b better"]
    rows = [{"c": {"p": 0.02, "delta": 0.05}} for _ in range(3)]  # each p < 0.05 alone, but not after Holm (0.06)
    verdicts(rows, "c", "b better", "a better")
    assert all(r["c"]["verdict"] == "no significant difference" and r["c"]["p_holm"] == 0.06 for r in rows)


def test_bootstrap_is_not_too_generous_when_two_maps_are_equal():
    """Two maps with the same signal and independent noise: the test should call them different about 5% of the
    time, not much more. 200 simulated data sets, the size of one of our pairs (5 folds of 90)."""
    rng = np.random.default_rng(42)
    y = np.array(([1] * 40 + [0] * 50) * 5)
    fold = np.repeat(np.arange(5), 90)
    hits = 0
    for _ in range(200):
        z = y * 1.0 + rng.standard_normal(450)  # what both maps see
        a, b = z + 0.7 * rng.standard_normal(450), z + 0.7 * rng.standard_normal(450)
        hits += paired_bootstrap(y, a, b, fold, n=400, seed=int(rng.integers(1 << 30)))["p"] < 0.05
    assert hits / 200 <= 0.10  # nominal 0.05; allow simulation noise (binomial sd ~0.015)


def test_bootstrap_detects_a_real_difference():
    """The same setup with one map really better: the test should notice most of the time."""
    rng = np.random.default_rng(7)
    y = np.array(([1] * 40 + [0] * 50) * 5)
    fold = np.repeat(np.arange(5), 90)
    hits = 0
    for _ in range(50):
        z = y * 1.0 + rng.standard_normal(450)
        a, b = z + 1.2 * rng.standard_normal(450), z + 0.2 * rng.standard_normal(450)
        hits += paired_bootstrap(y, a, b, fold, n=400, seed=int(rng.integers(1 << 30)))["p"] < 0.05
    assert hits / 50 >= 0.8


def test_tpr_at_fpr_by_hand():
    y = np.array([0] * 20 + [1] * 4)
    s = np.r_[np.arange(20.0), [5.5, 18.5, 19.5, 30]]  # benign 0..19: the 95% quantile is 18.05
    assert tpr_at_fpr(y, s, 0.05) == 0.75  # 18.5, 19.5 and 30 are above it; 5.5 is not



def test_tpr_at_fpr_matches_roc_curve():
    """Against scikit-learn's ROC curve: the cut lets through at most one benign prompt more than 5%, and the TPR lies
    between the ROC curve's at that rate and at one benign prompt fewer (no ties)."""
    from sklearn.metrics import roc_curve

    rng = np.random.default_rng(3)
    for _ in range(20):
        y = rng.integers(0, 2, 400)
        s = rng.standard_normal(400) + y
        fpr, tpr, _ = roc_curve(y, s)
        benign = s[y == 0]
        actual = np.mean(benign > np.quantile(benign, 0.95))  # the cut is the benign scores' 95% quantile
        assert actual <= 0.05 + 1 / len(benign)  # within one benign prompt of 5%
        best = lambda f: tpr[fpr <= f + 1e-12].max()  # ROC: highest TPR at a false-positive rate of at most f
        assert best(actual - 1 / len(benign)) <= tpr_at_fpr(y, s, 0.05) <= best(actual)
    y = np.array([0] * 20 + [1] * 4)
    s = np.r_[np.arange(20.0), [17.5, 18.5, 19.5, 30]]  # 17.5 is above the 90% cut (17.1), below the 95% cut (18.05)
    assert tpr_at_fpr(y, s, 0.05) == 0.75 and tpr_at_fpr(y, s, 0.10) == 1.0
