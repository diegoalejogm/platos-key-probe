"""Splits, M3 and M4 on synthetic multi-layer 'models' with a known relation at one layer pair."""

import numpy as np
import pytest

from platoskey_probe.splits import make_folds, split
from platoskey_probe.stats import summarize
from platoskey_probe.synthetic import make_pair
from platoskey_probe.transfer import key_quality, transfer_fold, val_label_probe

LA, LB = 2, 3  # the planted layers: A's concept lives at layer 2, B's matching layer is 3


@pytest.fixture(scope="module")
def models():
    """A: 4 layers, B: 5 layers (+ layer 0). Only A[:, 2] and B[:, 3] share structure; other layers are noise."""
    n = 1000
    _, y, a, b = make_pair(n=n, d_a=24, d_b=32, k=16, concept_scale=0.6, noise=0.3, seed=0)
    rng = np.random.default_rng(1)
    H_A = rng.standard_normal((n, 5, 24))
    H_B = rng.standard_normal((n, 6, 32))
    H_A[:, LA], H_B[:, LB] = a, b
    fold = np.zeros(n, int)
    for lab in (0, 1):
        idx = np.where(y == lab)[0]
        fold[idx] = np.arange(len(idx)) % 5
    return H_A, H_B, y, fold


def test_split_is_disjoint_complete_and_reproducible(models):
    _, _, y, fold = models
    seen = []
    for f in range(5):
        tr, va, te = split(y, fold, f)
        assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
        assert len(tr) + len(va) + len(te) == len(y)
        assert set(te) == set(np.where(fold == f)[0])
        assert np.array_equal(tr, split(y, fold, f)[0])  # same split every call (G0 and transfer agree)
        seen += list(te)
    assert sorted(seen) == list(range(len(y)))


def test_key_quality_peaks_at_planted_layer_and_beats_controls(models):
    H_A, H_B, y, fold = models
    tr, _, te = split(y, fold, 0)
    rows = key_quality(H_A, H_B, LA, tr, te)
    key = {r["b_layer"]: r for r in rows if r["map"] == "key"}
    assert max(key, key=lambda l: key[l]["r2"]) == LB
    for ctrl in ("random", "shuffled"):
        c = next(r for r in rows if r["map"] == ctrl and r["b_layer"] == LB)
        assert key[LB]["r2"] > c["r2"] + 0.5 and key[LB]["match"] > c["match"] + 0.5


def test_transfer_picks_planted_layer_and_controls_are_near_chance(models):
    H_A, H_B, y, fold = models
    scores = {m: np.zeros(len(y)) for m in ("key", "ridge", "random", "shuffled")}
    for f in range(5):
        tr, va, te = split(y, fold, f)
        best = transfer_fold(H_A, H_B, y, LA, tr, va, te)
        assert best["key"]["b_layer"] == LB and best["ridge"]["b_layer"] == LB
        for m in scores:
            scores[m][te] = best[m]["test_scores"]
    s = {m: summarize(y, v, fold)["auroc"] for m, v in scores.items()}
    assert s["key"] > 0.95 and s["ridge"] > 0.95
    assert abs(s["random"] - 0.5) < 0.15 and abs(s["shuffled"] - 0.5) < 0.15


def test_val_label_probe_never_sees_train_or_test_labels(models):
    _, H_B, y, fold = models
    tr, va, te = split(y, fold, 0)
    y_poisoned = y.copy()
    y_poisoned[tr] = 1 - y_poisoned[tr]  # flipping train and test labels must not change a probe trained on validation
    y_poisoned[te] = 1 - y_poisoned[te]
    la, a = val_label_probe(H_B, y, va, te)
    lb, b = val_label_probe(H_B, y_poisoned, va, te)
    assert la == lb and np.allclose(a, b)


def test_val_label_probe_finds_the_signal_layer_by_cv_inside_val(models):
    _, H_B, y, fold = models
    tr, va, te = split(y, fold, 0)
    layer, s = val_label_probe(H_B, y, va, te)
    assert layer == LB and len(s) == len(te)


def test_summarize_reference_points():
    y = np.array([0] * 50 + [1] * 50)
    fold = np.arange(100) % 5
    perfect = summarize(y, y.astype(float) + np.linspace(0, 0.1, 100), fold)
    assert perfect["auroc"] == 1.0 and perfect["tpr_at_5fpr"] == 1.0 and perfect["per_fold"] == [1.0] * 5


def test_split_seeds_give_different_valid_splits(models):
    _, _, y, _ = models
    f0, f1 = make_folds(y, 0), make_folds(y, 1)
    assert not np.array_equal(f0, f1)
    for fold in (f0, f1):
        assert np.bincount(fold).tolist() == [len(y) // 5] * 5
        assert all(abs(y[fold == f].mean() - y.mean()) < 0.01 for f in range(5))  # stratified
    tr0, va0, _ = split(y, f0, 0, seed=0)
    tr1, va1, _ = split(y, f0, 0, seed=1)
    assert set(tr0) | set(va0) == set(tr1) | set(va1) and not np.array_equal(np.sort(va0), np.sort(va1))



def test_validation_set_is_stratified_inside_each_fold(models):
    """Inside each fold, train and validation keep the label balance of the non-test prompts (within one prompt)."""
    _, _, y, fold = models
    for seed in (0, 1):
        for f in range(5):
            tr, va, te = split(y, fold, f, seed)
            rest = np.r_[tr, va]
            assert abs(y[va].sum() - len(va) * y[rest].mean()) <= 1
            assert abs(y[tr].sum() - len(tr) * y[rest].mean()) <= 1



def test_transfer_layer_choice_never_uses_test_labels(models):
    """M4 picks B's layer per map on validation: flipping every test label changes nothing."""
    H_A, H_B, y, fold = models
    train, val, test = split(y, fold, 0)
    a = transfer_fold(H_A, H_B, y, 2, train, val, test, desc="t")
    y2 = y.copy(); y2[test] = 1 - y2[test]
    b = transfer_fold(H_A, H_B, y2, 2, train, val, test, desc="t")
    assert a.keys() == b.keys()
    for k in a:
        assert a[k]["b_layer"] == b[k]["b_layer"] and np.array_equal(a[k]["test_scores"], b[k]["test_scores"])
