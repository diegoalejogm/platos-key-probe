"""Logic inside the check scripts: fit subsets, Ridge strength, joint layer search, gate G2, seed combining."""

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_fitsize import fit_subset  # noqa: E402
from run_gates import control_scores, g2, retention, summary  # noqa: E402
from run_joint import joint_fold, score_at  # noqa: E402
from run_ridge_fixed import fold_scores  # noqa: E402
from run_overlap import fit_set  # noqa: E402
from combine_seeds import agree, combine  # noqa: E402

from platoskey_probe.maps import RidgeMap  # noqa: E402
from platoskey_probe.maps import PlatosKey  # noqa: E402
from platoskey_probe.probes import final_probe  # noqa: E402
from platoskey_probe.splits import rounds, split  # noqa: E402
from platoskey_probe.synthetic import make_pair  # noqa: E402
from platoskey_probe.transfer import RIDGE_STRENGTHS, map_configs  # noqa: E402


# ---------------------------------------------------------------- fit subsets (check 2)
def test_fit_subset_size_membership_and_label_ratio():
    y = np.array([0] * 300 + [1] * 100)
    train = np.arange(0, 400, 2)  # 150 zeros, 50 ones
    sub = fit_subset(train, y, 40, seed=0)
    assert len(sub) == 40 and set(sub) <= set(train) and len(set(sub)) == 40
    assert y[sub].sum() == 10  # 25% positives, as in train
    assert np.array_equal(sub, fit_subset(train, y, 40, seed=0))
    assert not np.array_equal(sub, fit_subset(train, y, 40, seed=1))
    assert fit_subset(train, y, "all", seed=0) is train


# ---------------------------------------------------------------- Ridge strength (transfer.map_configs)
def test_ridge_strength_is_a_multiple_of_trace_over_d():
    X = np.random.default_rng(0).standard_normal((50, 8)) * 3 + 1
    C = X - X.mean(0)
    unit = np.trace(C.T @ C) / X.shape[1]
    alphas = [mk().alpha for k, mk in map_configs(X).items() if k.startswith("ridge")]
    assert np.allclose(alphas, [a * unit for a in RIDGE_STRENGTHS])
    assert all(isinstance(mk(), RidgeMap) for k, mk in map_configs(X).items() if k.startswith("ridge"))


# ---------------------------------------------------------------- joint layer search
LA, LB = 2, 3  # planted: A's concept at layer 2, B's matching layer is 3


@pytest.fixture(scope="module")
def layered():
    n = 600
    _, y, a, b = make_pair(n=n, d_a=24, d_b=32, k=16, concept_scale=0.6, noise=0.3, seed=0)
    rng = np.random.default_rng(1)
    H_A, H_B = rng.standard_normal((n, 5, 24)), rng.standard_normal((n, 6, 32))
    H_A[:, LA], H_B[:, LB] = a, b
    fold = np.zeros(n, int)
    for lab in (0, 1):
        idx = np.where(y == lab)[0]
        fold[idx] = np.arange(len(idx)) % 5
    return H_A, H_B, y, fold


def test_joint_search_finds_the_planted_layer_pair(layered):
    H_A, H_B, y, fold = layered
    train, val, test = split(y, fold, 0)
    la, lb, v, key, ridge = joint_fold(H_A, H_B, y, [(train, train)], val, test, a_grid=[1, 2, 3, 4])
    assert (la, lb) == (LA, LB) and v > 0.95
    assert roc_auc_score(y[test], key) > 0.95 and roc_auc_score(y[test], ridge) > 0.95
    assert len(key) == len(ridge) == len(test)


def test_joint_search_only_considers_the_given_a_layers(layered):
    H_A, H_B, y, fold = layered
    train, val, test = split(y, fold, 0)
    la, *_ = joint_fold(H_A, H_B, y, [(train, train)], val, test, a_grid=[1, 4])
    assert la in (1, 4)


def test_fixed_ridge_at_the_picked_strength_reproduces_the_joint_search(layered):
    """Check: at the strength validation picks, the fixed-strength run gives the joint search's exact Ridge scores,
    and the key's scores are identical; every strength is scored."""
    H_A, H_B, y, fold = layered
    train, val, test = split(y, fold, 0)
    for fit in ("same", "cross"):
        R = rounds(y, train, 0, 0, fit)
        key, ridge = score_at(H_A, H_B, y, R, val, test, LA, LB)
        out, picked = fold_scores(H_A, H_B, y, R, val, test, LA, LB)
        assert set(out) == {"key"} | {f"{s:g}" for s in RIDGE_STRENGTHS} and picked in out
        assert np.array_equal(out["key"], key) and np.array_equal(out[picked], ridge)


# ---------------------------------------------------------------- cross-fitting (PK_FIT=cross)
def test_cross_fit_never_fits_a_map_on_its_probes_prompts(layered):
    """Cross: two rounds; in each, the probe's and the map's prompts are disjoint halves of train, stratified,
    and the roles swap. Same: one round, both on all of train."""
    _, _, y, fold = layered
    train, _, _ = split(y, fold, 0)
    assert [(list(P), list(O)) for P, O in rounds(y, train, 0, 0)] == [(list(train), list(train))]
    R = rounds(y, train, 0, 0, "cross")
    assert len(R) == 2 and list(R[0][0]) == list(R[1][1]) and list(R[0][1]) == list(R[1][0])
    P, O = R[0]
    assert not set(P) & set(O) and sorted(set(P) | set(O)) == sorted(train)
    assert abs(len(P) - len(O)) <= 1 and abs(y[P].sum() - y[O].sum()) <= 1  # stratified: harmful counts within one
    assert [list(p) for p in rounds(y, train, 0, 1, "cross")[0]] != [list(p) for p in R[0]]  # redrawn per fold


def test_same_fit_scores_are_unchanged(layered):
    """Same: the key's test scores are exactly A's probe (trained on train) on B's states through a key fit on train."""
    H_A, H_B, y, fold = layered
    train, val, test = split(y, fold, 0)
    key, _ = score_at(H_A, H_B, y, rounds(y, train, 0, 0), val, test, LA, LB)
    probe = final_probe().fit(H_A[train, LA], y[train])
    direct = probe.decision_function(PlatosKey().fit(H_B[train, LB], H_A[train, LA]).transform(H_B[test, LB]))
    assert np.array_equal(key, direct)


# ---------------------------------------------------------------- gate G2 (check 4)
def test_retention_by_hand():
    assert retention(0.85, 0.95) == {"raw": round(0.85 / 0.95, 3), "above_chance": round(0.35 / 0.45, 3)}
    assert retention(0.95, 0.95)["above_chance"] == 1.0
    assert retention(0.5, 0.95)["above_chance"] == 0.0  # chance keeps nothing, though the raw ratio says 53%


def test_g2_key_must_beat_the_best_control_of_either_kind():
    controls = {"random": [0.52, 0.61, 0.55], "shuffled": [0.50, 0.58, 0.53]}
    ok = g2(0.62, 0.95, controls)
    assert ok["pass"] and ok["best_control"] == 0.61
    assert not g2(0.60, 0.95, controls)["pass"]  # beats every shuffled seed, but not the best random one
    assert g2(0.55, 0.56, controls)["retention"]["above_chance"] > 0.8  # high retention alone does not pass


def test_summary_median_and_range():
    rows = [{"retention": {"above_chance": v}, "pass": p} for v, p in [(0.8, True), (0.9, True), (1.0, False)]]
    s = summary(rows)
    assert s["pairs_pass"] == 2 and s["retention_median"] == 0.9 and s["retention_range"] == [0.8, 1.0]


# ---------------------------------------------------------------- combining split seeds
def test_a_verdict_counts_only_if_every_seed_gives_it():
    assert agree(["Ridge better"] * 3) == "Ridge better"
    assert agree(["Ridge better", "Ridge better", "no significant difference"]) == "not consistent across seeds"


def test_combine_means_verdicts_and_g2():
    def joint(key, verdict):
        cmp = {"delta": 0.01, "folds_won": 4, "verdict": verdict}
        return [{"A": "a", "B": "b", "key": {"auroc": key}, "ridge": {"auroc": 0.9}, "baseline": {"auroc": 0.8},
                 "auroc": cmp, "key_vs_baseline": cmp, "ridge_vs_baseline": cmp}]

    def gates(ok):
        return {"pairs": [{"A": "a", "B": "b", "b_own_auroc": 0.95, "pass": ok, "best_control": 0.6,
                           "retention": {"above_chance": 0.8}}]}

    rows, s = combine([joint(0.8, "Ridge better"), joint(0.9, "Ridge better")], [gates(True), gates(False)])
    r = rows[0]
    assert r["key"] == {"per_seed": [0.8, 0.9], "mean": 0.85}
    assert r["auroc"]["verdict"] == "Ridge better" and r["auroc"]["folds_won_per_seed"] == [4, 4]
    assert r["g2"]["pass"] is False and s["g2_pass_all_seeds"] == 0
    assert s["auroc"] == {"Ridge better": 1} and s["retention_median"] == 0.8


# ---------------------------------------------------------------- overlap check
def test_overlap_fit_sets_have_equal_size_and_the_stated_share_of_probe_prompts():
    """q = 0: none of the probe's prompts; q = 1: only the probe's prompts; q = 0.5: half; always n = the smaller half."""
    P, O = np.arange(0, 51), np.arange(100, 150)
    rng = np.random.default_rng(0)
    for q, k in ((0.0, 0), (0.5, 25), (1.0, 50)):
        fit = fit_set(P, O, q, rng)
        assert len(fit) == 50 and len(set(fit)) == 50
        assert len(set(fit) & set(P)) == k and len(set(fit) & set(O)) == 50 - k



def test_cross_fit_halves_are_reproducible_and_change_with_the_seed(layered):
    """The same seed and fold always give the same halves (so reruns match); another seed gives different halves."""
    _, _, y, fold = layered
    train, _, _ = split(y, fold, 0)
    a, b = rounds(y, train, 0, 0, "cross"), rounds(y, train, 0, 0, "cross")
    assert all(np.array_equal(p, q) for ra, rb in zip(a, b) for p, q in zip(ra, rb))
    c = rounds(y, train, 1, 0, "cross")
    assert not np.array_equal(np.sort(a[0][0]), np.sort(c[0][0]))



@pytest.mark.parametrize("fit", ["same", "cross"])
def test_layer_and_strength_choice_never_uses_test_labels(layered, fit):
    """Flipping every test label must not change the chosen layers, the validation AUROC or any test score (the
    joint layer search and Ridge's strength use validation labels only); flipping validation labels must."""
    H_A, H_B, y, fold = layered
    train, val, test = split(y, fold, 0)
    R = rounds(y, train, 0, 0, fit)
    out = joint_fold(H_A, H_B, y, R, val, test, a_grid=[1, 2, 3, 4])
    y_test = y.copy(); y_test[test] = 1 - y_test[test]
    out_t = joint_fold(H_A, H_B, y_test, R, val, test, a_grid=[1, 2, 3, 4])
    assert out[:3] == out_t[:3] and np.array_equal(out[3], out_t[3]) and np.array_equal(out[4], out_t[4])
    y_val = y.copy(); y_val[val] = 1 - y_val[val]
    assert joint_fold(H_A, H_B, y_val, R, val, test, a_grid=[1, 2, 3, 4])[:3] != out[:3]


def test_cross_fitted_scores_train_the_probe_on_one_half_and_the_map_on_the_other(layered):
    """Rebuild the cross-fitted key score by hand: per round, A's probe on the round's first half, the key on its
    second half, averaged. score_at, joint_fold's validation AUROC and the controls must all match it."""
    H_A, H_B, y, fold = layered
    train, val, test = split(y, fold, 0)
    R = rounds(y, train, 0, 0, "cross")
    by_hand = lambda idx, Map: np.mean([final_probe().fit(H_A[P, LA], y[P]).decision_function(
        Map.fit(H_B[O, LB], H_A[O, LA]).transform(H_B[idx, LB])) for P, O in R], axis=0)
    key, _ = score_at(H_A, H_B, y, R, val, test, LA, LB)
    assert np.allclose(key, by_hand(test, PlatosKey()))
    same_half = np.mean([final_probe().fit(H_A[P, LA], y[P]).decision_function(
        PlatosKey().fit(H_B[P, LB], H_A[P, LA]).transform(H_B[test, LB])) for P, O in R], axis=0)
    assert not np.allclose(key, same_half)  # fitting the map on the probe's own half would be caught
    la, lb, v, *_ = joint_fold(H_A, H_B, y, R, val, test, a_grid=[LA])
    assert lb == LB and v == pytest.approx(roc_auc_score(y[val], by_hand(val, PlatosKey())))
    from platoskey_probe.maps import RandomRotation
    sc = control_scores(H_A, H_B, y, fold, [{"a_layer": LA, "b_layer": LB}] * 5, 0, "cross")
    assert np.allclose(sc[("random", 3)][test], by_hand(test, RandomRotation(seed=3)))


def test_joint_search_scores_each_layer_pair_with_the_map_on_the_other_half():
    """On harder data (validation AUROC well below 1): the search's best validation AUROC must equal the best over all
    B layers computed by hand the cross-fitted way (probe on one half, map on the other), not the inflated way."""
    n = 600
    _, y, a, b = make_pair(n=n, d_a=24, d_b=32, k=16, concept_scale=0.3, noise=1.0, seed=0)
    rng = np.random.default_rng(1)
    H_A, H_B = rng.standard_normal((n, 5, 24)), rng.standard_normal((n, 6, 32))
    H_A[:, LA], H_B[:, LB] = a, b
    fold = np.zeros(n, int)
    for lab in (0, 1):
        idx = np.where(y == lab)[0]
        fold[idx] = np.arange(len(idx)) % 5
    train, val, test = split(y, fold, 0)
    R = rounds(y, train, 0, 0, "cross")
    probes = [final_probe().fit(H_A[P, LA], y[P]) for P, _ in R]
    best = lambda half: max(roc_auc_score(y[val], np.mean([p.decision_function(PlatosKey().fit(
        H_B[half(P, O), lb], H_A[half(P, O), LA]).transform(H_B[val, lb])) for p, (P, O) in zip(probes, R)], axis=0))
        for lb in range(1, H_B.shape[1]))
    right, inflated = best(lambda P, O: O), best(lambda P, O: P)
    assert abs(right - inflated) > 0.01
    assert joint_fold(H_A, H_B, y, R, val, test, a_grid=[LA])[2] == pytest.approx(right)
