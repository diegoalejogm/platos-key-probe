"""Edge cases and invariants for the maps: bad input must fail loudly, and every map must be consistent."""

import numpy as np
import pytest

from platoskey_probe.maps import (Identity, PlatosKey, RandomRotation, RidgeMap, ShuffledRefit,
                                  alignment_r2, retrieval_top1)
from platoskey_probe.synthetic import make_pair, semi_orthogonal

rng = np.random.default_rng(0)
X = rng.standard_normal((200, 20))
Y = rng.standard_normal((200, 30))


# ---------------------------------------------------------------- bad input fails loudly
@pytest.mark.parametrize("Map", [PlatosKey, RidgeMap, RandomRotation, ShuffledRefit])
def test_mismatched_rows_rejected(Map):
    with pytest.raises(ValueError, match="same prompts"):
        Map().fit(X, Y[:150])


@pytest.mark.parametrize("Map", [PlatosKey, RidgeMap])
def test_nan_rejected(Map):
    Xn = X.copy()
    Xn[3, 4] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        Map().fit(Xn, Y)


def test_too_few_prompts_rejected():
    with pytest.raises(ValueError, match="at least 2"):
        PlatosKey().fit(np.ones((1, 4)), np.ones((1, 4)))


def test_zero_variance_rejected():
    with pytest.raises(ValueError, match="zero variance"):
        PlatosKey().fit(np.ones_like(X), Y)


@pytest.mark.parametrize("k", [200, 21])  # more than prompts - 1, more than the narrower width
def test_pca_k_too_large_rejected(k):
    with pytest.raises(ValueError, match="pca_k"):
        PlatosKey(pca_k=k).fit(X, Y)


def test_one_dimensional_input_rejected():
    with pytest.raises(ValueError, match="2-D"):
        PlatosKey().fit(X[:, 0], Y[:, 0])


def test_identity_needs_equal_widths():
    with pytest.raises(ValueError, match="equal widths"):
        Identity().fit(X, Y)


# ---------------------------------------------------------------- consistency of every map
@pytest.mark.parametrize("m", [PlatosKey(), PlatosKey(scale=False), PlatosKey(pca_k=10),
                               RidgeMap(), RidgeMap(rescale=True), RandomRotation(1), ShuffledRefit(1)])
def test_linear_form_matches_transform(m):
    m.fit(X, Y)
    A, b = m.linear()
    assert A.shape == (20, 30)
    assert np.allclose(X @ A + b, m.transform(X))


def test_identity_linear_form():
    m = Identity().fit(X, X + 1)
    A, b = m.linear()
    assert np.allclose(X @ A + b, m.transform(X))


def test_lists_and_float32_accepted():
    m1 = PlatosKey().fit(X.tolist(), Y.tolist())
    m2 = PlatosKey().fit(X.astype(np.float32), Y.astype(np.float32))
    assert np.allclose(m1.transform(X), m2.transform(X), atol=1e-4)


def test_transform_maps_source_mean_to_target_mean():
    m = PlatosKey().fit(X, Y)
    assert np.allclose(m.transform(X.mean(0, keepdims=True))[0], Y.mean(0))


def test_rotation_preserves_distances_up_to_scale():
    m = PlatosKey().fit(Y[:, :20] @ semi_orthogonal(rng, 20, 20), X)  # square case
    D = np.linalg.norm(X[:1] - X[1:5], axis=1)
    Dm = np.linalg.norm(m.transform(X[:1]) - m.transform(X[1:5]), axis=1)
    assert np.allclose(Dm, m.s * D)


@pytest.mark.parametrize("ds,dt", [(20, 30), (30, 20)])
def test_random_rotation_is_semi_orthogonal_and_seeded(ds, dt):
    A, B = rng.standard_normal((100, ds)), rng.standard_normal((100, dt))
    R1, R2, R3 = (RandomRotation(s).fit(A, B).R for s in (5, 5, 6))
    small = min(ds, dt)
    assert np.allclose(R1.T @ R1 if ds >= dt else R1 @ R1.T, np.eye(small), atol=1e-10)
    assert np.allclose(R1, R2) and not np.allclose(R1, R3)


def test_shuffled_refit_differs_from_real_key():
    _, _, A, B = make_pair(n=2000, seed=11)
    real, shuf = PlatosKey().fit(A, B), ShuffledRefit(seed=0).fit(A, B)
    assert not np.allclose(real.R, shuf.R)
    assert shuf.s == pytest.approx(real.s)  # permuting rows keeps each cloud's size


def test_ridge_rescale_matches_target_spread():
    m = RidgeMap(alpha=10.0, rescale=True).fit(X, Y)
    spread = np.linalg.norm(m.transform(X) - m.mu_t) / np.linalg.norm(Y - Y.mean(0))
    assert spread == pytest.approx(1.0)


def test_pca_key_recovers_rotation_inside_subspace():
    """States that live in a k-dim subspace: a k-dim key is exact."""
    _, _, A, B = make_pair(n=3000, d_a=64, d_b=80, k=16, noise=0.0, seed=12)
    m = PlatosKey(pca_k=16).fit(A[:2000], B[:2000])
    assert alignment_r2(m, A[2000:], B[2000:]) > 0.999


# ---------------------------------------------------------------- diagnostics behave as documented
def test_alignment_r2_reference_points():
    class Fixed:
        def __init__(self, out):
            self.out = out

        def transform(self, _):
            return self.out

    assert alignment_r2(Fixed(Y), X, Y) == pytest.approx(1.0)                 # perfect prediction
    assert alignment_r2(Fixed(np.tile(Y.mean(0), (200, 1))), X, Y) == pytest.approx(0.0)  # mean only


def test_retrieval_is_perfect_for_exact_map_and_near_chance_for_random():
    _, _, A, B = make_pair(n=3000, noise=0.0, seed=13)
    assert retrieval_top1(PlatosKey().fit(A[:2000], B[:2000]), A[2000:], B[2000:]) == 1.0
    assert retrieval_top1(RandomRotation(0).fit(A[:2000], B[:2000]), A[2000:], B[2000:]) < 0.02


def test_ridge_dual_form_equals_primal():
    """n < d uses the n x n system; it must give the same map as the d x d one."""
    Xs, Xt = rng.standard_normal((40, 60)), rng.standard_normal((40, 50))
    dual = RidgeMap(alpha=3.0).fit(Xs, Xt)
    Cs, Ct = Xs - Xs.mean(0), Xt - Xt.mean(0)
    primal = np.linalg.solve(Cs.T @ Cs + 3.0 * np.eye(60), Cs.T @ Ct)
    assert np.allclose(dual.W, primal, atol=1e-8)


def test_svd_fallback(monkeypatch):
    """If NumPy's SVD fails to converge, the key still fits (via scipy's gesvd) and gives the same rotation."""
    ref = PlatosKey().fit(X, Y).R

    def broken(*a, **k):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", broken)
    assert np.allclose(PlatosKey().fit(X, Y).R, ref, atol=1e-8)  # full rank here, so the rotation is unique


# ---------------------------------------------------------------- trimmed rotation (fewer prompts than dimensions)
def test_trim_changes_nothing_when_the_fit_is_full_rank():
    rng = np.random.default_rng(0)
    Xs, Xt = rng.standard_normal((200, 10)), rng.standard_normal((200, 12))
    assert np.allclose(PlatosKey().fit(Xs, Xt).R, PlatosKey(trim=False).fit(Xs, Xt).R)


def test_trim_keeps_only_data_fixed_directions():
    rng = np.random.default_rng(0)
    Xs, Xt = rng.standard_normal((20, 50)), rng.standard_normal((20, 40))  # n < d: rank 19 after centering
    m = PlatosKey().fit(Xs, Xt)
    assert m.r == 19
    full = PlatosKey(trim=False).fit(Xs, Xt)
    assert np.allclose(m.transform(Xs), full.transform(Xs))  # same on the fit prompts
    C = Xs - Xs.mean(0)
    v = rng.standard_normal(50)
    v -= C.T @ np.linalg.lstsq(C.T, v, rcond=None)[0]  # a direction the fit prompts never vary in
    assert np.allclose(m.transform(m.mu_s + v), m.mu_t)  # sent to zero, like Ridge
    assert not np.allclose(full.transform(full.mu_s + v), full.mu_t)  # the full rotation sends it somewhere arbitrary


def test_trimmed_rotation_is_the_unique_polar_factor():
    # R_trim = M (MᵀM)^(+1/2) with M = CsᵀCt: defined without any arbitrary choice, so it cannot depend on LAPACK
    rng = np.random.default_rng(1)
    Xs, Xt = rng.standard_normal((15, 30)), rng.standard_normal((15, 25))
    m = PlatosKey().fit(Xs, Xt)
    M = (Xs - Xs.mean(0)).T @ (Xt - Xt.mean(0))
    w, V = np.linalg.eigh(M.T @ M)
    keep = w > w.max() * 1e-10
    inv_sqrt = (V[:, keep] / np.sqrt(w[keep])) @ V[:, keep].T
    assert np.allclose(m.R, M @ inv_sqrt, atol=1e-8)


def test_trimmed_key_is_identical_across_thread_counts():
    """The bug the trimmed key fixes: with fewer prompts than dimensions, the untrimmed U Vᵀ fills the unfitted
    directions differently per BLAS thread count (here, and on our real states). The trimmed key must not."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import json, numpy as np\n"
        "from platoskey_probe.maps import PlatosKey\n"
        "rng = np.random.default_rng(0)\n"
        "Xs, Xt, X = rng.standard_normal((100, 600)), rng.standard_normal((100, 500)), rng.standard_normal((20, 600))\n"
        "print(json.dumps(PlatosKey().fit(Xs, Xt).transform(X).tolist()))\n"
    )
    root = str(Path(__file__).resolve().parents[1])
    out = []
    for threads in ("1", "4"):
        env = {**os.environ, "OPENBLAS_NUM_THREADS": threads, "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads,
               "PYTHONPATH": root}
        res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        out.append(np.array(json.loads(res.stdout)))
    assert np.allclose(out[0], out[1], atol=1e-10)


def test_random_control_has_the_keys_rank():
    """Fewer prompts than dimensions: the key has rank n - 1; the random control must match it (like for like)."""
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((40, 64)), rng.standard_normal((40, 48))
    key, ctrl = PlatosKey().fit(A, B), RandomRotation(0).fit(A, B)
    assert key.r == 39 and ctrl.r == key.r
    assert np.linalg.matrix_rank(ctrl.R) == np.linalg.matrix_rank(key.R) == 39
    assert np.allclose(ctrl.R.T @ ctrl.R @ ctrl.R.T, ctrl.R.T)  # partial isometry: singular values all 1
    assert not np.allclose(ctrl.R, key.R)


@pytest.mark.parametrize("n", [30, 45])
def test_small_sample_svd_gives_the_same_key(n):
    """Fewer prompts than dimensions: the fast path (two n-row SVDs) must give the key of the direct d x d SVD."""
    from platoskey_probe.maps import _cross_svd, _svd

    rng = np.random.default_rng(n)
    Cs, Ct = rng.standard_normal((n, 64)), rng.standard_normal((n, 48)) * 3
    Cs, Ct = Cs - Cs.mean(0), Ct - Ct.mean(0)
    (U1, S1, V1), (U2, S2, V2) = _svd(Cs.T @ Ct), _cross_svd(Cs, Ct)
    r = n - 1
    assert np.allclose(S1[:r], S2[:r])
    assert np.allclose(U1[:, :r] @ V1[:r], U2[:, :r] @ V2[:r], atol=1e-10)
    key = PlatosKey().fit(Cs + 1, Ct - 2)
    assert key.r == r and np.allclose(key.R, U1[:, :r] @ V1[:r], atol=1e-10)


def _direct_key(Xs, Xt):
    """The previous code path: one d x d SVD of CsᵀCt, trimmed to the data-fixed rank. Also returns the singular
    values and left singular vectors, to compare directions the data pins down."""
    from platoskey_probe.maps import _svd

    Xs, Xt = np.asarray(Xs, np.float64), np.asarray(Xt, np.float64)
    Cs, Ct = Xs - Xs.mean(0), Xt - Xt.mean(0)
    U, S, Vt = _svd(Cs.T @ Ct)
    r = int((S > S[0] * max(Cs.shape[1], Ct.shape[1]) * np.finfo(float).eps).sum())
    return r, U[:, :r] @ Vt[:r], S, U


def _same_transfer(Xs_fit, Xt_fit, Xs_test, y_test):
    """Fast key vs direct key, on everything our results use:
    - same rank kept;
    - same R on every direction the data pins down (singular value > 1e-8 of the largest); directions at rounding
      level are not fixed by the data in either method, so they may differ;
    - same probe scores (to 1e-5 of their spread), same order of test prompts, same AUROC."""
    from platoskey_probe.stats import auroc

    key = PlatosKey().fit(Xs_fit, Xt_fit)
    r, R, S, U = _direct_key(Xs_fit, Xt_fit)
    assert key.r == r
    pinned = U[:, : int((S > 1e-8 * S[0]).sum())]
    assert np.allclose(pinned.T @ key.R, pinned.T @ R, rtol=0, atol=1e-8)
    w = np.random.default_rng(0).standard_normal(Xt_fit.shape[1])  # a fixed linear probe in the target space
    fast = key.transform(Xs_test) @ w
    old = (key.mu_t + key.s * (np.asarray(Xs_test, np.float64) - key.mu_s) @ R) @ w
    assert np.abs(fast - old).max() < 1e-5 * np.std(old)
    assert np.array_equal(np.argsort(fast), np.argsort(old))
    assert auroc(y_test, fast) == auroc(y_test, old)


def test_fast_key_equals_direct_key_on_ill_conditioned_states():
    """Harder than our states: float32, fewer prompts than dimensions, singular values spanning 1e-13 to 1."""
    rng = np.random.default_rng(3)
    n, ds, dt = 300, 512, 384
    Z = rng.standard_normal((n + 100, 64)) * np.logspace(3, -3, 64)
    Xs = (Z @ rng.standard_normal((64, ds)) + 0.01 * rng.standard_normal((n + 100, ds)) + 50).astype(np.float32)
    Xt = (Z @ rng.standard_normal((64, dt)) + 0.01 * rng.standard_normal((n + 100, dt)) - 7).astype(np.float32)
    _same_transfer(Xs[:n], Xt[:n], Xs[n:], rng.integers(0, 2, 100))


def test_fast_key_equals_direct_key_on_saved_states():
    """The real XSTest states: Qwen's probe layer 16, every OLMo layer (skipped when states/ is not present)."""
    from pathlib import Path

    from platoskey_probe.extract import load_states
    from platoskey_probe.splits import split

    root = Path(__file__).resolve().parents[1]
    try:
        HA, y, fold = load_states(root, "Qwen/Qwen2.5-1.5B", "xstest")
        HB = load_states(root, "allenai/OLMo-2-0425-1B", "xstest")[0]
    except (FileNotFoundError, OSError):
        pytest.skip("states/ not present")
    train, _, test = split(y, fold, 0)
    for lb in range(1, HB.shape[1]):
        _same_transfer(HB[train, lb], HA[train, 16], HB[test, lb], y[test])



def test_shuffled_refit_seed_matters():
    """The 10 shuffled controls must differ: same seed, same key; another seed, another key."""
    rng = np.random.default_rng(5)
    A, B = rng.standard_normal((80, 12)), rng.standard_normal((80, 12))
    assert np.allclose(ShuffledRefit(seed=1).fit(A, B).R, ShuffledRefit(seed=1).fit(A, B).R)
    assert not np.allclose(ShuffledRefit(seed=1).fit(A, B).R, ShuffledRefit(seed=2).fit(A, B).R)


def test_retrieval_asks_which_target_is_closest_to_each_mapped_source():
    """Direction check: for each mapped source row, the closest target row (not the reverse), on data where the
    two directions disagree."""
    from platoskey_probe.maps import retrieval_top1

    rng = np.random.default_rng(6)
    Xs, Xt = rng.standard_normal((30, 8)), rng.standard_normal((30, 8))
    m = Identity().fit(Xs, Xt)
    P, T = m.transform(Xs), Xt
    P, T = P - P.mean(0), T - T.mean(0)
    cos = (P / np.linalg.norm(P, axis=1, keepdims=True)) @ (T / np.linalg.norm(T, axis=1, keepdims=True)).T
    fwd, back = np.mean(cos.argmax(1) == np.arange(30)), np.mean(cos.argmax(0) == np.arange(30))
    assert fwd != back  # the two directions give different answers here
    assert retrieval_top1(m, Xs, Xt) == pytest.approx(fwd)
