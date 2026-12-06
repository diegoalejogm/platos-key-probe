"""End to end: the whole pipeline (scripts/run_pipeline.sh, two split seeds, then combine_seeds.py) on three fake
models whose states share a planted harmful direction at one layer. Catches wiring bugs between the scripts
(file names, fields, seeds), which the unit tests cannot."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from platoskey_probe.extract import fingerprint
from platoskey_probe.sets import SETS
from platoskey_probe.splits import make_folds
from platoskey_probe.synthetic import semi_orthogonal

REPO = Path(__file__).resolve().parents[1]
N, K, LAYERS, SIGNAL = 700, 8, 4, 2  # prompts, latent size, layers (+ layer 0), the layer holding the signal
WIDTHS = [16, 20, 24]


def fake_root(root):
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * (N // 2))
    Z = rng.standard_normal((N, K)) * np.linspace(2.0, 0.5, K)
    Z[:, 0] = (2 * y - 1) + 0.8 * rng.standard_normal(N)
    (root / "data" / "stage1").mkdir(parents=True)
    baselines = {}
    for ds in ("xstest", "orbench"):
        texts = [f"User input: {ds} prompt {i}\nIntent:" for i in range(N)]
        with (root / "data" / "stage1" / f"{ds}.jsonl").open("w") as fh:
            for i, (t, lab, f) in enumerate(zip(texts, y, make_folds(y, 0))):
                fh.write(json.dumps({"id": i, "label": int(lab), "text": t, "fold": int(f)}) + "\n")
        baselines[ds] = {"bow_auroc": 0.5}
        for m, d in zip(SETS["smoke"], WIDTHS):
            H = rng.standard_normal((N, LAYERS + 1, d))
            H[:, SIGNAL] = Z @ semi_orthogonal(rng, K, d) + 0.3 * rng.standard_normal((N, d))
            out = root / "states" / m.replace("/", "__")
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / f"{ds}.npz", colon=H, sha=np.array([fingerprint(t) for t in texts]))
    (root / "data" / "stage1" / "baselines.json").write_text(json.dumps(baselines))


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    root = tmp_path_factory.mktemp("pk")
    fake_root(root)
    env = {**os.environ, "PK_SET": "smoke", "PK_ROOT": str(root), "PK_BOOT": "50",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    for seed in ("0", "1"):
        subprocess.run(["bash", "scripts/run_pipeline.sh"], cwd=REPO, env={**env, "PK_SEED": seed}, check=True,
                       capture_output=True)
    for fit in ("same", "cross"):
        if fit == "cross":
            for seed in ("0", "1"):
                subprocess.run(["bash", "scripts/run_pipeline.sh"], cwd=REPO, env={**env, "PK_SEED": seed, "PK_FIT": fit},
                               check=True, capture_output=True)
        for ds in ("xstest", "orbench"):
            for cmd in (["scripts/combine_seeds.py", "--dataset", ds, "--seeds", "0", "1"],
                        ["scripts/run_ridge_fixed.py", "--dataset", ds, "--combine", "--seeds", "0", "1"],
                        ["scripts/run_vs_own.py", "--dataset", ds, "--combine", "--seeds", "0", "1"],
                        ["scripts/make_figure.py", "--dataset", ds, "--title", "Smoke"]) + (
                        (["scripts/run_overlap.py", "--dataset", ds, "--combine", "--seeds", "0", "1"],) if fit == "same" else ()):
                subprocess.run([sys.executable, *cmd], cwd=REPO, env={**env, "PK_FIT": fit}, check=True, capture_output=True)
    return root / "results" / "stage1_smoke"


def load(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize("ds", ["xstest", "orbench"])
def test_every_step_writes_its_file(results, ds):
    for step in ("key", "transfer", "controls", "bootstrap", "fitsize", "joint", "ridge_fixed", "overlap", "vs_own", "gates"):
        assert (results / "seed0" / f"{step}_{ds}.json").exists(), step
    for step in ("transfer", "controls", "bootstrap", "joint", "gates"):
        assert (results / "seed1" / f"{step}_{ds}.json").exists(), step
    assert not (results / "seed1" / f"fitsize_{ds}.json").exists()  # seed 0 only
    assert (results / f"combined_{ds}.json").exists()


@pytest.mark.parametrize("seed", ["seed0", "seed1"])
def test_refits_reproduce_earlier_steps(results, seed):
    for ds in ("xstest", "orbench"):
        for c in load(results / seed / f"controls_{ds}.json"):
            assert c["key"]["auroc"] == c["key_m4"]
        assert all(r["matches_check1"] for r in load(results / seed / f"bootstrap_{ds}.json"))
    if seed == "seed0":
        assert all(r["matches_check1"] for r in load(results / seed / "fitsize_xstest.json"))


def test_seeds_use_different_splits(results):
    g = [{r["model"]: r for r in load(results / s / "g0.json") if r["dataset"] == "xstest"} for s in ("seed0", "seed1")]
    assert any(g[0][m]["per_fold"] != g[1][m]["per_fold"] for m in g[0])


def test_planted_signal_transfers_and_beats_controls(results):
    for ds in ("xstest", "orbench"):
        c = load(results / f"combined_{ds}.json")
        assert c["summary"]["g2_pass_all_seeds"] == 6
        for r in c["pairs"]:
            assert r["key"]["mean"] > 0.85 and r["baseline"]["mean"] > 0.7
            assert {"auroc", "key_vs_baseline", "ridge_vs_baseline"} <= set(r)
        for j in load(results / "seed0" / f"joint_{ds}.json"):
            assert all(f["b_layer"] == SIGNAL and f["a_layer"] == SIGNAL for f in j["folds"])
            assert all(f["baseline_b_layer"] == SIGNAL for f in j["folds"])
            assert j["auroc"]["folds"] == 5 and "p_holm" in j["key_vs_baseline"]


@pytest.mark.parametrize("ds", ["xstest", "orbench"])
def test_cross_fit_writes_its_own_files_and_leaves_the_same_fit_alone(results, ds):
    """PK_FIT=cross reruns joint, ridge_fixed and gates into stage1_smoke_crossfit/, reading G0 from stage1_smoke/;
    its key scores differ from the same-fit ones (the maps are fit on other prompts); both still find the planted signal."""
    cross = results.with_name(results.name + "_crossfit")
    for seed in ("seed0", "seed1"):
        for step in ("joint", "ridge_fixed", "vs_own", "gates"):
            assert (cross / seed / f"{step}_{ds}.json").exists(), step
        assert not (cross / seed / "g0.json").exists()
    same_key = [r["key_auroc"] for r in load(results / "seed0" / f"joint_{ds}.json")]
    cross_key = [r["key_auroc"] for r in load(cross / "seed0" / f"joint_{ds}.json")]
    assert same_key != cross_key and min(cross_key) > 0.7
    assert (cross / f"combined_{ds}.json").exists()


@pytest.mark.parametrize("fit", ["same", "cross"])
def test_figure_states_the_combined_numbers(results, fit):
    """The figure's subtitle and value labels come from the combined file (same and cross-fitted)."""
    stage = results if fit == "same" else results.with_name(results.name + "_crossfit")
    C = load(stage / "combined_xstest.json")
    svg = (stage / "figure_xstest.svg").read_text()
    assert f"Key beats every control in {C['summary']['g2_pass_all_seeds']}/6" in svg
    for p in C["pairs"]:
        assert f"{p['key']['mean']:.3f}" in svg and f"{p['ridge']['mean']:.3f}" in svg


@pytest.mark.parametrize("fit", ["same", "cross"])
def test_fixed_ridge_combine_matches_its_seeds(results, fit):
    """Combined fixed-strength Ridge: the key is the mean of the seeds' keys (and equals the joint search's key);
    a verdict is kept only when every seed gives it; the summary counts the pairs."""
    stage = results if fit == "same" else results.with_name(results.name + "_crossfit")
    C = load(stage / "ridge_fixed_xstest.json")
    seeds = [load(stage / f"seed{s}" / "ridge_fixed_xstest.json") for s in (0, 1)]
    joint = [load(stage / f"seed{s}" / "joint_xstest.json") for s in (0, 1)]
    for i, p in enumerate(C["pairs"]):
        assert p["key"] == round(float(np.mean([s[i]["key"]["auroc"] for s in seeds])), 3)
        assert [s[i]["key"]["auroc"] for s in seeds] == [j[i]["key"]["auroc"] for j in joint]
        for st in ("0.01", "0.1", "1"):
            vs = [s[i][f"vs_key_{st}"]["verdict"] for s in seeds]
            assert p[st]["verdict"] == (vs[0] if len(set(vs)) == 1 else "not consistent across seeds")
    assert all(sum(v for k, v in C["summary"][st].items()) == 6 for st in ("0.01", "0.1", "1"))


def test_overlap_check_combines_its_seeds(results):
    """The overlap check: AUROC at q = 0, 0.5, 1 per map, the full-size same-fit key next to it (= the joint key),
    and verdicts kept only when both seeds agree."""
    C = load(results / "overlap_xstest.json")
    seeds = [load(results / f"seed{s}" / "overlap_xstest.json") for s in (0, 1)]
    joint = [load(results / f"seed{s}" / "joint_xstest.json") for s in (0, 1)]
    for i, p in enumerate(C["pairs"]):
        assert p["full_size_same_fit"]["key"] == round(float(np.mean([j[i]["key"]["auroc"] for j in joint])), 3)
        for m in ("key", "ridge"):
            assert set(p[m]) == {"0", "0.5", "1"} and all(0.5 < v <= 1 for v in p[m].values())
            vs = [s[i][f"{m}_overlap"]["verdict"] for s in seeds]
            assert p[f"{m}_overlap"]["verdict"] == (vs[0] if len(set(vs)) == 1 else "not consistent across seeds")
    assert not (results.with_name(results.name + "_crossfit") / "seed0" / "overlap_xstest.json").exists()


@pytest.mark.parametrize("fit", ["same", "cross"])
def test_key_vs_own_probe_matches_its_inputs(results, fit):
    """Key and Ridge vs B's own probe: both maps equal the joint search's, the own probe equals G0's, and each combined
    verdict is kept only when both seeds agree."""
    stage = results if fit == "same" else results.with_name(results.name + "_crossfit")
    C = load(stage / "vs_own_xstest.json")
    seeds = [load(stage / f"seed{s}" / "vs_own_xstest.json") for s in (0, 1)]
    joint = [load(stage / f"seed{s}" / "joint_xstest.json") for s in (0, 1)]
    own = [{r["model"]: r["auroc"] for r in load(results / f"seed{s}" / "g0.json") if r["dataset"] == "xstest"} for s in (0, 1)]
    for i, p in enumerate(C["pairs"]):
        assert [s[i]["own"] for s in seeds] == [o[p["B"]] for o in own]
        for m in ("key", "ridge"):
            assert [s[i][m] for s in seeds] == [j[i][m]["auroc"] for j in joint]
            vs = [s[i][f"{m}_vs_own"]["verdict"] for s in seeds]
            assert p[f"{m}_vs_own"]["verdict"] == (vs[0] if len(set(vs)) == 1 else "not consistent across seeds")


@pytest.mark.parametrize("fit", ["same", "cross"])
def test_every_stored_difference_has_the_right_sign(results, fit):
    """Each comparison's delta is (second - first) of the two AUROCs it compares, and its verdict points the same way.
    Catches swapped arguments in the scripts (e.g. key - Ridge instead of Ridge - key)."""
    stage = results if fit == "same" else results.with_name(results.name + "_crossfit")
    checks = []  # (delta, expected difference, verdict, name of the side a positive delta favours)
    for s in ("seed0", "seed1"):
        for r in load(stage / s / "joint_xstest.json"):
            checks += [(r["auroc"]["delta"], r["ridge"]["auroc"] - r["key"]["auroc"], r["auroc"]["verdict"], "Ridge"),
                       (r["key_vs_baseline"]["delta"], r["key"]["auroc"] - r["baseline"]["auroc"], r["key_vs_baseline"]["verdict"], "key"),
                       (r["ridge_vs_baseline"]["delta"], r["ridge"]["auroc"] - r["baseline"]["auroc"], r["ridge_vs_baseline"]["verdict"], "Ridge")]
        for r in load(stage / s / "vs_own_xstest.json"):
            checks += [(r[f"{m}_vs_own"]["delta"], r[m] - r["own"], r[f"{m}_vs_own"]["verdict"], {"key": "key", "ridge": "Ridge"}[m])
                       for m in ("key", "ridge")]
        for r in load(stage / s / "ridge_fixed_xstest.json"):
            checks += [(r["vs_key_0.1"]["delta"], r["ridge_0.1"]["auroc"] - r["key"]["auroc"], r["vs_key_0.1"]["verdict"], "Ridge")]
        if fit == "same":
            for r in load(stage / s / "overlap_xstest.json"):
                checks += [(r[f"{m}_overlap"]["delta"], r[m]["1"] - r[m]["0"], r[f"{m}_overlap"]["verdict"], "higher with overlap")
                           for m in ("key", "ridge")]
    assert any(abs(e) > 0.005 for _, e, _, _ in checks)  # some differences are big enough that a sign flip shows
    for d, e, v, pos in checks:
        assert abs(d - e) <= 0.0015  # AUROCs are stored to 3 decimals
        if v.startswith(pos):
            assert d > 0
        elif v.endswith("better") or v.startswith("lower"):
            assert d < 0
