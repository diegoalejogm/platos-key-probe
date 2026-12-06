#!/usr/bin/env python3
"""Check: should the map be fit on the probe's own training prompts? (the reason for PK_FIT=cross)

A's probe memorises its training prompts. A map fit on those same prompts learns to send B's version of each one where
the probe already knows the answer, so labels reach B through a "label-free" map. Dose-response test at equal size:
per fold, train is split into halves (splits.rounds, cross); the probe trains on one half and the map (key, Ridge at
the fixed strength 0.1) is fit on n prompts of which a share q = 0, 0.5 or 1 comes from the probe's half and the rest
from the other half (n = the smaller half). Halves swap roles and test scores are averaged. Layers: the joint search's
(same fit). If the overlap lets labels through, test AUROC rises with q although n is fixed.
Paired bootstrap within folds (q = 0 vs q = 1), Holm over the 6 pairs, per map.
Writes results/stage1/seed<s>/overlap_<dataset>.json; with --combine, reads the seeds and writes
results/stage1/overlap_<dataset>.json (the full-size same-fit key and Ridge 0.1 alongside, from joint and ridge_fixed).
Usage: python scripts/run_overlap.py --dataset xstest [--combine [--seeds 0 1 2]]
"""

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from combine_seeds import agree  # noqa: E402
from platoskey_probe.extract import load_states  # noqa: E402
from platoskey_probe.maps import PlatosKey  # noqa: E402
from platoskey_probe.probes import final_probe  # noqa: E402
from platoskey_probe.sets import DATASETS, FIT, MODELS, RESULTS, SEED, STAGE, ROOT as DATA  # noqa: E402
from platoskey_probe.splits import rounds, split  # noqa: E402
from platoskey_probe.stats import paired_bootstrap, per_fold, verdicts  # noqa: E402
from platoskey_probe.transfer import map_configs  # noqa: E402

Q = (0.0, 0.5, 1.0)
MAPS = {"key": lambda XB: PlatosKey(), "ridge": lambda XB: map_configs(XB)["ridge0.1"]()}


def fit_set(P, O, q, rng):
    """n map-fit prompts (n = min half size): round(q n) from the probe's prompts P, the rest from the other half O."""
    n = min(len(P), len(O))
    k = int(round(q * n))
    return np.concatenate([rng.permutation(P)[:k], rng.permutation(O)[:n - k]])


def pair_scores(H_A, H_B, y, fold, folds):
    """Test scores per (map, q), averaged over the two cross-fitted rounds of each fold."""
    sc = {(m, q): np.zeros(len(y)) for m in MAPS for q in Q}
    for f, ch in enumerate(folds):
        train, _, test = split(y, fold, f, SEED)
        la, lb = ch["a_layer"], ch["b_layer"]
        for r, (P, O) in enumerate(rounds(y, train, SEED, f, "cross")):
            probe = final_probe().fit(H_A[P, la], y[P])
            for q in Q:
                fit = fit_set(P, O, q, np.random.default_rng([SEED, f, r]))
                for m, make in MAPS.items():
                    mp = make(H_B[fit, lb]).fit(H_B[fit, lb], H_A[fit, la])
                    sc[(m, q)][test] += probe.decision_function(mp.transform(H_B[test, lb])) / 2
    return sc


def run(dataset):
    assert FIT == "same", "run with the default PK_FIT (it reads the same-fit joint layers)"
    joint = {(r["A"], r["B"]): r for r in json.loads((RESULTS / f"joint_{dataset}.json").read_text())}
    states = {m: load_states(DATA, m, dataset, SEED) for m in MODELS}
    results = []
    for A, B in itertools.permutations(MODELS, 2):
        H_A, y, fold = states[A]
        sc = pair_scores(H_A, states[B][0], y, fold, joint[(A, B)]["folds"])
        r = {"A": A, "B": B}
        for m in MAPS:
            r[m] = {f"{q:g}": round(float(np.mean(per_fold(y, sc[(m, q)], fold))), 4) for q in Q}
            r[f"{m}_overlap"] = paired_bootstrap(y, sc[(m, 0.0)], sc[(m, 1.0)], fold)
        results.append(r)
        print(f"{A.split('/')[1]} <- {B.split('/')[1]}: key {r['key']}, Ridge {r['ridge']}", flush=True)
    for m in MAPS:
        verdicts(results, f"{m}_overlap", "higher with overlap", "lower with overlap")
    (RESULTS / f"overlap_{dataset}.json").write_text(json.dumps(results, indent=2))


def combine(dataset, seeds):
    runs = [json.loads((STAGE / f"seed{s}" / f"overlap_{dataset}.json").read_text()) for s in seeds]
    joint = [json.loads((STAGE / f"seed{s}" / f"joint_{dataset}.json").read_text()) for s in seeds]
    fixed = [json.loads((STAGE / f"seed{s}" / f"ridge_fixed_{dataset}.json").read_text()) for s in seeds]
    rows = []
    for i, r0 in enumerate(runs[0]):
        rs = [r[i] for r in runs]
        assert all((r["A"], r["B"]) == (r0["A"], r0["B"]) for r in rs), "pairs must line up across seeds"
        row = {"A": r0["A"], "B": r0["B"],
               "full_size_same_fit": {"key": round(float(np.mean([j[i]["key"]["auroc"] for j in joint])), 3),
                                      "ridge": round(float(np.mean([x[i]["ridge_0.1"]["auroc"] for x in fixed])), 3)}}
        for m in MAPS:
            row[m] = {k: round(float(np.mean([r[m][k] for r in rs])), 3) for k in r0[m]}
            row[f"{m}_rises_in_order"] = [r[m]["0"] < r[m]["0.5"] < r[m]["1"] for r in rs]
            row[f"{m}_overlap"] = {"delta_per_seed": [r[f"{m}_overlap"]["delta"] for r in rs],
                                   "folds_won_per_seed": [r[f"{m}_overlap"]["folds_won"] for r in rs],
                                   "verdict": agree([r[f"{m}_overlap"]["verdict"] for r in rs])}
        rows.append(row)
    mean = lambda f: round(float(np.mean([f(r) for r in rows])), 3)
    summary = {m: {"mean": {k: mean(lambda r: r[m][k]) for k in rows[0][m]},
                   "full_size_same_fit": mean(lambda r: r["full_size_same_fit"][m]),
                   "higher_with_overlap_all_seeds": sum(all(d > 0 for d in r[f"{m}_overlap"]["delta_per_seed"]) for r in rows),
                   "rises_in_order": [sum(r[f"{m}_rises_in_order"][s] for r in rows) for s in range(len(seeds))],
                   "verdicts": {v: sum(r[f"{m}_overlap"]["verdict"] == v for r in rows) for v in sorted({r[f"{m}_overlap"]["verdict"] for r in rows})}}
               for m in MAPS}
    (STAGE / f"overlap_{dataset}.json").write_text(json.dumps({"seeds": list(seeds), "pairs": rows, "summary": summary}, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    combine(a.dataset, a.seeds) if a.combine else run(a.dataset)
