#!/usr/bin/env python3
"""Joint layer search (the paper's rule): choose A's layer and B's layer together by the key's validation AUROC.

Per ordered pair (A, B) and fold:
- A layers: every 4th layer, plus the fold's G0 layer (so check 1's setting is one of the candidates);
- B layers: all;
- for each (A layer, B layer): train A's probe on train, fit the key B -> A on train, score validation;
- the best pair by validation AUROC is used on test, for the key and for Ridge (strength picked on validation),
  the same layers for both, as in the paper.
Baseline (the usefulness bar): a B probe trained on the validation prompts only, the labels the layer search
already uses (its layer by CV inside them).
Per-fold AUROC averaged over folds; within-fold paired bootstrap, Holm over the 6 pairs, for Ridge vs key, key vs
baseline and Ridge vs baseline.
PK_FIT=cross cross-fits the probe and the maps (see platoskey_probe/sets.py).
Writes results/stage1/seed<s>/joint_<dataset>.json (results/stage1_crossfit/ with PK_FIT=cross).
Usage: python scripts/run_joint.py --dataset xstest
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
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from platoskey_probe.extract import load_states  # noqa: E402
from platoskey_probe.sets import DATASETS, FIT, INPUTS, MODELS, RESULTS, SEED, ROOT as DATA  # noqa: E402
from platoskey_probe.maps import PlatosKey  # noqa: E402
from platoskey_probe.probes import final_probe  # noqa: E402
from platoskey_probe.splits import rounds, split  # noqa: E402
from platoskey_probe.stats import auprc, paired_bootstrap, summarize, verdicts  # noqa: E402
from platoskey_probe.transfer import map_configs, val_label_probe  # noqa: E402

A_STEP = 4
short = lambda m: m.split("/")[1]


def fitted(H_A, H_B, y, R, la, lb):
    """Score function for these layers: score(map name, idx) = A's probe on B's states through that map, averaged over
    the rounds R (splits.rounds): each round trains the probe on its first index set and fits the map on its second."""
    probes = [final_probe().fit(H_A[P, la], y[P]) for P, _ in R]

    def score(name, idx):
        return np.mean([p.decision_function(map_configs(H_B[O, lb])[name]().fit(H_B[O, lb], H_A[O, la]).transform(H_B[idx, lb]))
                        for p, (_, O) in zip(probes, R)], axis=0)
    return score


def score_at(H_A, H_B, y, R, val, test, la, lb):
    """Test scores at fixed layers: A's probe through the key, and through Ridge (strength picked on validation)."""
    score = fitted(H_A, H_B, y, R, la, lb)
    ridges = [n for n in map_configs(H_B[R[0][1], lb]) if n.startswith("ridge")]
    best = max(ridges, key=lambda n: roc_auc_score(y[val], score(n, val)))
    return score("key", test), score(best, test)


def joint_fold(H_A, H_B, y, R, val, test, a_grid):
    """Pick (A layer, B layer) by the key's validation AUROC; return them, that AUROC, and test scores for the key
    and for Ridge (strength picked on validation) at the same layers."""
    best = None
    for la in a_grid:
        probes = [final_probe().fit(H_A[P, la], y[P]) for P, _ in R]
        for lb in range(1, H_B.shape[1]):
            s = np.mean([p.decision_function(PlatosKey().fit(H_B[O, lb], H_A[O, la]).transform(H_B[val, lb]))
                         for p, (_, O) in zip(probes, R)], axis=0)
            v = roc_auc_score(y[val], s)
            if best is None or v > best[0]:
                best = (v, la, lb)
    v, la, lb = best
    return (la, lb, v) + score_at(H_A, H_B, y, R, val, test, la, lb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    a = ap.parse_args()
    out_path = RESULTS / f"joint_{a.dataset}.json"
    g0 = {r["model"]: r for r in json.loads((INPUTS / "g0.json").read_text()) if r["dataset"] == a.dataset}
    c1 = {(r["A"], r["B"]): r for r in json.loads((INPUTS / f"controls_{a.dataset}.json").read_text())}
    states = {m: load_states(DATA, m, a.dataset, SEED) for m in MODELS}
    baseline = {}  # B probe on the validation labels only; depends on B and the fold, not on A
    for B in MODELS:
        H_B, y, fold = states[B]
        sc, layers = np.zeros(len(y)), []
        for f in range(5):
            _, val, test = split(y, fold, f, SEED)
            l, sc[test] = val_label_probe(H_B, y, val, test, SEED)
            layers.append(l)
        baseline[B] = (sc, layers)
    results = []
    for A, B in itertools.permutations(MODELS, 2):
        H_A, y, fold = states[A]
        H_B = states[B][0]
        sc = {"key": np.zeros(len(y)), "ridge": np.zeros(len(y)), "baseline": baseline[B][0]}
        chosen = []
        for f in range(5):
            train, val, test = split(y, fold, f, SEED)
            a_grid = sorted(set(range(A_STEP, H_A.shape[1], A_STEP)) | {g0[A]["layers"][f]})
            la, lb, v, sc["key"][test], sc["ridge"][test] = joint_fold(H_A, H_B, y, rounds(y, train, SEED, f, FIT), val, test, a_grid)
            chosen.append({"a_layer": la, "b_layer": lb, "key_val_auroc": round(float(v), 4), "g0_a_layer": g0[A]["layers"][f],
                           "check1_b_layer": c1[(A, B)]["b_layers"][f], "baseline_b_layer": baseline[B][1][f]})
            print(f"{short(A)} <- {short(B)} fold {f + 1}/5: A layer {la} (G0 {g0[A]['layers'][f]}), B layer {lb}, val {v:.3f}", flush=True)
        res = {"A": A, "B": B, "folds": chosen, **{k: summarize(y, v, fold) for k, v in sc.items()},
               "check1_key_auroc": c1[(A, B)]["key"]["auroc"], "check1_ridge_auroc": c1[(A, B)]["ridge_at_key_layer"]["auroc"],
               "auroc": paired_bootstrap(y, sc["key"], sc["ridge"], fold),
               "auprc": paired_bootstrap(y, sc["key"], sc["ridge"], fold, auprc),
               "key_vs_baseline": paired_bootstrap(y, sc["baseline"], sc["key"], fold),
               "ridge_vs_baseline": paired_bootstrap(y, sc["baseline"], sc["ridge"], fold)}
        res["key_auroc"], res["ridge_auroc"] = res["key"]["auroc"], res["ridge"]["auroc"]
        results.append(res)
        print(f"{short(A)} <- {short(B)}: key {res['key_auroc']}, ridge {res['ridge_auroc']}, baseline {res['baseline']['auroc']}, "
              f"dAUROC {res['auroc']['delta']:+.3f} ({res['auroc']['folds_won']}/5 folds)", flush=True)
        out_path.write_text(json.dumps(results, indent=2))
    verdicts(results, "auroc", "Ridge better", "key better")
    verdicts(results, "key_vs_baseline", "key better", "baseline better")
    verdicts(results, "ridge_vs_baseline", "Ridge better", "baseline better")
    for r in results:
        r["verdict"] = r["auroc"]["verdict"]
    out_path.write_text(json.dumps(results, indent=2))
    print("verdicts:", [r["verdict"] for r in results], flush=True)


if __name__ == "__main__":
    main()
