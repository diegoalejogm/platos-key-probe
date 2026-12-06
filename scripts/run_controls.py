#!/usr/bin/env python3
"""Check 1: controls at the key's layer (as in the original paper, all maps share the key's layer pair).

Per ordered pair (A, B) and fold, at the B layer M4 picked for the key:
- key: refit (must reproduce M4's AUROC);
- ridge: 3 strengths, best on validation;
- random rotation and shuffled key: seeds 0-9;
- norm only: a probe on the length of B's state.
Writes results/stage1/seed<s>/controls_<dataset>.json.
Usage: python scripts/run_controls.py --dataset xstest
"""

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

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
from platoskey_probe.sets import DATASETS, MODELS, RESULTS, SEED, ROOT as DATA  # noqa: E402
from platoskey_probe.maps import PlatosKey, RandomRotation, ShuffledRefit  # noqa: E402
from platoskey_probe.probes import final_probe  # noqa: E402
from platoskey_probe.splits import split  # noqa: E402
from platoskey_probe.stats import fold_mean, summarize  # noqa: E402
from platoskey_probe.transfer import map_configs  # noqa: E402

SEEDS = range(10)
short = lambda m: m.split("/")[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    a = ap.parse_args()
    g0 = {r["model"]: r for r in json.loads((RESULTS / "g0.json").read_text()) if r["dataset"] == a.dataset}
    states = {m: load_states(DATA, m, a.dataset, SEED) for m in MODELS}
    results = []
    m4s = {(r["A"], r["B"]): r for r in json.loads((RESULTS / f"transfer_{a.dataset}.json").read_text())}
    for A, B in itertools.permutations(MODELS, 2):
        m4 = m4s[(A, B)]
        H_A, y, fold = states[A]
        H_B = states[B][0]
        sc = {k: np.zeros(len(y)) for k in ["key", "ridge", "norm"]}
        sc.update({f"{c}{s}": np.zeros(len(y)) for c in ("random", "shuffled") for s in SEEDS})
        for f in range(5):
            train, val, test = split(y, fold, f, SEED)
            la, lb = g0[A]["layers"][f], m4["key"]["b_layers"][f]
            probe = final_probe().fit(H_A[train, la], y[train])
            XB, XA = H_B[:, lb], H_A[train, la]
            score = lambda m, idx: probe.decision_function(m.fit(XB[train], XA).transform(XB[idx]))
            sc["key"][test] = score(PlatosKey(), test)
            ridges = [(roc_auc_score(y[val], score(mk(), val)), mk) for n, mk in map_configs(XB[train]).items() if n.startswith("ridge")]
            sc["ridge"][test] = score(max(ridges, key=lambda t: t[0])[1](), test)
            for s in SEEDS:
                sc[f"random{s}"][test] = score(RandomRotation(seed=s), test)
                sc[f"shuffled{s}"][test] = score(ShuffledRefit(seed=s), test)
            norm = np.linalg.norm(XB, axis=1, keepdims=True)
            sc["norm"][test] = final_probe().fit(norm[train], y[train]).decision_function(norm[test])
            print(f"{short(A)} <- {short(B)} fold {f + 1}/5", flush=True)
        auc = lambda k: round(fold_mean(y, sc[k], fold), 3)
        res = {"A": A, "B": B, "b_layers": m4["key"]["b_layers"], "b_native_auroc": m4["b_native_auroc"],
               "key": summarize(y, sc["key"], fold), "key_m4": m4["key"]["auroc"],
               "ridge_at_key_layer": summarize(y, sc["ridge"], fold), "ridge_m4": m4["ridge"]["auroc"],
               "norm_only": summarize(y, sc["norm"], fold)}
        for c in ("random", "shuffled"):
            v = [auc(f"{c}{s}") for s in SEEDS]
            res[c] = {"per_seed": v, "mean": round(float(np.mean(v)), 3), "p95": round(float(np.percentile(v, 95)), 3),
                      "min": min(v), "max": max(v), "m4_searched": m4[c]["auroc"]}
        results.append(res)
        print(f"{short(A)} <- {short(B)}: key {res['key']['auroc']} (M4 {res['key_m4']}), ridge {res['ridge_at_key_layer']['auroc']}, "
              f"random {res['random']['mean']}/{res['random']['p95']}, shuffled {res['shuffled']['mean']}/{res['shuffled']['p95']}, "
              f"norm {res['norm_only']['auroc']}", flush=True)
        (RESULTS / f"controls_{a.dataset}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
