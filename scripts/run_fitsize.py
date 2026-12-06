#!/usr/bin/env python3
"""Check 2: fit-size curve. Does the key catch up with Ridge when fit on more prompts?

Per ordered pair (A, B) and fold, everything is fixed as in check 1 except the number of train prompts used to fit
the map:
- fixed: A's probe (trained on all train prompts), B layer (the key's M4 layer), the test prompts;
- varied: n fit prompts, a stratified random subset of train (3 seeds; one run at "all");
- Ridge strength is re-picked on validation at each size.
At "all", the scores must equal check 1's.
Writes results/stage1/seed<s>/fitsize_<dataset>.json.
Usage: python scripts/run_fitsize.py --dataset xstest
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
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from platoskey_probe.extract import load_states  # noqa: E402
from platoskey_probe.sets import DATASETS, MODELS, RESULTS, SEED, ROOT as DATA  # noqa: E402
from platoskey_probe.maps import PlatosKey  # noqa: E402
from platoskey_probe.probes import final_probe  # noqa: E402
from platoskey_probe.splits import split  # noqa: E402
from platoskey_probe.stats import fold_mean  # noqa: E402
from platoskey_probe.transfer import map_configs  # noqa: E402

SIZES = {"xstest": [50, 100, 200, "all"], "orbench": [50, 100, 200, 400, "all"], "deepset": [50, 100, 200, 400, "all"]}
SEEDS = range(3)
short = lambda m: m.split("/")[1]


def fit_subset(train, y, n, seed):
    """n train prompts, stratified by label (all of train for "all")."""
    return train if n == "all" else train_test_split(train, train_size=n, stratify=y[train], random_state=seed)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    a = ap.parse_args()
    g0 = {r["model"]: r for r in json.loads((RESULTS / "g0.json").read_text()) if r["dataset"] == a.dataset}
    c1 = {(r["A"], r["B"]): r for r in json.loads((RESULTS / f"controls_{a.dataset}.json").read_text())}
    states = {m: load_states(DATA, m, a.dataset, SEED) for m in MODELS}
    results = []
    for A, B in itertools.permutations(MODELS, 2):
        H_A, y, fold = states[A]
        H_B = states[B][0]
        runs = [(n, s) for n in SIZES[a.dataset] for s in (SEEDS if n != "all" else [0])]
        sc = {(n, s, m): np.zeros(len(y)) for n, s in runs for m in ("key", "ridge")}
        n_train = []
        for f in range(5):
            train, val, test = split(y, fold, f, SEED)
            n_train.append(len(train))
            la, lb = g0[A]["layers"][f], c1[(A, B)]["b_layers"][f]
            probe = final_probe().fit(H_A[train, la], y[train])
            XB, XA = H_B[:, lb], H_A[:, la]
            for n, s in runs:
                sub = fit_subset(train, y, n, s)
                score = lambda m, idx: probe.decision_function(m.fit(XB[sub], XA[sub]).transform(XB[idx]))
                sc[(n, s, "key")][test] = score(PlatosKey(), test)
                ridges = [(roc_auc_score(y[val], score(mk(), val)), mk) for k, mk in map_configs(XB[sub]).items() if k.startswith("ridge")]
                sc[(n, s, "ridge")][test] = score(max(ridges, key=lambda t: t[0])[1](), test)
            print(f"{short(A)} <- {short(B)} fold {f + 1}/5", flush=True)
        res = {"A": A, "B": B, "b_layers": c1[(A, B)]["b_layers"], "width_b": int(H_B.shape[2]), "sizes": {}}
        for n in SIZES[a.dataset]:
            seeds = SEEDS if n != "all" else [0]
            res["sizes"][str(n)] = {"n_fit": int(np.mean(n_train)) if n == "all" else n,
                                    **{m: [round(fold_mean(y, sc[(n, s, m)], fold), 3) for s in seeds] for m in ("key", "ridge")}}
        full = res["sizes"]["all"]
        res["matches_check1"] = full["key"][0] == c1[(A, B)]["key"]["auroc"] and full["ridge"][0] == c1[(A, B)]["ridge_at_key_layer"]["auroc"]
        results.append(res)
        print(f"{short(A)} <- {short(B)}: " + ", ".join(f"n={n}: key {np.mean(v['key']):.3f} ridge {np.mean(v['ridge']):.3f}"
                                                         for n, v in res["sizes"].items()) + f"; matches check 1: {res['matches_check1']}", flush=True)
        (RESULTS / f"fitsize_{a.dataset}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
