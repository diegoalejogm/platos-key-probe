#!/usr/bin/env python3
"""Check 3: is Ridge's lead over Plato's key significant? Paired bootstrap per run, Holm per dataset.

Per ordered pair (A, B): rebuild each test prompt's score for the key and Ridge at the key's B layer (check 1's
setup; must reproduce check 1's AUROCs), then resample the test prompts 10,000 times within each fold (harmful and
benign counts fixed; the same resample for both maps) and take delta = mean over folds of AUROC(Ridge) - AUROC(key).
Two-sided p from the bootstrap distribution; Holm correction over the 6 pairs of the dataset; folds won reported. Delta AUPRC is reported, not used for
the verdict.
Writes results/stage1/seed<s>/bootstrap_<dataset>.json.
Usage: python scripts/run_bootstrap.py --dataset xstest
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
from platoskey_probe.maps import PlatosKey  # noqa: E402
from platoskey_probe.probes import final_probe  # noqa: E402
from platoskey_probe.splits import split  # noqa: E402
from platoskey_probe.stats import auprc, fold_mean, paired_bootstrap, verdicts  # noqa: E402
from platoskey_probe.transfer import map_configs  # noqa: E402

short = lambda m: m.split("/")[1]


def scores_at_key_layer(H_A, H_B, y, fold, a_layers, b_layers):
    """Check 1's refit: test scores for the key and for Ridge (strength picked on validation), each fold's own."""
    sc = {"key": np.zeros(len(y)), "ridge": np.zeros(len(y))}
    for f in range(5):
        train, val, test = split(y, fold, f, SEED)
        la, lb = a_layers[f], b_layers[f]
        probe = final_probe().fit(H_A[train, la], y[train])
        XB, XA = H_B[:, lb], H_A[train, la]
        score = lambda m, idx: probe.decision_function(m.fit(XB[train], XA).transform(XB[idx]))
        sc["key"][test] = score(PlatosKey(), test)
        ridges = [(roc_auc_score(y[val], score(mk(), val)), mk) for n, mk in map_configs(XB[train]).items() if n.startswith("ridge")]
        sc["ridge"][test] = score(max(ridges, key=lambda t: t[0])[1](), test)
    return sc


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
        sc = scores_at_key_layer(H_A, states[B][0], y, fold, g0[A]["layers"], c1[(A, B)]["b_layers"])
        auc = {m: round(fold_mean(y, sc[m], fold), 3) for m in sc}
        ok = auc["key"] == c1[(A, B)]["key"]["auroc"] and auc["ridge"] == c1[(A, B)]["ridge_at_key_layer"]["auroc"]
        res = {"A": A, "B": B, "key_auroc": auc["key"], "ridge_auroc": auc["ridge"], "matches_check1": ok,
               "auroc": paired_bootstrap(y, sc["key"], sc["ridge"], fold),
               "auprc": paired_bootstrap(y, sc["key"], sc["ridge"], fold, auprc)}
        results.append(res)
        print(f"{short(A)} <- {short(B)}: dAUROC {res['auroc']['delta']:+.3f} {res['auroc']['ci95']} p {res['auroc']['p']}; "
              f"dAUPRC {res['auprc']['delta']:+.3f}; matches check 1: {ok}", flush=True)
    verdicts(results, "auroc", "Ridge better", "key better")
    for r in results:
        r["verdict"] = r["auroc"]["verdict"]
    (RESULTS / f"bootstrap_{a.dataset}.json").write_text(json.dumps(results, indent=2))
    print("verdicts:", [r["verdict"] for r in results], flush=True)


if __name__ == "__main__":
    main()
