#!/usr/bin/env python3
"""Check 4: gate G2 on the joint-search results (the final Stage 1 transfer numbers).

Per ordered pair (A, B):
- controls at the joint layers: random rotation and shuffled-pair key, seeds 0-9 each;
- G2 (the paper's floor): the key must beat the best control;
- retention: the key's AUROC vs B's own probe (G0), raw (key / own) and above chance ((key - 0.5) / (own - 0.5)),
  reported, not gated; across pairs it is summarised as median and range. The paper's self-swap share is stored for
  reference only and not compared: different task and metric. The paper sets no retention bar, so neither do we.
AUROCs are means over folds. PK_FIT=cross cross-fits the probe and the controls, as for the key. Writes results/stage1/seed<s>/gates_<dataset>.json.
Usage: python scripts/run_gates.py --dataset xstest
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
from platoskey_probe.extract import load_states  # noqa: E402
from platoskey_probe.sets import DATASETS, FIT, INPUTS, MODELS, RESULTS, SEED, ROOT as DATA  # noqa: E402
from platoskey_probe.maps import RandomRotation, ShuffledRefit  # noqa: E402
from platoskey_probe.probes import final_probe  # noqa: E402
from platoskey_probe.splits import rounds, split  # noqa: E402
from platoskey_probe.stats import fold_mean  # noqa: E402

SEEDS = range(10)
PAPER_RETENTION = {"median": 0.73, "range": [0.60, 0.93]}  # the paper's key ÷ self-swap accuracy; reference only, not compared
CONTROLS = {"random": RandomRotation, "shuffled": ShuffledRefit}
short = lambda m: m.split("/")[1]


def retention(key, own):
    """Share of B's own probe performance the transferred probe keeps: raw ratio and above-chance ratio."""
    return {"raw": round(key / own, 3), "above_chance": round((key - 0.5) / (own - 0.5), 3)}


def g2(key, own, controls):
    """controls: {name: [AUROC per seed]}. Passes if the key beats the best control (the paper's floor)."""
    best = max(max(v) for v in controls.values())
    return {"retention": retention(key, own), "best_control": best,
            "best_control_retention": retention(best, own)["above_chance"], "pass": key > best}  # both rounded to 3 decimals: a tie fails


def control_scores(H_A, H_B, y, fold, folds, seed, fit):
    """Test scores of every control (random, shuffled; seeds 0-9) at each fold's joint layers. A's probe trains on
    each round's first index set and the control is fit on its second (splits.rounds: same or cross)."""
    sc = {(c, s): np.zeros(len(y)) for c in CONTROLS for s in SEEDS}
    for f, ch in enumerate(folds):
        train, _, test = split(y, fold, f, seed)
        la, lb = ch["a_layer"], ch["b_layer"]
        R = rounds(y, train, seed, f, fit)
        probes = [final_probe().fit(H_A[P, la], y[P]) for P, _ in R]
        for c, s in sc:
            sc[(c, s)][test] = np.mean([p.decision_function(CONTROLS[c](seed=s).fit(H_B[O, lb], H_A[O, la]).transform(H_B[test, lb]))
                                        for p, (_, O) in zip(probes, R)], axis=0)
    return sc


def summary(results):
    r = [x["retention"]["above_chance"] for x in results]
    return {"pairs_pass": sum(x["pass"] for x in results), "pairs": len(results),
            "retention_median": round(float(np.median(r)), 3), "retention_range": [min(r), max(r)], "paper": PAPER_RETENTION}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    a = ap.parse_args()
    own = {r["model"]: r["auroc"] for r in json.loads((INPUTS / "g0.json").read_text()) if r["dataset"] == a.dataset}
    joint = {(r["A"], r["B"]): r for r in json.loads((RESULTS / f"joint_{a.dataset}.json").read_text())}
    states = {m: load_states(DATA, m, a.dataset, SEED) for m in MODELS}
    results = []
    for A, B in itertools.permutations(MODELS, 2):
        H_A, y, fold = states[A]
        H_B = states[B][0]
        j = joint[(A, B)]
        sc = control_scores(H_A, H_B, y, fold, j["folds"], SEED, FIT)
        controls = {c: [round(fold_mean(y, sc[(c, s)], fold), 3) for s in SEEDS] for c in CONTROLS}
        res = {"A": A, "B": B, "key_auroc": j["key_auroc"], "b_own_auroc": own[B], "controls": controls,
               **g2(j["key_auroc"], own[B], controls)}
        results.append(res)
        print(f"{short(A)} <- {short(B)}: key {res['key_auroc']}, own {own[B]}, retention {res['retention']}, "
              f"best control {res['best_control']}, G2 {'pass' if res['pass'] else 'fail'}", flush=True)
    out = {"pairs": results, "summary": summary(results)}
    print("summary:", out["summary"], flush=True)
    (RESULTS / f"gates_{a.dataset}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
