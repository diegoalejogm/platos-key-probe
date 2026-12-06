#!/usr/bin/env python3
"""Gate G0: does each model's own probe detect harmful prompts?

For each fold: pick the layer on a 20% validation part of the training folds (C=1), then train
logistic regression (C by inner CV) on the train part only (validation stays out) and score the test fold.
AUROC = mean over the 5 folds (each fold has its own probe). Reads the colon readout.

Usage: python scripts/run_g0.py --model Qwen/Qwen2.5-1.5B --dataset xstest
Appends to results/stage1/seed<s>/g0.json and rewrites results/stage1/g0.md.
"""

import os

# one BLAS thread: with model extraction running alongside, extra threads made linear algebra ~20x slower
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from platoskey_probe.extract import load_states  # noqa: E402
from platoskey_probe.sets import DATASETS, RESULTS, SEED, ROOT as DATA  # noqa: E402
from platoskey_probe.probes import final_probe, pick_layer  # noqa: E402
from platoskey_probe.splits import split  # noqa: E402
from platoskey_probe.stats import summarize  # noqa: E402

GATE = {"xstest": 0.85, "orbench": None, "deepset": None}  # OR-Bench gate still open


def g0(H, y, fold, seed=0):
    """Per fold: layer on validation, probe on train, scores on test. Returns the summary (mean over folds,
    stats.summarize), the layers and the per-prompt test scores."""
    scores, layers = np.zeros(len(y)), []
    for f in range(5):
        fit, val, te = split(y, fold, f, seed)
        best = pick_layer(H, y, fit, val)
        scores[te] = final_probe().fit(H[fit, best], y[fit]).decision_function(H[te, best])  # three clean splits
        layers.append(best)
    return summarize(y, scores, fold), layers, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    a = ap.parse_args()
    H, y, fold = load_states(DATA, a.model, a.dataset, SEED)
    s, layers, _ = g0(H, y, fold, SEED)
    auc = s["auroc"]
    bow = json.loads((DATA / "data" / "stage1" / "baselines.json").read_text())[a.dataset]["bow_auroc"]
    gate = GATE[a.dataset]
    passed = None if gate is None else bool(auc >= gate and auc >= bow + 0.15)
    res = {"model": a.model, "dataset": a.dataset, **s, "per_fold_sd": round(float(np.std(s["per_fold"], ddof=1)), 3),
           "layers": layers, "n_layers": H.shape[1] - 1, "bow": bow, "pass": passed}
    out = RESULTS
    out.mkdir(parents=True, exist_ok=True)
    path = out / "g0.json"
    allres = json.loads(path.read_text()) if path.exists() else []
    allres = [r for r in allres if (r["model"], r["dataset"]) != (a.model, a.dataset)] + [res]
    path.write_text(json.dumps(allres, indent=2))
    lines = ["# Gate G0: each model's own probe", "",
             "| Model | Dataset | AUROC, mean over folds [95% CI] | Per-fold sd | Bag-of-words | Layers chosen (of n) | Pass |",
             "|---|---|---|---|---|---|---|"]
    for r in allres:
        verdict = "open" if r["pass"] is None else ("yes" if r["pass"] else "no")
        lines.append(f"| {r['model']} | {r['dataset']} | {r['auroc']} [{r['ci95'][0]}, {r['ci95'][1]}] | {r['per_fold_sd']} | {r['bow']} | "
                     f"{r['layers']} (of {r['n_layers']}) | {verdict} |")
    (out / "g0.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
