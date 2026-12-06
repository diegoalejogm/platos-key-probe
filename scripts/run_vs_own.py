#!/usr/bin/env python3
"""Check: does the transferred probe match B's own probe (trained on all of B's train labels, gate G0)?

Per ordered pair (A, B): the key's and Ridge's test scores at the joint search's layers (rebuilt with the same fit,
same or cross; Ridge's strength picked on validation, as in the joint search) against B's own probe's test scores (layer on validation, probe on train; run_g0.g0). Both are recomputed
and checked against the stored joint and G0 results. Paired bootstrap within folds (delta = map - own), Holm over
the 6 pairs, per map. Writes results/<stage>/seed<s>/vs_own_<dataset>.json; with --combine, reads the seeds and writes
results/<stage>/vs_own_<dataset>.json (a verdict counts only if all seeds give it).
Usage: python scripts/run_vs_own.py --dataset xstest [--combine [--seeds 0 1 2]]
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
from run_g0 import g0  # noqa: E402
from run_joint import score_at  # noqa: E402
from platoskey_probe.extract import load_states  # noqa: E402
from platoskey_probe.sets import DATASETS, FIT, INPUTS, MODELS, RESULTS, SEED, STAGE, ROOT as DATA  # noqa: E402
from platoskey_probe.splits import rounds, split  # noqa: E402
from platoskey_probe.stats import paired_bootstrap, summarize, verdicts  # noqa: E402


def run(dataset):
    joint = {(r["A"], r["B"]): r for r in json.loads((RESULTS / f"joint_{dataset}.json").read_text())}
    stored_own = {r["model"]: r["auroc"] for r in json.loads((INPUTS / "g0.json").read_text()) if r["dataset"] == dataset}
    states = {m: load_states(DATA, m, dataset, SEED) for m in MODELS}
    own = {}
    for m in MODELS:
        s, _, sc = g0(*states[m], SEED)
        assert abs(s["auroc"] - stored_own[m]) < 1e-3, "B's own probe must match G0"
        own[m] = sc
    results = []
    for A, B in itertools.permutations(MODELS, 2):
        H_A, y, fold = states[A]
        H_B, j = states[B][0], joint[(A, B)]
        sc = {"key": np.zeros(len(y)), "ridge": np.zeros(len(y))}
        for f, ch in enumerate(j["folds"]):
            train, val, test = split(y, fold, f, SEED)
            sc["key"][test], sc["ridge"][test] = score_at(H_A, H_B, y, rounds(y, train, SEED, f, FIT), val, test, ch["a_layer"], ch["b_layer"])
        r = {"A": A, "B": B, "own": stored_own[B]}
        for m in ("key", "ridge"):
            r[m] = summarize(y, sc[m], fold)["auroc"]
            r[f"{m}_vs_own"] = paired_bootstrap(y, own[B], sc[m], fold)
            assert abs(r[m] - j[m]["auroc"]) < 1e-3, f"{m} must match the joint search"
        results.append(r)
        print(f"{A.split('/')[1]} <- {B.split('/')[1]}: key {r['key']}, Ridge {r['ridge']}, own {r['own']}", flush=True)
    verdicts(results, "key_vs_own", "key better", "own better")
    verdicts(results, "ridge_vs_own", "Ridge better", "own better")
    (RESULTS / f"vs_own_{dataset}.json").write_text(json.dumps(results, indent=2))


def combine(dataset, seeds):
    runs = [json.loads((STAGE / f"seed{s}" / f"vs_own_{dataset}.json").read_text()) for s in seeds]
    rows = []
    for i, r0 in enumerate(runs[0]):
        rs = [r[i] for r in runs]
        assert all((r["A"], r["B"]) == (r0["A"], r0["B"]) for r in rs), "pairs must line up across seeds"
        row = {"A": r0["A"], "B": r0["B"], "own": round(float(np.mean([r["own"] for r in rs])), 3)}
        for m in ("key", "ridge"):
            c = f"{m}_vs_own"
            row[m] = round(float(np.mean([r[m] for r in rs])), 3)
            row[c] = {"delta_per_seed": [r[c]["delta"] for r in rs], "ci95_per_seed": [r[c]["ci95"] for r in rs],
                      "folds_won_per_seed": [r[c]["folds_won"] for r in rs], "verdict_per_seed": [r[c]["verdict"] for r in rs],
                      "verdict": agree([r[c]["verdict"] for r in rs])}
        rows.append(row)
    summary = {c: {v: sum(r[c]["verdict"] == v for r in rows) for v in sorted({r[c]["verdict"] for r in rows})}
               for c in ("key_vs_own", "ridge_vs_own")}
    (STAGE / f"vs_own_{dataset}.json").write_text(json.dumps({"seeds": list(seeds), "pairs": rows, "summary": summary}, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    combine(a.dataset, a.seeds) if a.combine else run(a.dataset)
