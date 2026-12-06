#!/usr/bin/env python3
"""Check: Ridge with its strength fixed, not picked on validation labels.

In the joint search Ridge picks its strength (0.01, 0.1 or 1 x the data's scale) by validation AUROC, which uses B's
validation labels; the key has nothing to tune. Here Ridge runs at each strength, fixed, at the layers the key chose
(joint_<dataset>.json), so a Ridge win cannot come from that choice. 0.1, the middle, is the main row.
Per fold it also records which strength validation picked. Holm over the 6 pairs, per strength.
Writes results/stage1/seed<s>/ridge_fixed_<dataset>.json; with --combine, reads seeds 0-2 instead and writes
results/stage1/ridge_fixed_<dataset>.json (a verdict counts only if all seeds give it).
Usage: python scripts/run_ridge_fixed.py --dataset xstest [--combine [--seeds 0 1 2]]
"""

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from combine_seeds import agree  # noqa: E402
from run_joint import fitted  # noqa: E402
from platoskey_probe.extract import load_states  # noqa: E402
from platoskey_probe.sets import DATASETS, FIT, MODELS, RESULTS, SEED, STAGE, ROOT as DATA  # noqa: E402
from platoskey_probe.splits import rounds, split  # noqa: E402
from platoskey_probe.stats import paired_bootstrap, summarize, verdicts  # noqa: E402
from platoskey_probe.transfer import RIDGE_STRENGTHS  # noqa: E402

S = [f"{s:g}" for s in RIDGE_STRENGTHS]


def fold_scores(H_A, H_B, y, R, val, test, la, lb):
    """Test scores at fixed layers for the key and for Ridge at every strength; and the strength validation picks.
    R: the fitting rounds (splits.rounds)."""
    score = fitted(H_A, H_B, y, R, la, lb)
    out = {"key": score("key", test)}
    val_auc = {s: roc_auc_score(y[val], score(f"ridge{s}", val)) for s in S}
    out.update({s: score(f"ridge{s}", test) for s in S})
    return out, max(val_auc, key=val_auc.get)


def run(dataset):
    joint = json.loads((RESULTS / f"joint_{dataset}.json").read_text())
    states = {m: load_states(DATA, m, dataset, SEED) for m in MODELS}
    results = []
    for j in joint:
        H_A, y, fold = states[j["A"]]
        H_B = states[j["B"]][0]
        sc, picked = {k: np.zeros(len(y)) for k in ["key"] + S}, []
        for f, ch in enumerate(j["folds"]):
            train, val, test = split(y, fold, f, SEED)
            out, p = fold_scores(H_A, H_B, y, rounds(y, train, SEED, f, FIT), val, test, ch["a_layer"], ch["b_layer"])
            for k, v in out.items():
                sc[k][test] = v
            picked.append(p)
        r = {"A": j["A"], "B": j["B"], "picked": picked, "key": summarize(y, sc["key"], fold)}
        assert abs(r["key"]["auroc"] - j["key"]["auroc"]) < 1e-3, "key must match the joint search"
        for s in S:
            r[f"ridge_{s}"] = summarize(y, sc[s], fold)
            r[f"vs_key_{s}"] = paired_bootstrap(y, sc["key"], sc[s], fold)
        results.append(r)
        print(f"{j['A'].split('/')[1]} <- {j['B'].split('/')[1]}: key {r['key']['auroc']}, Ridge "
              + ", ".join(f"{s}: {r[f'ridge_{s}']['auroc']}" for s in S) + f", picked {picked}", flush=True)
    for s in S:
        verdicts(results, f"vs_key_{s}", "Ridge better", "key better")
    (RESULTS / f"ridge_fixed_{dataset}.json").write_text(json.dumps(results, indent=2))


def combine(dataset, seeds=(0, 1, 2)):
    runs = [json.loads((STAGE / f"seed{s}" / f"ridge_fixed_{dataset}.json").read_text()) for s in seeds]
    rows = []
    for i, r0 in enumerate(runs[0]):
        rs = [r[i] for r in runs]
        row = {"A": r0["A"], "B": r0["B"], "key": round(float(np.mean([r["key"]["auroc"] for r in rs])), 3),
               "picked": [r["picked"] for r in rs]}
        for s in S:
            row[s] = {"ridge": round(float(np.mean([r[f"ridge_{s}"]["auroc"] for r in rs])), 3),
                      "delta_per_seed": [r[f"vs_key_{s}"]["delta"] for r in rs],
                      "verdict": agree([r[f"vs_key_{s}"]["verdict"] for r in rs])}
        rows.append(row)
    summary = {s: {v: sum(r[s]["verdict"] == v for r in rows) for v in sorted({r[s]["verdict"] for r in rows})} for s in S}
    summary["ridge_above_key_all_seeds"] = {s: sum(all(d > 0 for d in r[s]["delta_per_seed"]) for r in rows) for s in S}
    summary["picked_counts"] = {s: sum(p.count(s) for r in rows for p in r["picked"]) for s in S}
    (STAGE / f"ridge_fixed_{dataset}.json").write_text(json.dumps({"pairs": rows, "summary": summary}, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    combine(a.dataset, a.seeds) if a.combine else run(a.dataset)
