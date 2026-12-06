#!/usr/bin/env python3
"""Combine split seeds: a verdict counts only if every seed gives it.

Per pair: AUROCs per seed and their mean (key, Ridge, the validation-label baseline, B's own probe), each seed's
verdicts (Ridge vs key, key vs baseline, Ridge vs baseline, G2), and the combined verdict: the shared verdict if all
seeds agree, else "not consistent across seeds".
Writes results/stage1/combined_<dataset>.json. Usage: python scripts/combine_seeds.py --dataset xstest [--seeds 0 1 2]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from platoskey_probe.sets import DATASETS, STAGE  # noqa: E402

COMPARISONS = ["auroc", "key_vs_baseline", "ridge_vs_baseline"]


def agree(vs):
    return vs[0] if len(set(vs)) == 1 else "not consistent across seeds"


def combine(joints, gates):
    """joints, gates: one loaded joint / gates file per seed. Returns per-pair rows and a summary."""
    rows = []
    for i, j0 in enumerate(joints[0]):
        js = [j[i] for j in joints]
        gs = [g["pairs"][i] for g in gates]
        assert all((x["A"], x["B"]) == (j0["A"], j0["B"]) for x in js + gs)
        r = {"A": j0["A"], "B": j0["B"]}
        for m in ("key", "ridge", "baseline"):
            v = [x[m]["auroc"] for x in js]
            r[m] = {"per_seed": v, "mean": round(float(np.mean(v)), 3)}
        v = [g["b_own_auroc"] for g in gs]
        r["b_own"] = {"per_seed": v, "mean": round(float(np.mean(v)), 3)}
        for c in COMPARISONS:
            r[c] = {"delta_per_seed": [x[c]["delta"] for x in js], "folds_won_per_seed": [x[c]["folds_won"] for x in js],
                    "verdict_per_seed": [x[c]["verdict"] for x in js]}
            r[c]["verdict"] = agree(r[c]["verdict_per_seed"])
        r["g2"] = {"pass_per_seed": [g["pass"] for g in gs], "pass": all(g["pass"] for g in gs),
                   "best_control_per_seed": [g["best_control"] for g in gs]}
        r["retention"] = {"per_seed": [g["retention"]["above_chance"] for g in gs]}
        r["retention"]["mean"] = round(float(np.mean(r["retention"]["per_seed"])), 3)
        rows.append(r)
    ret = [r["retention"]["mean"] for r in rows]
    summary = {"seeds": len(joints), "pairs": len(rows), "g2_pass_all_seeds": sum(r["g2"]["pass"] for r in rows),
               "retention_median": round(float(np.median(ret)), 3), "retention_range": [min(ret), max(ret)],
               **{c: {v: sum(r[c]["verdict"] == v for r in rows) for v in sorted({r[c]["verdict"] for r in rows})}
                  for c in COMPARISONS}}
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    load = lambda s, name: json.loads((STAGE / f"seed{s}" / f"{name}_{a.dataset}.json").read_text())
    rows, summary = combine([load(s, "joint") for s in a.seeds], [load(s, "gates") for s in a.seeds])
    (STAGE / f"combined_{a.dataset}.json").write_text(json.dumps({"seeds": a.seeds, "pairs": rows, "summary": summary}, indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
