#!/usr/bin/env python3
"""M4: does A's probe detect harm in B's states translated by the map?

For each ordered pair (A, B) and fold: A's probe at A's G0 layer (trained on train); for each map, B's layer =
best validation AUROC; AUROC = mean over folds. Baselines: B's own probe (G0) and a B probe trained on the
validation prompts only (its layer by CV inside them). Joins M3's key quality (key_<dataset>.json) at the chosen B layer, if present.
Writes results/stage1/seed<s>/transfer_<dataset>.json and transfer_<dataset>.md.
Usage: python scripts/run_transfer.py --dataset xstest
"""

import os

# one BLAS thread: with model extraction running alongside, extra threads made linear algebra ~20x slower
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from platoskey_probe.extract import load_states  # noqa: E402
from platoskey_probe.sets import DATASETS, MODELS, RESULTS, SEED, ROOT as DATA  # noqa: E402
from platoskey_probe.splits import split  # noqa: E402
from platoskey_probe.stats import summarize  # noqa: E402
from platoskey_probe.transfer import transfer_fold, val_label_probe  # noqa: E402

MAPS = ["key", "ridge", "random", "shuffled"]
short = lambda m: m.split("/")[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--a", help="only this probe model (A)")
    ap.add_argument("--b", help="only this target model (B)")
    a = ap.parse_args()
    pairs = [(A, B) for A, B in itertools.permutations(MODELS, 2) if (a.a in (None, A)) and (a.b in (None, B))]
    tag = "" if (a.a is None and a.b is None) else "_" + "__".join(m.split("/")[1] for m in (a.a, a.b) if m)
    g0 = {r["model"]: r for r in json.loads((RESULTS / "g0.json").read_text()) if r["dataset"] == a.dataset}
    kpath = RESULTS / f"key_{a.dataset}{tag}.json"
    key = {(r["A"], r["B"], r["fold"], r["map"], r["b_layer"]): r for r in json.loads(kpath.read_text())} if kpath.exists() else {}
    states = {m: load_states(DATA, m, a.dataset, SEED) for m in {x for p in pairs for x in p}}
    results = []
    for A, B in pairs:
        H_A, y, fold = states[A]
        H_B = states[B][0]
        scores = {m: np.zeros(len(y)) for m in MAPS + ["b_val_probe"]}
        per = {m: {"b_layers": [], "val_auroc": [], "r2": [], "match": []} for m in MAPS}
        for f in range(5):
            train, val, test = split(y, fold, f, SEED)
            best = transfer_fold(H_A, H_B, y, g0[A]["layers"][f], train, val, test,
                                desc=f"M4 {short(A)}<-{short(B)} fold {f + 1}/5")
            for m in MAPS:
                b = best[m]
                scores[m][test] = b["test_scores"]
                per[m]["b_layers"].append(b["b_layer"])
                per[m]["val_auroc"].append(round(b["val_auroc"], 3))
                k = key.get((A, B, f, b["config"], b["b_layer"]))
                if k:
                    per[m]["r2"].append(k["r2"])
                    per[m]["match"].append(k["match"])
            scores["b_val_probe"][test] = val_label_probe(H_B, y, val, test, SEED)[1]
        native = g0[B]["auroc"]
        res = {"A": A, "B": B, "b_native_auroc": native, "b_val_probe": summarize(y, scores["b_val_probe"], fold)}
        for m in MAPS:
            s = summarize(y, scores[m], fold)
            s["share_kept"] = round((s["auroc"] - 0.5) / (native - 0.5), 3)
            s["val_auroc_mean"] = round(float(np.mean(per[m]["val_auroc"])), 3)
            s["b_layers"] = per[m]["b_layers"]
            if per[m]["r2"]:
                s["r2_mean"] = round(float(np.mean(per[m]["r2"])), 3)
                s["match_mean"] = round(float(np.mean(per[m]["match"])), 3)
            res[m] = s
        results.append(res)
        print(f"{short(A)} <- {short(B)}: key {res['key']['auroc']}, ridge {res['ridge']['auroc']}, "
              f"random {res['random']['auroc']}, shuffled {res['shuffled']['auroc']}, B native {native}", flush=True)
    out = RESULTS
    out.mkdir(parents=True, exist_ok=True)
    (out / f"transfer_{a.dataset}{tag}.json").write_text(json.dumps(results, indent=2))
    L = [f"# Transfer ({a.dataset})", "",
         "A's probe applied to B's states translated into A's space. Test AUROC, mean over 5 folds [95% CI].",
         "Share kept = (AUROC - 0.5) / (B's own AUROC - 0.5). Alignment R² and matching (key quality, M3) at the chosen B layer, mean over folds.", "",
         "| A (probe) | B (target) | Plato's key | Share kept | Ridge | Random rot. | Shuffled key | B probe on val prompts | B own probe | Key R² / matching | Key's B layers |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        kq = f"{r['key'].get('r2_mean', '—')} / {r['key'].get('match_mean', '—')}"
        L.append(f"| {short(r['A'])} | {short(r['B'])} | {r['key']['auroc']} [{r['key']['ci95'][0]}, {r['key']['ci95'][1]}] | "
                 f"{r['key']['share_kept']} | {r['ridge']['auroc']} | {r['random']['auroc']} | {r['shuffled']['auroc']} | "
                 f"{r['b_val_probe']['auroc']} | {r['b_native_auroc']} | {kq} | {r['key']['b_layers']} |")
    (out / f"transfer_{a.dataset}{tag}.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
