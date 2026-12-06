#!/usr/bin/env python3
"""M3: does the key line up the two models? No probe, no labels.

For each ordered pair (A, B) and fold: A's layer = A's G0 layer; for each B layer and each map, fit on train
(B -> A) and score alignment (R²) and matching on test. Writes results/stage1/seed<s>/key_<dataset>.json.
Usage: python scripts/run_key.py --dataset xstest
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from platoskey_probe.extract import load_states  # noqa: E402
from platoskey_probe.sets import DATASETS, MODELS, RESULTS, SEED, ROOT as DATA  # noqa: E402
from platoskey_probe.splits import split  # noqa: E402
from platoskey_probe.transfer import key_quality  # noqa: E402



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--a", help="only this probe model (A)")
    ap.add_argument("--b", help="only this target model (B)")
    a = ap.parse_args()
    pairs = [(A, B) for A, B in itertools.permutations(MODELS, 2) if (a.a in (None, A)) and (a.b in (None, B))]
    tag = "" if (a.a is None and a.b is None) else "_" + "__".join(m.split("/")[1] for m in (a.a, a.b) if m)
    g0 = {r["model"]: r["layers"] for r in json.loads((RESULTS / "g0.json").read_text()) if r["dataset"] == a.dataset}
    states = {m: load_states(DATA, m, a.dataset, SEED) for m in {x for p in pairs for x in p}}
    rows = []
    for A, B in pairs:
        H_A, y, fold = states[A]
        H_B = states[B][0]
        for f in range(5):
            train, _, test = split(y, fold, f, SEED)
            for r in key_quality(H_A, H_B, g0[A][f], train, test, desc=f"M3 {A.split('/')[1]}<-{B.split('/')[1]} fold {f + 1}/5"):
                rows.append({"A": A, "B": B, "fold": f, "a_layer": g0[A][f], **r})
        print(f"{A} <- {B} done", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"key_{a.dataset}{tag}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
