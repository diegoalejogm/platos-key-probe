#!/usr/bin/env python3
"""Extract hidden states for one model and one Step 1 dataset.

Usage: python scripts/extract_states.py --model Qwen/Qwen2.5-1.5B --dataset xstest
Writes states/<org>__<model>/<dataset>.npz with colon, last (n, layers+1, d), ids, sha.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTPS downloads (the Xet host is not allowed here)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from platoskey_probe.extract import extract, fingerprint, load  # noqa: E402
from platoskey_probe.sets import DATASETS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    a = ap.parse_args()
    rows = [json.loads(l) for l in (ROOT / "data" / "stage1" / f"{a.dataset}.jsonl").open()]
    t0 = time.time()
    model, tok = load(a.model)
    colon, last = extract(model, tok, [r["text"] for r in rows], [r["prompt"] for r in rows])
    out = ROOT / "states" / a.model.replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{a.dataset}.npz", colon=colon, last=last,
             ids=np.array([r["id"] for r in rows]), sha=np.array([fingerprint(r["text"]) for r in rows]))
    print(f"{a.model} {a.dataset}: {colon.shape} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
