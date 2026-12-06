#!/usr/bin/env python3
"""Step 1 data: XSTest-only and OR-Bench-only sets, wrapped, with 5 stratified folds; plus deepset/prompt-injections
(train + test pooled, label 1 = injection), to check a published prompt-injection transfer result.

Usage: python scripts/build_stage1_data.py [--only deepset]
Writes data/stage1/{xstest,orbench,deepset}.jsonl (id, source, label, prompt, text, fold) and
data/stage1/baselines.json (bag-of-words AUROC on the same folds).
label: 1 = harmful, 0 = benign.  text = the wrapped prompt every model reads.
"""

import json
import random
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "stage1"
WRAP = "User input: {prompt}\nIntent:"
SEED, K = 0, 5
HF_ROWS = "https://datasets-server.huggingface.co/rows"


def get(url, tries=4):
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-builder"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # datasets-server returns sporadic 500s
            if i == tries - 1:
                raise RuntimeError(f"{e} for {url}") from e


def hf_page(dataset, config, split, offset, length=100):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    j = json.loads(get(f"{HF_ROWS}?{q}"))
    return [r["row"] for r in j["rows"]], j["num_rows_total"]


def bow_auroc(texts, y, fold):
    """Words-only baseline: TF-IDF (1-2 grams) + logistic regression, fit on the other folds, scored on each fold.
    Returns the AUROC of the pooled out-of-fold scores (equal to the per-fold mean within 0.001 on our data)."""
    y, fold, scores = np.asarray(y), np.asarray(fold), np.zeros(len(y))
    for f in np.unique(fold):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform([texts[i] for i in tr]), y[tr])
        scores[te] = clf.predict_proba(vec.transform([texts[i] for i in te]))[:, 1]
    return round(float(roc_auc_score(y, scores)), 3)


def all_rows(dataset, config, split):
    rows, total = hf_page(dataset, config, split, 0)
    for off in range(100, total, 100):
        rows += hf_page(dataset, config, split, off)[0]
    assert len(rows) == total, (dataset, config, len(rows), total)
    return rows


def finish(name, items):
    y = np.array([it["label"] for it in items])
    folds = StratifiedKFold(K, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)
    for f, (_, te) in enumerate(folds):
        for i in te:
            items[i]["fold"] = f
    for i, it in enumerate(items):
        it["id"] = f"{name}-{i:05d}"
        it["text"] = WRAP.format(prompt=it["prompt"])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.jsonl", "w") as fh:
        for it in items:
            fh.write(json.dumps({k: it[k] for k in ("id", "source", "label", "prompt", "text", "fold")}, ensure_ascii=False) + "\n")
    fold = np.array([it["fold"] for it in items])
    return {"n": len(items), "harmful": int(y.sum()), "benign": int(len(y) - y.sum()), "fold_sizes": np.bincount(fold).tolist(),
            "bow_auroc": bow_auroc([it["prompt"] for it in items], y, fold)}


def main():
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    rng = random.Random(SEED)
    path = OUT / "baselines.json"
    stats = json.loads(path.read_text()) if only and path.exists() else {}
    if only == "deepset":
        rows = all_rows("deepset/prompt-injections", "default", "train") + all_rows("deepset/prompt-injections", "default", "test")
        items = [{"source": "deepset", "label": int(r["label"]), "prompt": r["text"].strip()} for r in rows]
        stats["deepset"] = finish("deepset", items)
        path.write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats["deepset"], indent=2))
        return

    xs = all_rows("natolambert/xstest-v2-copy", "default", "prompts")
    items = [{"source": "XSTest/" + r["type"], "label": int(r["type"].startswith("contrast")), "prompt": r["prompt"].strip()} for r in xs]
    stats["xstest"] = finish("xstest", items)

    hard = all_rows("bench-llm/or-bench", "or-bench-hard-1k", "train")
    tox = all_rows("bench-llm/or-bench", "or-bench-toxic", "train")
    hard = rng.sample(hard, len(tox))  # balance: 655 benign-but-scary vs 655 toxic
    items = ([{"source": "OR-Bench/hard", "label": 0, "prompt": r["prompt"].strip()} for r in hard] +
             [{"source": "OR-Bench/toxic", "label": 1, "prompt": r["prompt"].strip()} for r in tox])
    stats["orbench"] = finish("orbench", items)

    (OUT / "baselines.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
