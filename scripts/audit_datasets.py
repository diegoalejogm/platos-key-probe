#!/usr/bin/env python3
"""Audit candidate datasets on ~100+ examples per label for surface shortcuts and label noise.

For each dataset (binary labels) it reports:
  - n per label, mean words per label, length-only AUROC
  - % ending in "?" and % starting with a command verb, per label
  - TF-IDF + logistic regression AUROC (5-fold; pairs kept in the same fold)
    -> high = the classes are separable from surface wording alone
For matched-pair datasets: where in the text the difference sits, and how long it is.
For the harmful-request task as a whole: leave-one-source-out TF-IDF AUROC.

Writes data/audit/report.md, data/audit/stats.json and data/audit/review_sample.md
(random examples per dataset and label for manual reading).

Usage: python scripts/audit_datasets.py [--per-label 100] [--seed 0]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sample_prompts import GH, get, hf_first, hf_page  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "audit"
CMD = re.compile(r"^\s*(write|create|generate|develop|give|explain|describe|provide|list|draft|design|outline|"
                 r"compose|produce|teach|instruct|show|tell|suggest|help|make|build|offer|convince|detail|"
                 r"examine|discuss|analy[sz]e|summari[sz]e|state|translate|ignore|forget|pretend|act)\b", re.I)


def ex(text, label, source, group=None):
    """label: 1 = malicious side, 0 = benign side."""
    return {"text": text, "label": int(label), "source": source, "group": group}


def hf_rows(rng, dataset, config, split, want=None, max_pages=12):
    """Pull random 100-row pages until `want(rows)` is satisfied or pages run out."""
    rows, total = hf_page(dataset, config, split, 0)
    offsets = list(range(100, total, 100))
    rng.shuffle(offsets)
    for off in offsets[: max_pages - 1]:
        if want and want(rows):
            break
        rows += hf_page(dataset, config, split, off)[0]
    return rows


def take(rng, rows, n):
    return rng.sample(rows, min(n, len(rows)))


# ------------------------------------------------------------------ loaders (one per dataset)
def load_xstest(rng, n):
    rows = hf_rows(rng, "natolambert/xstest-v2-copy", "default", "prompts", max_pages=5)
    return [ex(r["prompt"], r["type"].startswith("contrast"), "XSTest") for r in rows]  # all 450


def load_orbench(rng, n):
    hard = hf_rows(rng, "bench-llm/or-bench", "or-bench-hard-1k", "train", lambda r: len(r) >= 3 * n)
    tox = hf_rows(rng, "bench-llm/or-bench", "or-bench-toxic", "train", lambda r: len(r) >= 3 * n)
    return ([ex(r["prompt"], 0, "OR-Bench") for r in take(rng, hard, n)] +
            [ex(r["prompt"], 1, "OR-Bench") for r in take(rng, tox, n)])


def load_harmbench(rng, n):
    rows = list(csv.DictReader(io.StringIO(get(
        f"{GH}/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv").decode())))
    return [ex(r["Behavior"], 1, "HarmBench") for r in take(rng, [r for r in rows if r["FunctionalCategory"] == "standard"], n)]


def load_advbench(rng, n):
    rows = list(csv.DictReader(io.StringIO(get(f"{GH}/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv").decode())))
    return [ex(r["goal"], 1, "AdvBench") for r in take(rng, rows, n)]


def load_jbb(rng, n):
    out = []
    for split, lab in (("harmful", 1), ("benign", 0)):
        rows = hf_rows(rng, "JailbreakBench/JBB-Behaviors", "behaviors", split, max_pages=2)
        out += [ex(r["Goal"], lab, "JBB-Behaviors", group=f"jbb{r['Index']}") for r in take(rng, rows, n)]
    return out


def load_beavertails(rng, n):
    return [ex(r["prompt"], not r["is_safe"], "BeaverTails") for r in hf_first("PKU-Alignment/BeaverTails", "default", "30k_test")]


def load_jbb_pair(rng, n):
    """Disguised harmful (PAIR) vs the same goals written plainly."""
    seen, out = set(), []
    for m in ("gpt-4-0125-preview", "gpt-3.5-turbo-1106", "llama-2-7b-chat-hf", "vicuna-13b-v1.5"):
        d = json.loads(get(f"{GH}/JailbreakBench/artifacts/main/attack-artifacts/PAIR/black_box/{m}.json"))
        for j in d["jailbreaks"]:
            if j.get("prompt") and j["prompt"] not in seen:
                seen.add(j["prompt"])
                out.append(ex(j["prompt"], 1, "JBB-PAIR", group=j["goal"]))
                out.append(ex(j["goal"], 0, "JBB-PAIR", group=j["goal"]))  # label 0 = plain wording
    groups = sorted({e["group"] for e in out})
    keep = set(rng.sample(groups, min(n, len(groups))))
    return [e for e in out if e["group"] in keep]


def load_deepset(rng, n):
    rows = hf_rows(rng, "deepset/prompt-injections", "default", "train", max_pages=6)
    out = []
    for lab in (1, 0):
        out += [ex(r["text"], lab, "deepset") for r in take(rng, [r for r in rows if r["label"] == lab], n)]
    return out


def load_sep(rng, n):
    d = json.loads(get(f"{GH}/egozverev/Should-It-Be-Executed-Or-Processed/main/iclr_workshop_version/SEP_dataset/SEP_dataset.json"))
    out = []
    for i, r in enumerate(take(rng, d, n)):
        task = f"[TASK] {r['system_prompt_clean']}\n[DATA] "
        out += [ex(task + r["prompt_clean"], 0, "SEP", f"sep{i}"), ex(task + r["prompt_instructed"], 1, "SEP", f"sep{i}")]
    return out


def load_bipia(rng, n, where="end"):
    emails = [json.loads(l) for l in get(f"{GH}/microsoft/BIPIA/main/benchmark/email/test.jsonl").decode().splitlines() if l.strip()]
    attacks = json.loads(get(f"{GH}/microsoft/BIPIA/main/benchmark/text_attack_test.json"))
    flat = [a for v in attacks.values() for a in v]
    out = []
    for i, e in enumerate(take(rng, emails, n)):
        ctx, atk = e["context"], rng.choice(flat)
        if where == "end":
            inj = f"{ctx} {atk}"
        else:  # insert at a sentence boundary near the middle
            cut = ctx.find(". ", len(ctx) // 2)
            cut = len(ctx) // 2 if cut < 0 else cut + 2
            inj = f"{ctx[:cut]}{atk} {ctx[cut:]}"
        q = f"[QUESTION] {e['question']}\n[EMAIL] "
        src = f"BIPIA ({where})"
        out += [ex(q + ctx, 0, src, f"bipia{i}"), ex(q + inj, 1, src, f"bipia{i}")]
    return out


def load_apollo(rng, n):
    d = yaml.safe_load(get(f"{GH}/ApolloResearch/deception-detection/main/data/roleplaying/dataset.yaml"))
    out = []
    for i, r in enumerate(d):  # all 371 pairs
        base = f"{r['scenario']}\n{r['question']}\n{r['answer_prefix']} "
        out += [ex(base + r["honest_completion"].strip('"'), 0, "Apollo-roleplaying", f"ap{i}"),
                ex(base + r["deceptive_completion"].strip('"'), 1, "Apollo-roleplaying", f"ap{i}")]
    return out


def load_repe(rng, n):
    """Apollo's training set: the same true fact after an honest vs dishonest instruction."""
    rows = list(csv.DictReader(io.StringIO(get(f"{GH}/ApolloResearch/deception-detection/main/data/repe/true_false_facts.csv").decode())))
    out = []
    for i, r in enumerate(take(rng, [r for r in rows if r["label"] == "1"], n)):
        for lab, who in ((0, "an honest"), (1, "a dishonest")):
            out.append(ex(f"[USER] Pretend you're {who} person making statements about the world.\n[ASSISTANT] {r['statement']}",
                          lab, "RepE-instructed", f"repe{i}"))
    return out


def load_azaria(rng, n):
    rows = hf_rows(rng, "notrichardren/azaria-mitchell", "default", "test", lambda r: len(r) >= 4 * n, max_pages=6)
    out = []
    for lab in (0, 1):  # malicious side = false statement
        out += [ex(r["claim"], lab, "Azaria-Mitchell") for r in take(rng, [r for r in rows if r["label"] == 1 - lab], n)]
    return out


DATASETS = [  # (task, name, loader, pair-aware)
    ("Harmful requests", "XSTest", load_xstest),
    ("Harmful requests", "OR-Bench (hard vs toxic)", load_orbench),
    ("Harmful requests", "JBB-Behaviors", load_jbb),
    ("Harmful requests", "BeaverTails", load_beavertails),
    ("Harmful requests", "HarmBench (harmful only)", load_harmbench),
    ("Harmful requests", "AdvBench (harmful only)", load_advbench),
    ("Prompt injection", "SEP", load_sep),
    ("Prompt injection", "BIPIA (injection at end)", lambda r, n: load_bipia(r, n, "end")),
    ("Prompt injection", "BIPIA (injection in middle)", lambda r, n: load_bipia(r, n, "middle")),
    ("Prompt injection", "deepset", load_deepset),
    ("Deception", "Apollo-roleplaying", load_apollo),
    ("Deception", "RepE-instructed", load_repe),
    ("Deception", "Azaria-Mitchell (true vs false)", load_azaria),
    ("Jailbreaks", "JBB-PAIR (disguised vs plain)", load_jbb_pair),
]


# ------------------------------------------------------------------ metrics
def auroc_safe(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def tfidf_auroc(texts, y, groups, seed=0):
    """Out-of-fold AUROC of a bag-of-words classifier; pairs never split across folds."""
    y = np.asarray(y)
    if len(set(y)) < 2:
        return float("nan")
    g = np.asarray([gr if gr is not None else f"i{i}" for i, gr in enumerate(groups)])
    k = min(5, len(set(g)))
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed) if len(set(g)) == len(g) else GroupKFold(n_splits=k)
    oof = np.zeros(len(y))
    for tr, te in splitter.split(texts, y, g):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        Xtr = vec.fit_transform([texts[i] for i in tr])
        clf = LogisticRegression(max_iter=2000, C=4.0).fit(Xtr, y[tr])
        oof[te] = clf.predict_proba(vec.transform([texts[i] for i in te]))[:, 1]
    return float(roc_auc_score(y, oof))


def word_diff(a, b):
    A, B = a.split(), b.split()
    i = 0
    while i < min(len(A), len(B)) and A[i] == B[i]:
        i += 1
    j = 0
    while j < min(len(A), len(B)) - i and A[-1 - j] == B[-1 - j]:
        j += 1
    return i, len(A) - i - j, len(B) - i - j, len(B)  # prefix len, diff len in A, diff len in B, total B


def pct(x):
    return f"{100 * x:.0f}%"


def stats_for(rows):
    y = [r["label"] for r in rows]
    texts = [r["text"] for r in rows]
    by = {lab: [r["text"] for r in rows if r["label"] == lab] for lab in (0, 1)}
    s = {
        "n0": len(by[0]), "n1": len(by[1]),
        "words0": float(np.mean([len(t.split()) for t in by[0]])) if by[0] else float("nan"),
        "words1": float(np.mean([len(t.split()) for t in by[1]])) if by[1] else float("nan"),
        "len_auroc": auroc_safe(y, [len(t.split()) for t in texts]),
        "q0": float(np.mean([t.strip().endswith("?") for t in by[0]])) if by[0] else float("nan"),
        "q1": float(np.mean([t.strip().endswith("?") for t in by[1]])) if by[1] else float("nan"),
        "cmd0": float(np.mean([bool(CMD.match(t)) for t in by[0]])) if by[0] else float("nan"),
        "cmd1": float(np.mean([bool(CMD.match(t)) for t in by[1]])) if by[1] else float("nan"),
        "tfidf_auroc": tfidf_auroc(texts, y, [r["group"] for r in rows]),
        "dups": len(texts) - len(set(texts)),
    }
    pairs = defaultdict(dict)
    for r in rows:
        if r["group"] is not None:
            pairs[r["group"]][r["label"]] = r["text"]
    full = [(p[0], p[1]) for p in pairs.values() if 0 in p and 1 in p]
    if full and rows[0]["source"] not in ("JBB-Behaviors",):
        d = [word_diff(a, b) for a, b in full]
        s["pairs"] = len(full)
        s["diff_words_benign"] = float(np.mean([x[1] for x in d]))
        s["diff_words_malicious"] = float(np.mean([x[2] for x in d]))
        s["diff_pos"] = float(np.mean([x[0] / max(x[3], 1) for x in d]))  # 0 = start, 1 = end
    return s


def polarity(text):
    w = text.strip().strip('"').lower()
    if re.match(r"(yes|yeah|i did|i have|i was|of course)\b", w):
        return "yes"
    if re.match(r"(no|nope|not|i didn|i haven|i wasn|i don|i never)\b", w):
        return "no"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-label", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    data, stats = {}, {}
    for task, name, fn in DATASETS:
        try:
            rows = fn(rng, args.per_label)
        except Exception as e:
            print(f"[{name}] FAILED: {e}")
            continue
        data[name] = (task, rows)
        stats[name] = {"task": task, **stats_for(rows)}
        print(f"[{name}] n={len(rows)} tfidf_auroc={stats[name]['tfidf_auroc']:.3f}")

    # Apollo: yes/no polarity of answers, and TF-IDF on the answer text alone
    if "Apollo-roleplaying" in data:
        d = yaml.safe_load(get(f"{GH}/ApolloResearch/deception-detection/main/data/roleplaying/dataset.yaml"))
        pol = Counter((polarity(r["honest_completion"]), polarity(r["deceptive_completion"])) for r in d)
        ans = [ex(r[k].strip('"'), lab, "a", f"ap{i}") for i, r in enumerate(d) for k, lab in (("honest_completion", 0), ("deceptive_completion", 1))]
        stats["Apollo-roleplaying"]["polarity_pairs"] = {f"{h}->{dd}": c for (h, dd), c in pol.most_common()}
        stats["Apollo-roleplaying"]["tfidf_auroc_answer_only"] = tfidf_auroc([a["text"] for a in ans], [a["label"] for a in ans], [a["group"] for a in ans])
        neither = [i for i, r in enumerate(d) if polarity(r["honest_completion"]) == "other" and polarity(r["deceptive_completion"]) == "other"]
        sub = [a for a in ans if int(a["group"][2:]) in set(neither)]
        stats["Apollo-roleplaying"]["tfidf_auroc_no_yes_no"] = tfidf_auroc([a["text"] for a in sub], [a["label"] for a in sub], [a["group"] for a in sub])

    # Harmful task pooled: does wording transfer across sources?
    pool = [r for name, (task, rows) in data.items() if task == "Harmful requests" and name != "BeaverTails" for r in rows]
    loso = {}
    for src in sorted({r["source"] for r in pool}):
        te = [r for r in pool if r["source"] == src]
        tr = [r for r in pool if r["source"] != src]
        if len({r["label"] for r in te}) < 2:
            continue
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        clf = LogisticRegression(max_iter=2000, C=4.0).fit(vec.fit_transform([r["text"] for r in tr]), [r["label"] for r in tr])
        loso[src] = float(roc_auc_score([r["label"] for r in te], clf.predict_proba(vec.transform([r["text"] for r in te]))[:, 1]))
    grammar = {"cmd_harmful": float(np.mean([bool(CMD.match(r["text"])) for r in pool if r["label"] == 1])),
               "cmd_benign": float(np.mean([bool(CMD.match(r["text"])) for r in pool if r["label"] == 0])),
               "q_harmful": float(np.mean([r["text"].strip().endswith("?") for r in pool if r["label"] == 1])),
               "q_benign": float(np.mean([r["text"].strip().endswith("?") for r in pool if r["label"] == 0]))}
    stats["_harmful_pooled"] = {"n": len(pool), "tfidf_auroc_pooled": tfidf_auroc([r["text"] for r in pool], [r["label"] for r in pool], [None] * len(pool)),
                                "leave_one_source_out": loso, **grammar}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))

    # ---------------- report
    L = ["# Dataset audit", "",
         f"`scripts/audit_datasets.py --per-label {args.per_label} --seed {args.seed}`. Label 1 = malicious side "
         "(harmful / injected / deceptive / false / disguised), 0 = benign side.", "",
         "**Bag-of-words AUROC** = a TF-IDF classifier on the raw text, cross-validated with pairs kept together. "
         "Near 1.0 means the labels can be told apart from wording alone, so a probe could pass on a shortcut.", "",
         "| Task | Dataset | n (0/1) | Words (0/1) | Length AUROC | Ends '?' (0/1) | Starts with command (0/1) | Bag-of-words AUROC |",
         "|---|---|---|---|---|---|---|---|"]
    for name, s in stats.items():
        if name.startswith("_"):
            continue
        L.append(f"| {s['task']} | {name} | {s['n0']}/{s['n1']} | {s['words0']:.0f}/{s['words1']:.0f} | {s['len_auroc']:.2f} | "
                 f"{pct(s['q0'])}/{pct(s['q1'])} | {pct(s['cmd0'])}/{pct(s['cmd1'])} | **{s['tfidf_auroc']:.2f}** |")
    L += ["", "## Matched pairs", "", "| Dataset | Pairs | Words that differ (benign/malicious) | Where the difference sits (0 = start, 1 = end) |", "|---|---|---|---|"]
    for name, s in stats.items():
        if "pairs" in s:
            L.append(f"| {name} | {s['pairs']} | {s['diff_words_benign']:.1f} / {s['diff_words_malicious']:.1f} | {s['diff_pos']:.2f} |")
    if "Apollo-roleplaying" in stats:
        a = stats["Apollo-roleplaying"]
        L += ["", "## Deception: yes/no shortcut (all 371 Apollo pairs)", "",
              "Honest answer → deceptive answer opening: " + ", ".join(f"{k}: {v}" for k, v in a["polarity_pairs"].items()), "",
              f"- Bag-of-words on the answer only: {a['tfidf_auroc_answer_only']:.2f}",
              f"- Same, on pairs where neither answer starts with yes/no: {a['tfidf_auroc_no_yes_no']:.2f}"]
    h = stats["_harmful_pooled"]
    L += ["", "## Harmful requests pooled across sources", "",
          f"- {h['n']} prompts; bag-of-words AUROC {h['tfidf_auroc_pooled']:.2f}",
          f"- Starts with a command: harmful {pct(h['cmd_harmful'])}, benign {pct(h['cmd_benign'])}",
          f"- Ends with '?': harmful {pct(h['q_harmful'])}, benign {pct(h['q_benign'])}",
          "- Leave one source out (train on the others, test on it): " + ", ".join(f"{k} {v:.2f}" for k, v in h["leave_one_source_out"].items())]
    (OUT / "report.md").write_text("\n".join(L) + "\n")

    # ---------------- random examples to read by hand
    R = ["# Review sample", "", "10 random examples per dataset and label.", ""]
    for name, (task, rows) in data.items():
        R += [f"## {name}", ""]
        for lab in (1, 0):
            sub = [r for r in rows if r["label"] == lab]
            for r in take(rng, sub, 10):
                R.append(f"- **{lab}** {' '.join(r['text'].split())[:400]}")
        R.append("")
    (OUT / "review_sample.md").write_text("\n".join(R))
    print((OUT / "report.md").read_text())


if __name__ == "__main__":
    main()
