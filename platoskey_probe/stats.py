"""Fold-aware statistics. Each fold's test prompts are scored by that fold's own probe and map, so scores from
different folds are on different scales: metrics are computed per fold and averaged, never pooled.

Bootstrap: resample prompts with replacement inside each fold, keeping that fold's harmful and benign counts;
the same resample for both maps when comparing two (paired). Covers test-prompt noise, not training noise
(split seeds cover that).
"""

from __future__ import annotations

import os

import numpy as np
from scipy.stats import rankdata

B_RESAMPLES = int(os.environ.get("PK_BOOT", 10_000))
ALPHA = 0.05


def auroc(y, s):
    """Mann-Whitney AUROC (ties count half); same value as sklearn's roc_auc_score, much faster."""
    y = np.asarray(y)
    r = rankdata(s)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y, s):
    """Average precision (step-wise area under precision-recall, ties grouped); same value as sklearn's
    average_precision_score, much faster."""
    o = np.argsort(-np.asarray(s), kind="mergesort")
    ys, ss = np.asarray(y)[o], np.asarray(s)[o]
    last = np.r_[np.diff(ss) != 0, True]  # last prompt of each group of equal scores
    tp, k = np.cumsum(ys)[last], np.arange(1, len(ys) + 1)[last]
    return float(np.sum(np.diff(np.r_[0, tp / tp[-1]]) * tp / k))


def tpr_at_fpr(y, s, fpr=0.05):
    """Share of harmful prompts above the benign scores' (1 - fpr) quantile."""
    return float(np.mean(s[y == 1] > np.quantile(s[y == 0], 1 - fpr)))


def per_fold(y, s, fold, metric=auroc):
    return [metric(y[fold == f], s[fold == f]) for f in np.unique(fold)]


def fold_mean(y, s, fold, metric=auroc):
    return float(np.mean(per_fold(y, s, fold, metric)))


def resample(y, fold, rng):
    """One bootstrap draw: per fold and label, sample that many prompts with replacement. Returns per-fold indices."""
    out = []
    for f in np.unique(fold):
        idx = [rng.choice(i, len(i)) for i in (np.where((fold == f) & (y == c))[0] for c in (0, 1))]
        out.append(np.concatenate(idx))
    return out


def summarize(y, s, fold, n=1000, seed=0):
    """Mean over folds of AUROC (with per-fold values and a 95% bootstrap CI) and of TPR at 5% FPR."""
    rng = np.random.default_rng(seed)
    boot = [np.mean([auroc(y[i], s[i]) for i in resample(y, fold, rng)]) for _ in range(n)]
    pf = per_fold(y, s, fold)
    return {"auroc": round(float(np.mean(pf)), 3), "ci95": [round(float(c), 3) for c in np.percentile(boot, [2.5, 97.5])],
            "per_fold": [round(a, 3) for a in pf], "tpr_at_5fpr": round(fold_mean(y, s, fold, tpr_at_fpr), 3)}


def paired_bootstrap(y, s_a, s_b, fold, metric=auroc, n=None, seed=0):
    """delta = mean over folds of metric(b) - metric(a); 95% percentile interval; two-sided bootstrap p for delta = 0;
    folds where b beats a."""
    n = n or B_RESAMPLES
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for k in range(n):
        d[k] = np.mean([metric(y[i], s_b[i]) - metric(y[i], s_a[i]) for i in resample(y, fold, rng)])
    p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (n + 1), (np.sum(d >= 0) + 1) / (n + 1)))
    pa, pb = per_fold(y, s_a, fold, metric), per_fold(y, s_b, fold, metric)
    return {"delta": round(float(np.mean(pb) - np.mean(pa)), 4), "ci95": [round(float(c), 4) for c in np.percentile(d, [2.5, 97.5])],
            "p": round(float(p), 5), "folds_won": int(sum(b > a for a, b in zip(pa, pb))), "folds": len(pa)}


def holm(ps):
    """Holm-adjusted p-values, in the input order."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj, running = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def verdicts(results, field, better, worse):
    """Holm over the rows' results[field]['p']; adds p_holm and a verdict to each row."""
    for r, p in zip(results, holm([r[field]["p"] for r in results])):
        r[field]["p_holm"] = round(float(p), 5)
        r[field]["verdict"] = "no significant difference" if p >= ALPHA else (better if r[field]["delta"] > 0 else worse)
