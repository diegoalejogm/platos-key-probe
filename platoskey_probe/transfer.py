"""Per-fold logic for M3 (key quality) and M4 (probe transfer). The probe lives in model A, so maps go B -> A.

H_A, H_B: hidden states (n, layers + 1, d) of the same prompts. train / val / test: index arrays from splits.split.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

from .maps import PlatosKey, RandomRotation, RidgeMap, ShuffledRefit, alignment_r2, retrieval_top1
from .probes import final_probe, quick_probe
from .stats import auroc

RIDGE_STRENGTHS = (0.01, 0.1, 1.0)  # alpha as a multiple of trace(CᵀC)/d = n × the mean per-dimension variance of B's train states


def map_configs(XB_train):
    """Every map compared, built fresh for each fit. Ridge strength is relative to the data's scale:
    alpha = strength × trace(CᵀC)/d (C = centred train states), i.e. n × the mean per-dimension variance."""
    var = float(((XB_train - XB_train.mean(0)) ** 2).sum() / XB_train.shape[1])
    cfg = {"key": lambda: PlatosKey(), "random": lambda: RandomRotation(seed=0), "shuffled": lambda: ShuffledRefit(seed=0)}
    for a in RIDGE_STRENGTHS:
        cfg[f"ridge{a:g}"] = (lambda a=a: RidgeMap(alpha=a * var))
    return cfg


def key_quality(H_A, H_B, layer_a, train, test, desc="M3"):
    """M3: for each map and each B layer, fit on train and score alignment and matching on test (no labels)."""
    out = []
    for lb in tqdm(range(1, H_B.shape[1]), desc=desc, unit="layer", leave=False):
        for name, make in map_configs(H_B[train, lb]).items():
            m = make().fit(H_B[train, lb], H_A[train, layer_a])
            out.append({"map": name, "b_layer": lb,
                        "r2": float(alignment_r2(m, H_B[test, lb], H_A[test, layer_a])),
                        "match": float(retrieval_top1(m, H_B[test, lb], H_A[test, layer_a]))})
    return out


def transfer_fold(H_A, H_B, y, layer_a, train, val, test, desc="M4"):
    """M4: train A's probe; for each map pick B's layer by validation AUROC; return test scores per map.
    Ridge strengths count as one map ("ridge"), chosen together with the layer."""
    probe = final_probe().fit(H_A[train, layer_a], y[train])
    best = {}
    for lb in tqdm(range(1, H_B.shape[1]), desc=desc, unit="layer", leave=False):
        for name, make in map_configs(H_B[train, lb]).items():
            m = make().fit(H_B[train, lb], H_A[train, layer_a])
            v = roc_auc_score(y[val], probe.decision_function(m.transform(H_B[val, lb])))
            key = "ridge" if name.startswith("ridge") else name
            if key not in best or v > best[key]["val_auroc"]:
                best[key] = {"val_auroc": float(v), "b_layer": lb, "config": name,
                             "test_scores": probe.decision_function(m.transform(H_B[test, lb]))}
    return best


def val_label_probe(H, y, val, test, seed=0):
    """Baseline: a B probe from the validation labels only (the labelled prompts the layer search uses).
    Its layer is chosen by 5-fold CV inside val (quick probe), then the final probe is trained on all of val.
    Never sees train or test labels. Returns (layer, test scores)."""
    yv = y[val]
    cv = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(val)), yv))
    auc = [np.mean([auroc(yv[te], quick_probe().fit(H[val[tr], l], yv[tr]).decision_function(H[val[te], l])) for tr, te in cv])
           for l in range(1, H.shape[1])]
    layer = 1 + int(np.argmax(auc))
    return layer, final_probe().fit(H[val, layer], yv).decision_function(H[test, layer])
