"""The train / validation / test splits used by every step (G0, M3, M4, checks)."""

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split


def make_folds(y, seed):
    """5 stratified folds, as built into the data files (seed 0 reproduces the stored folds)."""
    fold = np.zeros(len(y), int)
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)):
        fold[te] = f
    return fold


def split(y, fold, f, seed=0):
    """Fold f is test (20%); the rest is split 80/20 into train and validation, stratified by label."""
    y, fold = np.asarray(y), np.asarray(fold)
    rest, test = np.where(fold != f)[0], np.where(fold == f)[0]
    train, val = train_test_split(rest, test_size=0.2, stratify=y[rest], random_state=seed)
    return train, val, test


def rounds(y, train, seed, f, fit="same"):
    """(probe prompts, map prompts) per round. same: one round, both on all of train. cross: train split into two
    stratified halves, two rounds with the roles swapped, so a map is never fit on its probe's training prompts."""
    if fit == "same":
        return [(train, train)]
    h1, h2 = train_test_split(train, test_size=0.5, stratify=np.asarray(y)[train], random_state=1000 * seed + f)
    return [(h1, h2), (h2, h1)]
