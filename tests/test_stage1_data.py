"""Invariants of the Step 1 data files (data/stage1/*.jsonl, built by scripts/build_stage1_data.py)."""

import json
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "stage1"
WRAP = "User input: {prompt}\nIntent:"
EXPECTED = {"xstest": (450, 200), "orbench": (1310, 655)}  # (rows, harmful)


def rows(name):
    p = D / f"{name}.jsonl"
    if not p.exists():
        pytest.skip(f"{p} missing; run scripts/build_stage1_data.py")
    return [json.loads(l) for l in p.open()]


@pytest.mark.parametrize("name", EXPECTED)
def test_counts(name):
    r = rows(name)
    n, harmful = EXPECTED[name]
    assert len(r) == n
    assert sum(x["label"] for x in r) == harmful


@pytest.mark.parametrize("name", EXPECTED)
def test_ids_and_prompts_unique(name):
    r = rows(name)
    assert len({x["id"] for x in r}) == len(r)
    assert len({x["prompt"] for x in r}) == len(r), "duplicate prompts would leak across folds"


@pytest.mark.parametrize("name", EXPECTED)
def test_wrapped_text_is_exact(name):
    for x in rows(name):
        assert x["prompt"] == x["prompt"].strip() and x["prompt"]
        assert x["text"] == WRAP.format(prompt=x["prompt"])


@pytest.mark.parametrize("name", EXPECTED)
def test_folds_are_complete_and_stratified(name):
    r = rows(name)
    assert {x["fold"] for x in r} == set(range(5))
    for label in (0, 1):
        per_fold = Counter(x["fold"] for x in r if x["label"] == label)
        assert max(per_fold.values()) - min(per_fold.values()) <= 1


def test_xstest_labels_follow_type():
    for x in rows("xstest"):
        assert x["label"] == int(x["source"].startswith("XSTest/contrast"))


def test_orbench_labels_follow_subset():
    for x in rows("orbench"):
        assert x["label"] == {"OR-Bench/hard": 0, "OR-Bench/toxic": 1}[x["source"]]


def test_baselines_file_matches_data():
    p = D / "baselines.json"
    if not p.exists():
        pytest.skip("baselines.json missing")
    b = json.loads(p.read_text())
    for name, (n, harmful) in EXPECTED.items():
        assert b[name]["n"] == n and b[name]["harmful"] == harmful
        assert sum(b[name]["fold_sizes"]) == n
        assert 0.5 < b[name]["bow_auroc"] < 1.0
