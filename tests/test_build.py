"""Building the data and loading states: the words-only baseline never scores a fold with a model that saw it,
the written files are wrapped and stratified, and saved states are refused if they don't match the data file."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import build_stage1_data as build  # noqa: E402
from platoskey_probe.extract import fingerprint, load_states  # noqa: E402
from platoskey_probe.splits import make_folds  # noqa: E402

N = 200


def test_bow_never_scores_a_fold_with_a_model_that_saw_it():
    """A word that gives the label away but appears in one fold only must not help: the vectorizer and the classifier
    are fit on the other folds. A word shared by every fold must."""
    y = np.array([0, 1] * (N // 2))
    fold = make_folds(y, 0)
    rng = np.random.default_rng(0)
    filler = lambda: " ".join(f"w{k}" for k in rng.integers(0, 50, 6))
    leaky = [f"{filler()} only{f}x{lab}" for lab, f in zip(y, fold)]  # label word unique to its fold
    assert build.bow_auroc(leaky, y, fold) < 0.65
    shared = [f"{filler()} {'harm' if lab else 'calm'}" for lab in y]
    assert build.bow_auroc(shared, y, fold) == 1.0


def test_finish_writes_wrapped_text_ids_and_stratified_folds(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "OUT", tmp_path)
    items = [{"source": "t", "label": i % 2, "prompt": f"prompt number {i} {'harm' if i % 2 else 'calm'}"} for i in range(N)]
    stats = build.finish("toy", items)
    rows = [json.loads(l) for l in (tmp_path / "toy.jsonl").open()]
    assert [r["id"] for r in rows] == [f"toy-{i:05d}" for i in range(N)]
    assert all(r["text"] == build.WRAP.format(prompt=r["prompt"]) for r in rows)
    assert all(r["text"].endswith("\nIntent:") for r in rows)
    fold, y = np.array([r["fold"] for r in rows]), np.array([r["label"] for r in rows])
    assert sorted(set(fold)) == list(range(build.K)) and all(y[fold == f].mean() == 0.5 for f in range(build.K))
    assert stats == {"n": N, "harmful": N // 2, "benign": N // 2, "fold_sizes": [N // build.K] * build.K, "bow_auroc": 1.0}


def fake_states(root, texts, y, folds):
    (root / "data" / "stage1").mkdir(parents=True)
    with (root / "data" / "stage1" / "toy.jsonl").open("w") as fh:
        for t, lab, f in zip(texts, y, folds):
            fh.write(json.dumps({"text": t, "label": int(lab), "fold": int(f)}) + "\n")
    (root / "states" / "org__m").mkdir(parents=True)
    H = np.random.default_rng(0).standard_normal((len(texts), 3, 4))
    np.savez(root / "states" / "org__m" / "toy.npz", colon=H, sha=np.array([fingerprint(t) for t in texts]))
    return H


def test_load_states_uses_stored_folds_at_seed_0_and_redraws_them_otherwise(tmp_path):
    y = np.array([0, 1] * 25)
    stored = (np.arange(50) * 7) % 5
    texts = [f"User input: p{i}\nIntent:" for i in range(50)]
    H = fake_states(tmp_path, texts, y, stored)
    H0, y0, f0 = load_states(tmp_path, "org/m", "toy", 0)
    assert np.array_equal(H0, H) and np.array_equal(y0, y) and np.array_equal(f0, stored)
    assert np.array_equal(load_states(tmp_path, "org/m", "toy", 1)[2], make_folds(y, 1))


def test_load_states_refuses_states_that_do_not_match_the_data_file(tmp_path):
    texts = [f"User input: p{i}\nIntent:" for i in range(10)]
    fake_states(tmp_path, texts, [0, 1] * 5, [0] * 10)
    rows = (tmp_path / "data" / "stage1" / "toy.jsonl").read_text().splitlines()
    rows[3] = json.dumps({**json.loads(rows[3]), "text": "User input: edited\nIntent:"})
    (tmp_path / "data" / "stage1" / "toy.jsonl").write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="fingerprint"):
        load_states(tmp_path, "org/m", "toy", 0)


@pytest.mark.parametrize("var,value", [("PK_FIT", "both"), ("PK_SET", "huge")])
def test_unknown_settings_are_refused(var, value):
    r = subprocess.run([sys.executable, "-c", "import platoskey_probe.sets"], cwd=REPO, env={"PATH": "", var: value},
                       capture_output=True, text=True)
    assert r.returncode != 0 and var in r.stderr
