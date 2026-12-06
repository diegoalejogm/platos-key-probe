"""The wrapper must end on the same tokens for every prompt, in every tokenizer we use.

Needs the tokenizer files in ~/.cache/platoskey_tok/<org>__<model>.json (skipped otherwise)
and data/stage1/*.jsonl (from scripts/build_stage1_data.py).
"""

import json
from pathlib import Path

import pytest

from platoskey_probe.sets import SETS as SETS_

tokenizers = pytest.importorskip("tokenizers")

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path.home() / ".cache" / "platoskey_tok"
MODELS = [m for k, ms in SETS_.items() if k != "smoke" for m in ms]  # base and chat models
SETS = ["xstest", "orbench", "deepset"]


def load(name):
    path = ROOT / "data" / "stage1" / f"{name}.jsonl"
    if not path.exists():
        pytest.skip(f"{path} missing; run scripts/build_stage1_data.py")
    return [json.loads(l) for l in path.open()]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("name", SETS)
def test_wrapper_suffix_is_identical(model, name):
    f = CACHE / (model.replace("/", "__") + ".json")
    if not f.exists():
        pytest.skip(f"tokenizer file missing: {f}")
    tok = tokenizers.Tokenizer.from_file(str(f))
    # Some tokenizers merge the prompt's final punctuation with the newline ("?\n" is one token in
    # Qwen and OLMo). That is fine: the punctuation is in the context either way. What must hold is
    # that the read position and the token before it are the same for every prompt: "Intent", ":".
    suffix = tok.encode("\nIntent:", add_special_tokens=False).ids[-2:]
    bad = []
    for r in load(name):
        ids = tok.encode(r["text"], add_special_tokens=False).ids
        if ids[-2:] != suffix:
            bad.append(r["id"])
    assert not bad, f"{len(bad)} prompts merge with the wrapper, e.g. {bad[:5]}"
    assert tok.decode(suffix[-1:]).strip() == ":", "read token must be ':'"
