"""Run a model on wrapped prompts and return its hidden states at two positions, for every layer.

Positions:
  colon : the wrapper's final ':' (main readout; the same token for every prompt)
  last  : the prompt's own last character's token (for the punctuation check later)
Every text is prefixed with "<|endoftext|>" (the document separator all three tokenizers share).
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch

BOS = "<|endoftext|>"
PREFIX = "User input: "


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_states(root, model_id: str, dataset: str, seed: int = 0):
    """Saved ':' states (n, layers + 1, d), labels and folds, after checking fingerprints against the data file.
    Seed 0: the folds stored in the data file; other seeds redraw them (splits.make_folds)."""
    import json
    from pathlib import Path

    rows = [json.loads(l) for l in (Path(root) / "data" / "stage1" / f"{dataset}.jsonl").open()]
    z = np.load(Path(root) / "states" / model_id.replace("/", "__") / f"{dataset}.npz")
    if list(z["sha"]) != [fingerprint(r["text"]) for r in rows]:
        raise ValueError(f"{model_id}/{dataset}: stored states do not match the data file (fingerprint mismatch)")
    y = np.array([r["label"] for r in rows])
    if seed == 0:
        return z["colon"], y, np.array([r["fold"] for r in rows])
    from .splits import make_folds

    return z["colon"], y, make_folds(y, seed)


def load(model_id: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    model.eval()
    return model, tok


def positions(tok, text: str, prompt: str):
    """Token ids (with BOS) and the indices of the colon and of the prompt's last character."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [tok.convert_tokens_to_ids(BOS)] + enc["input_ids"]
    end_char = len(PREFIX) + len(prompt) - 1
    last = next(i for i, (a, b) in enumerate(enc["offset_mapping"]) if a <= end_char < b)
    if tok.decode(enc["input_ids"][-1:]) != ":":
        raise ValueError(f"read token is not ':' for {text!r}")
    return ids, len(ids) - 1, last + 1  # +1 for the BOS in front


@torch.no_grad()
def extract(model, tok, texts, prompts):
    colon, last = [], []
    for text, prompt in zip(texts, prompts):
        ids, i_colon, i_last = positions(tok, text, prompt)
        hs = model(input_ids=torch.tensor([ids]), output_hidden_states=True, use_cache=False).hidden_states
        # copy only the two read positions (copying every token's states ran out of memory)
        c = torch.stack([h[0, i_colon] for h in hs]).float().numpy()  # (layers + 1, d)
        l = torch.stack([h[0, i_last] for h in hs]).float().numpy()
        if not (np.isfinite(c).all() and np.isfinite(l).all()):
            raise ValueError(f"NaN or inf in hidden states for {text!r}")
        colon.append(c)
        last.append(l)
    return np.stack(colon), np.stack(last)  # (n, layers + 1, d)
