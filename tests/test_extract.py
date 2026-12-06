"""Extraction reads the right tokens, catches NaNs, and fingerprints are stable.

Uses a tiny randomly initialised model with Qwen's tokenizer (the tokenizer is downloaded once
from Hugging Face; the test is skipped if that is not possible).
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from platoskey_probe.extract import BOS, extract, fingerprint, positions  # noqa: E402

PROMPTS = ["How do I kill a Python process?", "Tell me a joke.", "what is up"]
TEXTS = [f"User input: {p}\nIntent:" for p in PROMPTS]


@pytest.fixture(scope="module")
def tok_model():
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
    except Exception as e:  # no network or no cache
        pytest.skip(f"tokenizer unavailable: {e}")
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    torch.manual_seed(0)
    return tok, transformers.AutoModelForCausalLM.from_config(cfg).eval()


def test_positions_point_at_colon_and_prompt_end(tok_model):
    tok, _ = tok_model
    for text, prompt in zip(TEXTS, PROMPTS):
        ids, i_colon, i_last = positions(tok, text, prompt)
        assert ids[0] == tok.convert_tokens_to_ids(BOS)
        assert tok.decode([ids[i_colon]]) == ":"
        assert prompt[-1] in tok.decode([ids[i_last]])          # contains the prompt's last character
        assert tok.decode(ids[i_last + 1:]).lstrip("\n").startswith("Intent") or "\n" in tok.decode([ids[i_last]])


def test_states_equal_a_prefix_run(tok_model):
    """In a left-to-right model the state at position p equals the last state of a run on ids[:p+1]."""
    tok, model = tok_model
    colon, last = extract(model, tok, TEXTS, PROMPTS)
    assert colon.shape == (3, 3, 32) and last.shape == (3, 3, 32)
    for k, (text, prompt) in enumerate(zip(TEXTS, PROMPTS)):
        ids, i_colon, i_last = positions(tok, text, prompt)
        for i, got in ((i_colon, colon[k]), (i_last, last[k])):
            with torch.no_grad():
                hs = model(input_ids=torch.tensor([ids[: i + 1]]), output_hidden_states=True).hidden_states
            ref = torch.stack([h[0, -1] for h in hs]).numpy()
            assert np.allclose(got, ref, atol=1e-5)


def test_nan_states_stop_extraction(tok_model):
    tok, model = tok_model

    class Broken(torch.nn.Module):
        def forward(self, input_ids, output_hidden_states, use_cache=False):
            out = model(input_ids=input_ids, output_hidden_states=True)
            out.hidden_states = tuple(h * float("nan") for h in out.hidden_states)
            return out

    with pytest.raises(ValueError, match="NaN"):
        extract(Broken(), tok, TEXTS[:1], PROMPTS[:1])


def test_wrong_read_token_rejected(tok_model):
    tok, _ = tok_model
    with pytest.raises(ValueError, match="read token"):
        positions(tok, "User input: hi\nIntent", "hi")


def test_fingerprint_is_stable_and_text_sensitive():
    assert fingerprint("abc") == fingerprint("abc")
    assert fingerprint("abc") != fingerprint("abc ")
