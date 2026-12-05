"""Action tokens must be single ids and must not split ordinary words."""

import pytest

from train.models.action_tokens import ACTION_TOKENS, add_action_tokens
from train.models.registry import load_for_training


@pytest.mark.parametrize("name", ["lfm3_vl", "qwen3_5"])
def test_action_tokens_single_id(name):
    model, proc = load_for_training(name, load_in_4bit=True)
    tok = proc.tokenizer
    words = ["Capsule", "seventeen", "Ninety", "sixty", "LBS", "Elevenses"]
    before = {w: tok.encode(w, add_special_tokens=False) for w in words}
    ids = add_action_tokens(proc, model)
    for t in ACTION_TOKENS:
        assert tok.encode(t, add_special_tokens=False) == [ids[t]], t
    # Added tokens must not hijack ordinary words (some, e.g. Qwen "Caps", are already base vocab).
    for w in words:
        assert tok.encode(w, add_special_tokens=False) == before[w], w
    assert model.get_input_embeddings().weight.shape[0] >= len(tok)
