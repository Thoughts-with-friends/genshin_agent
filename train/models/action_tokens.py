"""Fifteen action protocol tokens (same order as koboshchan/Lumine training/lfm3/action_tokens.py)."""

ACTION_TOKENS: tuple[str, ...] = (
    "<|action_start|>",
    "<|action_end|>",
    "<use_absolute>",
    "<|thought_start|>",
    "<|thought_end|>",
    "Eleven",
    "Twelve",
    "LB",
    "Caps",
    "six",
    "seven",
    "nine",
    "Seven",
    "Eight",
    "Nine",
)


def add_action_tokens(processor, model) -> dict[str, int]:
    """Register the action tokens and initialize new embedding rows to their old subword mean.

    Lexical tokens (alphanumeric) are single-word so "Capsule" or "seventeen" are not split.
    Returns a mapping token -> id.
    """
    import torch
    from tokenizers import AddedToken

    tok = processor.tokenizer
    old_size = len(tok)
    pieces = {t: tok.encode(t, add_special_tokens=False) for t in ACTION_TOKENS}

    emb_in = model.get_input_embeddings().weight
    emb_out = model.get_output_embeddings()

    with torch.no_grad():
        mean_in = {t: emb_in[ids].float().mean(0) for t, ids in pieces.items()}
        mean_out = (
            {t: emb_out.weight[ids].float().mean(0) for t, ids in pieces.items()}
            if emb_out is not None
            else {}
        )

    added = [
        AddedToken(
            t,
            single_word=t.isalnum(),
            lstrip=False,
            rstrip=False,
            normalized=False,
            special=True,
        )
        for t in ACTION_TOKENS
    ]
    tok.add_special_tokens(
        {"extra_special_tokens": added}, replace_extra_special_tokens=False
    )

    if len(tok) != old_size:
        model.resize_token_embeddings(len(tok), mean_resizing=False)

    ids = {t: tok.convert_tokens_to_ids(t) for t in ACTION_TOKENS}
    with torch.no_grad():
        w_in = model.get_input_embeddings().weight
        w_out = model.get_output_embeddings()

        for t, i in ids.items():
            if i >= old_size:
                w_in[i].copy_(mean_in[t].to(w_in.dtype))
                if w_out is not None and w_out.weight.data_ptr() != w_in.data_ptr():
                    w_out.weight[i].copy_(mean_out[t].to(w_out.weight.dtype))

    return ids


def existing_action_token_ids(tokenizer) -> dict[str, int]:
    """Action tokens that are already single tokens, for models trained on the action format.

    Lumine's tokenizer has `<|action_start|>` etc. as added tokens and spells the
    rest (`LB`, `Caps`, ...) with ordinary sub-words; nothing is added or resized.
    """
    out = {}
    for t in ACTION_TOKENS:
        ids = tokenizer.encode(t, add_special_tokens=False)
        if len(ids) == 1:
            out[t] = ids[0]
    return out


def setup_action_tokens(name: str, processor, model) -> dict[str, int]:
    """Registers the action tokens if the registry model needs them; returns token -> id."""
    from train.models.registry import MODELS

    if MODELS[name].add_tokens:
        return add_action_tokens(processor, model)
    return existing_action_token_ids(processor.tokenizer)
