"""QLoRA setup shared by the smoke spike and the Lightning trainer.

LoRA on language-model linears only; vision tower and projector stay frozen so
the official mmproj GGUF still matches. New action-token rows are trained via
PEFT `trainable_token_indices`.
"""

import torch

from train.models.action_tokens import setup_action_tokens
from train.models.registry import MODELS, load_for_training

EXCLUDE = ("vision", "visual", "projector", "multi_modal", "mm_", "lm_head", "merger", "patch")


def language_linear_names(model) -> list[str]:
    """Full names of linear layers in the language model only."""
    import bitsandbytes as bnb

    names = [n for n, m in model.named_modules()
             if isinstance(m, (torch.nn.Linear, bnb.nn.Linear4bit)) and not any(k in n for k in EXCLUDE)]
    if not names:
        raise RuntimeError("no language-model linear layers found")
    return names


def embedding_name(model) -> str:
    emb = model.get_input_embeddings()
    return next(n for n, m in model.named_modules() if m is emb)


def prepare_qlora(name: str, r: int = 16, alpha: int = 32, adapter: str | None = None):
    """Returns (peft_model, processor, action_token_ids). `adapter` resumes saved LoRA weights."""
    from peft import LoraConfig, PeftModel, get_peft_model

    model, processor = load_for_training(name, load_in_4bit=True)
    ids = setup_action_tokens(name, processor, model)
    # transformers' enable_input_require_grads() also hooks vision embeddings, whose outputs
    # can be integer tensors (LFM3), so hook only the text input embeddings.
    model.get_input_embeddings().register_forward_hook(
        lambda _m, _i, out: out.requires_grad_(True) if out.is_floating_point() else out)
    # gradient_checkpointing_enable() and PEFT call it again; make it a no-op.
    model.enable_input_require_grads = lambda: None
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    else:
        # New token rows are trained; models that already know the tokens keep their embeddings.
        extra = ({"trainable_token_indices": {embedding_name(model).split(".")[-1]: sorted(ids.values())}}
                 if MODELS[name].add_tokens else {})
        config = LoraConfig(
            r=r, lora_alpha=alpha, lora_dropout=0.0,
            target_modules=language_linear_names(model), **extra,
        )
        model = get_peft_model(model, config)
    return model, processor, ids
