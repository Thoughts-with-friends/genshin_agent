"""Phase 0 spike: a few QLoRA steps on N-frame windows, recording peak VRAM.

Usage: python -m train.spike.qlora_smoke --model lfm3_vl --frames 4 --steps 20 --out outputs/spike/lfm3_vl
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from train.dataloaders.frames import iter_windows
from train.models.action_tokens import add_action_tokens
from train.models.registry import load_for_training

DATA = Path(os.environ.get("GENSHIN_DATA_DIR", "../Lumine/lumine-data"))
EXCLUDE = ("vision", "visual", "projector", "multi_modal", "mm_", "lm_head", "merger", "patch")


def language_linear_names(model) -> list[str]:
    """Full names of linear layers in the language model only (vision tower/projector frozen)."""
    import bitsandbytes as bnb

    names = []
    for name, mod in model.named_modules():
        if isinstance(mod, (torch.nn.Linear, bnb.nn.Linear4bit)) and not any(k in name for k in EXCLUDE):
            names.append(name)
    if not names:
        raise RuntimeError("no language-model linear layers found")
    return names


def embedding_name(model) -> str:
    emb = model.get_input_embeddings()
    return next(n for n, m in model.named_modules() if m is emb)


def build_example(processor, window, instruction: str = ""):
    """Chat-format one window; labels cover only the assistant action."""
    user = {"role": "user", "content": [{"type": "image", "image": im} for im in window.images]
            + [{"type": "text", "text": instruction}]}
    full = [user, {"role": "assistant", "content": [{"type": "text", "text": window.target_action}]}]
    # Native <think> is disabled: reasoning uses our own <|thought_start|> tokens (paper format),
    # so the prompt always ends with an empty <think></think> and labels start at the action.
    kw = dict(tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False)
    enc = processor.apply_chat_template(full, **kw)
    prompt = processor.apply_chat_template([user], add_generation_prompt=True, **kw)
    n = prompt["input_ids"].shape[1]
    if not torch.equal(enc["input_ids"][0, :n], prompt["input_ids"][0]):
        raise RuntimeError("chat template prompt is not a prefix of the full example")
    labels = enc["input_ids"].clone()
    labels[:, :n] = -100
    enc["labels"] = labels
    return enc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from bitsandbytes.optim import PagedAdamW8bit
    from peft import LoraConfig, get_peft_model

    model, processor = load_for_training(args.model, load_in_4bit=True)
    ids = add_action_tokens(processor, model)
    # transformers' enable_input_require_grads() also hooks vision embeddings, whose outputs
    # can be integer tensors (LFM3), so hook only the text input embeddings.
    model.get_input_embeddings().register_forward_hook(
        lambda _m, _i, out: out.requires_grad_(True) if out.is_floating_point() else out)
    # gradient_checkpointing_enable() and get_peft_model() call it again; make it a no-op.
    model.enable_input_require_grads = lambda: None
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=language_linear_names(model),
        trainable_token_indices={embedding_name(model).split(".")[-1]: sorted(ids.values())},
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    opt = PagedAdamW8bit([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    torch.cuda.reset_peak_memory_stats()
    losses = []
    windows = iter_windows(DATA, "train", n_frames=args.frames, limit=args.steps)
    model.train()
    t0 = time.time()
    for step, w in enumerate(windows):
        batch = {k: v.to(model.device) for k, v in build_example(processor, w).items()}
        loss = model(**batch).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        print(f"step {step} loss {losses[-1]:.4f} peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GB")

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out / "adapter")
    processor.save_pretrained(args.out / "processor")
    result = {
        "model": args.model, "frames": args.frames, "steps": len(losses),
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
        "loss_first": losses[0], "loss_last": losses[-1],
        "sec_per_step": (time.time() - t0) / len(losses),
        "action_token_ids": ids,
    }
    (args.out / "smoke.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
