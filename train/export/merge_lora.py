"""Merge a spike/stage LoRA adapter into the bf16 base model (CPU).

Usage: python -m train.export.merge_lora --model lfm3_vl --run outputs/spike/lfm3_vl --out outputs/spike/lfm3_vl/merged
"""

import argparse
import json
from pathlib import Path

from train.models.action_tokens import setup_action_tokens
from train.models.registry import MODELS, load_for_training


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoProcessor

    if not MODELS[args.model].exportable:
        raise SystemExit(f"{args.model} is not exportable (merging needs the bf16 base in RAM)")
    model, _ = load_for_training(args.model, load_in_4bit=False)
    processor = AutoProcessor.from_pretrained(args.run / "processor", trust_remote_code=MODELS[args.model].trust_remote_code)
    ids = setup_action_tokens(args.model, processor, model)  # idempotent on the saved tokenizer: same ids
    expected = json.loads((args.run / "smoke.json").read_text())["action_token_ids"]
    if ids != expected:
        raise RuntimeError(f"action token ids differ from training run: {ids} vs {expected}")
    model = PeftModel.from_pretrained(model, args.run / "adapter").merge_and_unload()
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True)
    processor.save_pretrained(args.out)
    print(f"merged -> {args.out}")


if __name__ == "__main__":
    main()
