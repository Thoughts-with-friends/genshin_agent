"""Convert a merged HF model to a quantized GGUF checkpoint for auto_play.

Usage: python -m train.export.to_gguf --model lfm3_vl --merged DIR --name spike-lfm3_vl [--quant Q4_K_M]
Writes checkpoints/<name>/{model.gguf, mmproj.gguf, manifest.json}.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from train.export.manifest import MMPROJ_FILE, MODEL_FILE, write_manifest
from train.models.action_tokens import ACTION_TOKENS
from train.models.registry import MODELS

ROOT = Path(__file__).resolve().parents[2]
CONVERT = ROOT / "tools" / "llama.cpp-src" / "convert_hf_to_gguf.py"
QUANTIZE = ROOT / "tools" / "llama.cpp" / "llama-quantize.exe"
SPEC_VERSION = "0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--merged", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--quant", default="Q4_K_M")
    ap.add_argument("--frames", type=int, default=4)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    spec = MODELS[args.model]
    if not spec.exportable:
        raise SystemExit(f"{args.model} is not exportable to GGUF (see train/models/registry.py)")
    out = ROOT / "checkpoints" / args.name
    out.mkdir(parents=True, exist_ok=True)
    full = out / "model-bf16.gguf"
    subprocess.run([sys.executable, str(CONVERT), str(args.merged), "--outtype", "bf16",
                    "--outfile", str(full)], check=True)
    subprocess.run([str(QUANTIZE), str(full), str(out / MODEL_FILE), args.quant], check=True)
    full.unlink()
    shutil.copyfile(hf_hub_download(spec.mmproj_repo, spec.mmproj_file), out / MMPROJ_FILE)

    tok = AutoTokenizer.from_pretrained(args.merged, trust_remote_code=spec.trust_remote_code)
    ids = {t: tok.convert_tokens_to_ids(t) for t in ACTION_TOKENS}
    write_manifest(out / "manifest.json", model=args.model, base=spec.hf_id, revision=spec.revision,
                   quant=args.quant, frames=args.frames, image_size=(640, 360),
                   spec_version=SPEC_VERSION, action_token_ids=ids)
    print(json.dumps({"checkpoint": str(out)}))


if __name__ == "__main__":
    main()
