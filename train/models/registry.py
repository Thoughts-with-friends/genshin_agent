"""Model registry: base VLMs that can be fine-tuned and exported to GGUF."""

import os

# Hub kernels are fetched over the network at first forward; rate limits (HTTP 429) abort
# training and make runs non-reproducible. Use the built-in PyTorch paths instead.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    hf_id: str
    revision: str | None
    trust_remote_code: bool
    mmproj_repo: str
    mmproj_file: str


MODELS: dict[str, ModelSpec] = {
    "lfm3_vl": ModelSpec(
        hf_id="LiquidAI/LFM3-VL-2B",
        revision="23387beda43c60310348e83e25f78f33c3140d3a",
        trust_remote_code=True,
        mmproj_repo="LiquidAI/LFM3-VL-2B-GGUF",
        mmproj_file="mmproj-LFM3-VL-2B-Q8_0.gguf",
    ),
    "qwen3_5": ModelSpec(
        hf_id="Qwen/Qwen3.5-0.8B",
        revision=None,
        trust_remote_code=False,
        mmproj_repo="ggml-org/Qwen3.5-0.8B-GGUF",
        mmproj_file="mmproj-Qwen3.5-0.8B-Q8_0.gguf",
    ),
}


def load_for_training(name: str, *, load_in_4bit: bool = True):
    """Load (model, processor). 4-bit NF4 with bf16 compute for QLoRA, or plain bf16."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    spec = MODELS[name]
    kw = dict(revision=spec.revision, trust_remote_code=spec.trust_remote_code)
    processor = AutoProcessor.from_pretrained(spec.hf_id, **kw)
    if load_in_4bit:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16,
                                   bnb_4bit_use_double_quant=True)
        model = AutoModelForImageTextToText.from_pretrained(
            spec.hf_id, quantization_config=quant, dtype=torch.bfloat16, device_map={"": 0}, **kw)
    else:
        model = AutoModelForImageTextToText.from_pretrained(spec.hf_id, dtype=torch.bfloat16, **kw)
    return model, processor
