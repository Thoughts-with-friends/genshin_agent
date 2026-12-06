"""Model registry: VLMs that can be fine-tuned (and, for students, exported to GGUF)."""

from dataclasses import dataclass

from train.paths import MODELS_DIR  # also sets cache dirs and disables Hub kernels


@dataclass(frozen=True)
class ModelSpec:
    hf_id: str
    revision: str | None
    trust_remote_code: bool
    mmproj_repo: str | None
    mmproj_file: str | None
    # Subdirectory of MODELS_DIR used instead of the Hub when it holds a config.json
    # (for example a checkpoint resharded with train.tools.reshard_safetensors).
    local_dir: str | None = None
    # Register the action tokens as new special tokens. Off for models already trained
    # on the action format, whose learned tokenization must not change.
    add_tokens: bool = True
    # GGUF export for auto_play. Off when the model cannot run next to the game.
    exportable: bool = True
    # 4-bit loading for a 7B on a 6 GB GPU: quantize lm_head too and keep the frozen input
    # embedding in CPU RAM (bitsandbytes 4-bit layers cannot be CPU-offloaded).
    low_vram: bool = False

    def source(self) -> tuple[str, str | None]:
        """(path or Hub id, revision) to load from; a local copy wins."""
        if self.local_dir and (MODELS_DIR / self.local_dir / "config.json").exists():
            return str(MODELS_DIR / self.local_dir), None
        return self.hf_id, self.revision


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
    # Lumine stage-1 pretrain (Qwen2-VL-7B). Already speaks the action format, so tuning
    # continues from it. Too large to run next to the game on 6 GB: it is tuned to be a
    # better teacher for train.distill.teacher, not exported.
    "lumine_7b": ModelSpec(
        hf_id="koboshchan/Lumine-Agent-Pretrain-VL-7B",
        revision="f5eb71bddbe627f0b2b7f7edc310c91ce87bdcce",
        trust_remote_code=False,
        mmproj_repo=None,
        mmproj_file=None,
        local_dir="lumine_7b",
        add_tokens=False,
        exportable=False,
        low_vram=True,
    ),
}


def cpu_embedding(emb):
    """Frozen input embedding kept in CPU RAM: looks rows up on the CPU, returns them on the GPU.

    Saves ~1 GB of VRAM for a 152k x 3584 vocabulary. Only for models whose
    embedding is not trained (no new tokens).
    """
    import torch

    class CpuEmbedding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # A plain attribute, not a parameter or buffer, so `.to(cuda)` leaves it alone.
            self.cpu_weight = emb.weight.detach().to("cpu")
            self.padding_idx = emb.padding_idx
            self.num_embeddings, self.embedding_dim = self.cpu_weight.shape

        def forward(self, ids):
            rows = torch.nn.functional.embedding(ids.cpu(), self.cpu_weight, self.padding_idx)
            return rows.to(ids.device)

    return CpuEmbedding()


def load_for_training(name: str, *, load_in_4bit: bool = True):
    """Load (model, processor). 4-bit NF4 with bf16 compute for QLoRA, or plain bf16."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    spec = MODELS[name]
    src, revision = spec.source()
    kw = dict(revision=revision, trust_remote_code=spec.trust_remote_code)
    processor = AutoProcessor.from_pretrained(src, **kw)
    if load_in_4bit:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16,
                                   bnb_4bit_use_double_quant=True,
                                   # [] quantizes every linear, lm_head included; None keeps the default skips.
                                   llm_int8_skip_modules=[] if spec.low_vram else None)
        model = AutoModelForImageTextToText.from_pretrained(
            src, quantization_config=quant, dtype=torch.bfloat16, device_map={"": 0}, **kw)
        if spec.low_vram:
            model.set_input_embeddings(cpu_embedding(model.get_input_embeddings()))
            torch.cuda.empty_cache()
    else:
        model = AutoModelForImageTextToText.from_pretrained(src, dtype=torch.bfloat16, **kw)
    return model, processor
