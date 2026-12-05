"""checkpoints/<name>/manifest.json: everything auto_play needs to drive a model."""

import json
from pathlib import Path

MODEL_FILE = "model.gguf"
MMPROJ_FILE = "mmproj.gguf"


def write_manifest(path: Path, *, model: str, base: str, revision: str | None, quant: str,
                   frames: int, image_size: tuple[int, int], spec_version: str,
                   action_token_ids: dict[str, int]) -> None:
    data = {
        "model": model, "base": base, "revision": revision, "quant": quant,
        "frames": frames, "image_size": list(image_size), "spec_version": spec_version,
        "action_token_ids": action_token_ids,
        "model_file": MODEL_FILE, "mmproj_file": MMPROJ_FILE,
    }
    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
