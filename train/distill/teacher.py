"""Teacher models for distillation and the labeling CLI.

The Lumine 7B pretrain checkpoint was trained on single 1280x720 frames with
no text (Lumine `DataProcessor` stage 1: image -> action), so the teacher
prompt mirrors that exactly.

Usage:
    python -m train.distill.teacher --teacher lumine_7b --fetch --split train --limit 1000

Runs offline (not alongside the game): 7B in 4-bit needs about 5 GB VRAM;
layers that do not fit are offloaded to CPU RAM.
"""

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from train.dataloaders.frames import iter_windows
from train.distill.labels import LabelStore

DATA = Path(os.environ.get("GENSHIN_DATA_DIR", "../Lumine/lumine-data"))
ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TeacherSpec:
    repo: str
    revision: str | None
    image_size: tuple[int, int]


TEACHERS = {
    "lumine_7b": TeacherSpec("koboshchan/Lumine-Agent-Pretrain-VL-7B",
                              "f5eb71bddbe627f0b2b7f7edc310c91ce87bdcce", (1280, 720)),
}


def teacher_messages(frame: Image.Image, size: tuple[int, int] = (1280, 720)) -> list[dict]:
    """Single user turn with one frame and no text, as in the teacher's pretraining."""
    img = frame if frame.size == size else frame.resize(size, Image.BILINEAR)
    return [{"role": "user", "content": [{"type": "image", "image": img}]}]


def teacher_dir(name: str) -> Path:
    """Local copy under data/models (kept on the project drive, not the HF cache)."""
    return ROOT / "data" / "models" / name


def fetch_teacher(name: str) -> Path:
    """Downloads the pinned teacher snapshot into `teacher_dir(name)` (resumable)."""
    from huggingface_hub import snapshot_download

    spec = TEACHERS[name]
    path = teacher_dir(name)
    snapshot_download(spec.repo, revision=spec.revision, local_dir=path)
    return path


def load_teacher(name: str, gpu_gb: float):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    path = teacher_dir(name)
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"{path} missing; run with --fetch first")
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16,
                               llm_int8_enable_fp32_cpu_offload=True)
    model = AutoModelForImageTextToText.from_pretrained(
        path, quantization_config=quant, device_map="auto",
        max_memory={0: f"{gpu_gb}GiB", "cpu": "12GiB"}, torch_dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(path)
    return model.eval(), processor


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="lumine_7b", choices=sorted(TEACHERS))
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--gpu-gb", type=float, default=5.0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fetch", action="store_true", help="download the teacher first")
    args = ap.parse_args()
    if args.fetch:
        print(f"teacher at {fetch_teacher(args.teacher)}", flush=True)

    out = args.out or ROOT / "outputs" / "distill" / args.teacher / f"{args.split}.jsonl"
    store = LabelStore(out)
    model, processor = load_teacher(args.teacher, args.gpu_gb)
    size = TEACHERS[args.teacher].image_size
    done = valid = 0
    for w in iter_windows(DATA, args.split, n_frames=1, limit=args.limit):
        idx = w.frame_indices[-1]
        if store.has(w.session, idx):
            continue
        batch = processor.apply_chat_template(
            teacher_messages(w.images[-1], size), add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            ids = model.generate(**batch, max_new_tokens=64, do_sample=False)
        text = processor.decode(ids[0, batch["input_ids"].shape[1]:], skip_special_tokens=False)
        text = text.split("<|im_end|>")[0]
        valid += store.add(w.session, idx, text)
        done += 1
        if done % 50 == 0:
            print(f"{done} labeled, valid {valid / done:.1%}", flush=True)
    print(f"done: {done} new labels, valid {valid}/{done} -> {out}")


if __name__ == "__main__":
    main()
