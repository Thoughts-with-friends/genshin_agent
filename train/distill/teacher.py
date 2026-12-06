"""Teacher models for distillation and the labeling CLI.

The Lumine 7B pretrain checkpoint was trained on single 1280x720 frames with
no text (Lumine `DataProcessor` stage 1: image -> action), so the teacher
prompt mirrors that exactly.

Usage:
    python -m train.distill.teacher --teacher lumine_7b --fetch --split train --limit 1000
    # Teacher tuned with train.train (model_name lumine_7b): pass the adapter folder.
    python -m train.distill.teacher --adapter outputs/train_runs/<name>/version_0/final

With `--adapter`, the prompt is the one the adapter was trained on (history
frames and actions from `build_messages`, dataset frame size, the run's
`data.n_frames`), not the single 1280x720 frame of the original pretraining.

Runs offline (not alongside the game). The teacher loads through the model
registry (`lumine_7b`, `low_vram`): 4-bit including lm_head, input embedding in
CPU RAM, so the whole 7B sits in about 5 GB of VRAM with no CPU offload
(bitsandbytes 4-bit layers cannot be offloaded).
"""

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from train.dataloaders.frames import iter_windows
from train.distill.labels import LabelStore, normalize_teacher_output
from train.utils.render import build_messages
from train.web_ui.jobs import stop_requested

from train.paths import DATA_DIR as DATA, MODELS_DIR  # noqa: E402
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
    """Local copy under train.paths.MODELS_DIR (off the system drive)."""
    return MODELS_DIR / name


def fetch_teacher(name: str) -> Path:
    """Downloads the pinned teacher snapshot into `teacher_dir(name)` (resumable)."""
    from huggingface_hub import snapshot_download

    spec = TEACHERS[name]
    path = teacher_dir(name)
    snapshot_download(spec.repo, revision=spec.revision, local_dir=path)
    return path


def adapter_frames(adapter: Path) -> int:
    """History length N the adapter was trained with (LightningCLI `config.yaml` of the run)."""
    import yaml

    cfg = adapter.parent / "config.yaml"
    if not cfg.exists():
        return 1
    return int(yaml.safe_load(cfg.read_text(encoding="utf-8")).get("data", {}).get("n_frames", 1))


def load_teacher(name: str, adapter: Path | None = None):
    from train.models.registry import load_for_training

    path = teacher_dir(name)
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"{path} missing; run with --fetch first")
    model, processor = load_for_training(name, load_in_4bit=True)
    if adapter is not None:
        import json

        from peft import PeftModel

        trained = json.loads((adapter / "smoke.json").read_text())["model"]
        if trained != name:
            raise ValueError(f"adapter was trained on {trained}, not teacher {name}")
        model = PeftModel.from_pretrained(model, adapter / "adapter")
    return model.eval(), processor


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="lumine_7b", choices=sorted(TEACHERS))
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fetch", action="store_true", help="download the teacher first")
    ap.add_argument("--adapter", type=Path, default=None,
                    help="tuned teacher: adapter folder from train.train (<run>/final)")
    args = ap.parse_args()
    if args.fetch:
        print(f"teacher at {fetch_teacher(args.teacher)}", flush=True)

    tag = args.teacher
    if args.adapter:
        run = args.adapter.resolve()
        tag = f"{args.teacher}-{run.parent.parent.name}-{run.parent.name}-{run.name}"
    out = args.out or ROOT / "outputs" / "distill" / tag / f"{args.split}.jsonl"
    store = LabelStore(out)
    model, processor = load_teacher(args.teacher, args.adapter)
    size = TEACHERS[args.teacher].image_size
    n_frames = adapter_frames(args.adapter) if args.adapter else 1
    done = valid = 0
    for w in iter_windows(DATA, args.split, n_frames=n_frames, limit=args.limit):
        if stop_requested():
            print("stop requested", flush=True)
            break
        idx = w.frame_indices[-1]
        if store.has(w.session, idx):
            continue
        msgs = (build_messages(list(w.images), list(w.actions[:-1])) if args.adapter
                else teacher_messages(w.images[-1], size))
        batch = processor.apply_chat_template(
            msgs, add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            ids = model.generate(**batch, max_new_tokens=64, do_sample=False)
        text = processor.decode(ids[0, batch["input_ids"].shape[1]:], skip_special_tokens=False)
        text = normalize_teacher_output(text.split("<|im_end|>")[0])
        valid += store.add(w.session, idx, text)
        done += 1
        if done % 50 == 0:
            print(f"{done} labeled, valid {valid / done:.1%}", flush=True)
    print(f"done: {done} new labels, valid {valid}/{done} -> {out}")


if __name__ == "__main__":
    main()
