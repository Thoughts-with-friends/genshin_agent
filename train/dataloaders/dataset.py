"""Training samples and chat encoding for action prediction.

A sample is N consecutive frames: the first N-1 are history (their actions
become user observations), the last is current (its action is the target,
optionally replaced by a teacher label for distillation).
"""

import hashlib
from pathlib import Path

import torch
from torch.utils.data import IterableDataset

from train.dataloaders.frames import iter_windows
from train.distill.labels import LabelStore, mix_target
from train.annotate.store import InstructionLabels, ThoughtLabels
from train.utils.render import build_messages, format_target


def unit(key: str) -> float:
    """Stable value in [0, 1) for a key, identical across epochs and restarts."""
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64


class ActionWindows(IterableDataset):
    """Streams samples from parquet shards (single worker; shards are read in order).

    Stage 2: frames inside an instruction segment (or with a recorded
    `instruction`) get the instruction for an `instruction_ratio` share; the
    rest stay autonomous so stage 1 behaviour is kept. The language (ja / en)
    is picked per frame.
    Stage 3: keyframes with a thought get the thought before the action. Other
    frames are kept for an `unlabeled_keep` share so thoughts are not drowned
    out; the model learns to think only sometimes.
    """

    def __init__(
        self,
        data_dir: Path | list[Path],
        split: str,
        n_frames: int,
        limit: int,
        teacher_labels: Path | None = None,
        teacher_ratio: float = 0.0,
        instruction_labels: list[Path] | None = None,
        instruction_ratio: float = 0.0,
        thought_labels: list[Path] | None = None,
        unlabeled_keep: float = 1.0,
    ):
        self.data_dir = [Path(d) for d in data_dir] if isinstance(data_dir, (list, tuple)) else Path(data_dir)
        self.split, self.n_frames, self.limit = split, n_frames, limit
        self.store = LabelStore(Path(teacher_labels)) if teacher_labels else None
        self.teacher_ratio = teacher_ratio
        self.instructions = InstructionLabels(instruction_labels) if instruction_labels else None
        self.instruction_ratio = instruction_ratio
        self.thoughts = ThoughtLabels(thought_labels) if thought_labels else None
        self.unlabeled_keep = unlabeled_keep

    def _instruction(self, w, idx: int) -> str:
        key = f"{w.session}:{idx}"
        if unit("ins:" + key) >= self.instruction_ratio:
            return ""
        if w.instruction:
            return w.instruction
        seg = self.instructions.get(w.session, idx) if self.instructions else None
        if seg is None:
            return ""
        return seg["ja"] if unit("lang:" + key) < 0.5 else seg["en"]

    def __iter__(self):
        keep = None
        if self.thoughts is not None:
            def keep(session: str, idx: int) -> bool:
                return (self.thoughts.get(session, idx) is not None
                        or unit(f"keep:{session}:{idx}") < self.unlabeled_keep)

        for w in iter_windows(self.data_dir, self.split, self.n_frames, self.limit, keep=keep):
            idx = w.frame_indices[-1]
            target = w.target_action

            if self.store is not None:
                target = mix_target(
                    self.store, w.session, idx, target, self.teacher_ratio
                )

            if self.thoughts is not None:
                thought = self.thoughts.get(w.session, idx)
                if thought:
                    target = format_target(target, thought)

            yield {
                "session": w.session,
                "frame_index": idx,
                "frames": list(w.images),
                "past_actions": list(w.actions[:-1]),
                "instruction": self._instruction(w, idx),
                "target": target,
            }


def encode(processor, sample: dict) -> dict:
    """Tokenizes one sample; labels cover only the assistant action.

    Native <think> is disabled: reasoning uses our own <|thought_start|> tokens
    (paper format), so the prompt ends with an empty <think></think>.
    """
    kw = dict(
        tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False
    )
    prompt_msgs = build_messages(
        sample["frames"], sample["past_actions"], sample["instruction"]
    )
    full_msgs = build_messages(
        sample["frames"],
        sample["past_actions"],
        sample["instruction"],
        sample["target"],
    )

    enc = processor.apply_chat_template(full_msgs, **kw)
    prompt = processor.apply_chat_template(
        prompt_msgs, add_generation_prompt=True, **kw
    )

    n = prompt["input_ids"].shape[1]
    if not torch.equal(enc["input_ids"][0, :n], prompt["input_ids"][0]):
        raise RuntimeError("chat template prompt is not a prefix of the full example")

    labels = enc["input_ids"].clone()
    labels[:, :n] = -100
    enc["labels"] = labels

    return dict(enc)
