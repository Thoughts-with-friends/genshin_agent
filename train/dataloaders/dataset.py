"""Training samples and chat encoding for action prediction.

A sample is N consecutive frames: the first N-1 are history (their actions
become user observations), the last is current (its action is the target,
optionally replaced by a teacher label for distillation).
"""

from pathlib import Path

import torch
from torch.utils.data import IterableDataset

from train.dataloaders.frames import iter_windows
from train.distill.labels import LabelStore, mix_target
from train.utils.render import build_messages


class ActionWindows(IterableDataset):
    """Streams samples from parquet shards (single worker; shards are read in order)."""

    def __init__(
        self,
        data_dir: Path,
        split: str,
        n_frames: int,
        limit: int,
        teacher_labels: Path | None = None,
        teacher_ratio: float = 0.0,
    ):
        self.data_dir, self.split, self.n_frames, self.limit = (
            Path(data_dir),
            split,
            n_frames,
            limit,
        )
        self.store = LabelStore(Path(teacher_labels)) if teacher_labels else None
        self.teacher_ratio = teacher_ratio

    def __iter__(self):
        for w in iter_windows(self.data_dir, self.split, self.n_frames, self.limit):
            idx = w.frame_indices[-1]
            target = w.target_action

            if self.store is not None:
                target = mix_target(
                    self.store, w.session, idx, target, self.teacher_ratio
                )

            yield {
                "session": w.session,
                "frame_index": idx,
                "frames": list(w.images),
                "past_actions": list(w.actions[:-1]),
                "instruction": "",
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
