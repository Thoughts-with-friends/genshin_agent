"""Teacher pseudo-label store and target mixing for sequence-level distillation.

Teacher and student use different tokenizers (Qwen2-VL vs LFM3/Qwen3.5), so
logit distillation is not possible; the student learns from the teacher's
decoded action strings instead.
"""

import hashlib
import json
from pathlib import Path

from train.utils.action import parse_action


class LabelStore:
    """Append-only JSONL of teacher actions keyed by (session, frame_index); resumable."""

    def __init__(self, path: Path):
        self.path = path
        self._rows: dict[tuple[str, int], str | None] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self._rows[(r["session"], r["frame_index"])] = r["action"] if r["valid"] else None

    def has(self, session: str, frame_index: int) -> bool:
        return (session, frame_index) in self._rows

    def get(self, session: str, frame_index: int) -> str | None:
        """Valid teacher action, or None if missing or unparseable."""
        return self._rows.get((session, frame_index))

    def add(self, session: str, frame_index: int, raw: str) -> bool:
        """Records one teacher output; returns whether it parsed as an action."""
        text = raw.strip()
        try:
            parse_action(text)
            valid = True
        except ValueError:
            valid = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"session": session, "frame_index": frame_index,
                                "action": text, "valid": valid}) + "\n")
        self._rows[(session, frame_index)] = text if valid else None
        return valid


def normalize_teacher_output(text: str) -> str:
    """Repairs the Lumine pretrain checkpoint's most common slip.

    It often opens the action with `<|action_end|>` instead of `<|action_start|>`
    (18 of 20 frames in a trial) while the rest of the string is well formed.
    Only that leading token is replaced; anything else is left for the parser.
    """
    text = text.strip()
    if text.startswith("<|action_end|>") and text.count("<|action_end|>") == 2:
        return "<|action_start|>" + text[len("<|action_end|>"):]
    return text


def mix_target(store: LabelStore, session: str, frame_index: int, ground_truth: str, ratio: float) -> str:
    """Chooses the teacher label for a stable `ratio` share of frames, else ground truth.

    The choice is a hash of the frame key, so it is identical across epochs,
    workers and restarts.
    """
    teacher = store.get(session, frame_index)
    if teacher is None:
        return ground_truth
    h = int.from_bytes(hashlib.sha256(f"{session}:{frame_index}".encode()).digest()[:8], "big")
    return teacher if h / 2**64 < ratio else ground_truth
