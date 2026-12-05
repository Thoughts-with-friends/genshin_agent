"""Training samples: history actions align with frames; teacher labels mix in."""

import os
from pathlib import Path

from train.dataloaders.dataset import ActionWindows
from train.distill.labels import LabelStore

DATA = Path(os.environ.get("GENSHIN_DATA_DIR", Path(__file__).resolve().parents[3] / "Lumine" / "lumine-data"))
GOOD = "<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>"


def test_samples_have_history_actions_and_ground_truth_target():
    s = next(iter(ActionWindows(DATA, "validation", n_frames=3, limit=1)))
    assert len(s["frames"]) == 3 and len(s["past_actions"]) == 2
    assert s["target"].startswith("<|action_start|>") and s["instruction"] == ""


def test_teacher_label_replaces_target_at_ratio_one(tmp_path: Path):
    first = next(iter(ActionWindows(DATA, "validation", n_frames=2, limit=1)))
    store = LabelStore(tmp_path / "t.jsonl")
    store.add(first["session"], first["frame_index"], GOOD)
    s = next(iter(ActionWindows(DATA, "validation", n_frames=2, limit=1,
                                teacher_labels=tmp_path / "t.jsonl", teacher_ratio=1.0)))
    assert s["target"] == GOOD
