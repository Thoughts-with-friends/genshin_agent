"""Consecutive-frame windows never cross sessions or frame gaps."""

import os
from pathlib import Path

from train.dataloaders.frames import iter_windows
from train.utils.action import parse_action

DATA = Path(os.environ.get("GENSHIN_DATA_DIR", Path(__file__).resolve().parents[3] / "Lumine" / "lumine-data"))


def test_windows_consecutive_same_session():
    wins = list(iter_windows(DATA, "validation", n_frames=4, limit=30))
    assert len(wins) == 30
    for w in wins:
        assert len(w.images) == 4 and len(w.frame_indices) == 4
        assert list(w.frame_indices) == list(range(w.frame_indices[0], w.frame_indices[0] + 4))
        for im in w.images:
            assert im.size == (640, 360) and im.mode == "RGB"
        parse_action(w.target_action)


def test_window_never_spans_sessions():
    # limit large enough to cross at least one shard / session boundary
    sessions = {}
    for w in iter_windows(DATA, "validation", n_frames=8, limit=2000, decode=False):
        assert list(w.frame_indices) == list(range(w.frame_indices[0], w.frame_indices[0] + 8))
        sessions.setdefault(w.session, []).append(w.frame_indices)
    assert len(sessions) >= 2


def test_window_carries_every_frame_action():
    for w in iter_windows(DATA, "validation", n_frames=3, limit=5, decode=False):
        assert len(w.actions) == 3 and w.actions[-1] == w.target_action
