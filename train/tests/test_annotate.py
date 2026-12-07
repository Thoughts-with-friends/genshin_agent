"""Stage 2/3 labels: rule drafts, label stores, dataset injection, thought layout."""

import json
from pathlib import Path

import pytest

from train.annotate.rules import frame_tag, label_run, load_taxonomy, merge_short, runs
from train.annotate.store import InstructionLabels, ThoughtLabels
from train.evaluate import parse_or_noop
from train.utils.render import format_target

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = json.loads((ROOT / "auto_play" / "tests" / "fixtures" / "thought.json").read_text(encoding="utf-8"))


def act(keys: str = "", absolute: bool = False, dx: int = 0) -> str:
    chunks = " ; ".join([keys] * 6)
    move = f"<use_absolute> 640 360 0" if absolute else f"{dx} 0 0"
    return f"<|action_start|>{move} ; {chunks}<|action_end|>"


def test_frame_tags():
    assert frame_tag(act(absolute=True)) == "screen"
    assert frame_tag(act("Esc", absolute=True)) == "menu"
    assert frame_tag(act("F", absolute=True)) == "dialogue"
    assert frame_tag(act("F")) == "interact"
    assert frame_tag(act("E")) == "combat"
    assert frame_tag(act("W")) == "explore"
    assert frame_tag(act(dx=10)) == "explore"
    assert frame_tag(act()) == "idle"


def test_short_runs_merge_into_previous():
    segs = merge_short(runs(["a"] * 30 + ["b"] * 3 + ["a"] * 30 + ["c"] * 30), min_len=25)
    assert segs == [[0, 62, "a"], [63, 92, "c"]]


def test_label_run_segments_and_thoughts():
    tax = load_taxonomy()
    actions = [act("W")] * 50 + [act("E")] * 50
    ins, ths = label_run("s", list(range(100, 200)), actions, tax)
    assert [r["category"] for r in ins] == ["explore", "combat"]
    assert ins[0]["start"] == 100 and ins[-1]["end"] == 199
    assert ins[0]["end"] + 1 == ins[1]["start"]
    assert ins[1]["ja"] in tax["categories"]["combat"]["instructions"]["ja"]
    assert len(ths) == 1 and ths[0]["frame_index"] == ins[1]["start"]
    assert ths[0]["thought"].startswith(tax["categories"]["explore"]["thought"]["done"])


def test_idle_is_not_labelled():
    ins, _ = label_run("s", list(range(60)), [act()] * 60, load_taxonomy())
    assert ins == []


def _jsonl(path: Path, rows) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def test_later_instruction_file_wins(tmp_path: Path):
    a = _jsonl(tmp_path / "a.jsonl", [{"session": "s", "start": 0, "end": 9, "ja": "A", "en": "A"}])
    b = _jsonl(tmp_path / "b.jsonl", [{"session": "s", "start": 5, "end": 6, "ja": "B", "en": "B"}])
    store = InstructionLabels([a, b])
    assert store.get("s", 2)["ja"] == "A"
    assert store.get("s", 5)["ja"] == "B"
    assert store.get("s", 10) is None and store.get("x", 1) is None


def test_thought_labels(tmp_path: Path):
    p = _jsonl(tmp_path / "t.jsonl", [{"session": "s", "frame_index": 3, "thought": "T"}])
    assert ThoughtLabels([p]).get("s", 3) == "T" and ThoughtLabels([p]).get("s", 4) is None


def test_thought_target_matches_rust_fixture():
    assert format_target(FIXTURE["action"], FIXTURE["thought"]) == FIXTURE["target"]
    assert format_target(FIXTURE["action"]) == FIXTURE["action"]


def test_evaluate_ignores_leading_thought():
    assert parse_or_noop(FIXTURE["target"])[1]


def _dataset_needs_data():
    from train.paths import DATA_DIR

    if not list((DATA_DIR / "data").glob("validation-*.parquet")):
        pytest.skip("dataset not downloaded")
    return DATA_DIR


def test_dataset_injects_instruction_and_thought(tmp_path: Path):
    from train.dataloaders.dataset import ActionWindows

    data = _dataset_needs_data()
    first = next(iter(ActionWindows(data, "validation", n_frames=2, limit=1)))
    s, i = first["session"], first["frame_index"]
    ins = _jsonl(tmp_path / "i.jsonl", [{"session": s, "start": i, "end": i, "ja": "敵を倒して", "en": "Defeat"}])
    th = _jsonl(tmp_path / "t.jsonl", [{"session": s, "frame_index": i, "thought": "考え"}])
    got = next(iter(ActionWindows(data, "validation", n_frames=2, limit=1, instruction_labels=[ins],
                                  instruction_ratio=1.0, thought_labels=[th], unlabeled_keep=0.0)))
    assert (got["session"], got["frame_index"]) == (s, i)
    assert got["instruction"] in ("敵を倒して", "Defeat")
    assert got["target"] == format_target(first["target"], "考え")
