from pathlib import Path

from PIL import Image

from train.distill.labels import LabelStore, mix_target
from train.distill.teacher import TEACHERS, teacher_messages

GOOD = "<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>"


def test_teacher_registry_pins_lumine_7b():
    t = TEACHERS["lumine_7b"]
    assert t.repo == "koboshchan/Lumine-Agent-Pretrain-VL-7B"
    assert t.image_size == (1280, 720)


def test_teacher_prompt_is_single_image_without_text():
    msgs = teacher_messages(Image.new("RGB", (640, 360)))
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    assert [c["type"] for c in msgs[0]["content"]] == ["image"]
    assert msgs[0]["content"][0]["image"].size == (1280, 720)


def test_label_store_resumes_and_flags_invalid(tmp_path: Path):
    store = LabelStore(tmp_path / "train.jsonl")
    store.add("s1", 3, GOOD)
    store.add("s1", 4, "garbage")
    again = LabelStore(tmp_path / "train.jsonl")
    assert again.has("s1", 3) and again.has("s1", 4) and not again.has("s1", 5)
    assert again.get("s1", 3) == GOOD
    assert again.get("s1", 4) is None  # invalid teacher output is never used as a target


def test_mix_target_is_deterministic_and_respects_ratio(tmp_path: Path):
    store = LabelStore(tmp_path / "l.jsonl")
    store.add("s", 1, GOOD)
    gt = "<|action_start|>0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>"
    assert mix_target(store, "s", 1, gt, ratio=0.0) == gt
    assert mix_target(store, "s", 1, gt, ratio=1.0) == GOOD
    assert mix_target(store, "s", 2, gt, ratio=1.0) == gt  # no label -> ground truth
    picks = {mix_target(store, "s", 1, gt, ratio=0.5) for _ in range(5)}
    assert len(picks) == 1


def test_normalize_teacher_output():
    from train.distill.labels import normalize_teacher_output

    fixed = normalize_teacher_output("<|action_end|>0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>")
    assert fixed == "<|action_start|>0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>"
    ok = "<|action_start|>1 2 0 ; W ; W ; W ; W ; W ; W<|action_end|>"
    assert normalize_teacher_output(ok) == ok
    assert normalize_teacher_output("<|action_end|>junk") == "<|action_end|>junk"
