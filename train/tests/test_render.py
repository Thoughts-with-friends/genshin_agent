from PIL import Image

from train.utils.render import SYSTEM, build_messages

A1 = "<|action_start|>0 0 0 ; W ; W ; W ; W ; W ; W<|action_end|>"
A2 = "<|action_start|>5 0 0 ; LB ;  ;  ;  ;  ; <|action_end|>"


def img():
    return Image.new("RGB", (640, 360))


def test_history_frames_carry_previous_actions_and_current_is_last():
    msgs = build_messages([img(), img(), img()], [A1, A2], instruction="")
    assert msgs[0] == {"role": "system", "content": SYSTEM}
    kinds = [(m["role"], m["content"] if isinstance(m["content"], str) else "IMG") for m in msgs[1:]]
    assert kinds == [
        ("user", "IMG"), ("user", f"Previous action: {A1}"),
        ("user", "IMG"), ("user", f"Previous action: {A2}"),
        ("user", "IMG"),
    ]


def test_instruction_follows_current_frame_and_target_is_assistant():
    msgs = build_messages([img()], [], instruction="Open the chest", target=A1)
    assert msgs[-2]["content"][-1] == {"type": "text", "text": "Instruction: Open the chest"}
    assert msgs[-1] == {"role": "assistant", "content": A1}


def test_openai_messages_match_rust_golden_file():
    """`auto_play/tests/prompt.rs` checks the Rust prompt against the same file."""
    import json
    from pathlib import Path

    from train.utils.render import to_openai_messages

    path = Path(__file__).resolve().parents[2] / "auto_play" / "tests" / "fixtures" / "prompt.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    assert len(cases) >= 3
    for c in cases:
        frames = [img() for _ in range(c["frames"])]
        url = {id(f): f"IMAGE_{i}" for i, f in enumerate(frames)}
        msgs = build_messages(frames, c["past_actions"], c["instruction"])
        assert to_openai_messages(msgs, lambda im: url[id(im)]) == c["messages"]


def test_history_and_actions_must_align():
    import pytest

    with pytest.raises(ValueError):
        build_messages([img(), img()], [], instruction="")
