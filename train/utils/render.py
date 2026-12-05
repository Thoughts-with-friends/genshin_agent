"""Prompt layout shared by training and inference (spec/prompt_format.md).

Mirrors Lumine's trainer: a fixed system line, then each history frame
followed by its action as a *user observation* (never supervised), then the
current frame, an optional instruction, and the assistant action target.
The Rust runner (`auto_play/src/backend/llama_server.rs`) must build the
same message sequence.
"""

from PIL import Image

SYSTEM = "Predict the next game input. Reply with only the action string."


def build_messages(
    frames: list[Image.Image],
    past_actions: list[str],
    instruction: str = "",
    target: str | None = None,
) -> list[dict]:
    """Chat messages for one step; `frames` are oldest first, the last is current.

    `past_actions[i]` is the action taken at `frames[i]`, so there must be
    exactly one fewer action than frames.
    """
    if not frames or len(past_actions) != len(frames) - 1:
        raise ValueError(f"{len(frames)} frames need {len(frames) - 1} past actions, got {len(past_actions)}")
    msgs: list[dict] = [{"role": "system", "content": SYSTEM}]
    for frame, action in zip(frames[:-1], past_actions):
        msgs.append({"role": "user", "content": [{"type": "image", "image": frame}]})
        msgs.append({"role": "user", "content": f"Previous action: {action}"})
    current = [{"type": "image", "image": frames[-1]}]
    if instruction:
        current.append({"type": "text", "text": f"Instruction: {instruction}"})
    msgs.append({"role": "user", "content": current})
    if target is not None:
        msgs.append({"role": "assistant", "content": target})
    return msgs
