"""Turns the player's own input into dataset action strings.

The format follows `genshinPlayData2` and Lumine's DataProcessor:

- Each frame is paired with the input in the 200 ms that *follow* it, split
  into six chunks of about 33 ms.
- Camera mode: summed raw mouse motion, rounded to multiples of 5 (dX) and
  4 (dY), clamped to ±995 / ±996. Wheel: raw delta / 120, clamped to ±5.
- Menu mode (cursor visible): `<use_absolute> X Y`, the cursor position at the
  end of the window in 1280x720 space.
- A chunk lists every key held at any time during it (held at its start or
  pressed within it), so short taps are kept. At most four keys per chunk.

Only keys of the action vocabulary are recorded (the names the Rust runner
can press, `auto_play/src/input.rs`); anything else is dropped.

Pure Python, no Windows calls, so it is unit-tested anywhere.
"""

from dataclasses import dataclass

STEP_MS = 200
N_CHUNKS = 6
MAX_KEYS = 4
ABS_W, ABS_H = 1280, 720

_DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_FKEYS = ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve"]
_NAMED = {
    0x1B: "Esc", 0x09: "Tab", 0x14: "Caps", 0x10: "Shift", 0xA0: "Shift", 0xA1: "Shift",
    0x11: "Ctrl", 0xA2: "Ctrl", 0xA3: "Ctrl", 0x12: "Alt", 0xA4: "Alt", 0xA5: "Alt",
    0x20: "Space", 0x08: "Back", 0x0D: "Enter", 0x25: "Left", 0x26: "Up", 0x27: "Right", 0x28: "Down",
}
MOUSE_KEYS = ("LB", "RB", "MB")


def key_name(vk: int) -> str | None:
    """Action token name of a Windows virtual-key code, or None if not recorded."""
    if vk in _NAMED:
        return _NAMED[vk]
    if 0x30 <= vk <= 0x39:
        return _DIGITS[vk - 0x30]
    if 0x41 <= vk <= 0x5A:
        return chr(vk)
    if 0x70 <= vk <= 0x7B:
        return _FKEYS[vk - 0x70]
    return None


@dataclass(frozen=True)
class Rect:
    """Game client area in screen pixels."""

    left: int
    top: int
    width: int
    height: int


# Events: (ms since window start, kind, value)
#   ("down", name) / ("up", name)   key or mouse button by token name
#   ("move", (dx, dy))              raw relative mouse motion
#   ("wheel", delta)                raw wheel delta (120 per notch)


def build_action(held: set[str], events: list[tuple[float, str, object]],
                 cursor: tuple[int, int] | None, rect: Rect) -> str:
    """One action string for a 200 ms window.

    `held` (key names down at the window start) is updated in place to the
    state at the window end. `cursor` is the visible cursor's screen position
    at the window end, or None when hidden (camera mode).
    """
    dx = dy = wheel = 0
    chunks: list[list[str]] = []
    i_ev = 0
    for c in range(N_CHUNKS):
        end = (c + 1) * STEP_MS / N_CHUNKS
        during = set(held)
        while i_ev < len(events) and (events[i_ev][0] < end or c == N_CHUNKS - 1):
            _, kind, value = events[i_ev]
            i_ev += 1
            if kind == "down":
                held.add(value)
                during.add(value)
            elif kind == "up":
                held.discard(value)
            elif kind == "move":
                dx += value[0]
                dy += value[1]
            elif kind == "wheel":
                wheel += value
        chunks.append(sorted(during)[:MAX_KEYS])

    def snap(v: int, step: int, lim: int) -> int:
        return max(-lim, min(lim, int(round(v / step)) * step))

    z = max(-5, min(5, int(round(wheel / 120))))
    if cursor is not None and rect.width > 0 and rect.height > 0:
        x = min(ABS_W - 1, max(0, (cursor[0] - rect.left) * ABS_W // rect.width))
        y = min(ABS_H - 1, max(0, (cursor[1] - rect.top) * ABS_H // rect.height))
        movement = f"<use_absolute> {x} {y}"
    else:
        movement = f"{snap(dx, 5, 995)} {snap(dy, 4, 996)}"
    keys = " ; ".join(" ".join(c) for c in chunks)
    return f"<|action_start|>{movement} {z} ; {keys}<|action_end|>"
