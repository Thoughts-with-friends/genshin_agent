"""Action string parser/serializer. Single source of truth: spec/action_format.md."""

from dataclasses import dataclass

START = "<|action_start|>"
END = "<|action_end|>"
ABS = "<use_absolute> "
N_CHUNKS = 6
MAX_KEYS = 4
REL_RANGE = (-1000, 1000)
ABS_X_RANGE = (0, 1279)
ABS_Y_RANGE = (0, 719)
Z_RANGE = (-5, 5)


@dataclass(frozen=True)
class Action:
    """One 200 ms step: a movement prefix and six 33 ms key chunks."""

    absolute: bool  # True = <use_absolute> menu mode
    x: int  # dX, or absolute X in 1280x720 space
    y: int
    z: int  # wheel steps
    chunks: tuple[tuple[str, ...], ...]


def _check(name: str, value: int, lo_hi: tuple[int, int]) -> None:
    lo, hi = lo_hi
    if not lo <= value <= hi:
        raise ValueError(f"{name}={value} outside [{lo}, {hi}]")


def format_action(a: Action) -> str:
    """Serialize exactly as the dataset does."""
    keys = " ; ".join(" ".join(c) for c in a.chunks)
    return f"{START}{ABS if a.absolute else ''}{a.x} {a.y} {a.z} ; {keys}{END}"


def parse_action(s: str) -> Action:
    """Parse an action string; raise ValueError unless it is canonical and in range."""
    if not (s.startswith(START) and s.endswith(END)):
        raise ValueError("missing action markers")
    body = s[len(START):-len(END)]
    absolute = body.startswith(ABS)
    if absolute:
        body = body[len(ABS):]
    parts = body.split(" ; ")
    if len(parts) != N_CHUNKS + 1:
        raise ValueError(f"expected {N_CHUNKS} chunks, got {len(parts) - 1}")
    try:
        x, y, z = (int(v) for v in parts[0].split(" "))
    except ValueError as e:
        raise ValueError(f"bad movement prefix {parts[0]!r}") from e
    if absolute:
        _check("x", x, ABS_X_RANGE)
        _check("y", y, ABS_Y_RANGE)
    else:
        _check("dx", x, REL_RANGE)
        _check("dy", y, REL_RANGE)
    _check("z", z, Z_RANGE)
    chunks = tuple(tuple(p.split()) for p in parts[1:])
    if any(len(c) > MAX_KEYS for c in chunks):
        raise ValueError(f"chunk with more than {MAX_KEYS} keys")
    action = Action(absolute, x, y, z, chunks)
    if format_action(action) != s:
        raise ValueError("non-canonical spacing")
    return action
