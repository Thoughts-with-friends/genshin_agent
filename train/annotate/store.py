"""Stage 2/3 labels read at training time.

Instruction segments ({session, start, end, ja, en, ...}) and thoughts
({session, frame_index, thought, ...}) are JSONL files. Several files can be
given; a later file wins where they overlap, so human edits listed after the
rule drafts override them.
"""

import bisect
import json
from pathlib import Path


def _rows(paths):
    for p in paths or []:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)


class InstructionLabels:
    """Instruction segment covering a frame, if any."""

    def __init__(self, paths):
        # One index per file, newest first; segments within a file do not overlap.
        self._files: list[dict[str, tuple[list[int], list[dict]]]] = []
        for p in reversed(list(paths or [])):
            by_session: dict[str, list[dict]] = {}
            for r in _rows([p]):
                by_session.setdefault(r["session"], []).append(r)
            index = {}
            for s, rows in by_session.items():
                rows.sort(key=lambda r: r["start"])
                index[s] = ([r["start"] for r in rows], rows)
            self._files.append(index)

    def get(self, session: str, frame_index: int) -> dict | None:
        for index in self._files:
            if session not in index:
                continue
            starts, rows = index[session]
            k = bisect.bisect_right(starts, frame_index) - 1
            if k >= 0 and rows[k]["end"] >= frame_index:
                return rows[k]
        return None


class ThoughtLabels:
    """Thought text at a keyframe, if any."""

    def __init__(self, paths):
        self._rows = {(r["session"], r["frame_index"]): r["thought"] for r in _rows(paths)}

    def get(self, session: str, frame_index: int) -> str | None:
        return self._rows.get((session, frame_index))

    def __len__(self) -> int:
        return len(self._rows)
