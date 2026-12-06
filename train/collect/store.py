"""Recorded sessions on disk and their review edits (used by the Web UI).

Layout: `<collect_dir>/<YYYY-MM-DD>/<HH-MM-SS>/` with `frames/`,
`frames.jsonl` and `session.json` from the recorder, plus `edits.json` from
review:

    {"approved": false, "deleted": [3, 4], "labels": {"12": "open the chest"},
     "masks": [{"rect": [x, y, w, h], "frames": "all" | [i, ...]}]}

Deleting a frame removes its image file. Masking paints over the image files
in place: both are irreversible on purpose (private data must not linger).
"""

import json
import re
from pathlib import Path

from PIL import Image

from train.collect.masks import apply_masks, check_rect

DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TIME = re.compile(r"^\d{2}-\d{2}-\d{2}$")


def session_dir(root: Path, sid: str) -> Path:
    """`<root>/<date>/<time>` for a session id `date/time`; rejects anything else."""
    parts = sid.split("/")
    if len(parts) != 2 or not DATE.match(parts[0]) or not TIME.match(parts[1]):
        raise KeyError(f"bad session id {sid!r}")
    d = root / parts[0] / parts[1]
    if not (d / "session.json").exists():
        raise KeyError(f"no session {sid}")
    return d


def read_edits(d: Path) -> dict:
    p = d / "edits.json"
    e = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    e.setdefault("approved", False)
    e.setdefault("deleted", [])
    e.setdefault("labels", {})
    e.setdefault("masks", [])
    return e


def write_edits(d: Path, e: dict) -> None:
    tmp = d / "edits.json.tmp"
    tmp.write_text(json.dumps(e, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(d / "edits.json")


def read_rows(d: Path) -> list[dict]:
    p = d / "frames.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line cut by a crash
    return rows


def list_sessions(root: Path) -> list[dict]:
    out = []
    if not root.exists():
        return out
    for day in sorted((p for p in root.iterdir() if p.is_dir() and DATE.match(p.name)), reverse=True):
        for s in sorted((p for p in day.iterdir() if p.is_dir() and TIME.match(p.name)), reverse=True):
            if not (s / "session.json").exists():
                continue
            meta = json.loads((s / "session.json").read_text(encoding="utf-8"))
            e = read_edits(s)
            n = sum(1 for _ in read_rows(s))
            out.append({"id": f"{day.name}/{s.name}", "frames": n, "deleted": len(e["deleted"]),
                        "labels": len(e["labels"]), "approved": e["approved"], "format": meta.get("format"),
                        "finished": meta.get("finished", False), "dropped": meta.get("dropped", {})})
    return out


def frames(root: Path, sid: str, start: int, count: int) -> dict:
    d = session_dir(root, sid)
    e = read_edits(d)
    deleted = set(e["deleted"])
    rows = [r for r in read_rows(d) if r["frame_index"] not in deleted]
    page = rows[start:start + count]
    for r in page:
        r["label"] = e["labels"].get(str(r["frame_index"]), "")
    return {"total": len(rows), "frames": page, "approved": e["approved"], "masks": e["masks"]}


def image_path(root: Path, sid: str, index: int) -> Path:
    d = session_dir(root, sid)
    for r in read_rows(d):
        if r["frame_index"] == index:
            p = (d / r["file"]).resolve()
            if p.parent != (d / "frames").resolve():
                raise KeyError("bad frame file")
            return p
    raise KeyError(f"no frame {index}")


def _indices(d: Path, frames_sel) -> list[int]:
    e = read_edits(d)
    alive = [r["frame_index"] for r in read_rows(d) if r["frame_index"] not in set(e["deleted"])]
    if frames_sel == "all":
        return alive
    want = {int(i) for i in frames_sel}
    return [i for i in alive if i in want]


def delete_frames(root: Path, sid: str, indices: list[int]) -> int:
    d = session_dir(root, sid)
    targets = set(_indices(d, indices))
    rows = {r["frame_index"]: r for r in read_rows(d)}
    for i in targets:
        (d / rows[i]["file"]).unlink(missing_ok=True)
    e = read_edits(d)
    e["deleted"] = sorted(set(e["deleted"]) | targets)
    for i in targets:
        e["labels"].pop(str(i), None)
    write_edits(d, e)
    return len(targets)


def set_label(root: Path, sid: str, indices: list[int], text: str) -> int:
    d = session_dir(root, sid)
    targets = _indices(d, indices)
    e = read_edits(d)
    for i in targets:
        if text.strip():
            e["labels"][str(i)] = text.strip()
        else:
            e["labels"].pop(str(i), None)
    write_edits(d, e)
    return len(targets)


def mask(root: Path, sid: str, rect, frames_sel) -> int:
    """Paints `rect` (1280x720 space) black on the selected frames, in place."""
    rect = check_rect(rect)
    d = session_dir(root, sid)
    targets = _indices(d, frames_sel)
    rows = {r["frame_index"]: r for r in read_rows(d)}
    for i in targets:
        p = d / rows[i]["file"]
        with Image.open(p) as im:
            img = apply_masks(im.convert("RGB"), [rect])
            fmt = "PNG" if p.suffix == ".png" else "JPEG"
        img.save(p, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
    e = read_edits(d)
    e["masks"].append({"rect": rect, "frames": "all" if frames_sel == "all" else targets})
    write_edits(d, e)
    return len(targets)


def set_approved(root: Path, sid: str, approved: bool) -> None:
    d = session_dir(root, sid)
    e = read_edits(d)
    e["approved"] = bool(approved)
    write_edits(d, e)
