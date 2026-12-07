"""Draft stage 2/3 labels from the action log (design section 7, stage 2 step 1).

Each frame gets a tag from its own action (menu, dialogue, combat,
interact, explore, idle, or `screen` for a no-key cursor frame, which
counts half to menu and half to dialogue). A sliding window picks each frame's category from the weighted tag
shares, and runs shorter than `min_len` are merged into the previous segment,
so an instruction describes a few seconds of play rather than restating the
target frame's keys.

Outputs (overwritten on every run; human edits go in other files that the
training config lists after these):
- rules_instructions.jsonl: {session, start, end, category, ja, en, source}
  with `start`/`end` inclusive frame indices; idle segments are not written.
- rules_thoughts.jsonl: {session, frame_index, category, thought, source}
  at the first frame of every segment that follows another one.

Usage: python -m train.annotate.rules [--split train validation] [--out outputs/annotate]
"""

import argparse
import hashlib
import json
from pathlib import Path

from train.utils.action import parse_action

ROOT = Path(__file__).resolve().parents[2]
TAXONOMY = ROOT / "train" / "configs" / "taxonomy.yaml"
COMBAT_KEYS = {"E", "Q", "LB", "one", "two", "three", "four", "five"}
MOVE_KEYS = {"W", "A", "S", "D", "Shift", "Space"}


def load_taxonomy(path: Path = TAXONOMY) -> dict:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def frame_tag(action: str) -> str:
    """Category of one frame from its own action string."""
    a = parse_action(action)
    keys = {k for chunk in a.chunks for k in chunk}
    if a.absolute:
        if keys & {"F", "Space"}:
            return "dialogue"
        # Cursor visible and no key: waiting in a dialogue or browsing a menu.
        return "screen" if not keys else "menu"
    if "F" in keys:
        return "interact"
    if keys & COMBAT_KEYS:
        return "combat"
    if keys & MOVE_KEYS or a.x or a.y:
        return "explore"
    return "idle"


def window_categories(tags: list[str], tax: dict) -> list[str]:
    """Per-frame category from the weighted tag shares in a centred window."""
    cats = tax["categories"]
    half = tax["window"] // 2
    names = list(cats) + ["screen"]
    prefix = {c: [0] for c in names}
    for t in tags:
        for c in names:
            prefix[c].append(prefix[c][-1] + (t == c))
    out = []
    for i in range(len(tags)):
        lo, hi = max(0, i - half), min(len(tags), i + half + 1)
        share = {c: (prefix[c][hi] - prefix[c][lo]) / (hi - lo) for c in names}
        # A no-key cursor frame counts half to menu and half to dialogue.
        for c in ("menu", "dialogue"):
            share[c] = share.get(c, 0.0) + share["screen"] / 2
        if 1.0 - share.get("idle", 0.0) < tax["idle_share"]:
            out.append("idle")
            continue
        out.append(max((c for c in cats if c != "idle"), key=lambda c: share[c] * cats[c]["weight"]))
    return out


def runs(cats: list[str]) -> list[list]:
    """[start, end, category] runs with inclusive ends (list positions)."""
    out: list[list] = []
    for i, c in enumerate(cats):
        if out and out[-1][2] == c:
            out[-1][1] = i
        else:
            out.append([i, i, c])
    return out


def merge_short(segs: list[list], min_len: int) -> list[list]:
    """Merges runs shorter than `min_len` into the previous run (the first into the next)."""
    segs = [s[:] for s in segs]
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for k, (s, e, _) in enumerate(segs):
            if e - s + 1 >= min_len:
                continue
            if k > 0:
                segs[k - 1][1] = e
            else:
                segs[k + 1][0] = s
            del segs[k]
            # Neighbours with the same category become one run.
            merged: list[list] = []
            for seg in segs:
                if merged and merged[-1][2] == seg[2]:
                    merged[-1][1] = seg[1]
                else:
                    merged.append(seg)
            segs = merged
            changed = True
            break
    return segs


def thought_text(prev: str, cur: str, tax: dict) -> str:
    """Three-part first-person draft: what just ended, the situation, the plan."""
    cats = tax["categories"]
    return f"{cats[prev]['thought']['done']}。{cats[cur]['thought']['situation']}。{cats[cur]['thought']['plan']}。"


def pick(options: list[str], key: str) -> str:
    """Stable choice from `options` by a hash of `key`."""
    h = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    return options[h % len(options)]


def label_run(session: str, frame_indices: list[int], actions: list[str], tax: dict):
    """Instruction segments and thoughts for one run of consecutive frames."""
    tags = [frame_tag(a) for a in actions]
    segs = merge_short(runs(window_categories(tags, tax)), tax["min_len"])
    instructions, thoughts = [], []
    for k, (s, e, cat) in enumerate(segs):
        start, end = frame_indices[s], frame_indices[e]
        text = tax["categories"][cat]["instructions"]
        if text["ja"]:
            key = f"{session}:{start}"
            instructions.append({"session": session, "start": start, "end": end, "category": cat,
                                 "ja": pick(text["ja"], key), "en": pick(text["en"], key), "source": "rules"})
        if k > 0:
            thoughts.append({"session": session, "frame_index": start, "category": cat,
                             "thought": thought_text(segs[k - 1][2], cat, tax), "source": "rules"})
    return instructions, thoughts


def iter_runs(data_dir: Path, split: str):
    """(session, frame_indices, actions) for each run of consecutive frames."""
    import pyarrow.parquet as pq

    from train.dataloaders.frames import shards

    cur: tuple[str, list[int], list[str]] | None = None
    for shard in shards(data_dir, split):
        t = pq.read_table(shard, columns=["session", "frame_index", "action"])
        for s, i, a in zip(t["session"].to_pylist(), t["frame_index"].to_pylist(), t["action"].to_pylist()):
            if cur is None or s != cur[0] or i != cur[1][-1] + 1:
                if cur is not None:
                    yield cur
                cur = (s, [], [])
            cur[1].append(i)
            cur[2].append(a)
    if cur is not None:
        yield cur


def main() -> None:
    from train.paths import DATA_DIR

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--split", nargs="+", default=["train", "validation"])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "annotate")
    args = ap.parse_args()

    tax = load_taxonomy()
    args.out.mkdir(parents=True, exist_ok=True)
    n_ins = n_th = 0
    cats: dict[str, int] = {}
    with (args.out / "rules_instructions.jsonl").open("w", encoding="utf-8") as fi, \
         (args.out / "rules_thoughts.jsonl").open("w", encoding="utf-8") as ft:
        for split in args.split:
            for session, idx, actions in iter_runs(args.data_dir, split):
                ins, ths = label_run(session, idx, actions, tax)
                for r in ins:
                    fi.write(json.dumps(r, ensure_ascii=False) + "\n")
                    cats[r["category"]] = cats.get(r["category"], 0) + r["end"] - r["start"] + 1
                for r in ths:
                    ft.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_ins += len(ins)
                n_th += len(ths)
    print(json.dumps({"segments": n_ins, "thoughts": n_th, "frames_per_category": cats, "out": str(args.out)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
