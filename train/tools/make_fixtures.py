"""Build spec/fixtures/actions.json from real dataset action strings.

Usage: python -I train/tools/make_fixtures.py <data_dir> <out.json>
Selects a small, diverse set of rows so both Python and Rust parsers are
tested against real data. Exits non-zero if a required case is missing.
"""

import glob
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

START, END, ABS = "<|action_start|>", "<|action_end|>", "<use_absolute> "
MAX_ROWS = 200


def decompose(raw: str) -> dict:
    """Independent reference decomposition used only to label fixtures."""
    body = raw[len(START):-len(END)]
    absolute = body.startswith(ABS)
    if absolute:
        body = body[len(ABS):]
    parts = body.split(" ; ")
    x, y, z = (int(v) for v in parts[0].split(" "))
    chunks = [p.split() for p in parts[1:]]
    return {"raw": raw, "absolute": absolute, "x": x, "y": y, "z": z, "chunks": chunks}


def features(f: dict) -> set[str]:
    out = {"abs" if f["absolute"] else "cam"}
    if any(not c for c in f["chunks"]):
        out.add("empty_chunk")
    if any(len(c) == 4 for c in f["chunks"]):
        out.add("four_keys")
    if not f["absolute"] and (f["x"] < 0 or f["y"] < 0):
        out.add("negative_delta")
    if f["z"] != 0:
        out.add("wheel")
    out |= {"key:" + k for c in f["chunks"] for k in c}
    return out


def main(data_dir: str, out_path: str) -> None:
    files = sorted(glob.glob(str(Path(data_dir) / "data" / "train-*.parquet")))
    if not files:
        raise SystemExit(f"no parquet shards under {data_dir}/data")
    seen: set[str] = set()
    raws: list[str] = []
    for path in files:
        for raw in pq.read_table(path, columns=["action"]).column("action").to_pylist():
            if raw in raws:
                continue
            feats = features(decompose(raw))
            if feats - seen:  # keep rows that add a new feature
                seen |= feats
                raws.append(raw)
    required = {"abs", "cam", "empty_chunk", "four_keys", "negative_delta", "wheel"}
    missing = required - seen
    if missing:
        raise SystemExit(f"fixture coverage missing: {sorted(missing)}")
    # Every kept row adds a new feature, so the set is small; never truncate (would drop coverage).
    assert len(raws) <= MAX_ROWS, len(raws)
    fixtures = [decompose(r) for r in raws]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(fixtures, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(fixtures)} fixtures, features: {sorted(f for f in seen if not f.startswith('key:'))}")
    print("keys:", sorted(f[4:] for f in seen if f.startswith("key:")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
