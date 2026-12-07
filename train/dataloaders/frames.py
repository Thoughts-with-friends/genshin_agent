"""Consecutive-frame windows from genshinPlayData2 parquet shards."""

import io
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq
from PIL import Image


@dataclass(frozen=True)
class Window:
    session: str
    frame_indices: tuple[int, ...]
    images: tuple[Image.Image, ...]  # empty when decode=False
    target_action: str  # action of the last frame
    actions: tuple[str, ...] = ()  # action of every frame, oldest first
    instruction: str = ""  # `instruction` column of the last frame (recorded data)


def shards(data_dir: Path | list[Path], split: str) -> list[Path]:
    """`<dir>/data/<split>-*.parquet` of one or several dataset roots, in order."""
    dirs = data_dir if isinstance(data_dir, (list, tuple)) else [data_dir]
    out = [p for d in dirs for p in sorted((Path(d) / "data").glob(f"{split}-*.parquet"))]
    if not out:
        raise FileNotFoundError(f"no {split} shards under {', '.join(str(d) for d in dirs)}")
    return out


def iter_windows(
    data_dir: Path | list[Path],
    split: str,
    n_frames: int,
    limit: int,
    decode: bool = True,
    keep=None,
) -> Iterator[Window]:
    """Yield up to `limit` sliding windows of `n_frames` consecutive frames.

    A window only contains frames from one session with consecutive frame_index;
    any gap or session change restarts the buffer. `data_dir` may list several
    dataset roots (e.g. genshinPlayData2 and your exported recordings).
    `keep(session, frame_index)` drops windows by their last frame before any
    image is decoded; `limit` counts kept windows.
    """
    buf: deque = deque(maxlen=n_frames)
    prev: tuple[str, int] | None = None
    count = 0

    for shard in shards(data_dir, split):
        pf = pq.ParquetFile(shard)
        has_ins = "instruction" in pf.schema_arrow.names
        cols = ["session", "frame_index", "action"] + (["image"] if decode else []) + (["instruction"] if has_ins else [])
        for batch in pf.iter_batches(batch_size=256, columns=cols):
            d = batch.to_pydict()
            ins = d["instruction"] if has_ins else None
            for i, (sess, idx, act) in enumerate(
                zip(d["session"], d["frame_index"], d["action"])
            ):
                if prev is None or sess != prev[0] or idx != prev[1] + 1:
                    buf.clear()

                prev = (sess, idx)
                buf.append((idx, d["image"][i]["bytes"] if decode else None, act, (ins[i] or "") if ins else ""))

                if len(buf) < n_frames or (keep is not None and not keep(sess, idx)):
                    continue

                images = (
                    tuple(Image.open(io.BytesIO(b)).convert("RGB") for _, b, _, _ in buf)
                    if decode
                    else ()
                )
                yield Window(
                    sess,
                    tuple(f for f, *_ in buf),
                    images,
                    buf[-1][2],
                    tuple(b[2] for b in buf),
                    buf[-1][3],
                )
                count += 1

                if count >= limit:
                    return
