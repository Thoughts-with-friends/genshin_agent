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


def _shards(data_dir: Path, split: str) -> list[Path]:
    shards = sorted((Path(data_dir) / "data").glob(f"{split}-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no {split} shards under {data_dir}/data")
    return shards


def iter_windows(
    data_dir: Path, split: str, n_frames: int, limit: int, decode: bool = True
) -> Iterator[Window]:
    """Yield up to `limit` sliding windows of `n_frames` consecutive frames.

    A window only contains frames from one session with consecutive frame_index;
    any gap or session change restarts the buffer.
    """
    buf: deque = deque(maxlen=n_frames)
    prev: tuple[str, int] | None = None
    count = 0

    for shard in _shards(data_dir, split):
        cols = ["session", "frame_index", "action"] + (["image"] if decode else [])
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=256, columns=cols):
            d = batch.to_pydict()
            for i, (sess, idx, act) in enumerate(
                zip(d["session"], d["frame_index"], d["action"])
            ):
                if prev is None or sess != prev[0] or idx != prev[1] + 1:
                    buf.clear()

                prev = (sess, idx)
                buf.append((idx, d["image"][i]["bytes"] if decode else None, act))

                if len(buf) < n_frames:
                    continue

                images = (
                    tuple(Image.open(io.BytesIO(b)).convert("RGB") for _, b, _ in buf)
                    if decode
                    else ()
                )
                yield Window(
                    sess,
                    tuple(f for f, _, _ in buf),
                    images,
                    buf[-1][2],
                    tuple(a for _, _, a in buf),
                )
                count += 1

                if count >= limit:
                    return
