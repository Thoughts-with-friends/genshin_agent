"""Write approved recorded sessions as parquet in the genshinPlayData2 schema.

Usage:
    python -m train.collect.export --root <collect_dir> [--split train]

Only sessions marked approved in the Web UI are exported; deleted frames are
left out. Writes `<root>/parquet/data/<split>-collect-<date>_<time>.parquet`
(one file per session) with the dataset columns (image, action, session,
frame_index, timestamp_s, image_sha256, thumbnail) plus `instruction` (the
review label, empty if none). Point `dataset_dir` at `<root>/parquet`, or copy
the files next to the dataset shards, to train on them.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from train.collect.store import list_sessions, read_edits, read_rows, session_dir

THUMB = (320, 180)


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def export_session(root: Path, sid: str, out: Path, split: str) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    d = session_dir(root, sid)
    meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
    e = read_edits(d)
    deleted = set(e["deleted"])
    cols = {k: [] for k in ("image", "action", "session", "frame_index", "timestamp_s", "image_sha256",
                            "thumbnail", "instruction")}
    for r in read_rows(d):
        if r["frame_index"] in deleted:
            continue
        raw = (d / r["file"]).read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            im = im.convert("RGB")
            image = raw if r["file"].endswith(".png") else _png(im)
            thumb = _png(im.resize(THUMB, Image.BICUBIC))
        cols["image"].append({"bytes": image, "path": None})
        cols["action"].append(r["action"])
        cols["session"].append(meta["session"])
        cols["frame_index"].append(int(r["frame_index"]))
        cols["timestamp_s"].append(float(r["timestamp_s"]))
        cols["image_sha256"].append(hashlib.sha256(image).hexdigest())
        cols["thumbnail"].append({"bytes": thumb, "path": None})
        cols["instruction"].append(e["labels"].get(str(r["frame_index"]), ""))
    img_t = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    schema = pa.schema([("image", img_t), ("action", pa.string()), ("session", pa.string()),
                        ("frame_index", pa.int64()), ("timestamp_s", pa.float64()),
                        ("image_sha256", pa.string()), ("thumbnail", img_t), ("instruction", pa.string())])
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{split}-collect-{sid.replace('/', '_')}.parquet"
    pq.write_table(pa.table(cols, schema=schema), path, row_group_size=200)
    return len(cols["action"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--split", choices=("train", "validation"), default="train")
    args = ap.parse_args()
    out = args.root / "parquet" / "data"
    approved = [s["id"] for s in list_sessions(args.root) if s["approved"]]
    if not approved:
        raise SystemExit("no approved sessions: approve sessions in the Web UI first")
    total = 0
    for sid in approved:
        n = export_session(args.root, sid, out, args.split)
        total += n
        print(f"{sid}: {n} frames", flush=True)
    print(f"exported {total} frames from {len(approved)} sessions to {out}", flush=True)


if __name__ == "__main__":
    main()
