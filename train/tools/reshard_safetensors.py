"""Split large safetensors shards into small ones without memory-mapping them.

Windows cannot map a file larger than RAM + page file (os error 1455), so a
16.6 GB single-shard checkpoint fails to load on a 15 GB machine. This reads
each tensor with plain seeks and writes shards of at most `max_bytes`.

Usage: python -m train.tools.reshard_safetensors data/models/lumine_7b --max-gb 2
"""

import argparse
import json
import struct
from pathlib import Path


def _header(f) -> tuple[dict, int]:
    n = struct.unpack("<Q", f.read(8))[0]
    return json.loads(f.read(n)), 8 + n


def _write_shard(path: Path, items: list[tuple[str, dict, bytes]]) -> None:
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, info, data in items:
        header[name] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)  # keep tensor data 8-byte aligned
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for _, _, data in items:
            f.write(data)


def reshard(model_dir: Path, max_bytes: int) -> list[str]:
    """Rewrites every shard in `model.safetensors.index.json`; returns new shard names."""
    index_path = model_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    sources = sorted(set(index["weight_map"].values()))
    groups: list[list[tuple[str, dict, bytes]]] = [[]]
    size = 0
    tmp_names: list[str] = []

    def flush():
        nonlocal size
        if groups[-1]:
            name = f"reshard-{len(tmp_names):05d}.tmp"
            _write_shard(model_dir / name, groups[-1])
            tmp_names.append(name)
            groups[-1] = []
            size = 0

    for src in sources:
        with (model_dir / src).open("rb") as f:
            header, base = _header(f)
            for name, info in sorted(((k, v) for k, v in header.items() if k != "__metadata__"),
                                     key=lambda kv: kv[1]["data_offsets"][0]):
                start, end = info["data_offsets"]
                if size and size + (end - start) > max_bytes:
                    flush()
                f.seek(base + start)
                groups[-1].append((name, info, f.read(end - start)))
                size += end - start
    flush()

    total = len(tmp_names)
    final = [f"model-{i + 1:05d}-of-{total:05d}.safetensors" for i in range(total)]
    weight_map = {}
    for tmp, name in zip(tmp_names, final):
        with (model_dir / tmp).open("rb") as f:
            header, _ = _header(f)
        weight_map.update({k: name for k in header if k != "__metadata__"})
    for src in sources:
        (model_dir / src).unlink()
    for tmp, name in zip(tmp_names, final):
        (model_dir / tmp).rename(model_dir / name)
    index["weight_map"] = weight_map
    index_path.write_text(json.dumps(index, indent=2))
    return final


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--max-gb", type=float, default=2.0)
    args = ap.parse_args()
    shards = reshard(args.model_dir, int(args.max_gb * 2**30))
    print(f"{len(shards)} shards written to {args.model_dir}")


if __name__ == "__main__":
    main()
