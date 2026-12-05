import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from train.tools.reshard_safetensors import reshard


def test_reshard_splits_and_preserves_tensors(tmp_path: Path):
    tensors = {f"layer.{i}.weight": torch.randn(64, 64, dtype=torch.bfloat16) for i in range(5)}
    save_file(tensors, tmp_path / "model-00001-of-00001.safetensors", metadata={"format": "pt"})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}))

    shards = reshard(tmp_path, max_bytes=64 * 64 * 2 * 2)  # two tensors per shard

    assert len(shards) == 3
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == set(tensors)
    assert not (tmp_path / "model-00001-of-00001.safetensors").exists()
    loaded = {}
    for s in shards:
        loaded.update(load_file(tmp_path / s))
    for k, v in tensors.items():
        assert torch.equal(loaded[k], v)
