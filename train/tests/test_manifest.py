"""Checkpoint manifest consumed by auto_play."""

import json

from train.export.manifest import write_manifest
from train.models.action_tokens import ACTION_TOKENS


def test_manifest_roundtrip(tmp_path):
    ids = {t: 1000 + i for i, t in enumerate(ACTION_TOKENS)}
    p = tmp_path / "manifest.json"
    write_manifest(p, model="lfm3_vl", base="LiquidAI/LFM3-VL-2B", revision="abc", quant="Q4_K_M",
                   frames=4, image_size=(640, 360), spec_version="0", action_token_ids=ids)
    m = json.loads(p.read_text(encoding="utf-8"))
    for key in ("model", "base", "revision", "quant", "frames", "image_size", "spec_version",
                "action_token_ids", "model_file", "mmproj_file"):
        assert key in m, key
    assert m["spec_version"] == "0"
    assert m["image_size"] == [640, 360]
    assert set(m["action_token_ids"]) == set(ACTION_TOKENS)
