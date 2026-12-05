"""llama-server must never be left running after a failed start."""

import pytest

from train.spike.llama_probe import LlamaServer


def test_failed_start_leaves_no_process(tmp_path):
    server = LlamaServer(tmp_path / "missing.gguf", tmp_path / "missing-mmproj.gguf", port=8099,
                         startup_timeout=60)
    with pytest.raises(RuntimeError):
        with server:
            pass
    assert server.proc is not None and server.proc.poll() is not None
