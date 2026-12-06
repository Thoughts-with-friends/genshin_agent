"""Action tokens must leave the GGUF as USER_DEFINED so llama-server keeps them in replies."""

import sys

import pytest

from train.export.to_gguf import CONVERT, USER_DEFINED, mark_user_defined

pytest.importorskip("numpy")
if not (CONVERT.parent / "gguf-py").is_dir():
    pytest.skip("llama.cpp sources not checked out", allow_module_level=True)
sys.path.insert(0, str(CONVERT.parent / "gguf-py"))
import gguf  # noqa: E402

CONTROL = 3


def _write(path, tokens, types):
    w = gguf.GGUFWriter(path, "llama")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _types(path):
    r = gguf.GGUFReader(path)
    f = r.fields["tokenizer.ggml.token_type"]
    return [int(f.parts[i][0]) for i in f.data]


def test_retypes_only_action_tokens(tmp_path):
    p = tmp_path / "m.gguf"
    _write(p, ["<|im_end|>", "<|action_start|>", "LB", "hello"], [CONTROL, CONTROL, CONTROL, 1])
    assert mark_user_defined(p, ("<|action_start|>", "LB")) == 2
    assert _types(p) == [CONTROL, USER_DEFINED, USER_DEFINED, 1]


def test_missing_token_fails(tmp_path):
    p = tmp_path / "m.gguf"
    _write(p, ["<|action_start|>"], [CONTROL])
    with pytest.raises(SystemExit):
        mark_user_defined(p, ("<|action_start|>", "LB"))
