"""Environment smoke test: CUDA, bf16 and the QLoRA stack are importable."""


def test_cuda_and_bnb():
    import bitsandbytes  # noqa: F401
    import peft  # noqa: F401
    import pyarrow  # noqa: F401
    import torch
    import transformers  # noqa: F401

    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()
