"""Storage locations for datasets and model weights.

Machine-specific paths live in `local.toml` at the repository root, which is
git-ignored; copy `local.example.toml` and edit it. Nothing personal is
hard-coded here. Without `local.toml`, everything stays inside the repository
(`data/datasets`, `data/models`). Environment variables override the file:
GENSHIN_DATA_DIR, GENSHIN_MODELS_DIR, GENSHIN_COLLECT_DIR.

HF_HOME defaults into the models directory so hub downloads (base models,
mmproj) follow the same location.
"""

import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_TOML = ROOT / "local.toml"


def _local() -> dict:
    if not LOCAL_TOML.exists():
        return {}
    return tomllib.loads(LOCAL_TOML.read_text(encoding="utf-8")).get("paths", {})


def _pick(env: str, key: str, default: Path) -> Path:
    value = os.environ.get(env) or _local().get(key)
    return Path(value) if value else default


DATA_DIR = _pick("GENSHIN_DATA_DIR", "dataset_dir", ROOT / "data" / "datasets" / "genshinPlayData2")
MODELS_DIR = _pick("GENSHIN_MODELS_DIR", "models_dir", ROOT / "data" / "models")
# Your own recorded gameplay (Web UI "Collect" tab); one sub-folder per day.
COLLECT_DIR = _pick("GENSHIN_COLLECT_DIR", "collect_dir", ROOT / "data" / "collect")
# Keep every download/cache with the models, never in the user profile on the system drive.
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf"))
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))
os.environ.setdefault("TRITON_CACHE_DIR", str(MODELS_DIR / "triton"))
# transformers kernelizes models at load time with kernels fetched from the Hub (use_kernels
# defaults to on). That fails offline and rate limits (HTTP 429) make runs non-reproducible,
# so use the built-in PyTorch paths. Entry points import this module before transformers.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
