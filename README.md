# genshin_agent

A vision-language agent that plays Genshin Impact from screen pixels, outputting
keyboard/mouse actions at 5 Hz. It follows the training recipe of
[Lumine (arXiv:2511.08892)](https://arxiv.org/abs/2511.08892) and the open
reproduction [koboshchan/Lumine](https://github.com/koboshchan/Lumine), scaled
down to run **next to the game on a 6 GB laptop GPU**.

- `train/` (Python): dataset loading, QLoRA fine-tuning, distillation from the
  Lumine 7B model, export to GGUF.
- `auto_play/` (Rust): runs the exported model through `llama-server`, captures
  the game window and sends inputs.

> **Status: work in progress.** The training pipeline, the Web UI and the Rust
> runtime library are implemented and tested. The egui app and the
> instruction/reasoning stages (2 and 3) are not done yet. See
> [Roadmap](#roadmap).

> **Warning:** Automated input may violate the game's Terms of Service. Any
> account risk is yours. The runner is designed to start in dry-run mode.

## How it works

```
genshinPlayData2 ──▶ train/ (QLoRA, optional teacher labels) ──▶ merge ──▶ GGUF Q4_K_M
                                                                              │
             auto_play/: capture ─▶ privacy mask ─▶ llama-server ─▶ parse ─▶ SendInput
```

Each 200 ms step, the model receives the last N frames, each followed by the
action taken at that frame, plus an optional instruction. It replies with one
action string:

```
<|action_start|>dX dY dZ ; K1 ; K2 ; K3 ; K4 ; K5 ; K6<|action_end|>
```

- `dX dY` is the relative mouse movement and `dZ` the scroll wheel.
- `K1`–`K6` are the keys held during each 33 ms slice, up to 4 keys per slice.
- In menus the string starts with `<use_absolute> X Y` instead, as an absolute
  position in 1280×720 space.

## Requirements

Minimum hardware is the development machine: an RTX 3060 Laptop (6 GB VRAM),
15 GB RAM and a Ryzen 7 5800H, on Windows 11.

| Tool        | Version                                              |
| ----------- | ---------------------------------------------------- |
| Python      | 3.14 (managed with [uv](https://docs.astral.sh/uv/)) |
| Rust        | stable, edition 2024                                 |
| CUDA driver | ≥ 12.4                                               |
| llama.cpp   | pinned in `tools/LLAMA_CPP_VERSION`                  |

## Setup

### 1. Choose storage locations

Datasets and model weights are large: the dataset is about 28 GB and the
optional teacher model about 16 GB. Keep them off the system drive. Copy the
template and edit it:

```powershell
copy local.example.toml local.toml
```

```toml
[paths]
dataset_dir = "X:/path/to/datasets/genshinPlayData2"
models_dir  = "X:/path/to/models"
```

`local.toml` is git-ignored. Put machine-specific paths and secrets there and
never commit them.

- Hugging Face, torch and triton caches all go under `models_dir`.
- Without `local.toml`, everything is stored under `data/` in the repository.
- The environment variables `GENSHIN_DATA_DIR` and `GENSHIN_MODELS_DIR`
  override the file.

### 2. Python environment

```powershell
uv venv --python 3.14 .venv
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu134
uv pip install --python .venv/Scripts/python.exe -r train/requirements.txt
```

### 3. llama.cpp (inference server and GGUF tools)

```powershell
powershell -ExecutionPolicy Bypass -File tools/fetch_llama_cpp.ps1
uv pip install --python .venv/Scripts/python.exe -e tools/llama.cpp-src/gguf-py sentencepiece protobuf
```

### 4. Dataset

Download [koboshchan/genshinPlayData2](https://huggingface.co/datasets/koboshchan/genshinPlayData2)
into your `dataset_dir`. It must contain `data/train-*.parquet` and
`data/validation-*.parquet`.

```powershell
.venv/Scripts/python -c "from train.paths import DATA_DIR; from huggingface_hub import snapshot_download; snapshot_download('koboshchan/genshinPlayData2', repo_type='dataset', local_dir=DATA_DIR)"
```

## Models

| Name        | Base                                                                                                    | Role                  |
| ----------- | ------------------------------------------------------------------------------------------------------- | --------------------- |
| `lfm3_vl`   | [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B)                                       | default student       |
| `qwen3_5`   | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)                                           | lighter student       |
| `lumine_7b` | [koboshchan/Lumine-Agent-Pretrain-VL-7B](https://huggingface.co/koboshchan/Lumine-Agent-Pretrain-VL-7B) | teacher; can be tuned, not exported |

- The registry is in `train/models/registry.py`; add an entry to support
  another model.
- Fifteen action tokens are added to every student and initialised from their
  sub-word embeddings. `lumine_7b` was already trained on the action format, so
  its tokenizer is left unchanged.
- `lumine_7b` loads from `<models_dir>/lumine_7b` when that folder exists. It is
  loaded in 4-bit with `lm_head` quantized as well and the input embedding kept
  in CPU RAM, so the whole 7B fits on a 6 GB GPU without CPU offload.
- LFM3 is licensed under `lfm1.0`, so check its terms before redistributing
  weights. Qwen3.5 is Apache-2.0 and the Lumine 7B model is MIT.

## Training

### Train a student (stage 1: frames → action)

```powershell
.venv/Scripts/python -m train.train fit -c train/configs/stage1_pretrain.yaml
```

- **Method:** QLoRA (4-bit NF4) on the language-model layers only. The vision
  tower and projector stay frozen, so the official `mmproj` file still matches.
- **Default settings:** `lfm3_vl`, N = 2 frames, batch size 1, gradient
  accumulation 8.
- **Output:** runs go to `outputs/train_runs/stage1/version_*/`, with
  `metrics.csv`. Only LoRA adapters are saved:

  | Folder         | Written              |
  | -------------- | -------------------- |
  | `last/`        | every 500 steps      |
  | `interrupted/` | on Ctrl+C or a crash |
  | `final/`       | when training ends   |

- **Resume:** add `--model.resume_adapter <run>/last/adapter`.
- **Change settings:** override any value on the command line (for example
  `--model.model_name qwen3_5 --data.n_frames 1`), or print the full config
  with `--print_config`.

### Distill from the Lumine 7B teacher (optional)

The teacher and the students use different tokenizers. Distillation is
therefore sequence-level: the teacher labels frames, and the student trains on
a mix of the teacher's labels and the dataset's labels.

```powershell
# 1. Download the teacher and label frames (resumable, runs without the game)
.venv/Scripts/python -m train.distill.teacher --fetch --split train --limit 1000

# 2. If loading fails with "os error 1455" (file larger than RAM + page file),
#    split the checkpoint into 2 GB shards once:
.venv/Scripts/python -m train.tools.reshard_safetensors <models_dir>/lumine_7b --max-gb 2

# 3. Train with 30% of the labelled frames taught by the teacher
.venv/Scripts/python -m train.train fit -c train/configs/stage1_pretrain.yaml `
    --data.teacher_labels outputs/distill/lumine_7b/train.jsonl --data.teacher_ratio 0.3
```

- Teacher outputs that do not parse as an action are stored but never used for
  training.
- The teacher can itself be tuned on the dataset to label better (see below).

### Tune the Lumine 7B teacher (optional)

The 7B is tuned with the same trainer, continuing from its pretrain weights.
Close the game first: it needs the whole 6 GB GPU.

```powershell
.venv/Scripts/python -m train.train fit -c train/configs/stage1_lumine7b.yaml
# Label with the tuned teacher; it uses the prompt it was trained on (history, 640x360)
.venv/Scripts/python -m train.distill.teacher --adapter outputs/train_runs/stage1_lumine7b/version_0/final --split train --limit 1000
```

- Labels go to `outputs/distill/lumine_7b-<run>-<version>-<folder>/`.
- The tuned 7B is not exported to GGUF. It is too large to run next to the
  game, and merging needs about 16 GB of RAM. Use it as a teacher only.

### Export to `checkpoints/`

```powershell
.venv/Scripts/python -m train.export.merge_lora --model lfm3_vl --run <run>/final --out outputs/merged/lfm3_vl
.venv/Scripts/python -m train.export.to_gguf --model lfm3_vl --merged outputs/merged/lfm3_vl --name lfm3-stage1
```

This writes `checkpoints/lfm3-stage1/` with `model.gguf` (Q4_K_M),
`mmproj.gguf` and `manifest.json`. The manifest records the base model, frame
count, image size and the action-token ids.

### Measure latency and VRAM

```powershell
.venv/Scripts/python -m train.spike.llama_probe --ckpt checkpoints/lfm3-stage1 --frames 2 --n 50 [--with-game]
```

The probe checks four things:

- every action token is a single token in the GGUF file;
- p50 and p95 latency;
- the action parse rate;
- GPU memory use.

## Web UI

```powershell
.venv/Scripts/python -m train.web_ui.server   # http://127.0.0.1:7860
```

- **Datasets:** row counts, frame browser with the action drawn on the frame,
  teacher labels side by side, dataset download.
- **Distill:** label frames with the original or a tuned teacher, split
  teacher weights into 2 GB shards.
- **Train:** pick, edit, validate (`--print_config`) and save configs, start
  or resume training, loss and accuracy charts.
- **Export:** merge, GGUF conversion and quantization into `checkpoints/`.
- **Jobs:** live logs. *Interrupt* saves the adapter to `interrupted/` and
  exits; *Force quit* kills the process tree.

Notes:

- The server listens on 127.0.0.1 only and runs one GPU job at a time.
- Configs edited in the UI are saved to `outputs/web_ui/configs/`, not to
  `train/configs/`, because they may contain machine paths.
- English by default; switch to Japanese at the top right
  (`train/web_ui/static/translations/`).

## auto_play (Rust)

```powershell
cd auto_play
cargo test
cargo run --example grab -- ../outputs/capture/grab.png   # capture one masked frame of the game
```

| Module                           | Purpose                                                                        |
| -------------------------------- | ------------------------------------------------------------------------------ |
| `action`                         | parse and format action strings (same fixtures as Python)                      |
| `input`, `executor`, `sendinput` | turn an action into timed key/mouse events, run them, release all keys on stop |
| `control`                        | Agent / Manual / Copilot ownership; F8 emergency stop, F9 hand-over            |
| `agent`                          | one step: frames → model → action → input; stops on any error                  |
| `backend::llama_server`          | starts `llama-server` with a checkpoint and talks to it                        |
| `capture`, `frame`, `privacy`    | grab the game window, mask private regions, resize                             |
| `controller`                     | map gamepad input to keyboard/mouse action tokens                              |

**Capture notes:**

- The game must be visible and not minimized.
- The runner makes itself per-monitor DPI aware, so display scaling such as
  125% does not crop the frame.

## Privacy

- Recorded or captured frames are masked before they are saved or sent to any
  model. The fixed regions, such as the UID, are listed in
  `spec/privacy_masks.toml`.
- Masks are applied at full resolution, before downscaling.
- Usernames, UIDs and other personal data must never reach a model, the
  training data or the repository.

## Repository layout

```
auto_play/        Rust runtime crate
train/            Python training package
  configs/        LightningCLI YAML configs
  dataloaders/    parquet windows, samples, chat encoding
  distill/        teacher registry, labeling CLI, label store
  export/         LoRA merge, GGUF conversion, manifest
  models/         model registry, action tokens, QLoRA setup
  spike/          Phase 0 smoke training and llama-server probe
  tools/          fixture generator, safetensors resharder
  utils/          action format, prompt rendering
  web_ui/         local Web UI (stdlib server, plain JS)
  paths.py        storage locations (reads local.toml)
tools/            llama.cpp fetch script and pinned version
checkpoints/      exported models (git-ignored)
outputs/          runs, logs, labels (git-ignored)
spec/, docs/design/  format spec and design notes (local, git-ignored)
```

## Tests

```powershell
.venv/Scripts/python -m pytest train/tests -q
cd auto_play; cargo test
```

Some Python tests read the real dataset from `dataset_dir`.

## Roadmap

- [x] Phase 0: model choice, QLoRA fits in 6 GB, GGUF export, token audit, latency measured with the game running
- [x] Training pipeline (LightningCLI, adapter checkpoints, resume) and Lumine 7B distillation
- [ ] Stage 1 full training run and offline evaluation
- [ ] egui app (model picker, modes, preview, dry run, recording)
- [x] Web UI for datasets, distillation, training and export
- [ ] Web UI annotation (stage 2 and 3 data)
- [ ] Stage 2 instruction following, stage 3 hybrid thinking

**Phase 0 result:**

- With the game running, latency was 0.56–0.69 s at N = 1–2 frames, above the
  200 ms target.
- The plan is to run at a lower decision rate with asynchronous execution.

## Acknowledgements

- [Lumine](https://arxiv.org/abs/2511.08892) (Tan et al., 2025)
- [koboshchan/Lumine](https://github.com/koboshchan/Lumine) and the
  `genshinPlayData2` dataset
- [llama.cpp](https://github.com/ggml-org/llama.cpp)

## License

MIT (see `LICENSE`). Model weights keep their own licenses.
