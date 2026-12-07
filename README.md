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
- `train/collect/` (Python, no GPU): records your own play as new training
  data and lets you review it in the Web UI. See
  [Data collection](#data-collection).

> **Status: work in progress.** The training pipeline, offline evaluation,
> data collection, the Web UI and the egui app are implemented and tested. The
> full stage 1 run and the instruction/reasoning stages (2 and 3) are not done
> yet. See [Roadmap](#roadmap).

> **Warning:** Automated input may violate the game's Terms of Service. Any
> account risk is yours. The runner is designed to start in dry-run mode.

## How it works

```
genshinPlayData2 ─┐
your recordings ──┴▶ train/ (QLoRA, optional teacher labels) ──▶ merge ──▶ GGUF Q4_K_M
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
collect_dir = "X:/path/to/datasets/genshin_collect"   # your own recordings
```

`local.toml` is git-ignored. Put machine-specific paths and secrets there and
never commit them.

- Hugging Face, torch and triton caches all go under `models_dir`.
- Without `local.toml`, everything is stored under `data/` in the repository.
- The environment variables `GENSHIN_DATA_DIR`, `GENSHIN_MODELS_DIR` and
  `GENSHIN_COLLECT_DIR` override the file.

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

## Data collection

Build up training data while you play normally. Frames and your own
keyboard/mouse input are recorded in the same format as genshinPlayData2,
then reviewed in the Web UI before anything is used.

It needs no GPU, torch or Rust. A small separate environment is enough
(Pillow, mss, pyarrow), so it can run on any Windows PC that plays the game.

```powershell
uv venv --python 3.14 .venv-collect
uv pip install --python .venv-collect/Scripts/python.exe -r train/reqs_to_collect_data.txt
.venv-collect/Scripts/python -m train.web_ui.server   # open the Collect tab
```

### Steps

1. Set the folder. The default comes from `collect_dir` in `local.toml`.
   Keep it off the system drive.
2. Press **Record**, switch to the game and play. Press **Stop** in the UI
   when you are done.
3. Review the session:
   - delete frames;
   - label frames (the text becomes the `instruction` column);
   - draw rectangles to black out private information;
   - tick **Approved** when the session is clean.
4. Press **Export approved to parquet**.

### What is recorded

- Each recording is a session in `<folder>/<YYYY-MM-DD>/<HH-MM-SS>/`:
  - `frames/` holds 640×360 PNG frames (or JPEG) at 5 Hz;
  - `frames.jsonl` holds the action of each frame.
  - The action is your keyboard and mouse input in the following 200 ms, in
    the dataset's action format.
- Mouse motion is read with Raw Input, so camera turns are captured while the
  game hides the cursor. While the cursor is visible, its position is
  recorded as `<use_absolute> X Y` instead.
- Export writes one file per session to
  `<folder>/parquet/data/<split>-collect-<date>_<time>.parquet`, in the
  genshinPlayData2 schema plus an `instruction` column.

### Privacy while recording

- Fixed masks are applied before a frame is written. They come from
  `spec/privacy_masks.toml` if you created it, otherwise from the bundled
  `train/collect/default_masks.toml` (the UID at the bottom right). A mask
  file with no `[[mask]]` entries is allowed: frames are then saved unmasked,
  for example when no ID or name is shown on screen. The default positions are
  a draft, so check them on your own frames and add regions in the UI if
  needed.
- Nothing is recorded while another window is in front, so typing in other
  apps never reaches the files.
- Frames are dropped while the in-game chat is open. Enter opens it; Enter or
  Esc, or the cursor hiding again, closes it.
- Masking and deleting in the UI change the image files. They cannot be
  undone.
- Only approved sessions are exported.

### Use the recordings for training

- Exported files are ordinary dataset shards. To train on them, point
  `dataset_dir` at `<folder>/parquet`, or copy the files into the dataset's
  `data/` folder next to the genshinPlayData2 shards.
- Use the `validation` split on export for sessions you want to keep out of
  training.
- Labels are kept in the `instruction` column for stage 2. The current stage 1
  trainer does not read them yet.
- The recorder runs on the CPU. Avoid recording on the same PC while a
  training run uses most of the RAM.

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

### Evaluate offline

```powershell
.venv/Scripts/python -m train.evaluate --baseline --n 2000                    # copy-previous baseline only
.venv/Scripts/python -m train.evaluate --ckpt checkpoints/lfm3-stage1 --n 2000
```

- Runs the exported GGUF through `llama-server` with the runner's prompt, so
  it also catches export or prompt mismatches.
- Reports parse rate, key F1 per 33 ms chunk, camera dX/dY mean absolute
  error and camera/menu mode accuracy. Every model result is shown next to the
  "copy the previous action" baseline on the same frames.
- Results go to `outputs/eval/<name>-<split>-n<N>.json`, including per-key F1.
- Baseline on 2000 validation frames: key F1 0.736, mode accuracy 0.991,
  camera MAE dX 65 / dY 33.

## Web UI

```powershell
.venv/Scripts/python -m train.web_ui.server   # http://127.0.0.1:7860
```

- **Collect:** record your own play as new data, then review it (see
  [Data collection](#data-collection)).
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

### Run the app

```powershell
cd auto_play
cargo run --release      # run from inside the repository so checkpoints/ is found
```

1. Pick a model from `checkpoints/` and press **Load**. This starts
   `llama-server` as a child process. It stops when you unload the model or
   close the app, and also if the app crashes.
2. Enter the game window title (`原神` by default) and a mode:
   - **Agent:** the model plays. Any physical keyboard or mouse input stops it.
   - **Manual:** you play and the model is not called.
   - **Copilot:** the model plays until you touch the keyboard or mouse. It
     takes over again after the idle time. F9 hands control over explicitly.
3. Choose the output:
   - **Keyboard / mouse:** `SendInput`, the game must be in front.
   - **Controller (virtual Xbox pad):** needs the
     [ViGEmBus](https://github.com/nefarius/ViGEmBus) driver. Plays in the
     background: frames come from Windows Graphics Capture, so the game can
     sit behind other windows (not minimized) while you use the PC. Keys and camera
     moves are played on a virtual pad through `spec/controller_map.toml`
     (read backwards; set it to your in-game controller layout). Menu clicks
     and the mouse wheel have no pad equivalent and are skipped. The game
     shows controller button icons in this mode, unlike the keyboard
     training data.
   - In Copilot (and Agent) mode, using a physical controller counts as user
     input, like the keyboard and mouse. The agent's own virtual pad is ignored.
4. Optionally type a prompt. Leave it empty for autonomous play. The prompt
   can be changed while running.
5. Press **Start** and click the game window within the 5 s countdown.

Safety:

- **Dry run** is on by default. The model runs and its actions are shown, but
  no input is sent.
- With keyboard/mouse output, the run pauses while the game is not the
  foreground window: held keys are released and no input is sent (Windows
  delivers keyboard and mouse input to the focused window only). It resumes
  when the game is in front again.
- With controller output, the run continues in the background.
- Keyboard/mouse input while the game is in the background, and the click
  that brings it back, never stop the agent. Using a physical controller
  always counts as user input.
- Check background play once with `cargo run --release --example pad_probe`
  (another window in front): it captures the game and turns the camera and
  walks via the virtual pad, then reports whether the game reacted.
- **F8** stops the run from anywhere and releases every key. The app refuses
  to start if it cannot install the keyboard hook that F8 needs.
- The run also stops on Stop, a lost game window, or any output that is not a
  valid action.
- Capture copies the screen, so keep the app window beside the game, not on
  top of it.
- `spec/privacy_masks.toml` is required. Frames are masked before they are
  shown or sent to the model.
- Recording from the app (Manual mode) is not available yet. Use the Web UI
  **Collect** tab instead.

Paths are found from the working directory. Override them with the environment
variables `AUTO_PLAY_ROOT` (repository root) and `LLAMA_SERVER` (server
executable).

### Library and tests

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
| `prompt`                         | chat prompt identical to training (golden file `tests/fixtures/prompt.json`)   |
| `hooks`                          | low-level hooks: F8, F9 and physical (non-injected) user input                 |
| `runner`                         | background play loop for the app: capture, mask, step, pace, publish status    |

**Capture notes:**

- The game must be visible and not minimized.
- The runner makes itself per-monitor DPI aware, so display scaling such as
  125% does not crop the frame.

## Privacy

- Recorded or captured frames are masked before they are saved or sent to any
  model. The fixed regions, such as the UID, are listed in
  `spec/privacy_masks.toml`.
- Masks are applied at full resolution, before downscaling.
- Recordings of your own play are reviewed in the Web UI, where you can mask
  more regions or delete frames. Only approved sessions are exported. See
  [Privacy while recording](#privacy-while-recording).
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
  collect/        recording your own play, review edits, parquet export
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
`train/tests/test_collect.py` also runs in the minimal collection
environment (install `pytest` there as well).

## Roadmap

- [x] Phase 0: model choice, QLoRA fits in 6 GB, GGUF export, token audit, latency measured with the game running
- [x] Training pipeline (LightningCLI, adapter checkpoints, resume) and Lumine 7B distillation
- [x] Offline evaluation (metrics, copy-previous baseline, GGUF through `llama-server`)
- [ ] Stage 1 full training run
- [x] egui app: model picker, Agent / Manual / Copilot, prompt, preview, dry run, F8 / F9
- [x] Data collection from your own play (Web UI Collect tab, review, masking, parquet export)
- [ ] Automatic privacy checks while recording (sensitive-screen drop, OCR masking)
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
