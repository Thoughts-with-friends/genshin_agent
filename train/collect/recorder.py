"""Record your own Genshin Impact play as a dataset session (5 Hz frames + actions).

Usage:
    python -m train.collect.recorder --out <collect_dir> [--title 原神] [--format png|jpeg]

Writes `<out>/<YYYY-MM-DD>/<HH-MM-SS>/`:

- `frames/000000.png` ... : 640x360 frames, privacy masks applied *before*
  anything is written (`spec/privacy_masks.toml`, else `default_masks.toml`);
- `frames.jsonl`: one line per kept frame: index, time, action, file;
- `session.json`: settings and counters, rewritten as recording goes.

Each frame is paired with your keyboard/mouse input of the following 200 ms
(see `train.collect.actions`). Nothing is recorded while the game window is
not in front, so typing in other apps never reaches the files. Frames while
the in-game chat is open (Enter until Enter/Esc or until the cursor hides
again) are dropped with their input.

Stops on Ctrl+C or when the Web UI's stop file appears (GENSHIN_STOP_FILE).
Only needs Pillow and mss (`train/reqs_to_collect_data.txt`).
"""

import argparse
import json
import os
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

from train.collect.actions import STEP_MS, Rect, build_action
from train.collect.masks import load_masks, apply_masks

ROOT = Path(__file__).resolve().parents[2]
SIZE = (640, 360)
STOP_ENV = "GENSHIN_STOP_FILE"


def stop_requested() -> bool:
    path = os.environ.get(STOP_ENV)
    return bool(path) and Path(path).exists()


class ChatFilter:
    """Tracks whether the in-game chat is open, from Enter/Esc presses and the cursor."""

    def __init__(self):
        self.open = False

    def feed(self, events, cursor_visible: bool) -> bool:
        """Applies one window's events; returns True if chat was open at any time in it."""
        seen = self.open
        for _, kind, name in events:
            if kind != "down":
                continue
            if name == "Enter":
                self.open = not self.open
            elif name == "Esc":
                self.open = False
            seen = seen or self.open
        if not cursor_visible:
            self.open = False  # back in camera mode: chat is closed
        return seen


class Writer(threading.Thread):
    """Encodes and writes frames off the capture thread so 5 Hz holds."""

    def __init__(self, session: Path, fmt: str):
        super().__init__(name="writer", daemon=True)
        self.session, self.fmt = session, fmt
        self.q: queue.Queue = queue.Queue(maxsize=50)
        (session / "frames").mkdir(parents=True, exist_ok=True)
        self.index = (session / "frames.jsonl").open("a", encoding="utf-8")
        self.written = 0

    def run(self) -> None:
        while (item := self.q.get()) is not None:
            img, row = item
            if self.fmt == "png":
                img.save(self.session / row["file"], format="PNG", compress_level=6)
            else:
                img.save(self.session / row["file"], format="JPEG", quality=95)
            self.index.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.index.flush()
            self.written += 1
        self.index.close()

    def close(self) -> None:
        self.q.put(None)
        self.join()


def grab(sct, rect: Rect) -> Image.Image:
    shot = sct.grab({"left": rect.left, "top": rect.top, "width": rect.width, "height": rect.height})
    return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")


def main() -> None:
    from train.collect import win

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True, help="collection folder (a dated sub-folder is created)")
    ap.add_argument("--title", default="原神", help="exact game window title (原神 or Genshin Impact)")
    ap.add_argument("--format", choices=("png", "jpeg"), default="png", help="png matches genshinPlayData2")
    ap.add_argument("--masks", type=Path, default=None,
                    help="mask file (default: spec/privacy_masks.toml, else the bundled default_masks.toml)")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop after this long (0 = until stopped)")
    args = ap.parse_args()

    import mss

    if args.masks is None:
        local = ROOT / "spec" / "privacy_masks.toml"
        args.masks = local if local.exists() else Path(__file__).with_name("default_masks.toml")
    masks = load_masks(args.masks)  # refuse to record without the fixed masks
    if not masks:
        raise SystemExit(f"no masks in {args.masks}: refusing to record")
    win.enable_dpi_awareness()
    now = datetime.now()
    session = args.out / now.strftime("%Y-%m-%d") / now.strftime("%H-%M-%S")
    session.mkdir(parents=True, exist_ok=False)
    meta = {"session": now.strftime("%Y-%m-%d %H-%M-%S"), "created": now.isoformat(timespec="seconds"),
            "format": args.format, "image_size": list(SIZE), "fps": 1000 // STEP_MS, "masks": masks,
            "frames": 0, "dropped": {"unfocused": 0, "chat": 0, "no_window": 0}, "finished": False}

    def save_meta():
        (session / "session.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")

    save_meta()
    print(f"recording to {session}", flush=True)
    ext = "png" if args.format == "png" else "jpg"
    listener = win.RawInputListener().start()
    writer = Writer(session, args.format)
    writer.start()
    chat = ChatFilter()
    held: set[str] = set()
    pending = None  # (image, frame time, rect, tick index)
    hwnd = None
    t_start = time.perf_counter()
    tick = 0
    last_report = t_start
    try:
        with getattr(mss, "MSS", None)() if hasattr(mss, "MSS") else mss.mss() as sct:
            while not stop_requested() and not (args.max_seconds and time.perf_counter() - t_start >= args.max_seconds):
                t_tick = t_start + tick * STEP_MS / 1000
                if (delay := t_tick - time.perf_counter()) > 0:
                    time.sleep(delay)
                t_now = time.perf_counter()
                events = listener.take()
                if hwnd is None or win.client_rect(hwnd) is None:
                    hwnd = win.find_window(args.title)
                rect = win.client_rect(hwnd) if hwnd else None
                focused = rect is not None and win.is_foreground(hwnd)
                cursor = win.visible_cursor() if focused else None
                chat_seen = chat.feed(events, cursor is not None)

                # Close the window of the pending frame: its action is the input since it was taken.
                if pending is not None:
                    img, t_frame, frect, idx = pending
                    rel = [((t - t_frame) * 1000, k, v) for t, k, v in events]
                    action = build_action(held, rel, cursor, frect)
                    if not focused:
                        meta["dropped"]["unfocused"] += 1
                    elif chat_seen:
                        meta["dropped"]["chat"] += 1
                    else:
                        name = f"frames/{idx:06d}.{ext}"
                        row = {"frame_index": idx, "timestamp_s": round(t_frame - t_start, 3),
                               "action": action, "file": name}
                        writer.q.put((img, row))
                        meta["frames"] += 1
                else:
                    build_action(held, [(0, k, v) for _, k, v in events], None, Rect(0, 0, 1, 1))  # track held keys
                pending = None

                if rect is None:
                    meta["dropped"]["no_window"] += 1
                elif focused and not chat.open:
                    raw = grab(sct, rect)
                    pending = (apply_masks(raw, masks).resize(SIZE, Image.BICUBIC), t_now, rect, tick)
                tick += 1
                # Skip missed ticks instead of bursting to catch up.
                behind = int((time.perf_counter() - t_start) * 1000 // STEP_MS) - tick
                if behind > 0:
                    tick += behind
                    pending = None
                if t_now - last_report >= 10:
                    last_report = t_now
                    save_meta()
                    state = "recording" if focused else ("game not in front" if rect else "game window not found")
                    print(f"{meta['frames']} frames, dropped {meta['dropped']} ({state})", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()
        writer.close()
        meta["finished"] = True
        meta["frames"] = writer.written
        save_meta()
        print(f"stopped: {writer.written} frames in {session}", flush=True)


if __name__ == "__main__":
    main()
