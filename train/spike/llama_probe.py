"""Phase 0 probe: run a GGUF checkpoint in llama-server and measure what auto_play needs.

Usage: python -m train.spike.llama_probe --ckpt checkpoints/spike-lfm3_vl --frames 4 --n 50 [--with-game]
Writes outputs/spike/<ckpt-name>-probe.json. Exits 1 if any action token is not a single id.
"""

import argparse
import base64
import io
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from train.dataloaders.frames import iter_windows
from train.models.action_tokens import ACTION_TOKENS
from train.utils.action import parse_action

ROOT = Path(__file__).resolve().parents[2]
SERVER = ROOT / "tools" / "llama.cpp" / "llama-server.exe"
DATA = Path(os.environ.get("GENSHIN_DATA_DIR", ROOT.parent / "Lumine" / "lumine-data"))


class LlamaServer:
    """llama-server child process; always killed on exit, including failed starts."""

    def __init__(self, model: Path, mmproj: Path, port: int = 8089, ctx: int = 8192,
                 startup_timeout: float = 180):
        self.model, self.mmproj, self.port, self.ctx = model, mmproj, port, ctx
        self.startup_timeout = startup_timeout
        self.proc: subprocess.Popen | None = None
        self.url = f"http://127.0.0.1:{port}"

    def __enter__(self) -> "LlamaServer":
        self.proc = subprocess.Popen(
            [str(SERVER), "-m", str(self.model), "--mmproj", str(self.mmproj), "-ngl", "99",
             "-c", str(self.ctx), "--host", "127.0.0.1", "--port", str(self.port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.time() + self.startup_timeout
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited with code {self.proc.returncode}")
                try:
                    with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                        if r.status == 200:
                            return self
                except (urllib.error.URLError, ConnectionError, TimeoutError):
                    pass
                time.sleep(0.5)
            raise RuntimeError("llama-server did not become healthy")
        except BaseException:
            self._stop()
            raise

    def __exit__(self, *exc) -> None:
        self._stop()

    def _stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
        if self.proc:
            self.proc.wait(timeout=30)

    def post(self, path: str, body: dict, timeout: float = 120) -> dict:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)


def png_data_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def vram_used_gb() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip().splitlines()[0]) / 1024


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--with-game", action="store_true")
    args = ap.parse_args()

    ckpt = args.ckpt if args.ckpt.is_absolute() else ROOT / args.ckpt
    manifest = json.loads((ckpt / "manifest.json").read_text(encoding="utf-8"))
    out = ROOT / "outputs" / "spike" / f"{ckpt.name}{'-game' if args.with_game else ''}-probe.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    result: dict = {"ckpt": ckpt.name, "frames": args.frames, "with_game": args.with_game}

    with LlamaServer(ckpt / manifest["model_file"], ckpt / manifest["mmproj_file"]) as srv:
        audit = {t: len(srv.post("/tokenize", {"content": t, "parse_special": True})["tokens"])
                 for t in ACTION_TOKENS}
        result["token_audit"] = audit
        if any(n != 1 for n in audit.values()):
            out.write_text(json.dumps(result, indent=1))
            print(json.dumps(result))
            sys.exit(1)

        latencies, parsed, outputs = [], 0, []
        for w in iter_windows(DATA, "validation", n_frames=args.frames, limit=args.n):
            content = [{"type": "image_url", "image_url": {"url": png_data_url(im)}} for im in w.images]
            content.append({"type": "text", "text": ""})
            body = {"messages": [{"role": "user", "content": content}],
                    "temperature": 0, "max_tokens": 64,
                    "chat_template_kwargs": {"enable_thinking": False}}
            t0 = time.perf_counter()
            text = srv.post("/v1/chat/completions", body)["choices"][0]["message"]["content"]
            latencies.append((time.perf_counter() - t0) * 1000)
            outputs.append(text)
            try:
                parse_action(text.strip())
                parsed += 1
            except ValueError:
                pass
        result.update({
            "n": len(latencies),
            "p50_ms": statistics.median(latencies),
            "p95_ms": statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 20 else max(latencies),
            "parse_rate": parsed / len(latencies),
            "vram_used_gb": vram_used_gb(),
            "sample_outputs": outputs[:5],
        })
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
