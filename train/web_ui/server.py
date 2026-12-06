"""Local Web UI for datasets, distillation, training and export.

Usage:
    python -m train.web_ui.server            # http://127.0.0.1:7860
    python -m train.web_ui.server --port 7861

Standard library only (`http.server`) with plain HTML/CSS/JS in `static/`.
Binds to 127.0.0.1: the UI starts processes and must never be reachable from
other machines. Heavy work runs as jobs (see `jobs.py`); one GPU job at a time.
"""

import argparse
import csv
import io
import json
import re
import shlex
import subprocess
import sys
import time
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from train.paths import COLLECT_DIR, DATA_DIR, MODELS_DIR, ROOT
from train.collect import store
from train.web_ui.jobs import JobManager

STATIC = Path(__file__).resolve().parent / "static"
OUTPUTS = ROOT / "outputs"
RUNS = OUTPUTS / "train_runs"
DISTILL = OUTPUTS / "distill"
MERGED = OUTPUTS / "merged"
CHECKPOINTS = ROOT / "checkpoints"
BUILTIN_CONFIGS = ROOT / "train" / "configs"
# Configs edited in the UI stay out of the repository (they may hold machine paths).
USER_CONFIGS = OUTPUTS / "web_ui" / "configs"
SETTINGS = OUTPUTS / "web_ui" / "settings.json"
NAME = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
ADAPTER_DIRS = ("final", "last", "interrupted")
PY = sys.executable


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def inside(path: Path, base: Path) -> Path:
    """Resolves `path` and rejects anything outside `base` (path traversal)."""
    p = path.resolve()
    if not p.is_relative_to(base.resolve()):
        raise ApiError(HTTPStatus.FORBIDDEN, "path outside allowed directory")
    return p


def check_name(name: str) -> str:
    if not NAME.match(name or ""):
        raise ApiError(HTTPStatus.BAD_REQUEST, f"invalid name: {name!r}")
    return name


# ---------------------------------------------------------------- dataset

def shards(split: str) -> list[Path]:
    if split not in ("train", "validation"):
        raise ApiError(HTTPStatus.BAD_REQUEST, "split must be train or validation")
    return sorted((DATA_DIR / "data").glob(f"{split}-*.parquet"))


@lru_cache(maxsize=256)
def shard_meta(path: Path, mtime: float) -> list[int]:
    """Row counts per row group (parquet footer only)."""
    import pyarrow.parquet as pq

    md = pq.ParquetFile(path).metadata
    return [md.row_group(i).num_rows for i in range(md.num_row_groups)]


def rows_of(path: Path) -> list[int]:
    return shard_meta(path, path.stat().st_mtime)


@lru_cache(maxsize=8)
def row_group(path: Path, group: int, columns: tuple[str, ...]):
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).read_row_group(group, columns=list(columns)).to_pydict()


def locate(split: str, shard: int, row: int) -> tuple[Path, int, int]:
    files = shards(split)
    if not 0 <= shard < len(files):
        raise ApiError(HTTPStatus.NOT_FOUND, "shard out of range")
    groups = rows_of(files[shard])
    for g, n in enumerate(groups):
        if row < n:
            return files[shard], g, row
        row -= n
    raise ApiError(HTTPStatus.NOT_FOUND, "row out of range")


def dataset_summary() -> dict:
    out = {"data_dir_set": DATA_DIR.exists(), "splits": {}}
    for split in ("train", "validation"):
        files = shards(split)
        counts = [sum(rows_of(f)) for f in files]
        out["splits"][split] = {"shards": len(files), "rows": sum(counts), "rows_per_shard": counts}
    return out


def read_labels(path: Path) -> dict[tuple[str, int], dict]:
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            rows[(r["session"], r["frame_index"])] = r
    return rows


def frames(split: str, shard: int, start: int, count: int, labels: str | None) -> dict:
    from train.utils.action import parse_action

    files = shards(split)
    if not 0 <= shard < len(files):
        raise ApiError(HTTPStatus.NOT_FOUND, "shard out of range")
    total = sum(rows_of(files[shard]))
    teacher = read_labels(inside(DISTILL / labels, DISTILL)) if labels else {}
    items = []
    for row in range(max(0, start), min(total, start + max(1, min(count, 200)))):
        path, g, i = locate(split, shard, row)
        d = row_group(path, g, ("session", "frame_index", "action"))
        sess, idx, act = d["session"][i], d["frame_index"][i], d["action"][i]
        try:
            parse_action(act)
            valid = True
        except ValueError:
            valid = False
        t = teacher.get((sess, idx))
        items.append({"row": row, "session": sess, "frame_index": idx, "action": act,
                      "valid": valid, "teacher": t["action"] if t else None,
                      "teacher_valid": t["valid"] if t else None})
    return {"split": split, "shard": shard, "total": total, "items": items}


def frame_image(split: str, shard: int, row: int, thumb: bool) -> tuple[bytes, str]:
    from PIL import Image

    path, g, i = locate(split, shard, row)
    col = "thumbnail" if thumb else "image"
    data = row_group(path, g, (col,))[col][i]["bytes"]
    img = Image.open(io.BytesIO(data))
    fmt = (img.format or "PNG").lower()
    return data, "image/jpeg" if fmt in ("jpeg", "jpg") else f"image/{fmt}"


# ---------------------------------------------------------------- outputs

def label_files() -> list[dict]:
    out = []
    for p in sorted(DISTILL.rglob("*.jsonl")) if DISTILL.exists() else []:
        rows = read_labels(p).values()
        out.append({"path": p.relative_to(DISTILL).as_posix(), "count": len(rows),
                    "valid": sum(r["valid"] for r in rows)})
    return out


def list_configs() -> list[dict]:
    out = [{"name": p.name, "source": "builtin"} for p in sorted(BUILTIN_CONFIGS.glob("*.yaml"))]
    if USER_CONFIGS.exists():
        out += [{"name": p.name, "source": "user"} for p in sorted(USER_CONFIGS.glob("*.yaml"))]
    return out


def config_path(name: str, source: str) -> Path:
    base = USER_CONFIGS if source == "user" else BUILTIN_CONFIGS
    p = inside(base / check_name(name), base)
    if p.suffix != ".yaml":
        raise ApiError(HTTPStatus.BAD_REQUEST, "config must be .yaml")
    return p


def list_runs() -> list[dict]:
    out = []
    for metrics in sorted(RUNS.glob("*/version_*/metrics.csv")) if RUNS.exists() else []:
        run = metrics.parent
        adapters = [d for d in ADAPTER_DIRS if (run / d / "smoke.json").exists()]
        model = None
        for d in adapters:
            model = json.loads((run / d / "smoke.json").read_text()).get("model")
            break
        out.append({"run": run.relative_to(ROOT).as_posix(), "adapters": adapters, "model": model,
                    "modified": metrics.stat().st_mtime})
    return sorted(out, key=lambda r: -r["modified"])


def run_metrics(run: str, max_points: int = 2000) -> dict:
    path = inside(ROOT / run / "metrics.csv", RUNS)
    if not path.exists():
        raise ApiError(HTTPStatus.NOT_FOUND, "metrics.csv not found")
    series: dict[str, list[tuple[float, float]]] = {}
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            step = r.get("step")
            for k, v in r.items():
                if k in ("step", "epoch") or not v or not step:
                    continue
                try:
                    series.setdefault(k, []).append((float(step), float(v)))
                except ValueError:
                    pass
    for k, pts in series.items():
        if len(pts) > max_points:
            stride = len(pts) / max_points
            series[k] = [pts[int(i * stride)] for i in range(max_points)] + [pts[-1]]
    return {"run": run, "series": series}


def list_checkpoints() -> list[dict]:
    out = []
    for m in sorted(CHECKPOINTS.glob("*/manifest.json")) if CHECKPOINTS.exists() else []:
        try:
            man = json.loads(m.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            man = {}
        out.append({"name": m.parent.name, "manifest": man})
    return out


_gpu_cache: tuple[float, dict | None] = (0.0, None)


def gpu() -> dict | None:
    global _gpu_cache
    if time.time() - _gpu_cache[0] < 2:
        return _gpu_cache[1]
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=5, check=True)
        name, used, total = [s.strip() for s in r.stdout.splitlines()[0].split(",")]
        info = {"name": name, "used_mb": int(used), "total_mb": int(total)}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        info = None
    _gpu_cache = (time.time(), info)
    return info


def status(jobs: JobManager) -> dict:
    busy = jobs.busy_gpu()
    out = {"collect_dir": str(collect_root()), "training_env": True}
    try:
        from train.distill.teacher import TEACHERS, teacher_dir
        from train.models.registry import MODELS
    except ImportError:  # minimal data-collection environment (train/reqs_to_collect_data.txt)
        return {**out, "training_env": False, "data_dir_exists": DATA_DIR.exists(), "models_dir_exists": MODELS_DIR.exists(), "llama_cpp": False, "models": [],
                "teachers": [], "gpu": gpu(), "gpu_job": busy.info() if busy else None}
    return {**out,
        "data_dir_exists": DATA_DIR.exists(),
        "models_dir_exists": MODELS_DIR.exists(),
        "models": [{"name": k, "base": v.hf_id, "local": v.local_dir is not None,
                    "exportable": v.exportable} for k, v in MODELS.items()],
        "teachers": [{"name": k, "repo": v.repo, "downloaded": (teacher_dir(k) / "config.json").exists()}
                     for k, v in TEACHERS.items()],
        "llama_cpp": (ROOT / "tools" / "llama.cpp-src" / "convert_hf_to_gguf.py").exists(),
        "gpu": gpu(),
        "gpu_job": busy.info() if busy else None,
    }


# ---------------------------------------------------------------- data collection

def collect_root() -> Path:
    """Collection folder: set in the UI (settings.json), else local.toml / default."""
    if SETTINGS.exists():
        d = json.loads(SETTINGS.read_text(encoding="utf-8")).get("collect_dir")
        if d:
            return Path(d)
    return COLLECT_DIR


def set_collect_root(d: str) -> Path:
    p = Path(d.strip())
    if not p.is_absolute():
        raise ApiError(HTTPStatus.BAD_REQUEST, "collection folder must be an absolute path")
    p.mkdir(parents=True, exist_ok=True)
    data = json.loads(SETTINGS.read_text(encoding="utf-8")) if SETTINGS.exists() else {}
    data["collect_dir"] = str(p)
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return p


def _frame_list(v) -> list[int] | str:
    if v == "all":
        return "all"
    if not isinstance(v, list) or not v or len(v) > 100_000:
        raise ApiError(HTTPStatus.BAD_REQUEST, "frames must be 'all' or a non-empty list")
    return [_int(i, 0, 10**9, "frame") for i in v]


# ---------------------------------------------------------------- job kinds

def _int(v, lo: int, hi: int, name: str) -> int:
    try:
        n = int(v)
    except (TypeError, ValueError):
        raise ApiError(HTTPStatus.BAD_REQUEST, f"{name} must be an integer") from None
    if not lo <= n <= hi:
        raise ApiError(HTTPStatus.BAD_REQUEST, f"{name} must be in [{lo}, {hi}]")
    return n


def adapter_run(run: str) -> Path:
    """An adapter folder (`<run>/final` etc.) under outputs/train_runs."""
    p = inside(ROOT / run, RUNS)
    if not (p / "smoke.json").exists():
        raise ApiError(HTTPStatus.BAD_REQUEST, f"{run} has no adapter (smoke.json)")
    return p


def build_job(kind: str, a: dict) -> tuple[str, list[list[str]], bool]:
    """Returns (title, argv steps, uses GPU) for a whitelisted job kind."""
    if kind == "collect":
        fmt = a.get("format", "png")
        if fmt not in ("png", "jpeg"):
            raise ApiError(HTTPStatus.BAD_REQUEST, "format must be png or jpeg")
        title = str(a.get("title") or "原神")
        if len(title) > 100:
            raise ApiError(HTTPStatus.BAD_REQUEST, "window title too long")
        root = collect_root()
        return "record gameplay", [[PY, "-m", "train.collect.recorder", "--out", str(root), "--title", title,
                                    "--format", fmt]], False
    if kind == "collect_export":
        split = a.get("split", "train")
        if split not in ("train", "validation"):
            raise ApiError(HTTPStatus.BAD_REQUEST, "split must be train or validation")
        return "export recordings", [[PY, "-m", "train.collect.export", "--root", str(collect_root()),
                                      "--split", split]], False
    from train.distill.teacher import TEACHERS
    from train.models.registry import MODELS

    if kind == "train":
        cfg = config_path(a.get("config", ""), a.get("source", "builtin"))
        argv = [PY, "-m", "train.train", "fit", "-c", str(cfg)]
        if a.get("resume_adapter"):
            argv += ["--model.resume_adapter", str(adapter_run(a["resume_adapter"]) / "adapter")]
        argv += shlex.split(a.get("overrides", ""))
        return f"train {cfg.name}", [argv], True
    if kind == "distill":
        teacher = a.get("teacher", "lumine_7b")
        if teacher not in TEACHERS:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"unknown teacher {teacher}")
        split = a.get("split", "train")
        shards(split)
        argv = [PY, "-m", "train.distill.teacher", "--teacher", teacher, "--split", split,
                "--limit", str(_int(a.get("limit", 1000), 1, 10_000_000, "limit"))]
        if a.get("fetch"):
            argv.append("--fetch")
        if a.get("adapter"):
            argv += ["--adapter", str(adapter_run(a["adapter"]))]
        if a.get("out"):
            argv += ["--out", str(inside(DISTILL / a["out"], DISTILL))]
        return f"distill {teacher} {split}", [argv], True
    if kind == "reshard":
        teacher = a.get("teacher", "lumine_7b")
        if teacher not in TEACHERS:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"unknown teacher {teacher}")
        from train.distill.teacher import teacher_dir
        return f"reshard {teacher}", [[PY, "-m", "train.tools.reshard_safetensors",
                                        str(teacher_dir(teacher)), "--max-gb", "2"]], False
    if kind == "export":
        run = adapter_run(a.get("run", ""))
        model = json.loads((run / "smoke.json").read_text())["model"]
        if model not in MODELS or not MODELS[model].exportable:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"{model} cannot be exported to GGUF")
        name = check_name(a.get("name", ""))
        quant = a.get("quant", "Q4_K_M")
        if quant not in ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"):
            raise ApiError(HTTPStatus.BAD_REQUEST, "unsupported quant")
        frames_n = _int(a.get("frames", 2), 1, 16, "frames")
        merged = MERGED / name
        return f"export {name}", [
            [PY, "-m", "train.export.merge_lora", "--model", model, "--run", str(run), "--out", str(merged)],
            [PY, "-m", "train.export.to_gguf", "--model", model, "--merged", str(merged), "--name", name,
             "--quant", quant, "--frames", str(frames_n)],
        ], True
    if kind == "download_dataset":
        code = ("from train.paths import DATA_DIR; from huggingface_hub import snapshot_download; "
                "print(snapshot_download('koboshchan/genshinPlayData2', repo_type='dataset', local_dir=DATA_DIR))")
        return "download genshinPlayData2", [[PY, "-c", code]], False
    raise ApiError(HTTPStatus.BAD_REQUEST, f"unknown job kind {kind}")


def collect_edit(action: str, body: dict) -> dict:
    root, sid = collect_root(), str(body.get("session", ""))
    if action == "delete":
        return {"changed": store.delete_frames(root, sid, _frame_list(body.get("frames")))}
    if action == "label":
        text = str(body.get("text", ""))
        if len(text) > 500:
            raise ApiError(HTTPStatus.BAD_REQUEST, "label too long")
        return {"changed": store.set_label(root, sid, _frame_list(body.get("frames")), text)}
    if action == "mask":
        try:
            return {"changed": store.mask(root, sid, body.get("rect"), _frame_list(body.get("frames")))}
        except ValueError as e:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(e)) from None
    if action == "approve":
        store.set_approved(root, sid, bool(body.get("approved")))
        return {"approved": bool(body.get("approved"))}
    raise ApiError(HTTPStatus.NOT_FOUND, f"unknown endpoint collect/{action}")


def validate_config(text: str) -> dict:
    """Parses a config through LightningCLI (`--print_config`) without training."""
    USER_CONFIGS.mkdir(parents=True, exist_ok=True)
    tmp = USER_CONFIGS / f".validate-{time.time_ns()}.yaml"
    tmp.write_text(text, encoding="utf-8")
    try:
        r = subprocess.run([PY, "-m", "train.train", "fit", "-c", str(tmp), "--print_config"],
                           cwd=ROOT, capture_output=True, text=True, timeout=180,
                           encoding="utf-8", errors="replace")
    finally:
        tmp.unlink(missing_ok=True)
    return {"ok": r.returncode == 0, "output": (r.stdout if r.returncode == 0 else r.stderr)[-20000:]}


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    jobs: JobManager  # set by make_server
    server_version = "GenshinAgentUI/1"

    def log_message(self, fmt, *args):  # keep the console for errors only
        pass

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 2_000_000:
            raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body too large")
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            raise ApiError(HTTPStatus.BAD_REQUEST, "invalid JSON") from None

    def _dispatch(self, method: str) -> None:
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if method == "POST" and self.headers.get("Origin") not in (None, self._origin()):
                raise ApiError(HTTPStatus.FORBIDDEN, "cross-origin request")
            if url.path.startswith("/api/"):
                self._api(method, url.path[5:], q)
            elif method == "GET":
                self._static(url.path)
            else:
                raise ApiError(HTTPStatus.NOT_FOUND, "not found")
        except ApiError as e:
            self._json({"error": str(e)}, e.status)
        except (KeyError, FileNotFoundError) as e:
            self._json({"error": f"not found: {e}"}, HTTPStatus.NOT_FOUND)
        except RuntimeError as e:
            self._json({"error": str(e)}, HTTPStatus.CONFLICT)
        except (ConnectionError, BrokenPipeError):
            pass

    def _origin(self) -> str:
        return f"http://{self.headers.get('Host', '')}"

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def _static(self, path: str) -> None:
        rel = "index.html" if path in ("", "/") else path.lstrip("/")
        p = inside(STATIC / rel, STATIC)
        if not p.is_file():
            raise ApiError(HTTPStatus.NOT_FOUND, "not found")
        ctype = {".html": "text/html", ".js": "text/javascript", ".css": "text/css",
                 ".json": "application/json"}.get(p.suffix, "application/octet-stream")
        self._send(200, p.read_bytes(), f"{ctype}; charset=utf-8")

    def _api(self, method: str, route: str, q: dict) -> None:
        jobs = self.jobs
        if method == "GET":
            if route == "status":
                return self._json(status(jobs))
            if route == "dataset":
                return self._json(dataset_summary())
            if route == "frames":
                return self._json(frames(q.get("split", "validation"), _int(q.get("shard", 0), 0, 10**6, "shard"),
                                         _int(q.get("start", 0), 0, 10**9, "start"),
                                         _int(q.get("count", 24), 1, 200, "count"), q.get("labels") or None))
            if route == "frame":
                data, ctype = frame_image(q.get("split", "validation"), _int(q.get("shard", 0), 0, 10**6, "shard"),
                                          _int(q.get("row", 0), 0, 10**9, "row"), q.get("thumb") == "1")
                return self._send(200, data, ctype)
            if route == "labels":
                return self._json(label_files())
            if route == "configs":
                return self._json(list_configs())
            if route == "config":
                p = config_path(q.get("name", ""), q.get("source", "builtin"))
                return self._json({"name": p.name, "text": p.read_text(encoding="utf-8")})
            if route == "runs":
                return self._json(list_runs())
            if route == "metrics":
                return self._json(run_metrics(q.get("run", "")))
            if route == "checkpoints":
                return self._json(list_checkpoints())
            if route == "collect/sessions":
                return self._json({"dir": str(collect_root()), "sessions": store.list_sessions(collect_root())})
            if route == "collect/frames":
                return self._json(store.frames(collect_root(), q.get("session", ""),
                                               _int(q.get("start", 0), 0, 10**9, "start"),
                                               _int(q.get("count", 48), 1, 500, "count")))
            if route == "collect/image":
                p = store.image_path(collect_root(), q.get("session", ""), _int(q.get("i", 0), 0, 10**9, "i"))
                return self._send(200, p.read_bytes(), "image/png" if p.suffix == ".png" else "image/jpeg")
            if route == "jobs":
                return self._json([j.info() for j in sorted(jobs.jobs.values(), key=lambda j: -j.started)])
            if route == "log":
                text, nxt = jobs.read_log(q.get("id", ""), _int(q.get("offset", 0), 0, 10**12, "offset"))
                return self._json({"text": text, "offset": nxt, "job": jobs.get(q["id"]).info()})
        else:
            body = self._body()
            if route == "config/save":
                p = config_path(body.get("name", ""), "user")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body.get("text", ""), encoding="utf-8")
                return self._json({"name": p.name, "source": "user"})
            if route == "config/validate":
                return self._json(validate_config(body.get("text", "")))
            if route == "collect/settings":
                return self._json({"dir": str(set_collect_root(str(body.get("dir", ""))))})
            if route.startswith("collect/"):
                return self._json(collect_edit(route[8:], body))
            if route == "jobs":
                if body.get("kind") == "collect" and any(
                        j.kind == "collect" and j.status in ("queued", "running") for j in jobs.jobs.values()):
                    raise RuntimeError("already recording")
                title, steps, uses_gpu = build_job(body.get("kind", ""), body.get("args", {}))
                return self._json(jobs.start(body["kind"], title, steps, uses_gpu).info())
            if route == "jobs/stop":
                jobs.stop(body.get("id", ""))
                return self._json({"ok": True})
            if route == "jobs/kill":
                jobs.kill(body.get("id", ""))
                return self._json({"ok": True})
        raise ApiError(HTTPStatus.NOT_FOUND, f"unknown endpoint {route}")


def make_server(port: int = 7860, jobs: JobManager | None = None) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"jobs": jobs or JobManager(OUTPUTS / "web_ui" / "jobs", ROOT)})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    server = make_server(args.port)
    print(f"Genshin Agent Web UI: http://127.0.0.1:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
