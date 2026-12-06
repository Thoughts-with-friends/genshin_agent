"""Background jobs for the Web UI: sequential argv steps, a log file, graceful stop.

A job is a list of commands run one after another (for example merge, then
GGUF conversion). Commands are argv lists built by the server from a fixed set
of job kinds; no shell is involved. Only one GPU job runs at a time.

Graceful stop: the job's environment carries GENSHIN_STOP_FILE. Training
(`train.train.AdapterCheckpoint`) and labeling poll that file and finish
cleanly, saving what they have. Kill terminates the whole process tree.
"""

import itertools
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

STOP_ENV = "GENSHIN_STOP_FILE"


@dataclass
class Job:
    id: str
    kind: str
    title: str
    steps: list[list[str]]
    gpu: bool
    log: Path
    stop_file: Path
    status: str = "queued"  # queued | running | done | failed | stopped | killed
    step: int = 0
    returncode: int | None = None
    started: float = field(default_factory=time.time)
    ended: float | None = None
    proc: subprocess.Popen | None = None

    def info(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "status": self.status,
                "step": self.step, "steps": len(self.steps), "gpu": self.gpu,
                "returncode": self.returncode, "started": self.started, "ended": self.ended,
                "commands": [" ".join(Path(a).name if i == 0 else a for i, a in enumerate(s))
                             for s in self.steps]}


class JobManager:
    def __init__(self, root: Path, cwd: Path):
        self.root = root
        self.cwd = cwd
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._seq = itertools.count(1)

    def busy_gpu(self) -> Job | None:
        return next((j for j in self.jobs.values() if j.gpu and j.status in ("queued", "running")), None)

    def start(self, kind: str, title: str, steps: list[list[str]], gpu: bool = True) -> Job:
        with self._lock:
            if gpu and (busy := self.busy_gpu()):
                raise RuntimeError(f"GPU busy: job {busy.id} ({busy.title})")
            jid = f"{time.strftime('%Y%m%d-%H%M%S')}-{next(self._seq)}"
            job = Job(jid, kind, title, steps, gpu, self.root / f"{jid}.log", self.root / f"{jid}.stop")
            self.jobs[jid] = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def _run(self, job: Job) -> None:
        env = {**os.environ, STOP_ENV: str(job.stop_file), "PYTHONUNBUFFERED": "1",
               "PYTHONIOENCODING": "utf-8"}
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        job.status = "running"
        with job.log.open("ab") as log:
            for i, argv in enumerate(job.steps):
                job.step = i
                log.write(f"$ {' '.join(argv)}\n".encode())
                log.flush()
                try:
                    job.proc = subprocess.Popen(argv, cwd=self.cwd, env=env, stdout=log,
                                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                                creationflags=flags)
                except OSError as e:
                    log.write(f"failed to start: {e}\n".encode())
                    job.returncode = -1
                    break
                job.returncode = job.proc.wait()
                if job.returncode != 0 or job.status == "killed" or job.stop_file.exists():
                    break
        job.ended = time.time()
        if job.status != "killed":
            if job.stop_file.exists():
                job.status = "stopped"
            else:
                job.status = "done" if job.returncode == 0 else "failed"
        job.stop_file.unlink(missing_ok=True)

    def get(self, jid: str) -> Job:
        if jid not in self.jobs:
            raise KeyError(jid)
        return self.jobs[jid]

    def stop(self, jid: str) -> None:
        """Asks the running step to finish cleanly; later steps are skipped."""
        job = self.get(jid)
        if job.status == "running":
            job.stop_file.write_text("stop")

    def kill(self, jid: str) -> None:
        job = self.get(jid)
        if job.status != "running" or job.proc is None:
            return
        job.status = "killed"
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(job.proc.pid)],
                           capture_output=True, check=False)
        else:
            job.proc.kill()

    def read_log(self, jid: str, offset: int = 0, limit: int = 256_000) -> tuple[str, int]:
        """Log text from `offset` bytes; returns (text, next offset)."""
        path = self.get(jid).log
        if not path.exists():
            return "", offset
        with path.open("rb") as f:
            f.seek(offset)
            data = f.read(limit)
        return data.decode("utf-8", errors="replace"), offset + len(data)


def stop_requested() -> bool:
    """True when the Web UI asked the current job to stop (see GENSHIN_STOP_FILE)."""
    path = os.environ.get(STOP_ENV)
    return bool(path) and Path(path).exists()
