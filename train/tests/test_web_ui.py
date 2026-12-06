"""Web UI: job lifecycle, GPU exclusivity, path checks. No GPU or dataset needed."""

import json
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from train.web_ui.jobs import JobManager
from train.web_ui.server import make_server

PY = sys.executable
# Polls the stop file like train.train.AdapterCheckpoint does.
STOPPABLE = ("import time; from train.web_ui.jobs import stop_requested\n"
             "while not stop_requested(): time.sleep(0.05)\nprint('saved')")


def wait(job, timeout=30):
    end = time.time() + timeout
    while job.status in ("queued", "running") and time.time() < end:
        time.sleep(0.05)
    return job.status


@pytest.fixture
def jobs(tmp_path):
    from train.paths import ROOT
    return JobManager(tmp_path / "jobs", ROOT)


def test_job_runs_steps_in_order_and_logs(jobs):
    job = jobs.start("t", "two steps", [[PY, "-c", "print('one')"], [PY, "-c", "print('two')"]], gpu=False)
    assert wait(job) == "done"
    text, _ = jobs.read_log(job.id)
    assert text.index("one") < text.index("two")


def test_failed_step_stops_the_job(jobs):
    job = jobs.start("t", "fail", [[PY, "-c", "raise SystemExit(3)"], [PY, "-c", "print('never')"]], gpu=False)
    assert wait(job) == "failed"
    assert job.returncode == 3
    assert "never" not in jobs.read_log(job.id)[0]


def test_graceful_stop(jobs):
    job = jobs.start("t", "stoppable", [[PY, "-c", STOPPABLE]], gpu=False)
    time.sleep(1.0)
    jobs.stop(job.id)
    assert wait(job) == "stopped"
    assert "saved" in jobs.read_log(job.id)[0]


def test_kill(jobs):
    job = jobs.start("t", "sleep", [[PY, "-c", "import time; time.sleep(60)"]], gpu=False)
    time.sleep(0.5)
    jobs.kill(job.id)
    assert wait(job) == "killed"


def test_one_gpu_job_at_a_time(jobs):
    job = jobs.start("t", "gpu", [[PY, "-c", "import time; time.sleep(60)"]], gpu=True)
    with pytest.raises(RuntimeError, match="GPU busy"):
        jobs.start("t", "gpu2", [[PY, "-c", "pass"]], gpu=True)
    jobs.kill(job.id)
    wait(job)


@pytest.fixture
def base(jobs):
    server = make_server(0, jobs)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def get(url):
    try:
        with urllib.request.urlopen(url) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def post(url, body, origin=None):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    if origin:
        req.add_header("Origin", origin)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_binds_loopback_only(jobs):
    server = make_server(0, jobs)
    assert server.server_address[0] == "127.0.0.1"
    server.server_close()


def test_index_and_builtin_configs(base):
    status, body = get(base + "/")
    assert status == 200 and b"Genshin Agent" in body
    status, body = get(base + "/api/configs")
    assert {"name": "stage1_pretrain.yaml", "source": "builtin"} in json.loads(body)


@pytest.mark.parametrize("path", [
    "/api/metrics?run=../../train",
    "/api/metrics?run=outputs/../../x",
    "/api/config?name=..%2F..%2Flocal.toml&source=builtin",
    "/api/frames?split=validation&labels=..%2F..%2Flocal.toml",
    "/..%2F..%2Flocal.toml",
])
def test_rejects_paths_outside_allowed_dirs(base, path):
    status, _ = get(base + path)
    assert status in (400, 403, 404)


def test_rejects_cross_origin_post(base):
    status, _ = post(base + "/api/jobs", {"kind": "download_dataset"}, origin="http://evil.example")
    assert status == 403


def test_unknown_job_kind(base):
    status, body = post(base + "/api/jobs", {"kind": "rm"})
    assert status == 400 and "unknown job kind" in body["error"]


def test_user_config_saved_outside_repo_configs(base, monkeypatch, tmp_path):
    import train.web_ui.server as srv

    monkeypatch.setattr(srv, "USER_CONFIGS", tmp_path / "configs")
    status, body = post(base + "/api/config/save", {"name": "x.yaml", "text": "seed_everything: 1\n"})
    assert status == 200 and (tmp_path / "configs" / "x.yaml").exists()
    status, _ = post(base + "/api/config/save", {"name": "../x.yaml", "text": ""})
    assert status == 400
