"""Data collection: action building, masks, session review edits, parquet export, Web UI API.

No game, GPU or torch needed (the minimal `reqs_to_collect_data.txt` environment).
"""

import json
import struct
import threading
import urllib.request

import pytest
from PIL import Image

from train.collect import store
from train.collect.actions import Rect, build_action, key_name
from train.collect.masks import apply_masks, check_rect
from train.collect.recorder import ChatFilter
from train.utils.action import parse_action

RECT = Rect(100, 50, 1920, 1080)
NOOP = "<|action_start|>0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>"


def test_key_names_match_playback_vocabulary():
    assert [key_name(v) for v in (0x57, 0x20, 0xA0, 0x11, 0x31, 0x70, 0x7B, 0x0D)] == \
        ["W", "Space", "Shift", "Ctrl", "one", "One", "Twelve", "Enter"]
    assert key_name(0x5B) is None  # Windows key is never recorded


def test_idle_window_is_the_dataset_noop():
    assert build_action(set(), [], None, RECT) == NOOP


def test_held_key_tap_motion_and_wheel():
    held = {"W"}
    events = [(10, "move", (7, -3)), (40, "down", "E"), (50, "up", "E"),
              (120, "move", (6, -3)), (150, "up", "W"), (160, "wheel", -240)]
    s = build_action(held, events, None, RECT)
    assert s == "<|action_start|>15 -8 -2 ; W ; E W ; W ; W ; W ; <|action_end|>"
    assert held == set()
    parse_action(s)


def test_visible_cursor_gives_absolute_position():
    s = build_action(set(), [(5, "down", "LB")], (100 + 960, 50 + 540), RECT)
    assert s == "<|action_start|><use_absolute> 640 360 0 ; LB ; LB ; LB ; LB ; LB ; LB<|action_end|>"
    parse_action(s)


def test_four_keys_max_and_clamped_motion():
    s = build_action({"W", "A", "S", "D", "Space"}, [(0, "move", (5000, -5000))], None, RECT)
    a = parse_action(s)
    assert (a.x, a.y) == (995, -996)
    assert all(len(c) == 4 for c in a.chunks)


def test_late_events_land_in_the_last_chunk():
    s = build_action(set(), [(250, "down", "Q")], None, RECT)
    assert parse_action(s).chunks[-1] == ("Q",)


def test_chat_filter():
    c = ChatFilter()
    assert c.feed([(0, "down", "Enter")], True) is True
    assert c.feed([], True) is True  # still typing
    assert c.feed([(0, "down", "Enter")], True) is True  # closed within the window: still dropped
    assert c.feed([], True) is False
    c.feed([(0, "down", "Enter")], True)
    assert c.feed([], False) is True and c.open is False  # cursor hidden: back in the game


def test_mask_scales_outward():
    img = Image.new("RGB", (640, 360), (255, 255, 255))
    apply_masks(img, [check_rect([1081, 697, 199, 23])])
    assert img.getpixel((540, 348)) == (0, 0, 0)  # 1081/2 rounded down
    assert img.getpixel((639, 359)) == (0, 0, 0)
    assert img.getpixel((539, 348)) == (255, 255, 255)
    with pytest.raises(ValueError):
        check_rect([1200, 0, 100, 10])


def test_raw_input_parsing():
    pytest.importorskip("ctypes.wintypes")
    import sys
    if sys.platform != "win32":
        pytest.skip("Windows only")
    from train.collect.win import HEADER_SIZE, parse_raw

    head = b"\0" * HEADER_SIZE
    kb = struct.pack("<I", 1) + head[4:] + struct.pack("<HHHHI", 0, 0, 0, 0x57, 0x100)
    assert parse_raw(kb) == [("down", "W")]
    kb_up = struct.pack("<I", 1) + head[4:] + struct.pack("<HHHHI", 0, 1, 0, 0x57, 0x101)
    assert parse_raw(kb_up) == [("up", "W")]
    ms = struct.pack("<I", 0) + head[4:] + struct.pack("<HxxHhIiiI", 0, 0x0001 | 0x0400, -120, 0, 4, -2, 0)
    assert parse_raw(ms) == [("move", (4, -2)), ("down", "LB"), ("wheel", -120)]


def make_session(root, sid="2026-12-07/10-00-00", n=4, fmt="png"):
    d = root / sid
    (d / "frames").mkdir(parents=True)
    ext = "png" if fmt == "png" else "jpg"
    rows = []
    for i in range(n):
        Image.new("RGB", (640, 360), (200, 200, 200)).save(d / f"frames/{i:06d}.{ext}")
        rows.append({"frame_index": i, "timestamp_s": i * 0.2, "action": NOOP, "file": f"frames/{i:06d}.{ext}"})
    (d / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "session.json").write_text(json.dumps({"session": sid.replace("/", " "), "format": fmt,
                                                "finished": True, "dropped": {}}), encoding="utf-8")
    return d


def test_store_delete_label_mask_approve(tmp_path):
    d = make_session(tmp_path)
    sid = "2026-12-07/10-00-00"
    assert store.list_sessions(tmp_path)[0]["frames"] == 4
    assert store.delete_frames(tmp_path, sid, [1]) == 1
    assert not (d / "frames/000001.png").exists()
    assert store.set_label(tmp_path, sid, [0, 2], "open the chest") == 2
    assert store.mask(tmp_path, sid, [0, 0, 128, 72], "all") == 3
    assert Image.open(d / "frames/000003.png").getpixel((10, 10)) == (0, 0, 0)
    store.set_approved(tmp_path, sid, True)
    page = store.frames(tmp_path, sid, 0, 10)
    assert [f["frame_index"] for f in page["frames"]] == [0, 2, 3]
    assert page["frames"][0]["label"] == "open the chest" and page["approved"]
    with pytest.raises(KeyError):
        store.session_dir(tmp_path, "../../etc")


def test_export_writes_dataset_schema(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    from train.collect.export import export_session

    make_session(tmp_path, fmt="jpeg")
    sid = "2026-12-07/10-00-00"
    store.delete_frames(tmp_path, sid, [0])
    store.set_label(tmp_path, sid, [2], "go north")
    n = export_session(tmp_path, sid, tmp_path / "out", "train")
    t = pq.read_table(next((tmp_path / "out").glob("train-collect-*.parquet")))
    assert n == 3 and t.num_rows == 3
    assert {"image", "action", "session", "frame_index", "timestamp_s", "image_sha256", "thumbnail"} <= set(t.column_names)
    row = t.slice(1, 1).to_pylist()[0]
    assert row["instruction"] == "go north"
    assert row["image"]["bytes"][:4] == b"\x89PNG"  # JPEG frames are stored as PNG like the dataset
    import io
    assert Image.open(io.BytesIO(row["thumbnail"]["bytes"])).size == (320, 180)


def test_web_ui_collect_endpoints(tmp_path, monkeypatch):
    from train.web_ui import server as srv
    from train.web_ui.jobs import JobManager

    monkeypatch.setattr(srv, "SETTINGS", tmp_path / "settings.json")
    root = tmp_path / "collect"
    make_session(root)
    httpd = srv.make_server(0, JobManager(tmp_path / "jobs", srv.ROOT))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}/api/"

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            return r.read() if path.startswith("collect/image") else json.load(r)

    try:
        assert call("collect/settings", {"dir": str(root)})["dir"] == str(root)
        s = call("collect/sessions")
        assert s["sessions"][0]["id"] == "2026-12-07/10-00-00"
        sid = s["sessions"][0]["id"]
        assert call(f"collect/frames?session={sid}&start=0&count=2")["total"] == 4
        assert call(f"collect/image?session={sid}&i=3")[:4] == b"\x89PNG"
        assert call("collect/delete", {"session": sid, "frames": [3]})["changed"] == 1
        assert call("collect/approve", {"session": sid, "approved": True})["approved"] is True
        title, steps, gpu = srv.build_job("collect", {"title": "原神", "format": "png"})
        assert not gpu and steps[0][2] == "train.collect.recorder" and str(root) in steps[0]
    finally:
        httpd.shutdown()
