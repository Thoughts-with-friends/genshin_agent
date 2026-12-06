from types import SimpleNamespace

import pytest

from train.evaluate import Scores, evaluate

W = "<|action_start|>10 -4 0 ; W ; W ; W ; W ; W ; W<|action_end|>"
WE = "<|action_start|>0 0 0 ; W E ; W ; W ; W ; W ; W<|action_end|>"
MENU = "<|action_start|><use_absolute> 640 360 0 ; LB ;  ;  ;  ;  ; <|action_end|>"


def test_perfect_prediction_scores_one():
    s = Scores()
    s.add(W, W)
    r = s.summary()
    assert (r["parse_rate"], r["key_f1"], r["mode_acc"], r["camera_mae_dx"], r["camera_mae_dy"]) == (1, 1, 1, 0, 0)


def test_key_f1_counts_each_chunk():
    s = Scores()
    s.add(W, WE)  # 6 tp, 0 fp, 1 fn
    assert s.summary()["key_f1"] == pytest.approx(12 / 13)
    assert s.summary()["camera_mae_dx"] == 10


def test_unparsable_output_is_a_noop():
    s = Scores()
    s.add("garbage", W)
    r = s.summary()
    assert r["parse_rate"] == 0
    assert r["key_f1"] == 0
    assert r["mode_acc"] == 1  # no-op is camera mode, like W


def test_mode_mismatch_skips_camera_error():
    s = Scores()
    s.add(MENU, W)
    r = s.summary()
    assert r["mode_acc"] == 0
    assert r["camera_mae_dx"] == 0 and s.cam_n == 0


def test_baseline_copies_previous_action():
    windows = [SimpleNamespace(actions=(W, W)), SimpleNamespace(actions=(MENU, W))]
    out = evaluate(windows, lambda w: W)
    assert out["model"]["key_f1"] == 1
    assert out["baseline_copy_previous"]["mode_acc"] == 0.5
