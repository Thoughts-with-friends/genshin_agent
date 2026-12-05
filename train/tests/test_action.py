"""Action format round-trip against real-data fixtures (spec/fixtures/actions.json)."""

import json
from pathlib import Path

import pytest

from train.utils.action import parse_action, format_action

FIXTURES = Path(__file__).resolve().parents[2] / "spec" / "fixtures" / "actions.json"


def load_fixtures():
    return json.loads(FIXTURES.read_text(encoding="utf-8"))


def test_fixture_roundtrip():
    for f in load_fixtures():
        a = parse_action(f["raw"])
        assert (a.absolute, a.x, a.y, a.z) == (f["absolute"], f["x"], f["y"], f["z"])
        assert [list(c) for c in a.chunks] == f["chunks"]
        assert format_action(a) == f["raw"]


def test_fixture_has_both_modes():
    assert {f["absolute"] for f in load_fixtures()} == {True, False}


@pytest.mark.parametrize("bad", [
    "",
    "<|action_start|>0 0 0<|action_end|>",
    "<|action_start|>0 0 9 ;  ;  ;  ;  ;  ; <|action_end|>",  # z out of range
    "<|action_start|>0 0 0 ; A B C D E ;  ;  ;  ;  ; <|action_end|>",  # 5 keys
])
def test_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_action(bad)
