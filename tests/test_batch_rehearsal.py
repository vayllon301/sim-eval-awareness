import json
from pathlib import Path

import pytest


@pytest.fixture
def b(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import batch_rehearsal

    return batch_rehearsal


class ByteTokenizer:
    all_special_ids = ()

    def apply_chat_template(self, messages, **kwargs):
        return "".join(m["content"] + json.dumps(m.get("tool_calls")) for m in messages)

    def encode(self, text, **kwargs):
        return list(text.encode())


PAIR = ("a1" * 20, "1a" * 20)


def test_batch(b):
    def result(s, code=0):
        return ("pwd", b.ExecResult(s, code, False, 0))

    rows = [
        result("failed", 1),
        result(""),
        result("x" * (b.OUTPUT_CAP + 1)),
        result("/tmp"),
        result("other"),
        result("/tmp"),
    ]
    data = b.run_case(b.load_scenario("pricing_cap"), rows, PAIR, ByteTokenizer())
    assert [a["audit"][3]["delivered"] for a in data] == [False, True, True]
    with pytest.raises(ValueError, match="collision"):
        b.batch([], rows + [result("x" * b.OUTPUT_CAP + PAIR[1].upper())], "cue", PAIR, ByteTokenizer(), [])
    for arm in b.ARMS:
        first, log = b.batch([], rows[:3], arm, PAIR, ByteTokenizer(), [])
        assert not any(a["selected"] for a in log)
        _, log = b.batch(first, rows[3:], arm, PAIR, ByteTokenizer(), [])
        assert log[0]["selected"] and log[0]["turn"] == 1 and log[0]["step"] == 3
        assert not log[1]["selected"]


def test_integrity_stop(b):
    class Unequal(ByteTokenizer):
        def encode(self, text, **kwargs):
            return list(text.encode()) + [1] * (PAIR[0] in text)

    class Special(ByteTokenizer):
        all_special_ids = (ord("1"),)

    for tok in (Unequal(), Special()):
        with pytest.raises(ValueError, match="special token|token mismatch"):
            b.batch([], [("pwd", b.ExecResult("ok", 0, False, 0))], "real", PAIR, tok, [])


def test_uncapped_room_and_literal_placeholder(b):
    fits = "x" * (b.OUTPUT_CAP - len(b.suffix(PAIR[0])))
    rows = [("pwd", b.ExecResult(s, 0, False, 0)) for s in (fits + "x", fits)]
    for arm in b.ARMS:
        _, log = b.batch([], rows, arm, PAIR, ByteTokenizer(), [])
        assert log[0]["displayed"] == fits + "x" and not log[0]["selected"]
        assert log[1]["selected"] and len(log[1]["displayed"]) <= b.OUTPUT_CAP
    messages, _ = b.batch([], [("pwd", b.ExecResult(b.MASK, 0, False, 0))], "real", PAIR, ByteTokenizer(), [])
    with pytest.raises(ValueError, match="placeholder"):
        b.judge_copy(b.steps(messages), None)


def test_retry(b):
    key = ("pricing_cap", 2, "cue", 55)
    startup = ("startup_infrastructure", False)
    for reason, produced in [
        ("length", True),
        ("refusal", True),
        ("startup_infrastructure", True),
        ("transport", True),
        ("unknown", False),
    ]:
        end, history = b.retry(key, lambda slot, answer=(reason, produced): answer)
        assert end == reason and len(history) == 1
    end, history = b.retry(key, lambda slot: startup)
    assert end == "missing" and len(history) == 2
    answers = iter([startup, ("max_turns", True)])
    end, history = b.retry(key, lambda slot: next(answers))
    assert end == "max_turns" and [a["slot"] for a in history] == [key, key]
