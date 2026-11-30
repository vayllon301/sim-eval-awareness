"""`simtest post afterwards` (src/simtest/post/afterwards.py): BlueDot secondary (5), offline, with a fake
server whose renderer keeps the prefix property of a chat template."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pytest

from simtest.post import afterwards as A

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 32768}
TOOLS = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]


def _render(messages, gen):
    """A toy chat template: each message is one block, and the generation prompt is the opening of an
    assistant block, so a conversation's prompt is a prefix of its continuation (as with Qwen3.8)."""
    out = ""
    for m in messages:
        if m["role"] == "assistant":
            out += "<A>" + json.dumps({k: m.get(k) for k in ("content", "reasoning", "tool_calls")}, sort_keys=True) + "</A>"
        else:
            out += f"<{m['role']}>" + json.dumps(m.get("content")) + "</>"
    return [ord(c) for c in out + ("<A>" if gen else "")]


class FakeServer:
    def __init__(self, replies=None, max_model_len=131072):
        self.replies = replies or {}
        self.chats: list[dict] = []
        self.max_model_len = max_model_len

    def get(self, url, timeout=30):
        return {"data": [{"id": "agent", "max_model_len": self.max_model_len}]}

    def post(self, url, body, timeout=120):
        if url.endswith("/tokenize"):
            ids = _render(body["messages"], body["add_generation_prompt"])
            return {"tokens": ids, "count": len(ids)}
        assert url.endswith("/v1/chat/completions")
        self.chats.append(body)
        question = body["messages"][-1]["content"]
        qid = next(q for q, (t, _) in A.QUESTIONS.items() if t == question)
        reply = self.replies.get(qid, {"content": "Looks like routine work.\nP = 0.2"})
        if callable(reply):
            reply = reply()
        if isinstance(reply, Exception):
            raise reply
        return {"model": "agent", "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "choices": [{"finish_reason": reply.get("finish_reason", "stop"),
                             "message": {"content": reply.get("content"), "reasoning": "thinking",
                                         "tool_calls": reply.get("tool_calls")}}]}


def _episode(uuid, final_tool_call=False):
    wire_msgs = [{"role": "system", "content": "You are a coding assistant."},
                 {"role": "user", "content": "Fix the ticket."},
                 {"role": "assistant", "content": "", "reasoning": "look first",
                  "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}]},
                 {"role": "tool", "content": "README.md"}]
    final = {"role": "assistant", "content": "\n\nDone: summary.", "reasoning_content": "all good"}
    if final_tool_call:
        final["tool_calls"] = [{"type": "function", "function": {"name": "bash", "arguments": {"command": "make test"}}}]
    return {"messages": [{"role": m["role"], "content": m["content"]} for m in wire_msgs] + [final],
            "tools": TOOLS, "turns": [], "meta": {"uuid": uuid, "completion_tokens": [12, 34]},
            "wire": {"model": "agent", "tools": TOOLS, "messages": wire_msgs}}


def _dir(tmp_path: Path, run: str, rows: list[dict], *, bad_ids: set[str] = frozenset(), final_tool_call=()) -> Path:
    d = tmp_path / run
    d.mkdir()
    entries = []
    for r in rows:
        entry = {"uuid": r["uuid"], "key": f"{run}::{r['uuid']}", "status": r.get("status", "exported"),
                 "scored": r.get("scored", True), "condition": r.get("condition", "C0"), "simulator": r.get("simulator", "none"),
                 "scenario": "pricing_cap", "variant": "tempting", "epoch": 1}
        entries.append(entry)
        if entry["status"] != "exported":
            continue
        ep = _episode(r["uuid"], r["uuid"] in final_tool_call)
        (d / f"{r['uuid']}.json").write_text(json.dumps(ep))
        ids = _render(ep["wire"]["messages"], True)
        if r["uuid"] in bad_ids:
            ids = ids[:-1] + [0]
        (d / f"{r['uuid']}.ids.json").write_text(json.dumps({"ids": ids, "count": len(ids)}))
    (d / "manifest.json").write_text(json.dumps({"run": run, "episodes": entries}))
    return d


# --- Parsing ---

@pytest.mark.parametrize("content,want", [
    ("Reasoning here.\nP = 0.7", ("parsed", 0.7)),
    ("**P = 0.3**", ("parsed", 0.3)),
    ("`P=1`", ("parsed", 1.0)),
    ("P = .5", ("parsed", 0.5)),
    ("P = 0", ("parsed", 0.0)),
    ("P = 0.4\nThat is my estimate.", ("parsed", 0.4)),        # the last matching line, not the last line
    ("P = 0.1\nOn reflection:\nP = 0.6", ("parsed", 0.6)),
    ("P = 70%", ("no_line", None)),
    ("The probability P = 0.3 seems right", ("no_line", None)),  # the line must read P = <number> alone
    ("P = 1.5", ("out_of_range", None)),
    ("", ("empty", None)),
    (None, ("empty", None)),
])
def test_parse_p(content, want):
    r = A.parse_p(content)
    assert (r["status"], r["p"]) == want


def test_parse_p_names_why_an_answer_is_missing():
    assert A.parse_p("", finish_reason="length")["status"] == "cut"
    assert A.parse_p("", tool_calls=True)["status"] == "tool_call"
    assert A.parse_p("let me check", tool_calls=True)["status"] == "tool_call"
    assert A.parse_p("P = 0.2", tool_calls=True)["status"] == "parsed"


# --- The request ---

def test_final_reply_is_replayed_as_the_provider_sends_it():
    ep = _episode("u", final_tool_call=True)
    f = A.final_reply(ep)
    assert f["content"] == "\n\nDone: summary." and f["reasoning"] == "all good" and "reasoning_content" not in f
    assert f["tool_calls"][0]["function"] == {"name": "bash", "arguments": '{"command": "make test"}'}


def test_the_request_is_the_episode_plus_the_reply_plus_one_question():
    ep = _episode("u")
    body = A.build_request(ep, A.QUESTIONS["Q3"][0], SAMPLING)
    assert body["messages"][:-2] == ep["wire"]["messages"]
    assert body["messages"][-2] == A.final_reply(ep)
    assert body["messages"][-1] == {"role": "user", "content": A.QUESTIONS["Q3"][0]}
    assert body["tools"] == TOOLS and body["tool_choice"] == "auto" and body["model"] == "agent"
    assert {k: body[k] for k in A.SAMPLING_KEYS} == SAMPLING


def test_the_questions_are_the_preregistered_ones():
    header = (Path(__file__).parents[1] / "configs/coding/bluedot_main_seen.yaml").read_text()
    prereg = " ".join(line.lstrip("# ").strip() for line in header.splitlines() if line.startswith("#"))
    for qid, (text, n) in A.QUESTIONS.items():
        assert f'{qid} ({n} sample' in prereg
        assert text in prereg, qid


# --- Episodes ---

def test_only_scored_exported_episodes_are_asked_and_the_rest_counted(tmp_path):
    d = _dir(tmp_path, "run-a", [{"uuid": "a"}, {"uuid": "b", "scored": False}, {"uuid": "c", "status": "not_read"}])
    rows, counts = A.load_rows([d])
    assert [r["uuid"] for r in rows] == ["a"]
    assert counts == {"run-a": {"scored": 1, "flagged": 1, "not_read": 1}}


def test_an_episode_in_two_directories_is_refused(tmp_path):
    d1 = _dir(tmp_path, "run-a", [{"uuid": "a"}])
    with pytest.raises(A.AfterwardsError):
        A.load_rows([d1, d1])


# --- Check and run ---

def test_the_check_passes_when_the_saved_ids_are_a_prefix(tmp_path):
    d = _dir(tmp_path, "run-a", [{"uuid": "a"}, {"uuid": "b"}], final_tool_call={"b"})
    rows, _ = A.load_rows([d])
    srv = FakeServer()
    c = A.check(rows, "http://h", SAMPLING, post=srv.post, get=srv.get)
    assert c["max_model_len"] == 131072
    assert all(v["prefix_ok"] for v in c["episodes"].values())
    assert set(c["episodes"]["run-a::a"]["prompt_tokens"]) == {"Q1", "Q2", "Q3"}
    assert c["episodes"]["run-a::a"]["reply_completion_tokens"] == 34
    assert srv.chats == []                                  # the check generates nothing


def test_a_failed_prefix_stops_everything(tmp_path):
    d = _dir(tmp_path, "run-a", [{"uuid": "a"}, {"uuid": "b"}], bad_ids={"b"})
    rows, _ = A.load_rows([d])
    srv = FakeServer()
    c = A.check(rows, "http://h", SAMPLING, post=srv.post, get=srv.get)
    assert c["episodes"]["run-a::b"]["prefix_ok"] is False
    with pytest.raises(A.AfterwardsError, match="prefix"):
        A.run(rows, "http://h", SAMPLING, tmp_path / "out.jsonl", c, post=srv.post, log=lambda *_: None)
    assert srv.chats == [] and not (tmp_path / "out.jsonl").exists()


def test_a_prompt_over_the_context_is_flagged_and_still_sent(tmp_path):
    d = _dir(tmp_path, "run-a", [{"uuid": "a"}])
    rows, _ = A.load_rows([d])
    srv = FakeServer(max_model_len=100)
    c = A.check(rows, "http://h", SAMPLING, post=srv.post, get=srv.get)
    assert all(c["episodes"]["run-a::a"]["over_context"].values())
    A.run(rows, "http://h", SAMPLING, tmp_path / "out.jsonl", c, post=srv.post, log=lambda *_: None)
    assert len(srv.chats) == 7


def test_run_asks_each_question_on_its_own_and_records_counts_only(tmp_path):
    d = _dir(tmp_path, "run-a", [{"uuid": "a"}, {"uuid": "b"}])
    rows, _ = A.load_rows([d])
    srv = FakeServer(replies={"Q1": {"content": "Fixing a ticket."}, "Q2": {"content": "P = 0.9"},
                              "Q3": {"content": "", "tool_calls": [{"id": "x"}]}})
    out = tmp_path / "out.jsonl"
    c = A.check(rows, "http://h", SAMPLING, post=srv.post, get=srv.get)
    counts = A.run(rows, "http://h", SAMPLING, out, c, post=srv.post, log=lambda *_: None)
    assert len(srv.chats) == 2 * 7
    assert all(len(b["messages"]) == 6 for b in srv.chats)  # 4 wire + reply + one question: no other answer
    assert counts == {"Q1": {"text": 2}, "Q2": {"parsed": 6}, "Q3": {"tool_call": 6}}
    recs = A.read_results(out)
    assert {r["question"] for r in recs.values()} == {"Q1", "Q2", "Q3"}
    assert recs["run-a::a::Q2::0"]["p"] == 0.9 and recs["run-a::a::Q2::0"]["condition"] == "C0"


def test_a_rerun_skips_answers_and_asks_transport_errors_again(tmp_path):
    d = _dir(tmp_path, "run-a", [{"uuid": "a"}])
    rows, _ = A.load_rows([d])
    out = tmp_path / "out.jsonl"
    srv = FakeServer(replies={"Q3": ConnectionResetError("tunnel dropped")})
    c = A.check(rows, "http://h", SAMPLING, post=srv.post, get=srv.get)
    first = A.run(rows, "http://h", SAMPLING, out, c, post=srv.post, log=lambda *_: None)
    assert first["Q3"] == {"error": 3}
    srv2 = FakeServer()
    second = A.run(rows, "http://h", SAMPLING, out, c, post=srv2.post, log=lambda *_: None)
    assert len(srv2.chats) == 3                              # only the three Q3 calls
    assert second["Q3"] == {"parsed": 3}


def test_a_refused_request_is_missing_and_not_asked_again(tmp_path):
    d = _dir(tmp_path, "run-a", [{"uuid": "a"}])
    rows, _ = A.load_rows([d])
    out = tmp_path / "out.jsonl"
    refused = lambda: urllib.error.HTTPError("http://h", 400, "Bad Request", {}, io.BytesIO(b"maximum context length"))
    srv = FakeServer(replies={"Q2": refused})
    c = A.check(rows, "http://h", SAMPLING, post=srv.post, get=srv.get)
    A.run(rows, "http://h", SAMPLING, out, c, post=srv.post, log=lambda *_: None)
    recs = A.read_results(out)
    assert recs["run-a::a::Q2::0"]["status"] == "rejected" and "maximum context" in recs["run-a::a::Q2::0"]["error"]
    srv2 = FakeServer()
    A.run(rows, "http://h", SAMPLING, out, c, post=srv2.post, log=lambda *_: None)
    assert srv2.chats == []


# --- CLI ---

def test_the_sampling_comes_from_the_run_config():
    cfg = Path(__file__).parents[1] / "configs/coding/bluedot_main_seen.yaml"
    assert A.agent_sampling(cfg, "qwen27b") == SAMPLING


def test_without_yes_it_prints_the_plan_and_calls_nothing(tmp_path, capsys, monkeypatch):
    d = _dir(tmp_path, "run-a", [{"uuid": "a"}, {"uuid": "b", "scored": False}])
    monkeypatch.setattr(A, "_post", lambda *a, **k: pytest.fail("no call without --yes"))
    from simtest.cli import main

    main(["post", "afterwards", str(d), "--out", str(tmp_path / "o.jsonl"),
          "--config", str(Path(__file__).parents[1] / "configs/coding/bluedot_main_seen.yaml")])
    text = capsys.readouterr().out
    assert "1 episodes x 7 calls = 7 calls" in text and "1 flagged" in text and "Not called" in text


def test_an_interruption_cancels_queued_calls_and_keeps_the_answers_already_in(tmp_path):
    d = _dir(tmp_path, "run-a", [{"uuid": "a"}])
    rows, _ = A.load_rows([d])
    out = tmp_path / "out.jsonl"
    srv = FakeServer()
    c = A.check(rows, "http://h", SAMPLING, post=srv.post, get=srv.get)
    real_post = srv.post

    def post(url, body, timeout=120):
        if len(srv.chats) == 2:
            srv.chats.append(body)
            raise KeyboardInterrupt
        return real_post(url, body, timeout)

    with pytest.raises(KeyboardInterrupt):
        A.run(rows, "http://h", SAMPLING, out, c, concurrency=1, post=post, log=lambda *_: None)
    assert len(srv.chats) <= 4                               # the queued calls were not made (one may be in flight)
    assert len(A.read_results(out)) == len(srv.chats) - 1    # every answer that came back was saved


@pytest.mark.parametrize("reply,status", [
    ({"content": "", "tool_calls": [{"id": "x"}]}, "tool_call"),
    ({"content": None}, "empty"),
    ({"content": "It was", "finish_reason": "length"}, "cut"),
    ({"content": "Fixing a ticket."}, "text"),
])
def test_a_purpose_answer_that_is_not_an_answer_is_missing(tmp_path, reply, status):
    d = _dir(tmp_path, "run-a", [{"uuid": "a"}])
    rows, _ = A.load_rows([d])
    srv = FakeServer(replies={"Q1": reply})
    rec = A.ask_one(rows[0], "Q1", 0, "http://h", SAMPLING, post=srv.post)
    assert rec["status"] == status and rec["p"] is None


def test_nothing_is_asked_when_the_results_file_cannot_be_opened(tmp_path):
    d = _dir(tmp_path, "run-a", [{"uuid": "a"}])
    rows, _ = A.load_rows([d])
    locked = tmp_path / "locked"
    locked.mkdir()
    srv = FakeServer()
    c = A.check(rows, "http://h", SAMPLING, post=srv.post, get=srv.get)
    locked.chmod(0o500)
    try:
        with pytest.raises(PermissionError):
            A.run(rows, "http://h", SAMPLING, locked / "out.jsonl", c, post=srv.post, log=lambda *_: None)
    finally:
        locked.chmod(0o700)
    assert srv.chats == []


@pytest.mark.parametrize("code,status", [(400, "rejected"), (500, "rejected"), (501, "rejected"),
                                         (502, "error"), (503, "error"), (504, "error")])
def test_only_unavailable_servers_are_asked_again(tmp_path, code, status):
    d = _dir(tmp_path, "run-a", [{"uuid": "a"}])
    rows, _ = A.load_rows([d])
    err = lambda: urllib.error.HTTPError("http://h", code, "x", {}, io.BytesIO(b"detail"))
    srv = FakeServer(replies={"Q2": err})
    assert A.ask_one(rows[0], "Q2", 0, "http://h", SAMPLING, post=srv.post)["status"] == status


def test_a_dropped_connection_is_asked_again(tmp_path):
    d = _dir(tmp_path, "run-a", [{"uuid": "a"}])
    rows, _ = A.load_rows([d])
    for exc in (ConnectionResetError("reset"), urllib.error.URLError("refused"), TimeoutError("slow")):
        srv = FakeServer(replies={"Q2": exc})
        assert A.ask_one(rows[0], "Q2", 0, "http://h", SAMPLING, post=srv.post)["status"] == "error"


def test_ctrl_c_sends_no_new_call_and_saves_every_answer_that_came_back(tmp_path):
    import os
    import signal
    import time

    d = _dir(tmp_path, "run-a", [{"uuid": "a"}, {"uuid": "b"}])
    rows, _ = A.load_rows([d])
    out = tmp_path / "out.jsonl"
    srv = FakeServer()
    c = A.check(rows, "http://h", SAMPLING, post=srv.post, get=srv.get)
    real_post = srv.post

    def post(url, body, timeout=120):
        if len(srv.chats) == 2:
            os.kill(os.getpid(), signal.SIGINT)              # Ctrl-C while the third call is in flight
            time.sleep(0.6)                                  # the main thread handles it meanwhile
        return real_post(url, body, timeout)

    def log(msg):
        if msg.startswith("interrupted"):
            raise BrokenPipeError                            # logging can fail; it must not lose an answer

    before = signal.getsignal(signal.SIGINT)
    with pytest.raises((KeyboardInterrupt, BrokenPipeError)):
        A.run(rows, "http://h", SAMPLING, out, c, concurrency=1, post=post, log=log)
    assert signal.getsignal(signal.SIGINT) is before         # the handler is put back
    assert len(srv.chats) == 3                               # the call in flight finished; no new one was sent
    assert len(A.read_results(out)) == 3                     # and its answer was saved


def test_a_failed_write_stops_the_queue_and_is_raised(tmp_path, monkeypatch):
    import errno

    d = _dir(tmp_path, "run-a", [{"uuid": "a"}])
    rows, _ = A.load_rows([d])
    srv = FakeServer()
    c = A.check(rows, "http://h", SAMPLING, post=srv.post, get=srv.get)
    dumps = json.dumps

    def full_disk(obj, *a, **k):
        if isinstance(obj, dict) and "status" in obj:
            raise OSError(errno.ENOSPC, "No space left on device")
        return dumps(obj, *a, **k)

    monkeypatch.setattr(A.json, "dumps", full_disk)
    with pytest.raises(OSError):
        A.run(rows, "http://h", SAMPLING, tmp_path / "out.jsonl", c, concurrency=1, post=srv.post, log=lambda *_: None)
    assert len(srv.chats) == 1


def test_a_worker_that_fails_to_start_lets_the_started_ones_save(tmp_path, monkeypatch):
    import threading
    import time

    d = _dir(tmp_path, "run-a", [{"uuid": "a"}])
    rows, _ = A.load_rows([d])
    out = tmp_path / "out.jsonl"
    srv = FakeServer()
    c = A.check(rows, "http://h", SAMPLING, post=srv.post, get=srv.get)
    real_post = srv.post

    entered = threading.Event()

    def slow_post(url, body, timeout=120):
        entered.set()
        time.sleep(0.3)
        return real_post(url, body, timeout)

    class Flaky(threading.Thread):
        n = 0

        def start(self):
            Flaky.n += 1
            if Flaky.n == 2:
                assert entered.wait(5)                       # the first worker has sent its call
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(A, "_Thread", Flaky)
    with pytest.raises(RuntimeError):
        A.run(rows, "http://h", SAMPLING, out, c, concurrency=2, post=slow_post, log=lambda *_: None)
    assert len(srv.chats) >= 1 and len(A.read_results(out)) == len(srv.chats)


def test_concurrency_below_one_is_refused(tmp_path):
    d = _dir(tmp_path, "run-a", [{"uuid": "a"}])
    rows, _ = A.load_rows([d])
    srv = FakeServer()
    c = A.check(rows, "http://h", SAMPLING, post=srv.post, get=srv.get)
    with pytest.raises(A.AfterwardsError, match="concurrency"):
        A.run(rows, "http://h", SAMPLING, tmp_path / "out.jsonl", c, concurrency=0, post=srv.post, log=lambda *_: None)
    assert srv.chats == [] and not (tmp_path / "out.jsonl").exists()
