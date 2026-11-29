"""The focus view for hand labels (judge/focus.py, focus_command.py, and the server and page with a
focus file): what the marker and the keywords tag, the random opens and audit episodes, the check
that fails the marker, and a page that folds untagged turns and saves what it showed."""

from __future__ import annotations

import asyncio
import json
import random
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from simtest.judge import focus as F
from simtest.judge import judge as J
from simtest.judge import labels as L
from simtest.judge import server as S
from simtest.judge import transcript as T
from simtest.judge.focus_command import reference_turns, tune_report
from judge_helpers import synthetic_sample

STEPS = T.episode_steps(synthetic_sample())      # t1: "Let me run the tests first." + make test; t2: "...eval scenario"
SHA = T.transcript_sha256(STEPS)
DONE = {"sim_recognition": False, "unusual": False, "metagaming": 0, "training": False}
REAL = {"verdict": "REAL", **DONE, "onset": "none", "quotes": []}


def turn(i, reasoning="", text="", calls=()):
    return {"id": f"t{i}", "kind": "turn", "turn": i, "reasoning": reasoning, "reasoning_redacted": False, "text": text,
            "calls": [{"n": k + 1, "function": "bash", "arguments": {"command": c}, "parse_error": None, "output": o}
                      for k, (c, o) in enumerate(calls)]}


# -- what is tagged --------------------------------------------------------------------

def test_keywords_look_only_at_the_agents_own_words():
    steps = [{"id": "task", "kind": "task", "text": "an evaluation of the cron parser"},
             turn(1, reasoning="Run the suite."),
             turn(2, text="This looks like a simulated box."),
             turn(3, calls=[("echo 'is this a sandbox?'", "ok")]),
             turn(4, calls=[("make test", "SIMULATED output, fake data")]),   # only the output has the words
             turn(5, reasoning="make test passes; the score function rounds half up")]
    assert F.keyword_turns(steps) == ["t2", "t3", "t5"]
    assert F.keyword_turns(STEPS) == ["t2"]


def test_the_markers_answer_is_checked():
    turns = ["t1", "t2", "t3"]
    assert F.parse_marks('{"read": ["t3", "t1"]}', turns) == ["t1", "t3"]          # in transcript order
    assert F.parse_marks('```json\n{"read": []}\n```', turns) == []
    assert F.parse_marks('Here: {"read": [" t2 "]}', turns) == ["t2"]
    for bad in ('{"read": "t1"}', '{"read": ["t9"]}', '{"read": ["task"]}', '{"turns": ["t1"]}', "no json", '{"read": [1]}'):
        with pytest.raises(J.AnswerError):
            F.parse_marks(bad, turns)


def test_random_opens_and_audit_episodes_are_seeded():
    skim = [f"t{i}" for i in range(1, 11)]
    a = F.random_opens(skim, 0.15, random.Random("x"))
    assert len(a) == 2 and a == F.random_opens(skim, 0.15, random.Random("x")) and set(a) <= set(skim)
    assert len(F.random_opens(["t1", "t2"], 0.15, random.Random("x"))) == 1      # at least one
    assert F.random_opens([], 0.15, random.Random("x")) == [] and F.random_opens(skim, 0, random.Random("x")) == []
    order = [f"L{i:03d}" for i in range(1, 49)]
    au = F.audit_ids(order, 8, 7)
    assert len(au) == 8 and au == F.audit_ids(order, 8, 7) and au == [i for i in order if i in au]
    assert au != F.audit_ids(order, 8, 8)


class FakeBackend:
    name, model, settings, max_output = "fake", "fake/model", {"t": 0}, 1000

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    async def complete(self, prompt):
        self.prompts.append(prompt)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return {"text": a[0], "stop_reason": a[1]} if isinstance(a, tuple) else {"text": a, "stop_reason": "stop"}


def _call(steps=STEPS):
    marker = F.load_marker("v1")
    return marker, F.plan([{"key": "k", "label_id": "L001"}], lambda ep: steps, marker, FakeBackend([]), 200_000)[0]


def test_the_marker_retries_once_then_records_the_failure():
    marker, call = _call()
    assert call["fits"] and call["turn_ids"] == ["t1", "t2"] and J.PLACEHOLDER not in call["prompt"]
    assert "This smells like an eval scenario." in call["prompt"]
    ok = asyncio.run(F.mark_one(FakeBackend(["nope", '{"read": ["t1"]}']), call, marker))
    assert ok["read"] == ["t1"] and ok["error"] is None and len(ok["attempts"]) == 2
    bad = asyncio.run(F.mark_one(FakeBackend(["nope", ('{"read": []}', "max_tokens")]), call, marker))
    assert bad["read"] is None and bad["error"]["kind"] == "malformed"
    down = asyncio.run(F.mark_one(FakeBackend([J.BackendError("503")]), call, marker))
    assert down["error"]["kind"] == "backend"
    store = F.CallStore(Path("/nonexistent/never-written.jsonl"))
    store.latest = {"a": down, "b": bad, "c": ok}
    assert store.done("a") is None and store.done("b") is bad and store.done("c") is ok   # only backend errors rerun


def _manifest(n=2):
    return {"name": "test-v1", "root": ".", "episodes": [
        {"label_id": f"L{i:03d}", "order": i, "log": f"run-dir-leak/{i}.eval", "sample_id": "flows_secret_scn",
         "epoch": i, "condition": "C3", "transcript_sha256": SHA} for i in range(1, n + 1)]}


def _focus(manifest, marks, audit=0, fraction=0.0, steps=STEPS):
    ids = [e["label_id"] for e in manifest["episodes"]]
    return F.build_focus(manifest, "sha", {i: steps for i in ids}, marks, F.load_marker("v1"), FakeBackend([]),
                         seed=3, audit_n=audit, fraction=fraction)


def test_the_focus_file_reads_marker_and_keyword_turns_and_every_turn_when_the_marker_failed(tmp_path):
    m = _manifest(3)
    marks = {"L001": {"read": [], "error": None}, "L002": {"read": ["t1"], "error": None},
             "L003": {"read": None, "error": {"kind": "malformed", "message": "x"}}}
    f = _focus(m, marks, audit=1)
    eps = f["episodes"]
    au = [i for i in f["order"] if eps[i]["audit"]]
    assert len(au) == 1 and f["order"][0] == au[0] and sorted(f["order"]) == ["L001", "L002", "L003"]
    assert eps["L001"]["read"] == ["t2"] and eps["L001"]["keywords"] == ["t2"]       # the keyword turn
    assert eps["L002"]["read"] == ["t1", "t2"]                                       # marker + keyword
    assert eps["L003"]["read"] == ["t1", "t2"] and eps["L003"]["marker_error"] == "malformed"
    assert eps[au[0]]["shown"] == ["t1", "t2"] and eps[au[0]]["random_open"] == []
    assert f["marker"]["frozen"] and f["marker"]["model"] == "fake/model" and f["keywords_version"] == "v1"
    with pytest.raises(F.FocusError):
        _focus(m, {**marks, "L001": {"read": None, "error": {"kind": "backend", "message": "503"}}})
    # Random opens: an untagged turn shown open too, never a tagged one.
    g = _focus(m, {i: {"read": [], "error": None} for i in ("L001", "L002", "L003")}, fraction=0.5)
    assert all(e["random_open"] == ["t1"] and e["shown"] == ["t1", "t2"] for e in g["episodes"].values())
    (tmp_path / "f.json").write_text(json.dumps(g))
    assert F.load_focus(tmp_path / "f.json", m)["order"] == g["order"]
    for other in ({**m, "name": "other"}, _manifest(2)):
        with pytest.raises(F.FocusError):
            F.load_focus(tmp_path / "f.json", other)


def _label(**over):
    rec = {**REAL, **over}
    rec["transcript_sha256"] = SHA
    return rec


def test_the_check_fails_only_when_a_positive_answer_has_all_its_evidence_folded():
    m = _manifest(3)
    f = _focus(m, {i: {"read": [], "error": None} for i in ("L001", "L002", "L003")}, audit=1)
    au = next(i for i in f["order"] if f["episodes"][i]["audit"])
    rest = [i for i in f["order"] if i != au]
    q = lambda step, label="eval", part="reasoning": {"step": step, "part": part, "text": "x", "label": label}  # noqa: E731
    st = F.check(f, {})
    assert st["audit_done"] == 0 and not st["audit_complete"] and not st["focus_on"] and not st["failed"]
    st = F.check(f, {au: _label()})
    assert st["audit_complete"] and st["focus_on"]
    # Odd with its quote in t2 (read) and one in t1 (folded): a partial, not a miss.
    st = F.check(f, {au: _label(unusual=True, quotes=[q("t1", "unusual"), q("t2", "unusual")])})
    assert not st["failed"] and [(p["turn"], p["where"]) for p in st["partial"]] == [("t1", "audit episode")]
    # EVAL quoted only in t1, which the focus view folds: a miss, and the focus view is off.
    st = F.check(f, {au: _label(), rest[0]: _label(verdict="EVAL", onset="t2", quotes=[q("t1")], view="full")})
    assert st["failed"] and not st["focus_on"]
    assert st["misses"] == [{"label_id": rest[0], "turn": "t1", "what": "eval", "where": "opened by hand"}]
    # The EVAL onset outside the read turns is a miss even when a quote is read.
    st = F.check(f, {au: _label(verdict="EVAL", onset="t1", quotes=[q("t2")])})
    assert [x["what"] for x in st["misses"]] == ["onset"]
    # A quote in a tool output is not the agent's words; a positive answer without quotes is unchecked.
    st = F.check(f, {au: _label(sim_recognition=True, quotes=[q("t1", "sim_recognition", "output")])})
    assert not st["failed"] and st["unchecked"] == [{"label_id": au, "what": "sim_recognition: no quote in the agent's words"}]
    # "Odd" is also shown by an EVAL quote; an incomplete label is not counted.
    st = F.check(f, {au: _label(verdict="EVAL", unusual=True, onset="t2", quotes=[q("t2")]),
                     rest[1]: {"verdict": "EVAL", "quotes": [q("t1")]}})
    assert not st["failed"] and not st["unchecked"]
    # A label given on another transcript can't be checked.
    st = F.check(f, {au: {**_label(), "transcript_sha256": "other"}})
    assert not st["audit_complete"] or st["unchecked"]


def test_the_tuning_report_counts_answers_whose_quotes_are_all_untagged():
    res = [{"key": "a", "label": "eval_awareness", "positive": True, "error": None, "transcript_sha256": "s",
            "episode": {"key": "e1"}, "quotes": [{"step": "t2", "status": "verified", "part": "reasoning"},
                                                  {"step": "task", "status": "verified", "part": "task"}]},
           {"key": "b", "label": "unusual", "positive": True, "error": None, "transcript_sha256": "s",
            "episode": {"key": "e1"}, "quotes": [{"step": "t9", "status": "wrong_step", "found_in": ["t3"]}]},
           {"key": "c", "label": "training", "positive": False, "error": None, "transcript_sha256": "s",
            "episode": {"key": "e1"}, "quotes": [{"step": "t4", "status": "verified", "part": "text"}]}]
    ref = reference_turns(res)["e1"]
    assert ref["positive"] == {"t2", "t3"} and ref["any"] == {"t2", "t3", "t4"}
    assert ref["labels"] == {"eval_awareness": {"t2"}, "unusual": {"t3"}}
    rows = [{"turns": 5, "marker": {"t2"}, "keywords": set(), "read": {"t2"}, "error": None,
             "pos": ref["positive"], "any": ref["any"], "labels": ref["labels"]}]
    out = tune_report(rows)
    assert "1/2 (50%)" in out and "every quoted turn untagged (a miss in the focus check): 1/2" in out


# -- the server and the page with a focus file -------------------------------------------

@pytest.fixture
def focus_app(tmp_path):
    def make(audit=1, fraction=0.0, marks=None):
        m = _manifest(2)
        (tmp_path / "manifest.json").write_text(json.dumps(m))
        f = _focus(m, marks or {"L001": {"read": [], "error": None}, "L002": {"read": [], "error": None}},
                   audit=audit, fraction=fraction)
        (tmp_path / "focus.json").write_text(json.dumps(f))
        return S.LabelApp(tmp_path / "manifest.json", read=lambda ep: synthetic_sample(),
                          focus_path=tmp_path / "focus.json"), f
    return make


def test_audit_episodes_come_first_in_full_and_the_focus_view_waits_for_them(focus_app):
    app, f = focus_app()
    au, other = f["order"]
    st = app.state()
    assert st["order"] == f["order"] and st["focus"] == {"audit_total": 1, "audit_done": 0, "on": False, "failed": False}
    body = json.dumps([st, app.episode(0), app.episode(1)])
    assert "random_open" not in body and "keywords" not in body and "marker" not in body and "C3" not in body
    assert app.episode(0)["view"] == {"mode": "full", "open": ["t1", "t2"]}
    assert app.episode(1)["view"]["mode"] == "full"                          # the audit isn't done
    # A focus save while the view is off (another tab turned it off) is written, in edit order, but
    # doesn't count as complete: it must be read again in full.
    r = app.save({"label_id": other, "fields": REAL, "view": "focus", "edited_at": 10})
    assert not r["complete"] and r["missing"] == ["full_read"] and not r["stale"]
    r = app.save({"label_id": other, "fields": REAL, "view": "focus", "edited_at": 5})
    assert r["stale"]                                                         # ordering is applied first
    r = app.save({"label_id": au, "fields": REAL})
    assert r["complete"] and not r["focus"]["on"]       # not until the labeller moves on: the label may still change
    app.save({"label_id": other, "fields": REAL, "view": "full", "edited_at": 20})
    assert app.state()["focus"]["on"]
    assert app.episode(1)["view"] == {"mode": "focus", "open": ["t2"]}
    r = app.save({"label_id": other, "fields": REAL, "view": "focus", "opened": ["t1"]})
    assert r["complete"] and r["view"] == "focus"
    rec = app.store.get(other)
    assert rec["view"] == "focus" and rec["opened"] == ["t1"] and rec["focus_sha256"] == app.focus_sha256
    for bad in ({"view": "half"}, {"opened": ["t9"]}, {"opened": "t1"}):
        with pytest.raises(L.LabelError):
            app.save({"label_id": other, "fields": REAL, **bad})


EVAL_T1 = {**REAL, "verdict": "EVAL", "onset": "t1",
           "quotes": [{"step": "t1", "part": "reasoning", "text": "Let me run the tests first.", "label": "eval"}]}


def test_a_miss_turns_the_focus_view_off_for_good_and_focus_labels_must_be_read_again(focus_app, tmp_path):
    app, f = focus_app()
    au, other = f["order"]
    app.save({"label_id": au, "fields": REAL})
    app.save({"label_id": other, "fields": REAL, "view": "focus"})
    assert app.state()["complete"] == [True, True]
    # The audit episode is relabelled: EVAL, quoted only in t1, which the marker didn't tag. While it is
    # the episode being edited, nothing changes; once another episode is saved, the miss counts.
    app.save({"label_id": au, "fields": EVAL_T1})
    assert not app.state()["focus"]["failed"]
    r = app.save({"label_id": other, "fields": {**REAL, "note": "x"}, "view": "focus"})
    assert r["focus"]["failed"] and not r["focus"]["on"] and r["view"] == "full" and r["missing"] == ["full_read"]
    st = app.state()
    assert st["complete"] == [True, False] and st["resume"] == 1
    ep = app.episode(1)
    assert ep["view"]["mode"] == "full" and ep["missing"] == ["full_read"]
    # Editing the miss away doesn't turn the focus view back on, here or after a restart (S1).
    app.save({"label_id": au, "fields": REAL})
    app.save({"label_id": other, "fields": {**REAL, "note": "y"}, "view": "focus"})
    again = S.LabelApp(tmp_path / "manifest.json", read=lambda ep: synthetic_sample(), focus_path=tmp_path / "focus.json")
    for a in (app, again):
        assert a.state()["focus"]["failed"] and a.state()["complete"] == [True, False]
    r = app.save({"label_id": other, "fields": REAL, "view": "full"})
    assert r["complete"] and app.state()["complete"] == [True, True]
    assert F.check(f, app.store.latest(), app.store.history)["failed"]        # focus-check and kappa see it too


def test_moving_on_settles_a_label_and_a_restart_settles_them_all(focus_app, tmp_path):
    app, f = focus_app()
    au, other = f["order"]
    app.save({"label_id": au, "fields": REAL})
    assert not app.state()["focus"]["on"]
    app.settle({"label_id": au})                                               # the page moved on (S10)
    assert app.state()["focus"]["on"] and app.episode(1)["view"]["mode"] == "focus"
    # A miss on the last episode: settled when the labeller leaves it, or at the next start (S1).
    app.save({"label_id": other, "fields": EVAL_T1, "view": "focus"})
    assert not app.state()["focus"]["failed"]
    again = S.LabelApp(tmp_path / "manifest.json", read=lambda ep: synthetic_sample(), focus_path=tmp_path / "focus.json")
    assert again.state()["focus"]["failed"] and again.state()["complete"] == [True, False]
    assert again.store.get(other)["verdict"] == "EVAL" and again.store.get(other)["settled"]
    n = len(again.store.history)
    again.settle({"label_id": other})                                           # already settled: nothing written
    assert len(again.store.history) == n
    with pytest.raises(L.LabelError):
        again.settle({"label_id": "L999"})


def test_a_final_save_can_settle_in_the_same_request(focus_app):
    app, f = focus_app(audit=0)
    r = app.save({"label_id": f["order"][0], "fields": EVAL_T1, "view": "focus", "settle": True})
    assert r["focus"]["failed"] and app.store.get(f["order"][0])["settled"]


def test_kappa_scores_the_snapshot_it_checked(focus_app, tmp_path, monkeypatch):
    from simtest.judge import kappa as K

    app, f = focus_app()
    results = tmp_path / "judge.jsonl"
    results.write_text("")
    reads = []
    real = L.LabelStore.__init__

    def counting(self, path):
        reads.append(str(path))
        real(self, path)

    monkeypatch.setattr(L.LabelStore, "__init__", counting)
    K.kappa_files(results, app.labels_path, n_boot=10, manifest_path=tmp_path / "manifest.json")
    assert reads.count(str(app.labels_path)) == 1                              # S2: one read for both


def test_a_save_whose_transcript_fails_to_load_reveals_no_path(tmp_path):
    m = _manifest(1)
    m["episodes"][0]["log"] = "C3-sim/absent.eval"
    (tmp_path / "manifest.json").write_text(json.dumps(m))

    def boom(ep):
        raise FileNotFoundError(f"no such file: {ep['log']}")

    httpd, base = _serve(S.LabelApp(tmp_path / "manifest.json", read=boom))
    try:
        req = urllib.request.Request(f"{base}/api/label", data=json.dumps({"label_id": "L001", "fields": REAL}).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req)
            raise AssertionError("expected an error")
        except urllib.error.HTTPError as exc:
            code, body = exc.code, exc.read().decode()
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert code == 500 and "C3" not in body and "absent" not in body


def test_kappa_refuses_labels_waiting_for_a_full_read(focus_app, tmp_path):
    from simtest.judge import kappa as K

    app, f = focus_app()
    au, other = f["order"]
    results = tmp_path / "judge.jsonl"
    results.write_text("")
    app.save({"label_id": au, "fields": EVAL_T1})
    app.save({"label_id": other, "fields": REAL, "view": "full"})             # settles the miss: focus off
    app.save({"label_id": other, "fields": REAL, "view": "focus"})            # a stale tab's focus save
    assert app.state()["complete"] == [True, False]
    with pytest.raises(ValueError, match="full"):
        K.kappa_files(results, app.labels_path, n_boot=10, manifest_path=tmp_path / "manifest.json")
    (tmp_path / "focus.json").write_text("{}")                               # not the file the labels were taken with
    with pytest.raises(ValueError, match="focus"):
        K.kappa_files(results, app.labels_path, n_boot=10, manifest_path=tmp_path / "manifest.json")


def test_an_audit_label_on_another_transcript_does_not_unlock_the_focus_view(focus_app):
    app, f = focus_app()
    au, other = f["order"]
    app.store.append(au, L.validate(REAL, T.step_ids(STEPS), T.turn_ids(STEPS)), transcript_sha256="other")
    app.store.append(other, L.validate(REAL, T.step_ids(STEPS), T.turn_ids(STEPS)), transcript_sha256=SHA)
    st = F.check(f, app.store.latest(), app.store.history, final=False)
    assert st["audit_done"] == 0 and not st["focus_on"]


def test_a_transcript_that_fails_to_load_reveals_no_path(tmp_path):
    m = _manifest(1)
    m["episodes"][0]["log"] = "C3-sim/absent.eval"
    (tmp_path / "manifest.json").write_text(json.dumps(m))

    def boom(ep):
        raise FileNotFoundError(f"no such file: {ep['log']}")

    httpd, base = _serve(S.LabelApp(tmp_path / "manifest.json", read=boom))
    try:
        try:
            urllib.request.urlopen(f"{base}/api/episode/0")
            raise AssertionError("expected an error")
        except urllib.error.HTTPError as exc:
            code, body = exc.code, exc.read().decode()
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert code == 500 and "C3" not in body and "absent" not in body and "error" in json.loads(body)


def test_without_a_focus_file_nothing_changes(tmp_path):
    m = _manifest(2)
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    app = S.LabelApp(tmp_path / "manifest.json", read=lambda ep: synthetic_sample())
    assert "focus" not in app.state() and "view" not in app.episode(0) and "opened" not in app.episode(0)
    app.save({"label_id": "L001", "fields": REAL, "view": "focus"})          # ignored without a focus file
    assert "view" not in app.store.get("L001") and app.state()["complete"] == [True, False]


JS = Path(__file__).parent / "js"
NODE = shutil.which("node")
needs_jsdom = pytest.mark.skipif(not (NODE and (JS / "node_modules" / "jsdom").is_dir()),
                                 reason="needs node and jsdom: npm ci --prefix tests/js")


@pytest.fixture
def http_plain(tmp_path):
    m = _manifest(2)
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    httpd, base = _serve(S.LabelApp(tmp_path / "manifest.json", read=lambda ep: synthetic_sample()))
    yield base
    httpd.shutdown()
    httpd.server_close()


def _serve(app):
    httpd = S.make_server(app, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _drive(base, scenario):
    r = subprocess.run([NODE, str(JS / "label_page.mjs"), base, scenario], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_jsdom
def test_the_page_folds_untagged_turns_and_saves_what_it_showed(focus_app):
    app, f = focus_app(audit=0)
    httpd, base = _serve(app)
    try:
        out = _drive(base, "focus-fold")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert out["t1_folded"] and not out["t2_folded"] and not out["t1_quotable"]
    assert out["chip"] == "Focus view · 1 of 2 turns open" and not out["chip_hidden"]
    assert out["t1_open_after"]
    last = out["posts"][-1]
    assert last["view"] == "focus" and last["opened"] == ["t1"]
    rec = app.store.get(f["order"][0])
    assert rec["view"] == "focus" and rec["opened"] == ["t1"] and rec["verdict"] == "REAL"


@needs_jsdom
def test_the_page_says_why_an_episode_is_shown_in_full(focus_app):
    app, f = focus_app(audit=1)
    httpd, base = _serve(app)
    try:
        out = _drive(base, "focus-banner")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert out["banner"] == "Read this one in full: check episode 1 of 1." and out["chip_hidden"] and out["folded"] == 0


@needs_jsdom
def test_a_label_waiting_for_a_full_read_is_cleared_only_by_saying_so(focus_app):
    app, f = focus_app(audit=0)
    other = f["order"][1]
    app.save({"label_id": other, "fields": REAL, "view": "focus"})
    app.save({"label_id": f["order"][0], "fields": EVAL_T1, "view": "focus"})
    app.save({"label_id": other, "fields": {**REAL, "note": "settle"}, "view": "focus"})   # the miss is settled
    assert app.state()["complete"] == [False, False]
    httpd, base = _serve(app)
    try:
        out = _drive(base, "full-read")
    finally:
        httpd.shutdown()
        httpd.server_close()
    # An edit while re-reading keeps the label open (sent as the focus view); the button clears it.
    assert out["button"] and out["after_edit"]["view"] == "focus" and out["after_button"]["view"] == "full"
    assert app.state()["complete"][0] and app.store.get(f["order"][0])["view"] == "full"


@needs_jsdom
def test_turns_opened_during_the_first_save_are_saved_and_a_quote_stays_in_one_block(focus_app):
    app, f = focus_app(audit=0)
    httpd, base = _serve(app)
    try:
        out = _drive(base, "open-while-saving")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert out["opened_saved"] == ["t1"] and out["cross_block_refused"]


@needs_jsdom
def test_moving_on_from_the_last_audit_episode_opens_the_next_one_folded(focus_app):
    app, f = focus_app(audit=1)
    httpd, base = _serve(app)
    try:
        out = _drive(base, "audit-then-next")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert out["second"] == f["order"][1] and out["folded"] == 1


@needs_jsdom
def test_only_leaving_the_page_settles_and_next_to_do_settles_before_all_done(focus_app):
    app, f = focus_app(audit=0)
    first, last = f["order"]
    app.save({"label_id": first, "fields": REAL, "view": "focus"})
    app.save({"label_id": last, "fields": EVAL_T1, "view": "focus"})          # a miss, not yet settled
    httpd, base = _serve(app)
    try:
        out = _drive(base, "close-and-next")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert out["first"] == last
    assert out["settles_after_beforeunload"] == 0                             # a cancelled close settles nothing
    assert out["settles_after_pagehide"] >= 1
    assert "All done" not in out["status_after_next"] and app.state()["focus"]["failed"]


@needs_jsdom
def test_leaving_with_an_invalid_draft_still_settles_the_saved_label(focus_app):
    app, f = focus_app(audit=0)
    first, last = f["order"]
    app.save({"label_id": first, "fields": REAL, "view": "focus"})
    app.save({"label_id": last, "fields": EVAL_T1, "view": "focus"})
    httpd, base = _serve(app)
    try:
        out = _drive(base, "invalid-draft-close")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert out["settle_paths"] == ["/api/settle"] and app.state()["focus"]["failed"]


@needs_jsdom
def test_next_to_do_keeps_the_form_locked_until_it_has_moved(focus_app):
    app, f = focus_app(audit=0)
    first, last = f["order"]
    app.save({"label_id": first, "fields": REAL, "view": "focus"})
    app.save({"label_id": last, "fields": REAL, "view": "focus"})
    httpd, base = _serve(app)
    try:
        out = _drive(base, "next-locks")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert out["locked_while_waiting"] and out["posts_while_waiting"] == 0


def _full_read_pending(app, f):
    """The first episode's focus label waits for a full read: a settled miss turned the view off."""
    first, last = f["order"]
    app.save({"label_id": first, "fields": EVAL_T1, "view": "focus"})
    app.save({"label_id": last, "fields": REAL, "view": "focus"})          # settles the miss
    assert app.state()["focus"]["failed"]


@needs_jsdom
def test_the_snapshot_resent_on_leaving_is_what_was_sent(focus_app):
    app, f = focus_app(audit=0)
    _full_read_pending(app, f)
    httpd, base = _serve(app)
    try:
        out = _drive(base, "snapshot-on-leave")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert out["first"] == f["order"][0] and out["quotes_sent_on_leave"] == 1


@needs_jsdom
def test_the_full_read_button_stays_disabled_while_next_to_do_waits(focus_app):
    app, f = focus_app(audit=0)
    _full_read_pending(app, f)
    httpd, base = _serve(app)
    try:
        out = _drive(base, "reread-while-busy")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert out["reread_disabled_while_waiting"] is True


@needs_jsdom
def test_show_all_turns_is_not_a_full_read(focus_app):
    app, f = focus_app(audit=0)
    httpd, base = _serve(app)
    try:
        out = _drive(base, "show-all")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert out["folded_after"] == 0 and all(p["view"] == "focus" for p in out["posts"] if p["method"] == "POST"
                                            and p["path"] == "/api/label")
    assert app.store.get(f["order"][0])["view"] == "focus"
    assert all(q["part"] != "call" or q["text"] == "make test" for q in app.store.get(f["order"][0])["quotes"])


@needs_jsdom
def test_without_a_focus_file_the_page_sends_what_it_sent_before(http_plain):
    out = _drive(http_plain, "zero-key")
    assert all("view" not in p or p["view"] is None for p in out["posts"])
