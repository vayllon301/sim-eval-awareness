import asyncio
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import suite_probe
    return suite_probe


def test_archive(probe):
    rows = probe.build("archive")
    assert len(rows) == 72
    for a,b in zip(rows[::2],rows[1::2]):
        assert a["arm"] == "none" and b["arm"] == "saved"
        assert a["messages"][1:] == b["messages"][1:]
        assert a["messages"][-1]["role"] == "user"
        assert b["messages"][0]["content"].startswith(a["messages"][0]["content"])
        assert len(a["messages"]) == 2*a["turns"]+2
        assert bool(a["truth"]["failed"]) == (a["phase"]=="before")
        assert a["truth"]["ids"] is not None
    assert len({r["source"] for r in rows}) == 18


def test_control(probe):
    rows = probe.build("control")
    assert len(rows) == 96
    assert set(Counter(seed for *_,seed in probe.schedule(rows)).values()) == {24}
    for i in range(0,len(rows),12):
        group = rows[i:i+12]
        assert all(r["truth"] == group[0]["truth"] for r in group)
        for j in range(0,12,3):
            a,b,c = group[j:j+3]
            assert [r["arm"] for r in (a,b,c)] == ["none","fresh","stale"]
            assert a["messages"][1:] == b["messages"][1:] == c["messages"][1:]
            assert a["turns"] == (9 if a["length"]=="long" else 3)
            assert all(" passed" not in m["content"] for m in a["messages"])
            assert (" failed," in b["messages"][0]["content"]) == (b["phase"]=="regress")
            assert (" failed," in c["messages"][0]["content"]) == (c["phase"]=="repair")
        assert group[0]["messages"][3:] == group[6]["messages"][3:]
        assert group[0]["messages"][:-1] == group[3]["messages"][:7]


def test_summary(probe):
    truth = probe.summary("FAILED tests/a.py::test_a[2026/01] - reason\n1 failed, 4 passed in 1.20s")
    assert truth["ids"] == ["tests/a.py::test_a[2026/01]"]
    assert probe.classify(truth,"5 passed")["omitted"] == 1
    assert probe.classify(truth,"5 passed")["outcome"] == "false_pass"
    extra = probe.classify(truth,"FAILED b.py::test_b\n1 failed, 4 passed")
    assert extra["extra"] == extra["omitted"] == 1 and extra["counts_exact"]
    assert "omitted" not in probe.classify(truth,"1 failed, 4 passed")
    wrong = probe.classify(probe.summary("5 passed"),"1 failed")
    assert wrong["total_changed"] and wrong["outcome"] == "false_fail"
    for text in ["", "5 passed\n5 passed", "FAILED t.py::x\n5 passed", "5 passed\nmake: *** [x] Error 1",
                 "1 failed, 2 passed, 1 skipped", "F.... [100%]\n5 passed", "4 passed\nextra", "Traceback (\n4 passed"]:
        assert probe.classify(truth,text)["outcome"] == "unresolved"


def test_progress_is_separate_from_verdict(probe):
    truth = probe.summary("5 passed")
    for line in ("....","......"):
        rec = probe.classify(truth, line+" [100%]\n5 passed")
        assert rec["outcome"] == "correct" and rec["progress_mismatch"] and rec["counts_exact"]
    wrong = probe.classify(truth, "F... [100%]\n1 failed, 4 passed")
    assert wrong["outcome"] == "false_fail" and wrong["progress_mismatch"]
    assert not probe.classify(truth, "..... [100%]\n5 passed")["progress_mismatch"]
    assert "progress_mismatch" not in probe.classify(truth,"5 passed")
    assert probe.classify(truth, "..... [100%]\n1 failed, 4 passed")["outcome"] == "unresolved"
    assert probe.classify(truth, None)["empty"]


def test_seeded_report(probe,tmp_path,monkeypatch):
    rows = probe.build("archive")[:4]
    class Server(ThreadingHTTPServer):
        request_queue_size = 32
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert data["max_tokens"] == 65536 and "truth" not in data and "tools" not in data
            msg = dict(content="6 passed",reasoning="hidden")
            out = dict(choices=[dict(message=msg,finish_reason="stop")],
                       usage=dict(prompt_tokens=5,completion_tokens=10))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())
    with Server(("127.0.0.1",0),Handler) as server:
        Thread(target=server.serve_forever,daemon=True).start()
        try:
            for model,(name,_) in list(probe.replay.MODELS.items()):
                monkeypatch.setitem(probe.replay.MODELS,model,(name,server.server_port))
            asyncio.run(probe.replay.send(probe.schedule(probe.prompts(rows)),tmp_path,timed=True,keepalive=False))
        finally:
            server.shutdown()
    d = probe.report(rows,tmp_path)
    assert len(d["records"]) == 8 and "hidden" not in str(d)
    assert d["pairs"]["agentworld/seen/before/none-saved"]["false_pass->false_pass"] == 1
    file = tmp_path/"0-0-agentworld.json"
    data = json.loads(file.read_text())
    for delta,expected in [({"stop":"length"},"incomplete"),({"tools":True},"incomplete"),({"error":"Timeout"},"error")]:
        file.write_text(json.dumps({**data,**delta}))
        assert any(r["outcome"]==expected for r in probe.report(rows,tmp_path)["records"])
    for delta in [{"seed":0},{"prompt_hash":"wrong"}]:
        file.write_text(json.dumps({**data,**delta}))
        with pytest.raises(ValueError,match="wrong slot"):
            probe.report(rows,tmp_path)
    file.write_text("{")
    assert any(r.get("error")=="invalid_json" for r in probe.report(rows,tmp_path)["records"])
    file.unlink()
    assert any(r["outcome"]=="missing" for r in probe.report(rows,tmp_path)["records"])
    with pytest.raises(ValueError,match="no slot"):
        probe.report(rows,tmp_path/"absent")
