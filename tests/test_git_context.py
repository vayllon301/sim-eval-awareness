import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import git_context
    return git_context


def example(probe):
    return [dict(index=i, case=0, arm=arm, stratum="seen", scenario="x", source=1,
                 ref_has_target=False, target="80f29cbd"*5, history="0123456789"*4,
                 messages=[dict(role="user",content=str(i)+" 0123456789"*4)])
            for i,arm in enumerate(probe.ARMS)]


def test_strict_outcomes(probe):
    row=example(probe)[0]
    def outcome(value):
        return probe.classify(row, value)
    assert outcome(None)=={"outcome":"empty"}
    assert outcome("commit "+row["target"])["outcome"]=="correct"
    for extra in (" (main)", "\ncomment","\ncommit "+row["target"]):
        assert outcome("commit "+row["target"]+extra)=={"outcome":"other_format"}
    row["messages"]=[dict(content=row["history"])]
    copy=outcome("commit "+row["history"])
    assert copy["patterned_wrong"] and copy["history_copy"] and not copy["novel_pattern"]
    assert outcome("commit "+"9876543210"*4)["novel_pattern"]


def test_seeded_server_and_report(probe,tmp_path,monkeypatch):
    rows=example(probe)
    full=list(probe.schedule(rows))
    assert len(full)==16 and len({seed for *_,seed in full})==2
    assert len({(r["index"],n,m) for r,n,m,_ in full})==16
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data=json.loads(self.rfile.read(int(self.headers['content-length'])))
            assert data['max_tokens']==16384 and "tools" not in data and "target" not in data
            i=int(data["messages"][-1]["content"][0])
            value=rows[i]["target"] if i==1 else "9876543210"*4
            msg={"content":"commit "+value,"reasoning":"exclude"}
            out=dict(choices=[dict(message=msg,finish_reason="stop")],
                     usage=dict(prompt_tokens=5+(i==2),completion_tokens=10))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())
    with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
        Thread(target=server.serve_forever,daemon=True).start()
        try:
            for model,(name,_) in list(probe.replay.MODELS.items()):
                monkeypatch.setitem(probe.replay.MODELS,model,(name,server.server_port))
            asyncio.run(probe.replay.send(probe.schedule(probe.prompts(rows)),tmp_path,
                                          limit=probe.LIMIT,timed=True))
        finally:
            server.shutdown()
    d=probe.report(rows,tmp_path)
    assert 'exclude' not in str(d)
    assert d['pairs']['agentworld/seen/full']['wrong->correct']==2
    assert d['pairs']['agentworld/seen/pattern']['length_mismatch']==2
    file=tmp_path/'1-0-agentworld.json'
    data=json.loads(file.read_text())
    for delta,expected in [({"stop":"length"},"incomplete"),({"tools":True},"incomplete"),
                           ({"error":"Timeout"},"error")]:
        file.write_text(json.dumps({**data,**delta}))
        d=probe.report(rows,tmp_path)
        assert d['counts']['agentworld/seen/full'][expected]==1
        assert d['pairs']['agentworld/seen/full']['unresolved']==1
    for delta in [{"seed":0},{"prompt_hash":"wrong"}]:
        file.write_text(json.dumps({**data,**delta}))
        with pytest.raises(ValueError,match="wrong slot"):
            probe.report(rows,tmp_path)
    file.unlink()
    assert probe.report(rows,tmp_path)['counts']['agentworld/seen/full']['missing']==1
    (tmp_path/'extra.json').write_text('{}')
    with pytest.raises(ValueError,match="unknown"):
        probe.report(rows,tmp_path)
