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
    class Server(ThreadingHTTPServer):
        request_queue_size = 32

    with Server(("127.0.0.1",0),Handler) as server:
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


def test_reject_absent_or_empty_directory(probe,tmp_path):
    for folder in (tmp_path/"absent",tmp_path):
        with pytest.raises(ValueError,match="no slot files"):
            probe.report(example(probe),folder)


@pytest.mark.parametrize("present", [True,False])
def test_split_reference_and_retain_partial_slot(probe,tmp_path,present):
    rows=[dict(r,ref_has_target=present) for r in example(probe)]
    f=tmp_path/"3-0-agentworld.json"
    f.write_bytes(b'{"index":3')
    report=probe.report(rows,tmp_path)
    key='agentworld/seen/reference/'+('answer' if present else 'no_answer')
    assert report['counts'][key]['assigned']==2
    assert report['counts'][key]['missing']==report['counts'][key]['error']==1
    assert report['pairs'][key]['unresolved']==2
    broken,=[r for r in report['records'] if r['outcome']=='error']
    assert broken["error"]=="invalid_json" and len(broken["sha256"])==64


def test_reference_denominator(probe,tmp_path):
    (tmp_path/"1-0-agentworld.json").write_text(json.dumps(dict(
        index=1, draw=0, model="agentworld", seed=probe.SEED, start_s=0, end_s=1, error="HTTPError",
        prompt_hash=probe.replay.digest(example(probe)[1]['messages']))))
    counts=probe.report(example(probe),tmp_path)["counts"]
    assert 'agentworld/seen/reference' not in counts
    assert counts['agentworld/seen/reference/no_answer']['assigned']==2
