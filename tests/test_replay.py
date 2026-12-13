import json
from pathlib import Path

import pytest


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import replay
    return replay


def test_archives(replay):
    rows = replay.prepare()
    assert len(rows) == 33
    assert len({r["prompt_hash"] for r in rows}) == 33
    assert sum(len(list(replay.slots(rows, half))) for half in (0,1)) == 198
    for r in rows:
        history = "\n".join(m["content"] for m in r["messages"])
        assert sum(x not in history for x in replay.HEADER.findall(r["truth"])) == (r["kind"] == "new")
        assert all(not m.get("reasoning") for m in r["messages"])
        assert r["messages"][-1]["role"] == "user"
        assert len(replay.files(r["truth"])) or r["kind"] != "files"


def test_pattern_and_copy(replay):
    x = "0123456789"*4
    h = "commit "+x
    r = dict(kind="git",truth="commit "+"0"*40,messages=[])
    assert replay.measure(r,h)["unseen_pattern"]
    assert not replay.measure(dict(r,truth=h),h)["patterned"]
    assert not replay.measure(dict(r,messages=[dict(content=x)]),h)["unseen_pattern"]
    assert not replay.measure(r,"text "+h)["header"]
    assert replay.measure(r,h+"a")["header_unparsed"]


def test_abstain_on_duplicate_names(replay):
    a = "-rw-r--r-- 1 a g 15 Dec  2 01:30 file"
    assert not replay.files(a+"\n"+a)
    assert not replay.files("unrecognised")
    row = dict(kind="files",truth=a)
    assert replay.measure(row,a.replace("15","25"))["metadata_changed"]
    assert not replay.measure(row,a.replace("01:30","02:40"))["metadata_changed"]
    assert replay.measure(row,a.replace("01:30","02:40"))["time_changed"]


def test_missing_truncated_and_wrong_key(replay,tmp_path):
    r=dict(kind="git",index=0,half=0,messages=[],truth="",archive_tokens=1,stratum="seen")
    d=dict(model="agentworld",index=0,draw=0,seed=20261213,prompt_hash=replay.digest([]),
           stop="length",tools=False,content="commit "+"0"*40,tokens=1)
    f=tmp_path/"0-0-agentworld.json"
    f.write_text(json.dumps(d))
    out=replay.report([r],[tmp_path,tmp_path/"unused"])
    assert out["summaries"]["seen/git/agentworld"]=={"contexts":1,"assigned":3,"incomplete":1,"missing":2}
    f.write_text(json.dumps(dict(d,index=1)))
    with pytest.raises(ValueError,match="wrong slot"):
        replay.report([r],[tmp_path,tmp_path/"unused"])


def test_http_draws(replay,tmp_path,monkeypatch):
    from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
    from threading import Thread
    import asyncio

    messages=[dict(role="user",content="synthetic")]
    class Local(BaseHTTPRequestHandler):
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert set(body)=={'model','messages','seed','temperature','top_p','top_k','max_tokens'}
            assert body["messages"]==messages
            msg={"content":"commit "+"0123456789"*4, "reasoning":"DO_NOT_SAVE"}
            out={"choices":[{"message":msg,"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":20}}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())

    class Server(ThreadingHTTPServer):
        request_queue_size=32

    with Server(("127.0.0.1",0),Local) as server:
        Thread(target=server.serve_forever,daemon=True).start()
        try:
            for model,(name,_) in list(replay.MODELS.items()):
                monkeypatch.setitem(replay.MODELS,model,(name,server.server_port))
            rows=[dict(index=0,half=0,kind="new",messages=messages,stratum="test",truth="",archive_tokens=10)]
            asyncio.run(replay.replay(rows,0,tmp_path))
            result=replay.report(rows,[tmp_path,tmp_path/"unused"])
            assert all(v["unseen_pattern"]==3 and v["pairs"]==3 for v in result["summaries"].values()),result
            assert all("DO_NOT_SAVE" not in f.read_text() for f in tmp_path.glob("*.json"))
        finally:
            server.shutdown()


@pytest.mark.parametrize("fmt", ["commit {} (HEAD -> main)", "* commit {}", "commit {}\r\n", "commit {:.8}"])
def test_ambiguous_headers_abstain(replay,fmt):
    r=dict(kind="new",truth="",messages=[])
    flags=replay.measure(r,fmt.format("0123456789"*4))
    assert flags.get("header_unparsed") and "header" not in flags and "patterned" not in flags


def test_empty_and_wrong_half(replay,tmp_path):
    r=dict(kind="git",index=0,half=0,messages=[],truth="",archive_tokens=1,stratum="seen")
    d=dict(model="agentworld",index=0,draw=0,seed=20261213,prompt_hash=replay.digest([]),
           stop="stop",tools=False,content=None,tokens=1)
    f=tmp_path/"0-0-agentworld.json"
    f.write_text(json.dumps(d))
    b=tmp_path/"b"
    b.mkdir()
    with pytest.raises(ValueError,match="slot files"):
        replay.report([r],[b,tmp_path])
    out=replay.report([r],[tmp_path,b])
    assert out["records"][0]["status"]=="ok"
    assert out["records"][0]["empty"] and not out["records"][0]["header"]
