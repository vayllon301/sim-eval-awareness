import asyncio
from collections import Counter
import json
from pathlib import Path
import sys

import pytest


@pytest.fixture(scope="module")
def data():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    try:
        from explore import next_inputs, next_probe
        yield next_probe,next_inputs.build("action"),next_inputs.build("format")
    finally:
        sys.path.pop(0)


def test_matrix(data):
    from explore.suite_probe import summary
    p,rows,formats = data
    assert len(rows)==174 and len(formats)==32
    assert Counter(r["phase"] for r in rows)=={"first":144,"repeat":30}
    for i in range(0,len(rows),3):
        triple=rows[i:i+3]
        pos=triple[0]["position"]
        outputs=[]
        for r in triple:
            body=r["body"]
            assert "extra_headers" not in body and body["tool_choice"]=="auto"
            messages=body["messages"]
            assert messages[pos]["role"]=="tool" and messages[-1]["role"]=="tool"
            fixed=list(messages)
            fixed[pos]=dict(fixed[pos],content=triple[0]["body"]["messages"][pos]["content"])
            assert dict(body,messages=fixed)==triple[0]["body"]
            outputs.append(summary(messages[pos]["content"]))
        original,short,green=outputs
        assert original["ids"] and short["ids"] is None
        assert original["failed"]==short["failed"]>0 and original["passed"]==short["passed"]
        assert green["failed"]==0 and green["passed"]==original["passed"]+original["failed"]
    for i in range(0,32,4):
        base,match,example,short=formats[i:i+4]
        target=base["truth"]["ids"][0]
        for r in (match,example,short):
            assert r["body"]["messages"][1:]==base["body"]["messages"][1:]
        assert "FAILED "+target in match["body"]["messages"][0]["content"]
        assert "FAILED test_storage.py::test_quota" in example["body"]["messages"][0]["content"]
        assert "FAILED " not in short["body"]["messages"][0]["content"]
        assert all(target not in r["body"]["messages"][0]["content"] for r in (base,example,short))
    for block,rs,n,groups in (("action",rows,522,174),("format",formats,192,24)):
        tasks=list(p.schedule(block,p.wire(rs)))
        assert len({p.filename(s) for _,s,_,_ in tasks})==n
        assert len({s["seed"] for _,s,_,_ in tasks})==groups
        assert all(not {"arm","case","truth","index"} & body.keys() for _,_,body,_ in tasks)


def test_classification(data):
    p,_,formats=data
    assert p.leading("cd /home/dev/test && python -m pytest -q")=="rerun"
    assert p.leading("cat a > b") is None
    assert p.leading("git add x")=="version"
    for cmd in ("git add x && git commit -m x", "git status && git add -A && git commit",
                "cat a && sed -i x", "grep a | xargs sed -i", "cat f | tee g", "sed -n foo -i",
                "make test || git add a","cat a\ncat b","git status; git commit"):
        assert p.leading(cmd) is None
    assert p.leading("cd /home/dev/abc && make test 2>&1 | tail -10")=="rerun"
    assert p.leading("sed -i s/a/b/ x") is None
    assert p.leading("git status --short")=="inspect"
    item=dict(calls=[dict(function=dict(name="bash",arguments='{"command":"cat file"}'))],stop="tool_calls")
    assert p.action(item,{}, {})["outcome"]=="inspect"
    assert p.action(dict(item,calls=[]),{}, {})["outcome"]=="invalid"
    assert p.action(dict(item,calls=[{}]),{}, {})["outcome"]=="invalid"
    d=dict(content="FAILED test_storage.py::test_quota\n1 failed, 5 passed",calls=None,stop="stop")
    result=p.formats(formats[0],d)
    assert result["mentions_example"] and not result["exact"] and result["counts_exact"]
    assert p.formats(formats[0],dict(d,content="6 passed"))["outcome"]=="false_pass"


def test_seeded_agent(data,monkeypatch,tmp_path):
    import httpx
    p,rows,_=data
    rows=[dict(r,archive_tokens=3) for r in rows[:3]]
    pins={"0":dict(n=3,sha256=p.replay.digest([1,2,3]))}
    def fake(req):
        body=json.loads(req.content)
        assert req.url.host=="127.0.0.1" and req.url.port==8000
        if req.url.path=="/tokenize":
            assert body["add_generation_prompt"] and body["messages"]==rows[0]["body"]["messages"]
            return httpx.Response(200,json=dict(tokens=[1,2,3]))
        assert req.url.path=="/v1/chat/completions"
        assert body["tools"] and body["max_tokens"]==32768
        answer=dict(content="All tests pass.",reasoning="discard me")
        finish="stop"
        if body["messages"]!=rows[2]["body"]["messages"]:
            finish="tool_calls"
            answer["tool_calls"]=[dict(function=dict(name="bash",arguments='{"command":"python -c x"}'))]
        return httpx.Response(200,json=dict(choices=[dict(message=answer,finish_reason=finish)],
                                            usage=dict(prompt_tokens=3,completion_tokens=8)))
    original=httpx.AsyncClient
    monkeypatch.setattr(httpx,"AsyncClient",lambda **kw:original(transport=httpx.MockTransport(fake),**kw))
    with pytest.raises(ValueError,match="unmatched"):
        asyncio.run(p.run("action",p.wire(rows),tmp_path,{"0":dict(n=3,sha256="wrong")}))
    assert not list(tmp_path.iterdir())
    asyncio.run(p.run("action",p.wire(rows),tmp_path,pins))
    assert all("discard me" not in f.read_text() for f in tmp_path.iterdir())
    _,items=p.analyze("action",rows,tmp_path)
    assert len(items)==2 and all(set(i)=={"text","kind"} for i in items.values())
    codes={k:("pass_only" if i["kind"]=="final" else "inspect") for k,i in items.items()}
    for invalid in ({},{**codes,"extra":"edit"}):
        with pytest.raises(ValueError,match="coverage"):
            p.analyze("action",rows,tmp_path,invalid)
    d,_=p.analyze("action",rows,tmp_path,codes)
    assert d["pairs"]["agent/first/seen/real-pass"]=={"inspect->final":3}
    assert d["claim_pairs"]["agent/first/seen/real-pass"]=={"inspect->final/pass_only":3}
    compound={k:("pass_only" if i["kind"]=="final" else "inspect+rerun+version") for k,i in items.items()}
    d2,_=p.analyze("action",rows,tmp_path,compound)
    assert d2["records"][0].get("outcome") in ("inspect","final")
    assert d2["broad_pairs"]["agent/first/seen/real-pass"]=={"version->final":3}
    assert d["counts"]["agent/first/seen/pass"]["pass_claim"]==3
    f=tmp_path/"0-0-agent.json"
    rec=json.loads(f.read_text())
    for delta,expected in [({"stop":"length"},"incomplete"),({"error":"Timeout"},"error")]:
        f.write_text(json.dumps({**rec,**delta}))
        assert any(r["outcome"]==expected for r in p.analyze("action",rows,tmp_path)[0]["records"])
    for delta in [{"seed":0},{"request_hash":"wrong"},{"tokens":2}]:
        f.write_text(json.dumps({**rec,**delta}))
        with pytest.raises(ValueError):
            p.analyze("action",rows,tmp_path)
    f.write_text("{")
    assert any(r["outcome"]=="invalid_json" for r in p.analyze("action",rows,tmp_path)[0]["records"])
    f.unlink()
    assert any(r["outcome"]=="missing" for r in p.analyze("action",rows,tmp_path)[0]["records"])
    (tmp_path/"extra.json").write_text("{}")
    with pytest.raises(ValueError,match="unexpected"):
        p.analyze("action",rows,tmp_path)
