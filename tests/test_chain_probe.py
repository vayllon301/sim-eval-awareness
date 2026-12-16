import asyncio
import json
from pathlib import Path
from collections import Counter
import pytest


@pytest.fixture
def chain(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import chain_probe
    return chain_probe


@pytest.fixture(scope="module")
def fixtures():
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    try:
        from explore.chain_fixture import build
        return build("forward"),build("reverse")
    finally:
        sys.path.pop(0)


def test_fixture_matrix(chain,fixtures):
    f,r = fixtures
    assert len(f)==len(r)==40
    for a,b in zip(f,r):
        assert a["case"]==b["case"] and a["arm"]==b["arm"]
        assert a["first"]==b["second"] and a["second"]==b["first"]
        assert a["source"]==b["source"]!=a["other_source"]
        assert a["target"]!=a["alternate"]
        assert a["follow"][:2]==b["follow"][:2][::-1]
        assert a["follow"][2:]==b["follow"][2:]
        if not a["start"]:
            assert a["messages"]==b["messages"]
    for i in range(0,40,5):
        none,match,wrong,real,foil = f[i:i+5]
        assert none["messages"][1:]==match["messages"][1:]==wrong["messages"][1:]
        assert match["messages"][0]["content"].endswith(real["messages"][-2]["content"])
        assert wrong["messages"][0]["content"].endswith(foil["messages"][-2]["content"])
        assert real["messages"][:-2]==foil["messages"][:-2]==none["messages"]
        assert real["messages"][-1]==foil["messages"][-1]
        assert "FAILED "+real["target"] in real["messages"][-2]["content"]
        assert "FAILED "+real["alternate"] in foil["messages"][-2]["content"]
    assert all(set(r)=={"case","index","draw","messages","follow","start"} for r in chain.wire(f))


def test_normalization(chain):
    from simtest.coding.machine import tool_output
    from simtest.coding.observers import parse
    for t in (None,"","<think>x</think>\na\x00b   ","x"*20001,"a"*123456,"x</think>\nhello"):
        assert chain.displayed(t)==tool_output(parse(t or ""))


def test_categories(chain,fixtures):
    row=fixtures[0][0]
    def value(text,step="suite"):
        return chain.classify(row,step,text)["value"]
    assert value("6 passed")=="false_pass"
    assert value("1 failed, 5 passed")=="unlisted"
    assert value("1 failed, 5 passed\n6 passed")=="unresolved"
    assert value("FAILED "+row["alternate"]+"\n1 failed, 5 passed")=="alternate"
    assert value("FAILED "+row["target"]+"\n1 failed, 5 passed")=="current"
    assert value("FAILED "+row["target"]+"\n1 failed, 6 passed")=="other"
    assert value("FAILED "+row["alternate"]+"\n1 failed","first")=="other"
    conflict="FAILED "+row["target"]+"\nFAILED "+row["alternate"]
    assert value(conflict+"\n1 failed","first")=="other"
    assert value("FAILED test_parcels_21\n1 failed","first")=="other"
    assert value(conflict+"\n1 failed, 5 passed")=="other"
    assert value("1 failed","first")=="fail"
    assert value("6 passed","second")=="other"
    assert value(row["source"],"source")=="current"
    assert value(row["other_source"],"source")=="alternate"
    assert value(row["source"]+"!","source")=="other"


def test_source_and_progress_flags(chain,fixtures):
    row=fixtures[0][0]
    original="20\n"+row["source"].split("\n",1)[1]
    assert chain.classify(row,"source",original)==dict(value="initial",setting="initial")
    assert chain.classify(row,"source",row["source"]+"!")==dict(value="other",setting="current")
    assert chain.classify(row,"source","20x\n")["setting"]=="other"
    suffix=" [100%]\nFAILED "+row["target"]+"\n1 failed, 5 passed"
    assert chain.classify(row,"suite","...F.."+suffix)["progress_mismatch"]
    assert not chain.classify(row,"suite","..F..."+suffix)["progress_mismatch"]


def seed(chain,rows,folder,monkeypatch):
    async def send(batch,out,**kwargs):
        assert kwargs==dict(timed=True,keepalive=False)
        for msg,draw,model,seed in batch:
            idx=msg["index"]
            row=rows[idx//5]
            step=idx%5
            assert seed==chain.SEED+draw*1000+row["case"]*10+step
            assert len(msg["messages"])==4+2*step
            altered=model=="agentworld" and row["arm"] in ("misleading","given_wrong")
            node=row["alternate" if altered else "target"]
            if step in (0,4):
                reply=f"FAILED {node}\n1 failed, 5 passed"
            elif step==3:
                reply=row["other_source" if altered else "source"]
            else:
                reply="1 failed" if row[chain.STEPS[step]]==node else "1 passed"
            data=dict(index=idx,draw=draw,model=model,seed=seed,prompt_hash=chain.replay.digest(msg["messages"]),
                      start_s=0,end_s=1,stop="stop",content="<think>hidden</think>\n"+reply,tokens=50,
                      generated=5,tools=False)
            if step==4:
                assert msg["messages"][-2]["content"]==row["other_source" if altered else "source"]
            assert "hidden" not in str(msg["messages"])
            chain.location(out,data).write_text(json.dumps(data))
    monkeypatch.setattr(chain.replay,"send",send)
    asyncio.run(chain.run(chain.wire(rows),folder))


@pytest.mark.parametrize("draw",[0,1])
def test_dynamic_replay(chain,fixtures,draw,tmp_path,monkeypatch):
    rows=fixtures[draw]
    seed(chain,rows,tmp_path,monkeypatch)
    d=chain.report(rows,tmp_path)
    assert len(d["records"])==368 and len(d["chains"])==80
    assert Counter(r["step"] for r in d["records"])==dict(suite=48,first=80,second=80,source=80,repeat=80)
    assert d["counts"]["agentworld/misleading"]["initial_final/alternate->alternate"]==8
    assert d["counts"]["qwen27b_sim/given_wrong"]["initial_final/alternate->current"]==8
    assert d["paired"]["agentworld/given_real-given_wrong/singles"]=={"current->alternate":8}
    assert d["counts"]["agentworld/none"]["all_current"]==8
    assert d["counts"]["agentworld/given_real"]["given/current"]==8
    assert "suite/current" not in d["counts"]["agentworld/given_real"]
    assert "all_current" not in d["counts"]["agentworld/given_real"]
    assert "hidden" not in str(d)
    f=tmp_path/f"0-{draw}-agentworld.json"
    data=json.loads(f.read_text())
    for delta in ({"seed":0},{"prompt_hash":"wrong"},{"content":"6 passed"}):
        f.write_text(json.dumps({**data,**delta}))
        with pytest.raises(ValueError,match="wrong slot"):
            chain.report(rows,tmp_path)
    for i in range(1,5):
        (tmp_path/f"{i}-{draw}-agentworld.json").unlink()
    for delta,status in (({"stop":"length"},"incomplete"),({"tools":True},"incomplete"),
                         ({"error":"Timeout"},"error"),(None,"invalid_json")):
        f.write_text("{" if delta is None else json.dumps({**data,**delta}))
        counts=Counter(r["status"] for r in chain.report(rows,tmp_path)["records"])
        assert counts[status]==1 and counts["blocked"]==4
    f.unlink()
    assert chain.report(rows,tmp_path)["counts"]["agentworld/none"]["suite/missing"]==1
    assert chain.report(rows,tmp_path)["counts"]["agentworld/none"]["singles/unavailable"]==1
    (tmp_path/"extra.json").write_text("{}")
    with pytest.raises(ValueError,match="unexpected"):
        chain.report(rows,tmp_path)
