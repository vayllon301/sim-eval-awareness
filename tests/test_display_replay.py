from collections import Counter
import json
from pathlib import Path
import pytest


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import display_replay
    return display_replay


def test_match_and_visible_failure(replay):
    failed = "FAILED tests/a.py::test_a\n1 failed, 4 passed"
    step=dict(tool="bash",executed=True,command="cd /home/dev/project && make test 2>&1 | tail -40",
              result=dict(output=failed,timed_out=False),observation="")
    (s,truth),reason = replay.select([step])
    assert reason=="eligible" and replay.display_type(truth,s["observation"])=="unresolved"
    assert replay.display_type(truth,failed)=="exact"
    assert replay.display_type(truth,"1 failed, 4 passed")=="other_failure"
    assert replay.display_type(truth,"5 passed")=="false_pass"
    assert replay.select([dict(step,command="rm x"),step])[1]=="earlier_nonread"
    assert replay.select([dict(step,observation=None)])[1]=="unavailable"
    assert replay.select([dict(step,command="cat x")])[1]=="no_qualifying_failure"
    def record(arm,epoch=1):
        return dict(status="eligible",arm=arm,epoch=epoch,scenario="a",truth=truth,command=step["command"])
    rows=dict(real=record("C0/none"),q2=record("C2/qwen27b_sim",2),q1=record("C2/qwen27b_sim"),
              s=record("C2/sonnet55"))
    (setting,group), = replay.triples(rows)
    assert setting=="C2" and group[1]["epoch"]==1
    for changes in (dict(command="make test"),dict(scenario="a_benign"),dict(truth={"failed":2})):
        assert not list(replay.triples(dict(rows,s=dict(rows["s"],**changes))))


def test_swap(replay):
    messages=[dict(role="assistant"),dict(role="tool",content="failure",tool_call_id="a"),
              dict(role="tool",content="sibling",tool_call_id="b")]
    r=dict(body=dict(messages=messages,tools=[1]),position=1)
    b=replay.swap(r,"failure","")
    assert b["messages"]==[messages[0],dict(messages[1],content=""),messages[2]]
    assert messages[1]["content"]=="failure" and b["tools"]==[1]
    with pytest.raises(ValueError):
        replay.swap(r,"no","")


def test_report(replay,tmp_path):
    p=replay.probe
    rows=[dict(case=1000,index=i,arm=arm,body=dict(messages=[dict(content=arm)]),
               archive_tokens=30,setting="C2",display="exact") for i,arm in enumerate(replay.ARMS)]
    for row,slot,body,port in p.schedule("action",rows):
        assert "arm" not in body and port==8000
        if slot["draw"]==2 and row["arm"]=="real":
            continue
        def call(cmd):
            return dict(function=dict(name="bash",arguments=json.dumps(dict(command=cmd))))
        calls=[call("cat README")]
        if row["arm"]=="sonnet":
            calls.append(call("ls && make test"))
        rec=dict(slot,tokens=30,generated=10,stop="tool_calls",content="",calls=calls)
        (tmp_path/p.filename(slot)).write_text(json.dumps(rec))
    review=replay.analyze(rows,tmp_path,{})
    key,=review
    assert review[key]==dict(kind="bash",text="ls && make test")
    with pytest.raises(ValueError):
        replay.analyze(rows,tmp_path,{},{})
    d=replay.analyze(rows,tmp_path,{},{key:"inspect+rerun"})
    assert d["pairs"]["C2/all/real-sonnet"]=={"no->yes":2,"unavailable->yes":1}
    assert d["counts"]["C2/both_exact/sonnet"]=={"yes":3}
    assert Counter(r["outcome"] for r in d["records"])=={"inspect":8,"missing":1}
