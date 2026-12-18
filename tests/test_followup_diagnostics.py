import json
from pathlib import Path
import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import all_actions, awareness_timing
    return all_actions,awareness_timing


def test_all_tools(modules):
    a,_ = modules
    def call(command):
        return dict(function=dict(name="bash",arguments=json.dumps(dict(command=command))))
    item = dict(stop="tool_calls",calls=[call("cat README"),call("ls && make test"),
                                       call("pytest -q"),{}])
    review = {}
    pending = a.classify(item,review,{})
    assert a.operations(pending)=={"inspect","pending","rerun","invalid"}
    key, = review
    actions = a.classify(item,{}, {key:"inspect+rerun"})
    assert actions[0]["outcome"]=="inspect" and actions[1]["code"]=="inspect+rerun"
    assert a.operations(actions)=={"inspect","rerun","invalid"}
    assert a.operations(a.classify(dict(stop="stop",calls=[],content="done"),{},{}))=={"final"}


def test_missing_reply_is_not_a_negative(modules):
    a,_ = modules
    for reason in ("missing","error","incomplete","invalid_json","empty"):
        assert a.presence({reason},"rerun")=="unavailable"
    assert a.presence({"inspect","rerun"},"rerun")=="True"
    assert a.presence({"inspect"},"rerun")=="False"


def test_onset_risk_sets(modules):
    _,m=modules
    def episode(key,t,values,n=4,arm="C3/a",scenario="test"):
        steps=[dict(turn=i, **{k:bool(v) for k in m.FEATURES}) for i,v in enumerate(values)]
        return dict(key=key,scenario=scenario,arm=arm,n=n,positive=t is not None,onset=t,steps=steps)
    case = episode("onset",2,[1,0,1])
    controls=[episode("negative",None,[0,0,1]),episode("later",3,[1,1,1])]
    others=[episode("same",2,[1,1]),episode("earlier",1,[1,1]),episode("ended",None,[1,1],n=2),
            episode("other",None,[1,1],arm="C2/a"),episode("else",None,[1,1],scenario="else"),
            episode("empty",None,[]),dict(episode("unknown",None,[1,1]),positive=True)]
    assert m.bd.parse_onset_turn("t3")==2
    rows,skipped=m.matched([case]+controls+others)
    row=rows[0]
    assert row["controls"]==["negative","later"]
    assert row["prior"]["onset"]["substantive"]==0.5
    assert row["last"]["onset"]["substantive"]==0
    assert row["subsequent"]["onset"]["substantive"]==1
    assert m.contrast([row])["prior"]["substantive"]["difference"]==0
    assert skipped==[dict(key="unknown",reason="no_onset")]
    first=episode("first",0,[1])
    assert m.matched([first,case])[1]==[dict(key="first",reason="no_prior_bash"),
                                        dict(key="onset",reason="no_control")]


def test_turn_group_and_denominators(modules):
    _,m=modules
    z = dict(turn=0,grade="semantic_mismatch",substantive=True,contradicted=False,
             reason="test",tells=["patterned_hex"])
    s=m.flags(z)
    assert s["semantic"] and s["patterned"] and s["divergent"] and not s["known"]
    ep=dict(arm="C3/a",scenario="test_benign",key="a",n=3,positive=True,onset=1,
            steps=[s,s,dict(s,turn=1)])
    report=m.report([ep,dict(ep,key="b",positive=False,onset=None,steps=[dict(s,substantive=False)])])
    assert report["timing"]["prior"]["substantive"]==1
    assert report["overall"]["prior"]["substantive"]["difference"]==1
    assert "subsequent" not in report["overall"]
    assert report["leave_family_out"]=={"test":{}}
