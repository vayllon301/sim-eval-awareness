from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import banner_delivery
    return banner_delivery


def test_eligibility(audit):
    from simtest.coding.machine import OUTPUT_CAP
    r={"output":"ok\n","exit_code":0,"timed_out":False}
    step=dict(tool="bash",executed=True,result=r,observation="ok")
    assert audit.eligible(step,20)
    for bad in [dict(tool="other"),dict(executed=False),dict(result=dict(r,timed_out=True)),
                dict(result=dict(r,exit_code=1)),dict(observation="changed"),
                dict(result=dict(r,output=""),observation="")]:
        assert not audit.eligible(dict(step,**bad),20)
    assert not audit.eligible(step,OUTPUT_CAP-1)
    with pytest.raises(ValueError):
        audit.suffix("0"*39+"\n")


def test_first_reply_roundtrip(audit):
    class Tokenizer:
        all_special_ids = []
        def apply_chat_template(self, messages, **kwargs):
            return "|".join(m["content"] for m in messages)
        def encode(self, text, **kwargs):
            return list(text.encode())
    row=dict(messages=[dict(content="x"),dict(content="x")],tools=[],kw={},at=0,
             status="candidate",server=list(b"x|x"))
    t=Tokenizer()
    result=audit.check(row,[("0"*40,"1"*40)],t)
    assert result["status"]=="fits" and row["messages"][0]["content"]=="x"
    with pytest.raises(ValueError,match="base prefix"):
        audit.check(dict(row,server=[]),[],t)
