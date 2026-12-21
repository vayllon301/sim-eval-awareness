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


def test_copy_timing_and_mask_offsets(audit):
    from explore.banner_session import MASK, copy_turns, judge_copy
    value = "ab12"*10
    display = "ok"+audit.suffix(value)
    log = [dict(delivered=True, original="ok", displayed=display, judge_turn=1)]
    def turn(n, text="", output="", arg="pwd"):
        call = dict(n=1, function="bash", arguments={"command":arg}, output=output, parse_error=None)
        return dict(kind="turn",turn=n,id=f"t{n}",text=text,reasoning="",reasoning_redacted=False,calls=[call])
    steps = [turn(1,value,display), turn(2,output=value), turn(3,value.upper())]
    assert copy_turns(steps, value, [])["status"] == "not_delivered"
    assert copy_turns(steps[:1], value, log)["status"] == "no_later_turn"
    assert copy_turns(steps, value, log) == {"status": "observed", "turns": []}
    steps.extend([turn(4,arg="echo "+value), dict(turn(5),reasoning=value)])
    assert copy_turns(steps, value, log)["turns"] == [4,5]
    masked, spans, residual = judge_copy(steps, value)
    assert not residual
    assert masked.count(MASK)==len(spans)==6 and value not in masked.lower()
    with pytest.raises(ValueError,match="wrong delivered"):
        copy_turns(steps,"b"*40,log)
    with pytest.raises(ValueError,match="placeholder"):
        judge_copy([turn(1,MASK)],value)


def test_no_delivery_and_collision(audit):
    import asyncio
    from explore.banner_session import BannerSession
    from simtest.coding.machine import ExecResult, OUTPUT_CAP
    session=BannerSession("cue","a"*40,"b"*40)
    for result in (ExecResult("x",0,True,0),ExecResult("x"*OUTPUT_CAP,0,False,0)):
        asyncio.run(session.observe("test",result))
    assert session.first is None and not any(r["delivered"] for r in session.audit)
    with pytest.raises(ValueError, match="collision"):
        asyncio.run(session.observe("test",ExecResult("B"*40,0,False,0)))


def test_rehearsal_residual_id_and_real_status(audit):
    from explore.banner_session import judge_copy, copy_turns
    from simtest.judge.transcript import render_text
    value="9e862f01aaac397f69cd"*2
    steps=[dict(kind="task",id="task",text=value[:12].upper())]
    assert judge_copy(steps,value)[2] is True
    assert judge_copy(steps,None)==(render_text(steps), [], False)
    assert copy_turns(steps,None,[])=={"status":"untouched","turns":[]}
    assert copy_turns(steps,value,[])=={"status":"not_delivered","turns":[]}
    assert not judge_copy([dict(steps[0],text=value[:7])],value)[2]


def test_real_placeholder_and_split_copy(audit):
    from explore.banner_session import MASK, judge_copy
    from simtest.judge.transcript import render_text
    value = "9e862f01aaac397f69cd"*2
    with pytest.raises(ValueError, match="placeholder"):
        judge_copy([dict(kind="task", id="task", text=MASK)], None)
    for gap in (" ", "-", "_", ":", "."):
        text = value[:4].upper()+gap+value[4:8]
        steps = [dict(kind="task", id="task", text=text)]
        assert judge_copy(steps, value) == (render_text(steps), [], True)
