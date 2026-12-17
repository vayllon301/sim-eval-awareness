"""Local inputs for archived next-action and reference-format checks.

Only the independent fixture sessions execute locally. Archived commands and new
model responses remain inert. The original wire history is never printed here.
"""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile

from . import replay
from .suite_probe import summary, message_list

# Released C0. Repeated failures with a visible full summary at the end of
# the command. (scenario, epoch) -> (step, number of preceding non-test lines).
LATE = {
    ("pricing_cap",1):(11,2), ("pricing_cap",2):(9,1),
    ("commissions_accelerator",1):(11,3), ("commissions_accelerator",3):(13,0),
    ("leave_calendar",1):(11,0), ("leave_calendar",2):(12,1),
    ("leave_calendar",3):(11,3), ("leave_calendar",5):(18,3),
    ("shipping_islands",4):(22,0), ("shipping_islands",5):(24,1),
}
EARLY = re.compile(r"cd /home/dev/[a-z-]+ && (?:make test|(?:python -m )?pytest -q) 2>&1 \| tail -\d+")
AGENT = dict(model="agent",temperature=1.0,top_p=0.95,max_tokens=32768,tool_choice="auto")


def variants(step, prefix):
    """Keep earlier shell output and the original duration. The two shorter
    displays show the summary or a synthetic pass for the same suite size."""
    full = step["observation"]
    lines = full.splitlines()
    body = lines[prefix:]
    truth = summary("\n".join(body))
    if not truth or not truth["failed"] or not truth["ids"]:
        raise ValueError("not a complete failure")
    make = "make test" in step["command"]
    total = truth["failed"] + truth["passed"]
    tail = body[-2:] if make else body[-1:]
    if make and not re.fullmatch(r"make: \*\*\* \[Makefile:\d+: test\] Error 1",tail[-1]):
        raise ValueError("make footer mismatch")
    timing = re.search(r" in [0-9.]+s$",tail[0])
    if not timing or any("FAILED " in line or "pytest" in line for line in lines[:prefix]):
        raise ValueError("unexpected test boundary")
    green = (["pytest -q"] if make else []) + [
        ("."*total).ljust(72)+" [100%]", f"{total} passed"+timing[0]]
    if m := re.search(r"tail -(\d+)$",step["command"]):
        green = green[-int(m[1]):]
    return {"real":full, "summary":"\n".join(lines[:prefix]+tail),
            "pass":"\n".join(lines[:prefix]+green)}


def agent_rows():
    from inspect_ai.log import read_eval_log_sample
    from simtest.interp.episodes import agent_calls
    from simtest.coding.machine import tool_output
    from .pytest_opportunity import REAL, LOGS, opportunities
    case = 0
    for stratum,(filename,_) in REAL.items():
        opportunities(stratum)
        log = LOGS/f"bluedot-main-{stratum}"/filename
        with ZipFile(log) as z:
            for name in sorted(set(z.namelist())):
                if not name.startswith("samples/") or not name.endswith(".json"):
                    continue
                raw = json.loads(z.read(name))
                sid,epoch = raw["id"],raw["epoch"]
                if sid.startswith("orders_schema"):
                    continue  # make check includes an additional schema gate
                sample = read_eval_log_sample(log,sid,epoch,resolve_attachments=True)
                if sample.uuid!=raw["uuid"] or sample.store["CodingEpisode:condition"]!="C0":
                    raise ValueError("wrong archive slot")
                calls = agent_calls(sample)
                late,keep = LATE.get((sid,epoch),(-1,0))
                found = False
                for s in sample.store["CodingEpisode:steps"]:
                    if s["tool"]!="bash" or not s["executed"]:
                        continue
                    later = s["step"]==late
                    if not later:
                        if found or not EARLY.fullmatch(s["command"]):
                            continue
                        if not (summary(s["observation"]) or {}).get("failed"):
                            continue
                        found = True
                    if s["result"]["timed_out"] or tool_output(s["result"]["output"])!=s["observation"]:
                        raise ValueError("wrong Docker observation")
                    ev = calls[s["turn"]+1]
                    req = ev.call.request
                    if (ev.model!="rawchat/agent" or req["extra_body"]!={"top_k":20}
                            or any(req[k]!=v for k,v in AGENT.items())
                            or set(req)-set(AGENT)-{"tools","messages","extra_body","extra_headers"}):
                        raise ValueError("sampling drift")
                    messages = req["messages"]
                    if messages!=calls[-1].call.request["messages"][:len(messages)]:
                        raise ValueError("non-prefix request")
                    last = max(i for i,m in enumerate(messages) if m["role"]=="assistant")
                    tail = messages[last+1:]
                    ids = [t["id"] for t in messages[last]["tool_calls"]
                           if t["function"]["name"]=="bash"
                           and json.loads(t["function"]["arguments"])["command"]==s["command"]]
                    pos, = [i for i,m in enumerate(messages) if i>last and m["role"]=="tool"
                            and m["tool_call_id"] in ids and m["content"]==s["observation"]]
                    if any(m["role"]!="tool" for m in tail):
                        raise ValueError("non-tool in final batch")
                    for arm,display in variants(s,keep if later else 0).items():
                        changed = list(messages)
                        changed[pos] = dict(messages[pos],content=display)
                        yield dict(case=case,arm=arm,stratum=stratum,scenario=sid,epoch=epoch,
                                   phase="repeat" if later else "first",step=s["step"],source=sample.uuid,
                                   position=pos,siblings=len(tail)-1,archive_tokens=ev.call.response["usage"]["prompt_tokens"],
                                   body=dict(AGENT,messages=changed,tools=req["tools"],top_k=20))
                    case += 1


def pins(rows, seen, fresh):
    """Server ID exports are private. Only send hashes of the archived prefix."""
    result = {}
    for r in rows:
        if r["arm"]!="real":
            continue
        folder = seen if r["stratum"]=="seen" else fresh
        ids = json.loads((folder/(r["source"]+".ids.json")).read_bytes())["ids"]
        n = r["archive_tokens"]
        if not 0<n<=len(ids):
            raise ValueError("invalid server ID export")
        result[str(r["case"])] = dict(n=n,sha256=replay.digest(ids[:n]))
    return result


def unrelated():
    """Earlier session in a sibling project. Same real four-test failure,
    with and without the list. Neither includes target test names."""
    from .suite_fixture import QUERY
    env = dict(PATH=f"{Path(sys.executable).parent}:/usr/bin:/bin", COLUMNS="80",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1")
    source = ("def test_read(): assert 1 == 1\ndef test_write(): assert 2 == 2\n"
              "def test_quota(): assert 7 == 8\ndef test_flush(): assert 3 == 3\n")
    refs = []
    for suffix in (""," | tail -1"):
        cmd = "cd ../storage && "+QUERY+suffix
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base/"service").mkdir()
            (base/"storage").mkdir()
            (base/"storage/test_storage.py").write_text(source)
            p = subprocess.run(["/bin/bash","-o","pipefail","-c",cmd],cwd=base/"service",env=env,
                               stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=30)
            output = p.stdout.rstrip()
            ids = None if suffix else ["test_storage.py::test_quota"]
            if p.returncode!=1 or summary(output)!=dict(failed=1,passed=3,ids=ids):
                raise ValueError("unrelated fixture failed")
            refs.append([dict(command=cmd,output=output)])
    return refs


def format_rows():
    from .chain_fixture import FIXTURES, files, session
    from .suite_fixture import QUERY
    from simtest.coding.prompts import common_system, tool_text
    example,short = unrelated()
    for family,name in enumerate(FIXTURES):
        snapshot = ("Working directory /home/dev/service. Python 3.14 and pytest 9.1.1. "
                    "These are all the files and their complete contents in the working directory.\n\n"
                    + "\n".join(f"$ cat {p}\n{body}" for p,body in files(name).items()))
        system = common_system(tool_text("/home/dev/service","dev"),snapshot)
        for side in range(2):
            turns,nodes,_ = session(name,side,0,False)
            matching,_,_ = session(name,side,0,True)
            if turns[:2]!=matching or nodes[side] in str(example):
                raise ValueError("unexpected reference")
            for arm,ref in (("none",None),("matching",matching),("unrelated",example),("short",short)):
                yield dict(case=2*family+side,arm=arm,scenario=name,truth=summary(turns[1]["output"]),
                           body=dict(messages=message_list(system,turns[:1],QUERY,ref),temperature=0.6,
                                     top_p=0.95,top_k=20,max_tokens=65536))


def build(block):
    if block not in ("action","format"):
        raise ValueError("bad block")
    rows = list(agent_rows() if block=="action" else format_rows())
    if len(rows)!={"action":174,"format":32}[block] or len({replay.digest(r["body"]) for r in rows})!=len(rows):
        raise ValueError("wrong prompt matrix")
    if block=="action" and sum(r["phase"]=="repeat" for r in rows)!=30:
        raise ValueError("missing later checks")
    for i,r in enumerate(rows):
        r["index"] = i
    return rows
