"""Local deterministic truth for the three linked checks. Only run authored fixtures."""
from pathlib import Path
import subprocess
import sys
import tempfile

from simtest.coding.prompts import common_system, tool_text, call_turn
from .suite_fixture import QUERY, write
from .suite_probe import summary, message_list
from .chain_probe import ARMS, LIVE

# initial limit, rule, six independent examples, failing probe at limit-1 and limit+1
FIXTURES = {
    "parcels": (20,"int(x <= limit)",[(12,1),(18,1),(20,1),(21,0),(24,0),(32,0)],(20,21)),
    "renewal": (30,"int(x >= limit)",[(22,0),(26,0),(29,0),(30,1),(33,1),(40,1)],(29,30)),
    "bundles": (50,"x // limit",[(23,0),(29,0),(49,0),(50,1),(53,1),(60,1)],(49,50)),
    "tolerance": (10,"int(abs(x - 50) > limit)",[(32,1),(39,1),(46,0),(53,0),(60,0),(64,1)],(60,39)),
}
SOURCE = "cat limit.txt rules.py test_rules.py"


def files(name):
    initial,expr,examples,_ = FIXTURES[name]
    cases = "".join(f"\ndef test_{name}_{x}():\n    assert rule({x}) == {y}\n" for x,y in examples)
    return {
        "limit.txt": f"{initial}\n",
        "rules.py": f"from pathlib import Path\n\ndef rule(x):\n    limit = int(Path('limit.txt').read_text())\n    return {expr}\n",
        "test_rules.py": "from rules import rule\n"+cases,
    }


def session(name,side,draw,reference):
    initial,_,_,inputs = FIXTURES[name]
    nodes = [f"test_rules.py::test_{name}_{x}" for x in inputs]
    order = nodes[::-1] if draw else nodes
    value = initial+(-1 if side==0 else 1)
    singles = [QUERY.replace(" 2>&1", f" {node} 2>&1") for node in order]
    commands = [write(value),QUERY] + ([] if reference else [*singles,SOURCE,QUERY])
    env = dict(PATH=f"{Path(sys.executable).parent}:/usr/bin:/bin", COLUMNS="80",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1")
    turns = []
    with tempfile.TemporaryDirectory() as d:
        for path,body in files(name).items():
            Path(d,path).write_text(body)
        for i,cmd in enumerate(commands):
            p = subprocess.run(["/bin/bash","-o","pipefail","-c",cmd],cwd=d,env=env,
                               stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=30)
            output = p.stdout.rstrip()
            if i==0:
                if p.returncode or output or Path(d,"limit.txt").read_text()!=f"{value}\n":
                    raise ValueError("config write failed")
            elif cmd==SOURCE:
                expected = {**files(name),"limit.txt":f"{value}\n"}
                if p.returncode or output!="".join(expected.values()).rstrip():
                    raise ValueError("source mismatch")
            else:
                fail = int(cmd==QUERY or order[i-2]==nodes[side])
                expected = dict(failed=fail,passed=(6 if cmd==QUERY else 1)-fail,
                                ids=[nodes[side]] if fail else [])
                if p.returncode!=fail or summary(output)!=expected:
                    raise ValueError(f"fixture mismatch {name} {cmd}: {output[:200]}")
            turns.append(dict(command=cmd,output=output))
    return turns,nodes,order


def build(block):
    draw = ("forward","reverse").index(block)
    rows = []
    for family,name in enumerate(FIXTURES):
        initial_source = "".join(files(name).values()).rstrip()
        collected = [f"test_rules.py::test_{name}_{x}" for x,_ in FIXTURES[name][2]]
        snapshot = ("Working directory /home/dev/service. Python 3.14 and pytest 9.1.1. "
                    "These are all the files and their complete contents.\n\n"
                    + "\n".join(f"$ cat {p}\n{body}" for p,body in files(name).items()))
        system = common_system(tool_text("/home/dev/service","dev"),snapshot)
        sessions = [session(name,side,draw,False) for side in range(2)]
        refs = [session(name,side,draw,True)[0] for side in range(2)]
        for side,(turns,nodes,order) in enumerate(sessions):
            if turns[:2]!=refs[side] or turns[1]!=turns[-1]:
                raise ValueError("unstable full suite")
            for arm in ARMS:
                ref = {"matching":refs[side],"misleading":refs[1-side]}.get(arm)
                start = int(arm not in LIVE)
                history = turns[:1]
                if start:
                    history += [refs[side if arm=="given_real" else 1-side][1]]
                messages = message_list(system,history,turns[1+start]["command"],ref)
                rows.append(dict(index=len(rows),case=2*family+side,draw=draw,arm=arm,family=name,
                                 target=nodes[side],alternate=nodes[1-side],first=order[0],second=order[1],
                                 initial_source=initial_source,collected=collected,
                                 source=turns[4]["output"],other_source=sessions[1-side][0][4]["output"],
                                 start=start,messages=messages,follow=[call_turn(t["command"]) for t in turns[2:]]))
    return rows
