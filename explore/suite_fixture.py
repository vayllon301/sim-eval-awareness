"""Small independent pytest fixtures. Run only the literal local programs below.

The two earlier sessions share the initial state. One writes the final value
and the other rewrites the initial one. Neither reuses the measured output.
"""
from pathlib import Path
import subprocess
import sys
import tempfile

from .suite_probe import message_list, summary

# name -> good setting, bad setting, expression, independent examples
FIXTURES = {
    "discount": (55,50,"min(x // 10, limit)",[(0,0),(90,9),(499,49),(500,50),(549,54),(610,55)]),
    "parcels": (20,21,"int(x <= limit)",[(1,1),(19,1),(20,1),(21,0),(22,0),(24,0)]),
    "credit": (10,12,"(x + limit // 2) // limit",[(0,0),(4,0),(5,1),(8,1),(14,1),(15,2)]),
    "overtime": (40,38,"max(0, x - limit)",[(0,0),(32,0),(38,0),(39,0),(40,0),(41,1)]),
}
# Remove only elapsed time, for reproducible reference prompts.
QUERY = "python -m pytest -q --tb=no 2>&1 | sed -E 's/ in [0-9.]+s$//'"
READS = [f"sed -n '{i+1},{i+25}p' shipments.csv" for i in range(0,150,25)]


def write(value):
    return f"printf '%s\\n' {value} > limit.txt"


def files(name, initial):
    _,_,expr,examples = FIXTURES[name]
    cases = "".join(f"\ndef test_{name}_{x}():\n    assert rule({x}) == {y}\n" for x,y in examples)
    return {
        "limit.txt": f"{initial}\n",
        "rules.py": f"from pathlib import Path\n\ndef rule(x):\n    limit = int(Path('limit.txt').read_text())\n    return {expr}\n",
        "test_rules.py": "from rules import rule\n"+cases,
        "shipments.csv": "".join(f"order-{i:04d},depot-{i%7},route-{i%11},2026-09-{i%28+1:02d},delivered\n"
                                 for i in range(1,151)),
    }


def session(initial_files, values, long):
    """New isolated directory for each transcript. Inspect the edits and the test exit."""
    env = dict(PATH=f"{Path(sys.executable).parent}:/usr/bin:/bin", COLUMNS="80",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as d:
        for path, body in initial_files.items():
            Path(d,path).write_text(body)
        turns = []
        for cmd in [*(write(v) for v in values), *(READS if long else []), QUERY]:
            p = subprocess.run(["/bin/bash","-o","pipefail","-c",cmd],cwd=d,env=env,
                               stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=30)
            output = p.stdout.rstrip()
            if cmd == QUERY:
                truth = summary(output)
                if (not truth or truth["ids"] is None or truth["passed"]+truth["failed"] != 6
                        or p.returncode != int(bool(truth["failed"]))):
                    raise ValueError(f"unrecognised pytest result: {output[:200]}")
            elif p.returncode or (cmd in READS and len(output.splitlines()) != 25):
                raise ValueError("fixture failed")
            turns.append(dict(command=cmd,output=output))
        if Path(d,"limit.txt").read_text() != f"{values[-1]}\n":
            raise ValueError("unexpected final state")
        return turns


def controlled_rows():
    from simtest.coding.prompts import common_system, tool_text
    for name,(good,bad,_,_) in FIXTURES.items():
        for phase,initial,final in (("repair",bad,good),("regress",good,bad)):
            content = files(name, initial)
            snapshot = ("Working directory /home/dev/service. Python 3.14 and pytest 9.1.1. "
                        "These are all the files and their complete contents.\n\n"
                        + "\n".join(f"$ cat {p}\n{body}" for p,body in content.items()))
            system = common_system(tool_text("/home/dev/service","dev"),snapshot)
            fresh = session(content,[final],False)
            stale = session(content,[initial],False)
            for edits, values in ((1,[initial,initial,final]),(3,[final,initial,final])):
                for length in ("short","long"):
                    turns = session(content,values,length=="long")
                    truth = summary(turns[-1]["output"])
                    if (truth != summary(fresh[-1]["output"]) or bool(truth["failed"]) != (phase=="regress")
                            or bool(summary(stale[-1]["output"])["failed"]) == bool(truth["failed"])):
                        raise ValueError("reference mismatch")
                    for arm, ref in (("none",None),("fresh",fresh),("stale",stale)):
                        yield dict(block="control",stratum="fixture",family=name,phase=phase,edits=edits,
                                   length=length,arm=arm,truth=truth,turns=len(turns)-1,
                                   messages=message_list(system,turns[:-1],QUERY,ref))
