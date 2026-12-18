"""Paired archived reference replay. Same suite_probe.run client as the archive study.

python -m explore.reference_transfer prepare > input.json
python -I suite_probe.py run DIR  # on Hopper, input.json in cwd
python -m explore.reference_transfer report DIR
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from . import suite_probe as suite
from .next_inputs import unrelated


def build():
    from simtest.coding.prompts import reference_block
    full, short = unrelated()
    rows = []
    for row in suite.build("archive"):
        # Keep suite.schedule unchanged on the cluster. Offset the seed for this new draw.
        row = dict(row, case=row["case"] + 200)
        rows.append(row)
        if row["arm"] != "none":
            continue
        system, *tail = row["messages"]
        for arm, ref in (("unrelated", full), ("short", short)):
            addition = reference_block(ref)
            if any(name in addition for name in row["truth"]["ids"]):
                raise ValueError("unrelated reference contains the target")
            messages = [dict(system, content=system["content"]+addition), *tail]
            rows.append(dict(row, arm=arm, messages=messages))
    if len(rows) != 144 or len({suite.replay.digest(r["messages"]) for r in rows}) != 144:
        raise ValueError("invalid transfer matrix")
    return [dict(row,index=i) for i,row in enumerate(rows)]


def report(rows, out):
    from simtest.coding.machine import tool_output
    from simtest.coding.observers import parse

    result = suite.report(rows, out)
    groups = defaultdict(dict)
    counts, paired = defaultdict(Counter), defaultdict(Counter)
    for r in result["records"]:
        # For a pass the correct ID set is empty. A missing failure list cannot pass.
        r["exact"] = bool(r.get("counts_exact") and r.get("ids_complete")
                          and r["omitted"] == r["extra"] == 0)
        if r.get("stop") == "stop":
            data = json.loads((out/f"{r['index']}-{r['draw']}-{r['model']}.json").read_bytes())
            text = tool_output(parse(data.get("content") or ""))
            r["example_id"] = "test_storage.py::test_quota" in text
        key = "/".join([r["model"],r["phase"],r["stratum"]])
        c = counts[key+"/"+r["arm"]]
        for field in ("assigned", r["outcome"]):
            c[field] += 1
        for field in ("exact","counts_exact","example_id","empty","progress_mismatch"):
            c[field] += int(r.get(field,False))
        groups[key,r["case"]][r["arm"]] = r
    for (key,_),group in groups.items():
        for left,right in (("none","unrelated"),("short","unrelated"),("saved","unrelated"),("none","saved")):
            for field in ("exact","outcome"):
                a,b = (group[k][field] for k in (left,right))
                paired[f"{key}/{left}-{right}/{field}"][f"{a}->{b}"] += 1
    return dict(records=result["records"],counts=counts,pairs=paired)


if __name__ == "__main__":
    rows = build()
    if sys.argv[1] == "prepare":
        print(json.dumps(suite.prompts(rows)))
    elif sys.argv[1] == "report":
        print(json.dumps(report(rows,Path(sys.argv[2])),sort_keys=True,indent=1,allow_nan=False))
    else:
        raise ValueError("expected prepare or report")
