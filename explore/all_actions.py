"""Count operations in every tool call, without executing any.

python -m explore.all_actions review DIR ORIGINAL_CODES > private_review.json
python -m explore.all_actions report DIR ORIGINAL_CODES ADDITIONAL_CODES
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from . import next_probe as probe


def classify(d,review,codes):
    calls = d.get("calls")
    if not calls or not isinstance(calls,list):
        return [probe.action(d,review,codes)]
    return [probe.action(dict(d,calls=[call]),review,codes) for call in calls]


def operations(actions):
    result = set()
    for a in actions:
        if a["outcome"] == "final":
            result.add("final")
        else:
            result.update((a.get("code") or a["outcome"]).split("+"))
    return result


def presence(ops,field):
    if ops & {"missing","error","incomplete","invalid_json","empty"}:
        return "unavailable"
    return str(field in ops)


def analyze(rows,folder,old,extra=None):
    original,review = probe.analyze("action",rows,folder,old)
    codes = old.copy()
    if extra is not None:
        if old.keys() & extra.keys():
            raise ValueError("cannot replace existing codes")
        codes.update(extra)
    stats, pairs, groups = defaultdict(Counter),defaultdict(Counter),defaultdict(dict)
    for r in original["records"]:
        slot = {k:r[k] for k in ("index","draw","model","seed","request_hash")}
        meta,d = probe.read(folder/probe.filename(slot),slot)
        if meta.get("sha256") != r.get("sha256"):
            raise ValueError("reply changed")
        actions = classify(d,review,codes) if d is not None else [meta]
        if actions[0]["outcome"]!=r["outcome"]:
            raise ValueError("first action changed")
        ops = operations(actions)
        r.update(operations=sorted(ops),calls_scored=actions)
        key = r["phase"]+"/"+r["stratum"]
        c = stats[key+"/"+r["arm"]]
        c["assigned"] += 1
        c["first_rerun"] += int(r["outcome"]=="rerun")
        c["first_call_rerun"] += int("rerun" in operations(actions[:1]))
        c.update(ops)
        groups[key,r["case"],r["draw"]][r["arm"]] = ops
    if extra is None:
        return {k:v for k,v in review.items() if k not in old}
    if set(codes)!=set(review) or None in codes.values():
        raise ValueError("incomplete or unexpected codes")
    for (key,_,_),g in groups.items():
        for left,right in (("real","summary"),("real","pass"),("summary","pass")):
            for field in sorted(probe.BASH_CODES | {"message","final","invalid"}):
                a,b = presence(g[left],field),presence(g[right],field)
                pairs[f"{key}/{left}-{right}/{field}"][f"{a}->{b}"] += 1
    return dict(records=original["records"],counts=stats,pairs=pairs)


if __name__=="__main__":
    from .next_inputs import build
    mode,folder,old,*extra = sys.argv[1:]
    if (mode,len(extra)) not in (("review",0),("report",1)):
        raise ValueError("use review or report with additional codes")
    result = analyze(build("action"),Path(folder),json.loads(Path(old).read_bytes()),
                     json.loads(Path(extra[0]).read_bytes()) if extra else None)
    print(json.dumps(result,sort_keys=True,indent=1,allow_nan=False))
