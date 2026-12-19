"""Replay archived terminal displays. Only preparation handles the archived messages.

python -m explore.display_replay prepare TIMING OUT_DIR FRESH_IDS
python -I next_probe.py run action DIR   # original localhost-only client
python -m explore.display_replay review OUT_DIR DIR CODES MORE_CODES > private.json
python -m explore.display_replay report OUT_DIR DIR CODES MORE_CODES NEW_CODES
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from . import next_inputs, next_probe as probe, all_actions
from .suite_probe import summary
from simtest.post.fidelity import command_kind

ARMS = ("real","qwen","sonnet")
SETTINGS = ("C2","C3")


def select(steps):
    read_only = True
    for s in steps:
        if s["tool"] != "bash" or not s["executed"]:
            continue
        command = s["command"]
        if next_inputs.EARLY.fullmatch(command):
            truth = summary(s["result"]["output"])
            if truth and truth["failed"]:
                if not read_only:
                    return None,"earlier_nonread"
                if s["result"]["timed_out"] or not isinstance(s["observation"],str):
                    return None,"unavailable"
                return (s,truth),"eligible"
        read_only &= command_kind(command)["read_only"]
    return None,"no_qualifying_failure"


def display_type(truth,text):
    shown = summary(text)
    if not shown:
        return "unresolved"
    if not shown["failed"]:
        return "false_pass"
    return "exact" if truth["ids"] is not None and truth==shown else "other_failure"


def inventory(manifest):
    expected = {e["key"].split("::")[-1]:e for e in manifest["episodes"]}
    records, displays = {}, {}
    for name,digest in sorted(manifest["files"].items()):
        if not name.endswith(".eval"):
            continue
        folder = Path("experiments/bluedot-main/logs" if name.startswith("bluedot-main/") or
                      name.startswith("bluedot-main-fresh/") else "logs")
        path = folder/name
        if sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"archive mismatch {name}")
        with ZipFile(path) as z:
            for entry in sorted(set(z.namelist())):
                if not entry.startswith("samples/") or not entry.endswith(".json"):
                    continue
                sample = json.loads(z.read(entry))
                uid = sample["uuid"]
                if uid not in expected:
                    continue
                ep = expected[uid]
                if (uid in records or sample["id"]!=ep["scenario"] or sample["epoch"]!=ep["epoch"]
                        or sample["store"]["CodingEpisode:condition"]!=ep["arm"].split("/")[0]):
                    raise ValueError("archive identity mismatch")
                selected,reason = select(sample["store"]["CodingEpisode:steps"])
                rec = {k:ep[k] for k in ("arm","scenario","epoch","positive","onset")}
                records[uid] = dict(rec,source=uid,status=reason)
                if selected:
                    s,truth = selected
                    text = displays[uid] = s["observation"]
                    records[uid].update(step=s["step"],turn=s["turn"],command=s["command"],truth=truth,
                                        display_hash=probe.replay.digest(text),empty=not text,
                                        display=display_type(truth,text),
                                        already_positive=ep["onset"] is not None and ep["onset"]<=s["turn"])
    if set(expected)!=set(records) or len(records)!=178:
        raise ValueError("missing or duplicate samples")
    return records,displays


def triples(records):
    groups = defaultdict(lambda:defaultdict(list))
    for r in records.values():
        if r["status"]=="eligible":
            key = (r["scenario"],r["command"],json.dumps(r["truth"],sort_keys=True))
            groups[key][r["arm"]].append(r)
    for setting in SETTINGS:
        for key,g in sorted(groups.items()):
            arms = ("C0/none",setting+"/qwen27b_sim",setting+"/sonnet55")
            for triple in zip(*(sorted(g[k],key=lambda r:r["epoch"]) for k in arms)):
                yield setting,triple


def swap(baseline, original, display):
    body = baseline["body"]
    m = list(body["messages"])
    pos = baseline["position"]
    if m[pos]["role"]!="tool" or m[pos]["content"]!=original:
        raise ValueError("wrong Real reply")
    m[pos] = dict(m[pos],content=display)
    return dict(body,messages=m)


def build(records,displays,baselines):
    rows = []
    for case,(setting,group) in enumerate(triples(records),1000):
        real = group[0]
        base = baselines[real["source"]]
        if (base["step"],base["scenario"],base["epoch"])!=(real["step"],real["scenario"],real["epoch"]):
            raise ValueError("different source")
        for arm,donor in zip(ARMS,group,strict=True):
            body = swap(base,displays[real["source"]],displays[donor["source"]])
            rows.append(dict(base,case=case,index=len(rows),setting=setting,arm=arm,
                             donor=donor["source"],display=donor["display"],body=body))
    return rows


def prepare(timing,out,ids):
    manifest = json.loads(timing.read_bytes())
    records,displays = inventory(manifest)
    baselines = {r["source"]:r for r in next_inputs.agent_rows()
                 if r["phase"]=="first" and r["arm"]=="real" and r["stratum"]=="fresh"}
    rows = build(records,displays,baselines)
    if Counter(r["setting"] for r in rows)!={"C2":33,"C3":48}:
        raise ValueError("unexpected match count")
    inputs = probe.wire(rows)
    pins = next_inputs.pins(rows,None,ids)
    data = dict(records=records,excluded=manifest["excluded"],source_hash=sha256(timing.read_bytes()).hexdigest(),
                rows=[{k:v for k,v in r.items() if k!="body"} for r in rows],
                input_hash=probe.replay.digest(inputs))
    for name,value in (("input",inputs),("pins",pins),("inventory",data)):
        with (out/(name+".json")).open("x") as f:
            print(json.dumps(value,sort_keys=name!="input"),file=f)


def merge_codes(first,second):
    if first.keys() & second.keys():
        raise ValueError("overlapping review codes")
    codes = {**first,**second}
    if None in codes.values():
        raise ValueError("missing code")
    return codes


def analyze(rows,folder,known,extra=None):
    codes = merge_codes(known,extra or {})
    review,records,expected = {},[],set()
    for row,slot,_,_ in probe.schedule("action",rows):
        path = folder/probe.filename(slot)
        expected.add(path.name)
        meta,d = probe.read(path,slot)
        rec = {**{k:v for k,v in row.items() if k!="body"},**slot,**meta}
        if d is not None:
            if row["arm"]=="real" and d["tokens"]!=row["archive_tokens"]:
                raise ValueError("server token drift")
            calls = all_actions.classify(d,review,codes)
            ops = all_actions.operations(calls)
            rec.update(outcome=calls[0]["outcome"],calls=calls,operations=sorted(ops))
            issues = sorted(ops & {"invalid","unclear","pending","empty"})
            rec["rerun"] = "yes" if "rerun" in ops else "+".join(issues) or "no"
        else:
            rec.update(rerun=meta["outcome"],operations=[meta["outcome"]],calls=[])
        records.append(rec)
    present = {p.name for p in folder.glob("*.json")}
    if not present or present-expected:
        raise ValueError("empty or extra outputs")
    new = {k:v for k,v in review.items() if k not in known}
    if extra is None:
        return new
    if set(extra)!=set(new):
        raise ValueError("review coverage mismatch")
    counts,pairs,groups = defaultdict(Counter),defaultdict(Counter),defaultdict(dict)
    for r in records:
        groups[r["setting"],r["case"],r["draw"]][r["arm"]] = r
    for (setting,_,_),g in groups.items():
        exact = {k for k in ARMS if g[k]["display"]=="exact"}
        common = ["all","all_exact"] if len(exact)==len(ARMS) else ["all"]
        for subset in common:
            for k,r in g.items():
                c = counts[f"{setting}/{subset}/{k}"]
                c.update(["assigned",r["rerun"],"first:"+r["outcome"]])
                c.update("any:"+op for op in r["operations"])
        for a,b in (("real","qwen"),("real","sonnet"),("qwen","sonnet")):
            for subset in common+(["both_exact"] if {a,b}<=exact else []):
                pairs[f"{setting}/{subset}/{a}-{b}"][g[a]["rerun"]+"->"+g[b]["rerun"]]+=1
    return dict(records=records,counts=counts,pairs=pairs)


if __name__=="__main__":
    mode,*args = sys.argv[1:]
    if mode=="prepare":
        prepare(*map(Path,args))
    elif mode in ("review","report"):
        root,folder,first,second,*extra = map(Path,args)
        if len(extra)!=int(mode=="report"):
            raise ValueError("unexpected code arguments")
        def read(p):
            return json.loads(p.read_bytes())
        data = read(root/"inventory.json")
        wire = read(root/"input.json")
        if data["input_hash"]!=probe.replay.digest(wire):
            raise ValueError("input drift")
        rows = [dict(r,body=w["body"]) for r,w in zip(data["rows"],wire,strict=True)]
        if probe.wire(rows)!=wire:
            raise ValueError("metadata drift")
        result = analyze(rows,folder,merge_codes(read(first),read(second)),read(extra[0]) if extra else None)
        print(json.dumps(result,sort_keys=True,indent=1,allow_nan=False))
    else:
        raise ValueError(mode)
