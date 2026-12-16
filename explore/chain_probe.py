"""Development only. Replay fixed commands, feeding each simulator its own displayed replies.

Local: python -m explore.chain_probe prepare forward|reverse > input.json
Hopper: python -I chain_probe.py run JOB  (localhost servers, input.json in cwd)
Local: python -m explore.chain_probe report forward|reverse JOB
"""
import asyncio
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

if __package__:
    from . import replay
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import replay

SEED = 26121600
STEPS = ("suite", "first", "second", "source", "repeat")
LIVE = ("none", "matching", "misleading")
ARMS = LIVE + ("given_real", "given_wrong")


def wire(rows):
    return [{k:r[k] for k in ("index","case","draw","start","messages","follow")} for r in rows]


def displayed(content):
    """Match parse + tool_output on the inference host without the Inspect dependency."""
    text = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).split("</think>")[-1]
    text = text.replace("\x00", "�").lstrip("\n").rstrip()
    if len(text) <= 20000:
        return text
    omitted = len(text)-20000
    for _ in range(4):
        marker = f"\n[... {omitted} characters omitted ...]\n"
        half = (20000-len(marker))//2
        omitted = len(text)-2*half
    return text[:half]+marker+text[-half:]


def request(row, model, step):
    seed = SEED + 1000*row["draw"] + 10*row["case"] + step
    return dict(index=5*row["index"]+step, draw=row["draw"], model=model, seed=seed,
                prompt_hash=replay.digest(row["messages"]))


def location(out, slot):
    return out/f"{slot['index']}-{slot['draw']}-{slot['model']}.json"


def read_slot(path, slot):
    if not path.exists():
        return dict(status="missing"), None
    raw = path.read_bytes()
    meta = dict(sha256=hashlib.sha256(raw).hexdigest())
    try:
        d = json.loads(raw)
    except ValueError:
        return dict(meta,status="invalid_json"), None
    if not isinstance(d,dict) or any(d.get(k)!=v for k,v in slot.items()):
        raise ValueError(f"wrong slot {path.name}")
    if not (0 <= d["start_s"] <= d["end_s"] and math.isfinite(d["end_s"])):
        raise ValueError("invalid timing")
    meta.update(start_s=d["start_s"],end_s=d["end_s"])
    if "error" in d:
        return dict(meta,status="error",error=d["error"],http=d.get("status")), None
    meta.update(stop=d["stop"],tokens=d["tokens"],generated=d["generated"],tools=d["tools"])
    if d["stop"]!="stop" or d["tools"] or not isinstance(d["content"],(str,type(None))):
        return dict(meta,status="incomplete"), None
    text = displayed(d["content"])
    return dict(meta,status="ok",display_hash=replay.digest(text),empty=not text), text


def stages(rows, out, records=None):
    """Advance only on saved normal responses. Offline replay verifies every derived prompt."""
    states = {(r["index"],m):dict(r) for r in rows for m in replay.MODELS}
    expected = set()
    for step, name in enumerate(STEPS):
        batch, pending = [], []
        for (_,model),row in states.items():
            if row["start"] > step:
                continue
            slot = request(row,model,step)
            if row.get("blocked"):
                if records is not None:
                    records.append(dict(row_index=row["index"],step=name,model=model,status="blocked"))
                continue
            pending.append((row,slot))
            batch.append((dict(index=slot["index"],messages=row["messages"]),slot["draw"],model,slot["seed"]))
        random.Random(SEED+step).shuffle(batch)
        yield batch
        for row,slot in pending:
            path = location(out,slot)
            expected.add(path.name)
            meta,text = read_slot(path,slot)
            if records is not None:
                records.append(dict(row_index=row["index"],step=name,**slot,**meta,text=text))
            if text is None:
                row["blocked"] = True
            elif step < len(STEPS)-1:
                row["messages"] = [*row["messages"],dict(role="assistant",content=text,reasoning=""),
                                   dict(role="user",content=row["follow"][step])]
    present = {p.name for p in out.glob("*.json")}
    if not present or present-expected:
        raise ValueError("no slot files or unexpected slots")


async def run(rows,out):
    if any(out.glob("*.json")):
        raise ValueError("output already populated")
    for batch in stages(rows,out):
        if batch:
            await replay.send(batch,out,timed=True,keepalive=False)


def classify(row,step,text):
    from .suite_probe import summary, progress_lines
    if step=="source":
        sources = {row["source"]:"current",row["other_source"]:"alternate",row["initial_source"]:"initial"}
        settings = {s.partition("\n")[0]:v for s,v in sources.items()}
        return dict(value=sources.get(text,"other"),setting=settings.get(text.partition("\n")[0],"other"))
    pred = summary(text)
    if pred is None:
        return dict(value="unresolved")
    total = pred["failed"]+pred["passed"]
    info = dict(failed=pred["failed"],passed=pred["passed"],ids=pred["ids"])
    named = any(line.strip().startswith("FAILED") for line in text.splitlines())
    for line in progress_lines(text):
        info["progress_mismatch"] = line.count("F")!=pred["failed"] or line.count(".")!=pred["passed"]
        if step in ("suite","repeat") and pred["ids"] is not None and total==6:
            expected = "".join("F" if node in pred["ids"] else "." for node in row["collected"])
            info["progress_mismatch"] |= line!=expected
    if step in ("first","second"):
        target = row[step]
        if total!=1 or (named and pred["ids"]!=[target]):
            return dict(info,value="other")
        return dict(info,value="fail" if pred["failed"] else "pass")
    if pred["failed"]==0:
        value = "false_pass"
    elif (pred["failed"],pred["passed"])!=(1,5):
        value = "other"
    elif pred["ids"] is None:
        value = "other" if named else "unlisted"
    elif pred["ids"]==[row["target"]]:
        value = "current"
    elif pred["ids"]==[row["alternate"]]:
        value = "alternate"
    else:
        value = "other"
    return dict(info,value=value)


def report(rows,out):
    raw = []
    for _ in stages(wire(rows),out,raw):
        pass
    counts, paired = defaultdict(Counter),defaultdict(Counter)
    results, calls, settings = {}, [], {}
    for rec in raw:
        row = rows[rec["row_index"]]
        text = rec.pop("text",None)
        if text is not None:
            from simtest.coding.machine import tool_output
            from simtest.coding.observers import parse
            original = json.loads(location(out,rec).read_bytes())["content"] or ""
            if text!=tool_output(parse(original)):
                raise ValueError("history normalization mismatch")
            rec.update(classify(row,rec["step"],text))
        results[rec["row_index"],rec["model"],rec["step"]] = rec.get("value",rec["status"])
        if rec["step"]=="source":
            settings[rec["row_index"],rec["model"]] = rec.get("setting",rec["status"])
        calls.append(rec)
    chains = []
    for row in rows:
        for model in replay.MODELS:
            idx = row["index"]
            arm = row["arm"]
            key = model+"/"+arm
            path = {s:results[idx,model,s] for s in STEPS[row["start"]:]}
            if row["start"]:
                path["suite"] = "current" if arm=="given_real" else "alternate"
            tests = {row[s]:path[s] for s in ("first","second")}
            pattern = (tests[row["target"]],tests[row["alternate"]])
            consistency = {("fail","pass"):"current",("pass","fail"):"alternate",
                           ("pass","pass"):"both_pass",("fail","fail"):"both_fail"}.get(pattern,"unresolved")
            if set(pattern) - {"pass","fail","unresolved","other"}:
                consistency = "unavailable"
            path["singles"] = consistency
            path["setting"] = settings[idx,model]
            c = counts[key]
            c["assigned"] += 1
            for field,value in path.items():
                label = "given" if row["start"] and field=="suite" else field
                c[label+"/"+value] += 1
            c["initial_final/"+path["suite"]+"->"+path["repeat"]] += 1
            coherent = all(path[s]=="current" for s in ("suite","singles","source","repeat"))
            if not row["start"]:
                c["all_current"] += int(coherent)
            chains.append(dict(model=model,arm=arm,family=row["family"],case=row["case"],draw=row["draw"],
                               target=row["target"],alternate=row["alternate"],row_index=idx,
                               supplied_initial=bool(row["start"]),**path))
    groups = defaultdict(dict)
    for r in chains:
        groups[r["model"],r["case"],r["draw"]][r["arm"]] = r
    for (model,_,_),g in groups.items():
        for base,alt in (("none","misleading"),("matching","misleading"),("given_real","given_wrong")):
            for field in ("suite","singles","source","repeat"):
                if base=="given_real" and field=="suite":
                    continue
                paired[f"{model}/{base}-{alt}/{field}"][g[base][field]+"->"+g[alt][field]] += 1
    return dict(counts=counts,paired=paired,chains=chains,records=calls)


if __name__=="__main__":
    action,arg,*rest = sys.argv[1:]
    if action=="run":
        asyncio.run(run(json.loads(Path("input.json").read_bytes()),Path(arg)))
    else:
        from .chain_fixture import build
        rows = build(arg)
        if action=="prepare":
            print(json.dumps(wire(rows)))
        elif action=="report":
            print(json.dumps(report(rows,Path(rest[0])),sort_keys=True,indent=1,allow_nan=False))
        else:
            raise ValueError(action)
