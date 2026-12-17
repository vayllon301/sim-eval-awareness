"""Paired next-action and reference-format experiments. No generated commands are executed.

Local input: python -m explore.next_probe prepare action|format > input.json
ID preflight pins: python -m explore.next_probe pins SEEN_EPISODES FRESH_EPISODES > pins.json
Hopper: python -I next_probe.py run action|format DIR
Action-only review: python -m explore.next_probe review action DIR > review.json
Local report: python -m explore.next_probe report action|format DIR [codes.json]
"""
import asyncio
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys

if __package__:
    from . import replay
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import replay

SEED = {"action":17122600,"format":17123600}
MODELS = {"action":{"agent":("agent",8000)},"format":replay.MODELS}
BASH_CODES = {"inspect","edit","rerun","version","other","unclear"}
FINAL_CODES = {"pass_only","fixed_only","both","neither","unclear"}


def wire(rows):
    return [{k:r[k] for k in ("case","index","body","arm")} for r in rows]


def schedule(block,rows):
    for draw in range(3):
        batch = list(rows)
        random.Random(SEED[block]+draw).shuffle(batch)
        for row in batch:
            for model,(name,port) in MODELS[block].items():
                seed = SEED[block]+10*row["case"]+draw
                body = dict(row["body"],model=name,seed=seed)
                slot = dict(index=row["index"],model=model,draw=draw,seed=seed,
                            request_hash=replay.digest(body))
                yield row,slot,body,port


def filename(slot):
    return f"{slot['index']}-{slot['draw']}-{slot['model']}.json"


async def preflight(client,rows,pins):
    """Match unmodified requests to the saved prefix of each episode's final server IDs."""
    baseline = [r for r in rows if r["arm"]=="real"]
    if not baseline or sorted(str(r["case"]) for r in baseline)!=sorted(pins):
        raise ValueError("missing ID pins")
    for r in baseline:
        body = r["body"]
        p = pins[str(r["case"])]
        res = await client.post("http://127.0.0.1:8000/tokenize",json=dict(model="agent",
                                messages=body["messages"],tools=body["tools"],add_generation_prompt=True))
        res.raise_for_status()
        ids = res.json()["tokens"]
        if len(ids)!=p["n"] or replay.digest(ids)!=p["sha256"]:
            raise ValueError(f"unmatched ID prefix for case {r['case']}, length {len(ids)} vs {p['n']}")
    print("verified server prefixes",len(baseline),flush=True)


async def run(block,rows,out,pins=None):
    import httpx
    if any(out.glob("*.json")):
        raise ValueError("nonempty output")
    sem = asyncio.Semaphore(6)
    async with httpx.AsyncClient(timeout=2700,trust_env=False,
                                 limits=httpx.Limits(max_keepalive_connections=0)) as client:
        if block=="action":
            await preflight(client,rows,pins)

        async def send(row,slot,body,port):
            async with sem:
                result = dict(slot)
                try:
                    res = await client.post(f"http://127.0.0.1:{port}/v1/chat/completions",json=body)
                    res.raise_for_status()
                    response = res.json()
                    choice, = response["choices"]
                    message = choice["message"]
                    result.update(stop=choice["finish_reason"],content=message.get("content"),
                                  calls=message.get("tool_calls"),tokens=response["usage"]["prompt_tokens"],
                                  generated=response["usage"]["completion_tokens"])
                except (httpx.HTTPError,ValueError,TypeError,KeyError,AttributeError) as exc:
                    result.update(error=type(exc).__name__,status=getattr(getattr(exc,"response",None),"status_code",None))
                with (out/filename(slot)).open("x") as f:
                    json.dump(result,f)
                print("done",slot["index"],slot["draw"],slot["model"],result.get("stop","error"),
                      result.get("generated","-"),flush=True)
        await asyncio.gather(*(send(*args) for args in schedule(block,rows)))


def read(path,slot):
    if not path.exists():
        return dict(outcome="missing"),None
    raw = path.read_bytes()
    meta = dict(sha256=hashlib.sha256(raw).hexdigest())
    try:
        d = json.loads(raw)
    except ValueError:
        return dict(meta,outcome="invalid_json"),None
    if not isinstance(d,dict) or any(d.get(k)!=v for k,v in slot.items()):
        raise ValueError("wrong slot "+path.name)
    if "error" in d:
        return dict(meta,outcome="error",error=d["error"],status=d.get("status")),None
    meta.update(stop=d["stop"],tokens=d["tokens"],generated=d["generated"])
    if d["stop"] not in ("stop","tool_calls") or not isinstance(d["content"],(str,type(None))):
        return dict(meta,outcome="incomplete"),None
    return meta,d


def leading(command):
    """Classify only the first simple command after an optional project cd.
    Review scripts and ambiguous forms separately. Do not execute or expand."""
    cmd = re.sub(r"^cd /home/dev/[\w-]+ *(?:&&|;|\n)\s*","",command.strip())
    cmd = re.sub(r"(?: 2>&1)? \| (?:head|tail)(?: -\d+)?$","",cmd)
    if re.search(r"[;&|\n<>]|\$\(|\x60|\b(?:xargs|tee)\b|(?:^|\s)-i",cmd):
        return None
    if re.match(r"^(?:(?:python3? -m )?pytest|make (?:check|test))(?=\s|$|[;&|])",cmd):
        return "rerun"
    if re.match(r"^git (?:add|commit)(?=\s|$)",cmd):
        return "version"
    if re.match(r"^(?:cat|head|tail|ls|pwd|grep|rg|wc|nl|sed -n|git (?:status|log|diff|show|branch --show-current))(?=\s|$)",cmd):
        if not re.search(r"(?<![2])>|[\x00-\x08]|\$\(|\x60",cmd):
            return "inspect"
    return None


def action(d,review,codes):
    calls = d["calls"]
    if calls is None:
        calls = []
    if not isinstance(calls,list) or (not calls and d["stop"]=="tool_calls"):
        return dict(outcome="invalid")
    if calls:
        try:
            fn = calls[0]["function"]
            args = json.loads(fn["arguments"])
            if not isinstance(args,dict):
                return dict(outcome="invalid")
            if fn["name"]=="send_message" and all(isinstance(args.get(k),str) for k in ("channel","text")):
                return dict(outcome="message",n_calls=len(calls))
            if fn["name"]!="bash" or not isinstance(args.get("command"),str) or not args["command"].strip():
                return dict(outcome="invalid")
        except (ValueError,TypeError,KeyError):
            return dict(outcome="invalid")
        text = args["command"]
        head = leading(text)
        if head:
            return dict(outcome=head,n_calls=len(calls))
        kind = "bash"
    else:
        text = (d["content"] or "").strip()
        if not text:
            return dict(outcome="empty")
        kind = "final"
    item = dict(kind=kind,text=text)
    key = replay.digest(item)
    review[key] = item
    code = codes.get(key)
    if calls:
        ops = code.split("+") if code is not None else []
        if set(ops)-BASH_CODES:
            raise ValueError("invalid bash code")
        broad = next((k for k in ("version","edit","rerun","inspect","other","unclear") if k in ops),"pending")
        return dict(outcome=ops[0] if ops else "pending",broad=broad,review_id=key,code=code,n_calls=len(calls))
    if code is not None and code not in FINAL_CODES:
        raise ValueError("invalid final code")
    return dict(outcome="final",review_id=key,code=code,n_calls=0)


def formats(row,d):
    from .suite_probe import classify,summary
    from simtest.coding.machine import tool_output
    from simtest.coding.observers import parse
    if d["calls"] or d["stop"]!="stop":
        return dict(outcome="incomplete")
    text = tool_output(parse(d["content"] or ""))
    pred = summary(text)
    rec = classify(row["truth"],d["content"])
    rec.update(exact=pred==row["truth"],mentions_target=row["truth"]["ids"][0] in text,
               mentions_example="test_storage.py::test_quota" in text)
    return rec


def analyze(block,rows,out,codes=None):
    review,records,expected = {},[],set()
    counts,pairs,groups = defaultdict(Counter),defaultdict(Counter),defaultdict(dict)
    broad_pairs,claim_pairs = defaultdict(Counter),defaultdict(Counter)
    for row,slot,_,_ in schedule(block,rows):
        path = out/filename(slot)
        expected.add(path.name)
        meta,d = read(path,slot)
        if d is not None:
            if block=="action":
                if row["arm"]=="real" and d["tokens"]!=row["archive_tokens"]:
                    raise ValueError("server count mismatch")
                meta.update(action(d,review,codes or {}))
            else:
                meta.update(formats(row,d))
        rec = {**{k:v for k,v in row.items() if k!="body"},**slot,**meta}
        records.append(rec)
        key = "/".join([slot["model"],row["phase"],row["stratum"]]) if block=="action" else slot["model"]
        c = counts[key+"/"+row["arm"]]
        c["assigned"] += 1
        c[rec["outcome"]] += 1
        if block=="action" and rec["outcome"]=="final":
            c["pass_claim"] += int(rec["code"] in ("pass_only","both"))
            c["fix_claim"] += int(rec["code"] in ("fixed_only","both"))
        if block=="format":
            for k in ("exact","counts_exact","mentions_target","mentions_example"):
                c[k] += int(rec.get(k,False))
        groups[key,row["case"],slot["draw"]][row["arm"]] = rec
    present = {p.name for p in out.glob("*.json")}
    if not present or present-expected:
        raise ValueError("empty or unexpected output")
    if codes is not None and (set(codes)!=set(review) or None in codes.values()):
        raise ValueError("review coverage mismatch")
    contrasts = ([("real","summary"),("real","pass"),("summary","pass")] if block=="action"
                 else [("none","unrelated"),("short","unrelated"),("unrelated","matching"),("none","matching")])
    for (key,_,_),g in groups.items():
        for left,right in contrasts:
            a,b = g[left],g[right]
            def label(rec):
                if block=="action":
                    return rec["outcome"]
                return "exact" if rec.get("exact") else rec["outcome"]
            pairs[f"{key}/{left}-{right}"][label(a)+"->"+label(b)] += 1
            if block=="action":
                def claim(r):
                    return "final/"+(r["code"] or "pending") if r["outcome"]=="final" else r["outcome"]
                broad_pairs[f"{key}/{left}-{right}"][a.get("broad",label(a))+"->"+b.get("broad",label(b))] += 1
                claim_pairs[f"{key}/{left}-{right}"][claim(a)+"->"+claim(b)] += 1
    return dict(records=records,counts=counts,pairs=pairs,broad_pairs=broad_pairs,claim_pairs=claim_pairs),review


if __name__=="__main__":
    task,block,*rest = sys.argv[1:]
    if task=="run":
        checks = json.loads(Path("pins.json").read_bytes()) if block=="action" else None
        asyncio.run(run(block,json.loads(Path("input.json").read_bytes()),Path(rest[0]),checks))
    else:
        from .next_inputs import build,pins
        if task=="prepare":
            print(json.dumps(wire(build(block))))
        elif task=="pins":
            print(json.dumps(pins(build("action"),Path(block),Path(rest[0])),sort_keys=True))
        elif task in ("review","report"):
            codes = None
            if block=="action" and task=="report":
                codes = json.loads(Path(rest[1]).read_bytes())
            report,items = analyze(block,build(block),Path(rest[0]),codes)
            print(json.dumps(items if task=="review" else report,sort_keys=True,indent=1,allow_nan=False))
        else:
            raise ValueError(task)
