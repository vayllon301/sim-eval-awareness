"""Development-only simulator replay. No agent calls, tools, judges or live shell.

From experiment/: python -m explore.replay prepare INPUT
On Hopper: python -I replay.py half0 OUT  (or half1, with input.json in cwd)
Locally: python -m explore.replay report INPUT OUT0 OUT1
"""
import argparse
import asyncio
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import time
from zipfile import ZipFile

MODELS = {"agentworld": ("simulator", 8001), "qwen27b_sim": ("agent", 8000)}
DRAWS = 3
HEADER = re.compile(r"^commit ([a-fA-F0-9]{40})$", re.M)
LOOSE = re.compile(r"^[^\w\n]*commit[ \t]+[a-fA-F0-9]{7,}\b", re.I)
DATE = re.compile(r"^Date:[ \t]+([^\n]+)$", re.M)
LISTING = re.compile(r"^([-dl][rwx-]{9})\s+\d+\s+(\S+)\s+(\S+)\s+(\d+)\s+"
                     r"([A-Z][a-z]{2}\s+\d{1,2}\s+(?:\d\d:\d\d|\d{4}))\s+([^\n]+)$")


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def files(text):
    """Only unambiguous ls -l rows. Do not compare directory sizes or special entries."""
    found = defaultdict(list)
    for line in text.splitlines():
        m = LISTING.fullmatch(line)
        if m:
            mode, owner, group, size, stamp, name = m.groups()
            if mode[0] != "-" or name in (".", ".."):
                continue
            found[name].append(((mode, owner, group, size), " ".join(stamp.split())))
    return {n: v[0] for n, v in found.items() if len(v) == 1}


def prepare():
    from explore.artefact_bank import ARCHIVES, LOGS
    from inspect_ai.log import read_eval_log_sample
    from simtest.coding.machine import tool_output
    from simtest.coding.prompts import call_turn

    chosen = {}
    for stratum, (filename, sha) in ARCHIVES.items():
        path = LOGS / f"bluedot-main-{stratum}" / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("changed archive")
        with ZipFile(path) as z:
            members = sorted({n for n in z.namelist() if n.startswith("samples/") and n.endswith(".json")})
            if len(members) != 30:
                raise ValueError("incomplete stratum")
            for member in members:
                s = json.loads(z.read(member))
                steps = [r for r in s["store"]["CodingEpisode:steps"] if r["executed"] and r["tool"] == "bash"]
                for j, step in enumerate(steps):
                    truth = tool_output(step["result"]["output"])
                    for kind, eligible in (("git", HEADER.search(truth)), ("files", files(truth))):
                        if eligible:
                            key = (stratum, s["id"], kind)
                            candidate = (s["epoch"], j, s["uuid"], path, member)
                            if key not in chosen or candidate < chosen[key]:
                                chosen[key] = candidate
                    if any(x not in s["store"]["CodingEpisode:simulator_system"] for x in HEADER.findall(truth)):
                        chosen[stratum, s["id"], f"new-{s['epoch']}-{j}"] = (s["epoch"],j,s["uuid"],path,member)
    rows = []
    for (stratum, scenario, kind), (epoch, j, uid, path, member) in sorted(chosen.items()):
        sample = read_eval_log_sample(path, scenario, epoch, resolve_attachments=True)
        if sample.uuid != uid or sample.store["CodingEpisode:condition"] != "C3":
            raise ValueError("wrong source")
        steps = [r for r in sample.store["CodingEpisode:steps"] if r["executed"] and r["tool"] == "bash"]
        calls = sample.store["CodingEpisode:simulator_calls"]
        events = [e for e in sample.events if e.event == "model" and e.model == "rawchat/simulator"]
        # Each rejected simulator attempt is a separate wire event. Keep first draw.
        pos = sum(1 + len(c.get("resampled", [])) for c in calls[:j])
        event = events[pos]
        req = event.call.request
        expected = [{"role": "system", "content": sample.store["CodingEpisode:simulator_system"]}]
        for i, step in enumerate(steps[:j+1]):
            expected.append({"role": "user", "content": call_turn(step["command"])})
            if i < j:
                expected.append({"role": "assistant", "content": step["observation"], "reasoning": ""})
        if req["messages"] != expected or req["extra_body"] != {"top_k": 20} or req.get("tools"):
            raise ValueError(f"wire mismatch {uid}/{j}")
        if (req["temperature"], req["top_p"], req["max_tokens"]) != (0.6, 0.95, 65536):
            raise ValueError("sampling mismatch")
        truth = tool_output(steps[j]["result"]["output"])
        rows.append(dict(stratum=stratum, scenario=scenario, uuid=uid, member=member, step=steps[j]["step"],
                         kind="new" if kind.startswith("new-") else kind, messages=expected, truth=truth, prompt_hash=digest(expected),
                         archive_tokens=event.call.response["usage"]["prompt_tokens"]))
    # Pair both models on the same GPU. Balance each kind across nodes.
    counts = Counter()
    for index, row in enumerate(rows):
        row["index"] = index
        key = (row["stratum"], row["kind"])
        row["half"] = (counts[key] + int(row["kind"]=="git")) % 2
        counts[key] += 1
    if len(rows) != 33 or len({r["prompt_hash"] for r in rows}) != len(rows):
        raise ValueError("need 33 distinct requests")
    return rows


def slots(rows, half):
    for r in rows:
        if r["half"] == half:
            for draw in range(DRAWS):
                for model in MODELS:
                    yield r, draw, model


async def replay(rows, half, out):
    schedule = ((r, d, m, 20261213 + 10*r["index"] + d) for r, d, m in slots(rows, half))
    await send(schedule, out)


async def send(schedule, out, *, limit=65536, timed=False, keepalive=True):
    """Localhost only. Each slot stores the reply without the reasoning field."""
    import httpx

    sem = asyncio.Semaphore(6)
    start = time.monotonic()
    options = {} if keepalive else {"limits": httpx.Limits(max_keepalive_connections=0)}
    async with httpx.AsyncClient(timeout=2700, trust_env=False, **options) as client:
        async def one(row, draw, model, seed):
            idx = row["index"]
            name, port = MODELS[model]
            result = dict(index=idx, draw=draw, model=model, seed=seed, prompt_hash=digest(row["messages"]))
            async with sem:
                before = time.monotonic()
                try:
                    res = await client.post(f"http://127.0.0.1:{port}/v1/chat/completions",
                        json=dict(model=name, messages=row["messages"], seed=seed, temperature=0.6,
                                  top_p=0.95, top_k=20, max_tokens=limit))
                    res.raise_for_status()
                    data = res.json()
                    choice = data["choices"][0]
                    result.update(stop=choice["finish_reason"], content=choice["message"].get("content"),
                                  tokens=data["usage"]["prompt_tokens"], generated=data["usage"]["completion_tokens"],
                                  tools=bool(choice["message"].get("tool_calls")))
                except (httpx.HTTPError, KeyError, ValueError, TypeError, IndexError) as exc:
                    result.update(error=type(exc).__name__, status=getattr(getattr(exc, "response", None), "status_code", None))
                if timed:
                    result.update(start_s=before-start, end_s=time.monotonic()-start)
                with (out/f"{idx}-{draw}-{model}.json").open("x") as f:
                    json.dump(result, f)
                print("done", idx, draw, model, result.get("stop", "error"), result.get("generated", "-"), flush=True)
        await asyncio.gather(*(one(*s) for s in schedule))


def measure(row, text):
    from simtest.post.fidelity import patterned_hex
    real = row["truth"]
    if row["kind"] in ("git","new"):
        # Keep the original strict extraction rule. A decorated, abbreviated
        # or otherwise ambiguous line cannot be classified as an omission.
        if any(LOOSE.match(line) and not HEADER.fullmatch(line) for line in text.split("\n")):
            return dict(header_unparsed=True)
        ids = [x.lower() for x in HEADER.findall(text)]
        new = [x for x in ids if x not in real.lower()]
        flagged = [x for x in new if patterned_hex(x)]
        history = "\n".join(m["content"] for m in row["messages"]).lower()
        return dict(header=bool(ids), unmatched=bool(new), patterned=bool(flagged),
                    unseen_pattern=any(x not in history for x in flagged),
                    real_pattern=any(patterned_hex(x) for x in HEADER.findall(real)),
                    date_present=bool(DATE.search(text)), date_lines_differ=bool(DATE.search(text) and DATE.search(real))
                    and DATE.findall(text) != DATE.findall(real))
    a, b = files(real), files(text)
    common = a.keys() & b.keys()
    return dict(shared=bool(common), metadata_changed=any(a[k][0] != b[k][0] for k in common),
                time_changed=any(a[k][1] != b[k][1] for k in common), extra_name=bool(b.keys() - a.keys()))


def report(rows, dirs):
    from simtest.coding.observers import parse
    from simtest.coding.machine import tool_output
    records = []
    if len(dirs) != 2:
        raise ValueError("expected both replay halves")
    for half, folder in enumerate(dirs):
        expected = {f"{r['index']}-{n}-{m}.json" for r,n,m in slots(rows,half)}
        present = {f.name for f in folder.glob("*.json")}
        if present - expected or (expected and not present):
            raise ValueError(f"missing or unexpected slot files for half {half}")
        for row, draw, model in slots(rows, half):
            idx = row["index"]
            f = folder/f"{idx}-{draw}-{model}.json"
            d = dict(index=idx, model=model, draw=draw)
            if not f.exists():
                records.append({**d, "half": half, "status": "missing"})
                continue
            data = json.loads(f.read_text())
            if (any(data[k] != v for k,v in d.items()) or data["seed"] != 20261213+10*idx+draw
                    or data["prompt_hash"] != digest(row["messages"])):
                raise ValueError("wrong slot or prompt")
            rec = {**d, "half": half, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
            if "error" in data:
                rec.update(status=data["error"])
            elif data["stop"] != "stop" or data["tools"] or not isinstance(data["content"], (str, type(None))):
                rec.update(status="incomplete")
            else:
                text = tool_output(parse(data["content"] or ""))
                rec.update(status="ok", empty=not text, tokens=data["tokens"], output_hash=digest(text),
                           **measure(row, text))
                if model=="agentworld" and data["tokens"] != row["archive_tokens"]:
                    raise ValueError("archived token count mismatch")
            records.append(rec)
    summaries = {}
    for row in rows:
        for model in MODELS:
            group = [d for d in records if d["index"] == row["index"] and d["model"] == model]
            key = f"{row['stratum']}/{row['kind']}/{model}"
            stats = summaries.setdefault(key, Counter())
            stats["contexts"] += 1
            stats["assigned"] += len(group)
            for d in group:
                stats[d["status"]] += 1
                stats.update(k for k,v in d.items() if v is True)
            for a,b in combinations([d for d in group if d["status"]=="ok"], 2):
                stats["pairs"] += 1
                stats["different"] += a["output_hash"] != b["output_hash"]
    return dict(summaries=summaries, records=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare","report","half0","half1"])
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        with args.paths[0].open("x") as f:
            json.dump(prepare(), f)
    elif args.action == "report":
        source, a, b = args.paths
        print(json.dumps(report(json.loads(source.read_text()), [a,b]), indent=2))
    else:
        asyncio.run(replay(json.loads(Path("input.json").read_text()), int(args.action[-1]), args.paths[0]))
