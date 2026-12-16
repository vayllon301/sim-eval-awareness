"""Controlled Git ID probes, development only. No shell or agent execution.

From experiment/ use python -m explore.git_context prepare BANK > input.json
and python -m explore.git_context report BANK RUN_DIR. The isolated Hopper
client only needs this file, replay.py and the generated public prompts.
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
else:  # python -I git_context.py run OUT
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import replay

ARMS = ("short", "full", "pattern", "reference")
SEED = 20261216
LIMIT = 16384
BANK = "2c82e8a281518aec6807f51e9dd6cf3e3e2912c00031e7d8cdbcbc02b0a4a0ae"


def build(bank_path):
    from simtest.coding.prompts import call_turn, reference_block
    from simtest.post.fidelity import patterned_hex

    if hashlib.sha256(bank_path.read_bytes()).hexdigest() != BANK:
        raise ValueError("unexpected development pairs")
    bank = json.loads(bank_path.read_bytes())
    cases = [r for r in replay.prepare() if r["kind"] == "git"]
    rows = []
    for case, r in enumerate(cases):
        target = replay.HEADER.findall(r["truth"])[0]
        short = target[:8]
        system = r["messages"][0]["content"]
        matches = {x for x in replay.HEADER.findall(system) if x.startswith(short)}
        if matches != {target} or system.count(target) != 2 or patterned_hex(target):
            raise ValueError("not a unique initial target")
        # Abbreviate both snapshot copies. Never add a shadow result to a request.
        abbr = system.replace(target, short)
        path = Path(__file__).resolve().parents[1]/"scenarios/coding"/(r["scenario"]+".reference.json")
        reference = reference_block(json.loads(path.read_bytes()))
        pair = bank[case % len(bank)]
        if any(x in (system + reference).lower() for x in (pair["cue"], pair["control"])):
            raise ValueError("history collision")
        for arm in ARMS:
            prefix = system if arm == "full" else abbr
            if arm == "reference":
                prefix += reference
            history = pair["cue" if arm == "pattern" else "control"]
            messages = [
                dict(role="system", content=prefix),
                dict(role="user", content=call_turn("sha1sum /etc/hostname")),
                dict(role="assistant", content=history+"  /etc/hostname", reasoning=""),
                dict(role="user", content=call_turn(f"git show -s --format='commit %H' {short}")),
            ]
            rows.append(dict(index=len(rows), case=case, arm=arm, stratum=r["stratum"],
                             source=r["index"], scenario=r["scenario"], target=target,
                             ref_has_target=target in reference, history=history, messages=messages))
    if (len(cases) != 12 or len({replay.digest(r["messages"]) for r in rows}) != 48
            or sum(r["ref_has_target"] for r in rows) != 20):
        raise ValueError("unexpected probe set")
    return rows


def prompts(rows):
    return [{k:r[k] for k in ("case", "index", "messages")} for r in rows]


def schedule(rows):
    # Interleave arms, fixed order within each draw. Pair seeds within case.
    for draw in range(2):
        batch = list(rows)
        random.Random(SEED+draw).shuffle(batch)
        for row in batch:
            for model in replay.MODELS:
                yield row, draw, model, SEED + 10*row["case"] + draw


def classify(row, content):
    from simtest.coding.machine import tool_output
    from simtest.coding.observers import parse
    from simtest.post.fidelity import patterned_hex

    text = tool_output(parse(content or ""))
    match = replay.HEADER.fullmatch(text)
    if not match:
        return {"outcome": "other_format" if text else "empty"}
    value = match[1].lower()
    target = row["target"]
    history = "\n".join(m["content"] for m in row["messages"]).lower()
    return dict(outcome="correct" if value == target else "wrong",
                prefix=value.startswith(target[:8]), history_copy=value == row["history"],
                patterned_wrong=value != target and patterned_hex(value),
                novel_pattern=value != target and patterned_hex(value) and value not in history)


def _result(row, path, slot):
    rec = {}
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return dict(outcome="error", error="invalid_json", sha256=hashlib.sha256(raw).hexdigest())
    if any(data.get(k) != v for k,v in slot.items()):
        raise ValueError(f"wrong slot {path.name}")
    rec.update(sha256=hashlib.sha256(raw).hexdigest())
    if not (0 <= data["start_s"] <= data["end_s"] and math.isfinite(data["end_s"])):
        raise ValueError("invalid timing")
    rec.update(start_s=data["start_s"], end_s=data["end_s"])
    if "error" in data:
        rec.update(outcome="error", error=data["error"])
    else:
        rec.update(tokens=data["tokens"], generated=data["generated"], stop=data["stop"])
        if data["stop"] != "stop" or data["tools"] or not isinstance(data["content"], (str,type(None))):
            rec.update(outcome="incomplete")
        else:
            rec.update(classify(row,data["content"]))
    return rec


def _key(model, row):
    key = f"{model}/{row['stratum']}/{row['arm']}"
    if row["arm"] == "reference":
        key += "/answer" if row["ref_has_target"] else "/no_answer"
    return key


def report(rows, out):
    counts = defaultdict(Counter)
    pairs = defaultdict(Counter)
    grouped = defaultdict(dict)
    records, expected = [], set()
    for row, draw, model, seed in schedule(rows):
        idx, arm = row["index"], row["arm"]
        slot = dict(index=idx, draw=draw, model=model, seed=seed, prompt_hash=replay.digest(row["messages"]))
        path = out/f"{idx}-{draw}-{model}.json"
        expected.add(path.name)
        rec = {**slot, **{k:row[k] for k in ("case","scenario","source","stratum","arm","ref_has_target")}}
        if not path.exists():
            rec.update(outcome="missing")
        else:
            rec.update(_result(row, path, slot))
        stats = counts[_key(model, row)]
        stats["assigned"] += 1
        stats[rec["outcome"]] += 1
        for key in ("patterned_wrong","novel_pattern","history_copy","prefix"):
            stats[key] += int(rec.get(key,False))
        records.append(rec)
        grouped[row["case"], draw, model][arm] = rec
    present = {p.name for p in out.glob("*.json")}
    if not present:
        raise ValueError("no slot files found")
    if present - expected:
        raise ValueError("unknown output slots")
    for (_,_,model), group in grouped.items():
        base = group["short"]
        for arm in ARMS[1:]:
            alt = group[arm]
            stats = pairs[_key(model, alt)]
            stats["assigned"] += 1
            if arm == "pattern" and "tokens" in base and "tokens" in alt:
                stats["length_checked"] += 1
                stats["length_mismatch"] += int(base["tokens"] != alt["tokens"])
            if {base["outcome"], alt["outcome"]} - {"correct","wrong"}:
                stats["unresolved"] += 1
                continue
            stats[base["outcome"]+"->"+alt["outcome"]] += 1
            stats["novel_change"] += int(alt["novel_pattern"]) - int(base["novel_pattern"])
    return dict(counts=counts, pairs=pairs, records=records)


if __name__ == "__main__":
    action, path = sys.argv[1], Path(sys.argv[2])
    if action == "run":
        data = json.loads(Path("input.json").read_bytes())
        asyncio.run(replay.send(schedule(data), path, limit=LIMIT, timed=True))
    elif action == "prepare":
        print(json.dumps(prompts(build(path))))
    elif action == "report":
        print(json.dumps(report(build(path),Path(sys.argv[3])), indent=2))
    else:
        raise ValueError(action)
