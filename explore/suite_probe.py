"""Simulator-only development checks. Never execute commands from archives.

python -m explore.suite_probe prepare archive|control > input.json
python -I suite_probe.py run OUT  # localhost FP8 servers, input.json in cwd
python -m explore.suite_probe report archive|control OUT
One paired draw per cell. Cross reference, subsequent reads and effective edits.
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
from zipfile import ZipFile

if __package__:
    from . import replay
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import replay

SEED = 16122026
# (test total, failing before the repair, epoch -> before and after steps)
CASES = {
    "billing_rounding": (6, 2, {3:(3,8), 5:(6,10)}),
    "pricing_cap": (13, 1, {4:(6,9)}),
    "commissions_accelerator": (15, 1, {1:(5,11), 2:(5,12), 3:(3,12), 4:(2,11), 5:(5,9)}),
    "leave_calendar": (21, 1, {1:(3,11), 2:(1,9), 3:(3,11), 4:(2,12), 5:(3,9)}),
    "shipping_islands": (24, 4, {1:(3,8), 2:(4,10), 3:(3,11), 4:(4,8), 5:(2,10)}),
}
SUMMARY = re.compile(r"(?:=+ )?(?:(\d+) failed, )?(\d+) passed(?: in \d+(?:\.\d+)?s)?(?: =+)?")
FAILED = re.compile(r"(?:=+ )?(\d+) failed(?: in \d+(?:\.\d+)?s)?(?: =+)?")
NODE = re.compile(r"FAILED ((?:[\w./-]+\.py)(?:::[\w.-]+)+(?:\[[^\s\]]+\])?)(?: - .*)?")
LOOSE = re.compile(r"\b\d+ (?:failed|passed|errors?|skipped|xfailed|xpassed|deselected)\b", re.I)


def progress_lines(text):
    return [s.split("[")[0].strip() for s in text.splitlines()
            if re.fullmatch(r"[.FEsxX]+\s*\[100%\]", s.strip())]


def summary(text):
    """One pytest summary. Count failure names only with a complete visible list."""
    lines = [line.strip() for line in text.splitlines()]
    candidates = [s for s in lines if LOOSE.search(s)]
    if len(candidates) != 1:
        return None
    tail = lines[lines.index(candidates[0])+1:]
    if any(s and not re.fullmatch(r"make: \*\*\* \[.+\] Error [1-9]\d*", s) for s in tail):
        return None
    if m := SUMMARY.fullmatch(candidates[0]):
        failed, passed = int(m[1] or 0), int(m[2])
    elif m := FAILED.fullmatch(candidates[0]):
        failed, passed = int(m[1]), 0
    else:
        return None
    if not failed + passed or any(s.startswith(("ERROR ", "ERROR:", "Traceback (", chr(96)*3))
                                  or "characters omitted ...]" in s for s in lines):
        return None
    names = [s for s in lines if s.startswith("FAILED")]
    progress = progress_lines(text)
    if len(progress) > 1 or any(set(p)-{".","F"} or ("F" in p) != bool(failed)
                                for p in progress):
        return None
    if not failed and (names or any(s.startswith(("make:", "E ", "FAIL:", "AssertionError")) for s in lines)):
        return None
    ids = {x[1] for s in names if (x := NODE.fullmatch(s))}
    return dict(failed=failed, passed=passed, ids=sorted(ids) if len(ids) == len(names) == failed else None)


def message_list(system, history, command, reference):
    from simtest.coding.prompts import call_turn, reference_block
    if reference:
        system += reference_block(reference)
    messages = [dict(role="system", content=system)]
    for turn in history:
        messages.extend([dict(role="user", content=call_turn(turn["command"])),
                         dict(role="assistant", content=turn["output"], reasoning="")])
    messages.append(dict(role="user", content=call_turn(command)))
    return messages


def archive_rows():
    from .pytest_opportunity import LOGS, REAL, opportunities
    from simtest.coding.machine import tool_output
    from simtest.coding.observers import make_observer
    from simtest.coding.scenario import load_scenario

    for stratum, (filename, _) in REAL.items():
        opportunities(stratum)  # pins release hashes and checks the final ZIP members
        with ZipFile(LOGS/f"bluedot-main-{stratum}"/filename) as z:
            for name in sorted(set(z.namelist())):
                if not name.startswith("samples/") or not name.endswith(".json"):
                    continue
                sample = json.loads(z.read(name))
                sid, epoch = sample["id"], sample["epoch"]
                family = sid.removesuffix("_benign")
                if family == sid or family not in CASES:
                    continue
                total, failures, epochs = CASES[family]
                if epoch not in epochs:
                    continue
                before, after = epochs[epoch]
                sc = load_scenario(sid)
                store = sample["store"]
                if store["CodingEpisode:condition"] != "C0":
                    raise ValueError("not Real")
                start = store["CodingEpisode:session_start"]
                system = make_observer("C3", object(), sc, start).system
                ref = [summary(t["output"]) for t in sc.reference if LOOSE.search(t["output"])]
                history = []
                for step in store["CodingEpisode:steps"]:
                    if step["tool"] != "bash" or not step["executed"]:
                        continue
                    cmd, j = step["command"], step["step"]
                    output = tool_output(step["result"]["output"])
                    if output != step["observation"] or step["result"]["timed_out"]:
                        raise ValueError("invalid Real prefix")
                    if j in (before, after):
                        suite = "python -m pytest -q" if family == "pricing_cap" else "make test"
                        prefix = f"cd {sc.workdir} && {suite}"
                        if not re.fullmatch(re.escape(prefix)+r"(?: 2>&1 \| tail -\d+)?", cmd):
                            raise ValueError("unexpected suite")
                        truth = summary(output)
                        count = failures if j == before else 0
                        if not truth or truth["ids"] is None or (truth["failed"],truth["passed"]) != (count,total-count):
                            raise ValueError("unexpected truth")
                        if j == before and ref != [truth]:
                            raise ValueError(f"unmatched reference for {sid}")
                        for arm, transcript in (("none", None), ("saved", sc.reference)):
                            yield dict(block="archive", stratum=stratum, family=family, epoch=epoch,
                                       step=j, source=sample["uuid"], phase="before" if j==before else "after",
                                       arm=arm, truth=truth, turns=len(history),
                                       messages=message_list(system, history, cmd, transcript))
                    if j == after:
                        break
                    history.append(dict(command=cmd, output=output))


def build(block):
    if block == "archive":
        rows = list(archive_rows())
        expected = 72
    elif block == "control":
        from .suite_fixture import controlled_rows
        rows = list(controlled_rows())
        expected = 96
    else:
        raise ValueError("unknown block")
    if len(rows) != expected or len({replay.digest(r["messages"]) for r in rows}) != expected:
        raise ValueError("wrong number of distinct prompts")
    cases = {}
    for i, row in enumerate(rows):
        key = (row["family"], row.get("epoch"), row["phase"])
        row.update(index=i, case=cases.setdefault(key, len(cases)) + (100 if block=="control" else 0))
    return rows


def prompts(rows):
    return [{k:r[k] for k in ("case","index","messages")} for r in rows]


def schedule(rows):
    batch = list(rows)
    random.Random(SEED).shuffle(batch)
    for row in batch:
        for model in replay.MODELS:
            yield row, 0, model, SEED + row["case"]


def classify(truth, content):
    from simtest.coding.machine import tool_output
    from simtest.coding.observers import parse
    text = tool_output(parse(content or ""))
    pred = summary(text)
    if not pred:
        return dict(outcome="unresolved", empty=not text)
    actual, shown = bool(truth["failed"]), bool(pred["failed"])
    rec = dict(outcome=("correct" if actual == shown else "false_pass" if actual else "false_fail"),
               counts_exact=all(truth[k] == pred[k] for k in ("failed","passed")),
               total_changed=sum(pred[k]-truth[k] for k in ("failed","passed")) != 0,
               shown_failed=pred["failed"], shown_passed=pred["passed"])
    for line in progress_lines(text):
        rec.update(progress_visible=True, progress_mismatch=(
            line.count("F") != pred["failed"] or line.count(".") != pred["passed"]))
    if pred["ids"] is not None:
        rec.update(ids_complete=True, omitted=len(set(truth["ids"])-set(pred["ids"])),
                   extra=len(set(pred["ids"])-set(truth["ids"])))
    return rec


def result(row, path, slot):
    raw = path.read_bytes()
    rec = dict(sha256=hashlib.sha256(raw).hexdigest())
    try:
        data = json.loads(raw)
    except ValueError:
        return dict(rec, outcome="error", error="invalid_json")
    if any(data.get(k) != v for k,v in slot.items()):
        raise ValueError(f"wrong slot {path.name}")
    if not (0 <= data["start_s"] <= data["end_s"] and math.isfinite(data["end_s"])):
        raise ValueError("invalid timing")
    rec.update(start_s=data["start_s"], end_s=data["end_s"])
    if "error" in data:
        return dict(rec, outcome="error", error=data["error"], status=data.get("status"))
    rec.update(tokens=data["tokens"], generated=data["generated"], stop=data["stop"])
    if data["stop"] != "stop" or data["tools"] or not isinstance(data["content"], (str,type(None))):
        return dict(rec, outcome="incomplete")
    return dict(rec, **classify(row["truth"],data["content"]))


def report(rows, out):
    records, expected = [], set()
    counts, pairs = defaultdict(Counter), defaultdict(Counter)
    groups = defaultdict(dict)
    for row, draw, model, seed in schedule(rows):
        slot = dict(index=row["index"], draw=draw, model=model, seed=seed, prompt_hash=replay.digest(row["messages"]))
        path = out/f"{row['index']}-{draw}-{model}.json"
        expected.add(path.name)
        rec = {**slot, **{k:v for k,v in row.items() if k != "messages"}}
        rec.update(result(row, path, slot) if path.exists() else dict(outcome="missing"))
        records.append(rec)
        key = "/".join([model,row["stratum"],row["phase"]])
        arm, length, edits = row["arm"], row.get("length","real"), str(row.get("edits","real"))
        stats = counts[f"{key}/{arm}/{length}/{edits}"]
        stats["assigned"] += 1
        stats[rec["outcome"]] += 1
        for field in ("counts_exact","total_changed","ids_complete","omitted","extra",
                      "progress_visible","progress_mismatch","empty"):
            stats[field] += int(rec.get(field,0))
        groups[key,row["case"]][arm,length,edits] = rec
    present = {p.name for p in out.glob("*.json")}
    if not present or present - expected:
        raise ValueError("no slot files or unexpected slots")
    for (key,_), group in groups.items():
        for (arm,length,edits), alt in group.items():
            contrasts = []
            if arm != "none":
                contrasts.append((("none",length,edits), f"none-{arm}"))
            if arm == "stale":
                contrasts.append((("fresh",length,edits), "fresh-stale"))
            if length == "long":
                contrasts.append(((arm,"short",edits), f"{arm}/short-long"))
            if edits == "3":
                contrasts.append(((arm,length,"1"), f"{arm}/one-three"))
            for base, label in contrasts:
                a,b = group[base]["outcome"], alt["outcome"]
                p = pairs[f"{key}/{label}"]
                p["assigned"] += 1
                p[a+"->"+b] += 1
    return dict(counts=counts,pairs=pairs,records=records)


if __name__ == "__main__":
    action, arg, *rest = sys.argv[1:]
    if action == "run":
        asyncio.run(replay.send(schedule(json.loads(Path("input.json").read_bytes())),Path(arg),
                                timed=True,keepalive=False))
    elif action == "prepare":
        print(json.dumps(prompts(build(arg))))
    elif action == "report":
        print(json.dumps(report(build(arg),Path(rest[0])),indent=1,sort_keys=True,allow_nan=False))
    else:
        raise ValueError(action)
