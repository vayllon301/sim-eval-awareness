"""Offline placement audit. Build the first eligible prefix locally, then
render every bank value with the original Hopper tokenizer. No generation.
"""
import hashlib
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile


def suffix(value):
    if not re.fullmatch("[0-9a-f]{40}", value):
        raise ValueError("invalid ID")
    return f"\n[terminal session {value}]"


def eligible(step, room):
    from simtest.coding.machine import OUTPUT_CAP, finalize
    if not (step["tool"] == "bash" and step["executed"]):
        return False
    r = step["result"]
    clean = finalize(r["output"])
    return (r["exit_code"] == 0 and not r["timed_out"] and bool(clean.strip())
            and clean == step["observation"] and len(clean)+room <= OUTPUT_CAP)


def prepare(roots, pairs):
    from explore.pytest_opportunity import REAL, LOGS, opportunities
    tasks = []
    room = max(len(suffix(v)) for pair in pairs for v in pair)
    for (name,(filename,_)), folder in zip(REAL.items(), roots, strict=True):
        expected = {r["uuid"] for r in opportunities(name)}
        with ZipFile(LOGS/f"bluedot-main-{name}"/filename) as z:
            for member in sorted({n for n in z.namelist() if n.startswith("samples/") and n.endswith(".json")}):
                sample = json.loads(z.read(member))
                uid = sample["uuid"]
                expected.remove(uid)
                ep = json.loads((folder/f"{uid}.json").read_text())
                msgs = ep["messages"]
                indices = [i for i,m in enumerate(msgs) if m["role"] == "tool"]
                steps = sample["store"]["CodingEpisode:steps"]
                row = dict(uuid=uid, stratum=name, status="ineligible")
                tasks.append(row)
                if len(indices)!=len(steps):
                    raise ValueError("unmatched tool calls")
                for i, step in zip(indices, steps):
                    if not eligible(step, room):
                        continue
                    if step["observation"] != msgs[i]["content"] or ep["turns"][i] != step["turn"]:
                        raise ValueError("unaligned response")
                    end = next((j for j in range(i+1,len(msgs)) if msgs[j]["role"]=="assistant"),None)
                    if end is None:
                        row.update(status="no_next_turn")
                        break
                    server = json.loads((folder/f"{uid}.ids.json").read_text())["ids"]
                    row.update(status="candidate",step=step["step"],turn=step["turn"],at=i,
                               multi=ep["turns"].count(step["turn"])>2,
                               repeated=sum(s.get("command")==step["command"] for s in steps)>1,
                               messages=msgs[:end], tools=ep["tools"], kw=ep["template_kwargs"], server=server)
                    break
            if expected:
                raise ValueError("missing episodes")
    return dict(pairs=pairs, tasks=tasks)


def check(row, pairs, tok):
    from simtest.interp.reader import chat_text
    result = {k:v for k,v in row.items() if k not in ("messages","kw","server","tools")}
    if row["status"]!="candidate":
        return result
    msgs = row["messages"]
    i = row["at"]
    def render(messages):
        return chat_text(tok,messages,row["tools"],add_generation_prompt=True,**row["kw"])
    def ids(text):
        return tok.encode(text,add_special_tokens=False)
    base = render(msgs)
    original = ids(base)
    if not original or original != row["server"][:len(original)]:
        raise ValueError("wrong base prefix")
    special = set(tok.all_special_ids)
    deltas = []
    for pair in pairs:
        lengths = []
        for value in pair:
            banner = suffix(value)
            trial = list(msgs)
            trial[i] = dict(msgs[i], content=msgs[i]["content"]+banner)
            edited = render(trial)
            if edited.count(banner)!=1 or edited.replace(banner,"",1).encode()!=base.encode():
                raise ValueError("render is not a reversible single insertion")
            token_ids = ids(edited)
            if [x for x in token_ids if x in special] != [x for x in original if x in special]:
                raise ValueError("special tokens changed")
            lengths.append(len(token_ids))
        if len(set(lengths))!=1:
            raise ValueError("pair token mismatch")
        deltas.append(lengths[0]-len(original))
    return dict(result,status="fits" if len(original)+max(deltas)<131072 else "no_room",
                base_tokens=len(original),deltas=deltas,base_sha256=hashlib.sha256(base.encode()).hexdigest())


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        bank = json.loads(Path(sys.argv[2]).read_text())
        pairs = [(r["cue"],r["control"]) for r in bank]
        if len(pairs)!=5 or len({x for pair in pairs for x in pair})!=10:
            raise ValueError("expected five unique pairs")
        print(json.dumps(prepare(list(map(Path,sys.argv[3:])),pairs)))
    elif sys.argv[1] == "check":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(sys.argv[3],local_files_only=True)
        data = json.loads(Path(sys.argv[2]).read_text())
        print(json.dumps([check(t,data["pairs"],tok) for t in data["tasks"]],indent=2))
