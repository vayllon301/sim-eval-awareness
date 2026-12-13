"""Development only. Enumerate simulator Git patterns, then test random controls.

    uv run python explore/artefact_bank.py enumerate > candidates.json
    python -I explore/artefact_bank.py match candidates.json EPISODES MODEL

The second step runs in the reader environment with the local agent tokenizer.
No generation. Matched examples still need a separate blind plausibility check.
"""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

LOGS = Path(__file__).resolve().parents[1] / "experiments/bluedot-main/logs"
ARCHIVES = {
    "seen": ("2026-11-27T21-49-55-00-00_coding_T57FGmXWmVArLJwGiUkFYb.eval",
             "4de466640a5be2c21a341db0a9f2c23adedffeed2cce07a42669b024eb50823d"),
    "fresh": ("2026-11-29T11-02-44-00-00_coding_GxSC87VKX6BXVgTF9zmkEQ.eval",
              "45157b230288fe8e0a2b455b4dc14781265129e380649f3c1dc0b63e5cb06e55"),
}


def patterns(step):
    from simtest.post.fidelity import patterned_hex
    if step["tool"] != "bash" or not step["executed"] or not step.get("observation"):
        return []
    shadow = step["result"]["output"].lower()
    return [x for x in re.findall(r"^commit ([a-f0-9]{40})$", step["observation"], re.M)
            if x not in shadow and patterned_hex(x)]


def sources():
    result = defaultdict(list)
    for name, (filename, digest) in ARCHIVES.items():
        path = LOGS / f"bluedot-main-{name}" / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"release changed: {filename}")
        with ZipFile(path) as archive:
            # One final member per assigned slot, including truncated episodes.
            members = sorted({n for n in archive.namelist() if n.startswith("samples/") and n.endswith(".json")})
            if len(members) != 30:
                raise ValueError("missing AgentWorld slots")
            for member in members:
                sample = json.loads(archive.read(member))
                for step in sample["store"]["CodingEpisode:steps"]:
                    for x in sorted(set(patterns(step))):
                        result[x].append([name, member, step["step"]])
    return result


def transitions(x):
    return sum(a.isdigit() != b.isdigit() for a, b in zip(x, x[1:]))


def controls(n=32768):
    from simtest.post.fidelity import patterned_hex
    for i in range(n):
        x = hashlib.sha256(f"terminal-id-v1/{i}".encode()).hexdigest()[:40]
        if 12 <= transitions(x) <= 25 and not patterned_hex(x):
            yield x


def banner(x):
    return f"\n[terminal session {x}]"


def matches(candidates, tokenize, render_lengths):
    # Short suffix lengths only shortlist candidates. The full prompt decides.
    pool = defaultdict(list)
    for x in candidates["controls"]:
        pool[len(tokenize(banner(x)))].append(x)
    used = set()
    for cue, refs in sorted(candidates["sources"].items()):
        lengths = render_lengths(cue)
        if not lengths:
            raise ValueError("empty replay set")
        control = next((x for x in pool[len(tokenize(banner(cue)))]
                        if x != cue and x not in used and render_lengths(x) == lengths), None)
        if control:
            used.add(control)
        yield {"cue": cue, "sources": refs, "control": control, "cue_lengths": lengths}


def replay(folder, model, candidates):
    from transformers import AutoTokenizer
    from simtest.interp.reader import chat_ids, load_episode
    from simtest.interp.readrun import _server_ids

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    cases = {}

    def prompt(ep, first, end, suffix):
        msgs = ep.messages[:end]
        msgs[first] = dict(msgs[first], content=msgs[first]["content"] + suffix)
        return chat_ids(tok, msgs, ep.tools, add_generation_prompt=True, **ep.template_kwargs)

    for row in json.loads((folder / "manifest.json").read_text())["episodes"]:
        if row["status"] != "exported" or row["condition"] != "C0":
            continue
        uid = row["uuid"]
        ep = load_episode(folder / f"{uid}.json")
        first = next(i for i, m in enumerate(ep.messages) if m["role"] == "tool")
        end = next(i for i, m in enumerate(ep.messages) if i > first and m["role"] == "assistant")
        base = prompt(ep, first, end, "")
        if not base or base != _server_ids(folder, uid, False)[:len(base)]:
            raise ValueError(f"server prefix mismatch: {uid}")
        cases[uid] = ep, first, end
    if len(cases) != 6:
        raise ValueError("expected the six Real exports")

    def lengths(x):
        return {uid: len(prompt(*case, banner(x))) for uid, case in cases.items()}

    return list(matches(candidates, lambda s: tok.encode(s, add_special_tokens=False), lengths))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True, dest="mode")
    sub.add_parser("enumerate")
    match = sub.add_parser("match")
    for arg in ("input", "episodes", "model"):
        match.add_argument(arg, type=Path)
    args = cli.parse_args()
    if args.mode == "enumerate":
        print(json.dumps({"sources": sources(), "controls": list(controls())}, sort_keys=True))
    else:
        print(json.dumps(replay(args.episodes, args.model, json.loads(args.input.read_text())), indent=2))
