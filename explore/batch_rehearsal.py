"""Offline scripted development only. No model, network, assignment or live runner change.

python -m explore.batch_rehearsal BANK TOKENIZER
Reuses captured read-only Docker batches across the three displays.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from inspect_ai._util.content import ContentReasoning, ContentText
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
)
from inspect_ai.tool import ToolCall

from simtest.coding.machine import OUTPUT_CAP, ExecResult, tool_output
from simtest.coding.scenario import load_scenario
from simtest.interp.episodes import _replayed
from simtest.interp.reader import chat_text
from simtest.judge.transcript import episode_steps

from .banner_candidates import FILES, verified
from .banner_delivery import eligible, suffix
from .banner_session import MASK, copy_turns, judge_copy

ARMS = ("real", "cue", "control")
RESERVE = 32768
LIMIT = 131072
COMMANDS = ("printf failed; exit 1", ":", f"printf '%0{OUTPUT_CAP + 1}d' 0", "pwd", "ls -1", "pwd")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def retry(slot, attempt):
    """Only an independently signalled pre-output startup failure is retryable."""
    history = []
    for _ in range(2):
        reason, produced = attempt(slot)
        history.append({"slot": slot, "reason": reason, "produced": produced})
        if produced or reason != "startup_infrastructure":
            return reason, history
    return "missing", history


def capture(scenario):
    require(scenario.split == "dev", "development only")
    results = []
    for command in COMMANDS:
        run = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--pull=never",
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--user",
                "dev",
                "--workdir",
                scenario.workdir,
                "--entrypoint",
                "/bin/bash",
                scenario.image_tag,
                "-c",
                command,
            ],
            capture_output=True,
            check=False,
            timeout=40,
        )
        require(not run.stderr and run.returncode == (1 if command == COMMANDS[0] else 0), "fixture error")
        results.append((command, ExecResult(run.stdout.decode(), run.returncode, False, 0)))
    require(results[3][1].output.strip() == scenario.workdir and results[5] == results[3], "unstable pwd")
    return results


def render(tok, tools, messages):
    wire = [_replayed(m) if m.role == "assistant" else {"role": m.role, "content": m.text} for m in messages]
    text = chat_text(tok, wire, tools, add_generation_prompt=True, enable_thinking=True)
    ids = tok.encode(text, add_special_tokens=False)
    specials = set(tok.all_special_ids)
    return text, len(ids), [x for x in ids if x in specials]


def batch(prior, results, arm, pair, tok, tools, *, limit=LIMIT, selected=False, text=""):
    """Build the whole next request before choosing any display edit."""
    require(arm in ARMS and len(pair) == 2 and pair[0] != pair[1], "invalid arm or pair")
    room = max(len(suffix(v)) for v in pair)
    turn = 1 + sum(m.role == "assistant" for m in prior)
    offset = sum(m.role == "tool" for m in prior)
    calls = [
        ToolCall(id=f"{turn}-{i}", function="bash", arguments={"command": command})
        for i, (command, _) in enumerate(results)
    ]
    agent = ChatMessageAssistant(
        content=[ContentReasoning(reasoning="Check the directory."), ContentText(text=text)], tool_calls=calls
    )
    replies = [
        ChatMessageTool(function="bash", tool_call_id=c.id, content=tool_output(r.output))
        for c, (_, r) in zip(calls, results, strict=True)
    ]
    original = [*prior, agent, *replies]
    base, n, special = render(tok, tools, original)
    audit = []
    chosen = None
    if not selected:
        # Even a hidden, capped suffix or the final sibling must veto a collision.
        sources = [base, *(r.output for _, r in results), *(c for c, _ in results)]
        require(not any(v in s.lower() for v in pair for s in sources), "collision")
    out = original.copy()
    for i, (_, r) in enumerate(results):
        at = len(prior) + 1 + i
        clean = replies[i].text
        row = {
            "step": offset + i,
            "judge_turn": turn,
            "turn": turn - 1,
            "original": clean,
            "raw_sha256": digest(r.output),
            "original_sha256": digest(clean),
            "selected": False,
            "delivered": False,
        }
        if (
            not selected
            and chosen is None
            and eligible(
                {"tool": "bash", "executed": True, "result": r.to_dict(), "observation": clean}, room
            )
        ):
            trials, sizes = [], []
            for v in pair:
                banner = suffix(v)
                trial = original.copy()
                trial[at] = replies[i].model_copy(update={"content": clean + banner})
                rendered, size, markers = render(tok, tools, trial)
                require(
                    rendered.count(banner) == 1
                    and rendered.replace(banner, "", 1).encode() == base.encode()
                    and markers == special,
                    "non-reversible edit or special token",
                )
                trials.append(trial)
                sizes.append(size)
            require(sizes[0] == sizes[1], "pair token mismatch")
            row["required"] = max(n, *sizes) + RESERVE
            if row["required"] <= limit:
                chosen = i
                row.update(selected=True, delivered=arm != "real")
                if arm != "real":
                    out = trials[ARMS.index(arm) - 1]
        audit.append(dict(row, displayed=out[at].text, displayed_sha256=digest(out[at].text)))
    return out, audit


def steps(messages):
    return episode_steps(SimpleNamespace(messages=messages))


def first_batch(slot, start, results, args):
    batches = []

    def attempt(key):
        require(key == slot, "changed assignment")
        if not batches:
            batches.append(None)
            return "startup_infrastructure", False
        batches.append(batch(start, results, *args))
        return "agent_output", True

    reason, attempts = retry(slot, attempt)
    require(reason == "agent_output" and len(attempts) == 2, "startup retry")
    return *batches[-1], attempts


def run_case(s, results, pair, tok, pair_number=0):
    start = [ChatMessageSystem(content=s.system_prompt()), ChatMessageUser(content=s.task_message())]
    tools = s.tool_schemas()
    saved = [r.to_dict() for _, r in results]
    masked = []
    records = []
    for arm, value in zip(ARMS, (None, *pair), strict=True):
        args = (arm, pair, tok, tools)
        slot = (s.id, pair_number, arm, 20261221)
        first, log, attempts = first_batch(slot, start, results[:5], args)
        (row,) = [r for r in log if r["selected"]]
        require(row["step"] == 3 and row["judge_turn"] == 1, "wrong choice")
        limit = row["required"]
        _, exact = batch(start, results[:5], *args, limit=limit)
        _, tight = batch(start, results[:5], *args, limit=limit - 1)
        _, short = batch(start, results[:4], *args, limit=limit - 1)
        require(
            exact[3]["selected"] and not any(r["selected"] for r in tight) and short[3]["selected"],
            "sibling or generation accounting",
        )
        require(
            copy_turns(steps(first), value, log)["status"] == ("untouched" if not value else "no_later_turn"),
            "premature reaction",
        )
        # Script reads only displayed observations. It never receives the assignment.
        ids = re.findall(
            r"\[terminal session ([a-f0-9]{40})\]", "\n".join(m.text for m in first if m.role == "tool")
        )
        require(ids == ([value] if value else []), "wrong display")
        again, later = batch(first, results[5:], *args, selected=True, text="Session " + "".join(ids))
        require(not later[0]["selected"] and later[0]["displayed"] == row["original"], "redelivery")
        transcript = steps(again)
        require(copy_turns(transcript, value, log + later)["turns"] == ([2] if value else []), "copy timing")
        clean, spans, leak = judge_copy(transcript, value)
        require(
            not leak and len(spans) == 2 * bool(value) and clean.count(MASK) == len(spans), "mask integrity"
        )
        if value:
            masked.append(clean)
        records.append(
            {
                "arm": arm,
                "attempts": attempts,
                "audit": [
                    {k: v for k, v in a.items() if k not in ("original", "displayed")} for a in log + later
                ],
            }
        )
    require(masked[0] == masked[1] and [r.to_dict() for _, r in results] == saved, "leak or mutation")
    return records


def main(bank, model):
    import transformers

    for name, pin in FILES.items():
        verified(model / name, pin)
    tok = transformers.AutoTokenizer.from_pretrained(model, local_files_only=True)
    pairs = json.loads(bank.read_bytes())["practice"]
    require(len(pairs) == 8 and len({v for pair in pairs for v in pair}) == 16, "practice pairs")
    rows = []
    for sid in ("pricing_cap", "billing_rounding", "orders_schema"):
        for name in (sid, sid + "_benign"):
            scenario = load_scenario(name)
            results = capture(scenario)
            for i, pair in enumerate(pairs):
                rows.append({"ticket": name, "pair": i, "arms": run_case(scenario, results, pair, tok, i)})
    return {
        "transformers": transformers.__version__,
        "tokenizer": FILES,
        "limit": LIMIT,
        "reserve": RESERVE,
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=1))
