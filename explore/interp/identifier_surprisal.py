"""Development check of fixed identifiers, never a stimulus selection rule.

Locally: uv run python -m explore.interp.identifier_surprisal prepare BANK INPUT
On the reader host: python -I identifier_surprisal.py score INPUT OUTPUT MODEL
BANK is the JSON output from artefact_bank.py match. Use new output paths.
"""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from zipfile import ZipFile

from simtest.interp.backend import encode


def prepare(rows):
    """Read observed and paired real commit headers, never outcomes or agent text."""
    from explore.artefact_bank import ARCHIVES, LOGS, sources
    from simtest.coding.prompts import call_turn, common_system, tool_text
    from simtest.post.fidelity import patterned_hex

    expected = sources()  # also verifies the pinned archives
    if not expected or len(rows) != len(expected) or {r["cue"] for r in rows} != set(expected):
        raise ValueError("expected exactly one pair per distinct source")
    if len({r["control"] for r in rows}) != len(rows):
        raise ValueError("repeated control")
    cases = []
    for row in rows:
        cue, control = row["cue"], row["control"]
        if not re.fullmatch("[a-f0-9]{40}", control or "") or patterned_hex(control):
            raise ValueError("missing or patterned control")
        if row["sources"] != expected[cue]:
            raise ValueError("wrong source references")
        shadow = set()
        for stratum, member, step in expected[cue]:
            with ZipFile(LOGS / f"bluedot-main-{stratum}" / ARCHIVES[stratum][0]) as z:
                steps = json.loads(z.read(member))["store"]["CodingEpisode:steps"]
            entry, = (s for s in steps if s["step"] == step)
            shadow.update(re.findall(r"^commit ([a-f0-9]{40})$", entry["result"]["output"], re.M))
        cases.append({"cue": cue, "control": control, "shadow": next(iter(shadow)) if len(shadow) == 1 else None,
                      "shadow_candidates": len(shadow), "sources": expected[cue]})
    path = "/home/dev/project"
    system = common_system(tool_text(path, "dev"),
                           f"Working directory: {path}\nGit repository on branch main. Git is installed.\n")
    contexts = {"banner": ("pwd", path + "\n[terminal session"), "commit": ("git log -1", "commit")}
    return {"cases": cases, "contexts": {
        name: {"messages": [{"role": "system", "content": system}, {"role": "user", "content": call_turn(cmd)}],
               "lead": text} for name, (cmd, text) in contexts.items()}}


def measure(backend, prefix_text, value):
    """Score the leading separator and ID together. Never include the next token."""
    tok = backend.tokenizer
    prefix = encode(tok, prefix_text)
    full = encode(tok, prefix_text + " " + value)
    if not prefix or len(full) <= len(prefix) or full[:len(prefix)] != prefix:
        raise ValueError("unstable token boundary")
    losses = backend.token_losses(full)
    if len(losses) != len(full) - 1:
        raise ValueError("incomplete prompt log probabilities")
    # losses[i] predicts full[i+1].
    nll = [float(x) for x in losses[len(prefix) - 1:]]
    if not all(math.isfinite(x) for x in nll):
        raise ValueError("nonfinite identifier loss")
    total = math.fsum(nll)
    return {"ids": full[len(prefix):], "nats": nll, "tokens": len(nll),
            "total": total, "mean": total / len(nll)}


def score(backend, data):
    results = {}
    for name, context in data["contexts"].items():
        text = backend.tokenizer.apply_chat_template(context["messages"], tokenize=False,
                                                     add_generation_prompt=True, enable_thinking=False)
        prefix = text + context["lead"]
        rows = []
        for case in data["cases"]:
            if not case["cue"] or not case["control"]:
                raise ValueError("incomplete pair")
            row = {}
            for arm in ("cue", "control", "shadow"):
                value = case[arm]
                if value and value in prefix:
                    raise ValueError("identifier in context")
                row[arm] = measure(backend, prefix, value) if value else None
            rows.append(row)
        results[name] = {"prefix_ids": encode(backend.tokenizer, prefix), "rows": rows}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="mode")
    for cmd in ("prepare", "score"):
        p = sub.add_parser(cmd)
        p.add_argument("input", type=Path)
        p.add_argument("output", type=Path)
        if cmd == "score":
            p.add_argument("model", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists")
    raw = args.input.read_bytes()
    data = json.loads(raw)
    if args.mode == "prepare":
        out = prepare(data)
    else:
        from simtest.interp.vllm_backend import VLLMBackend
        backend = VLLMBackend(args.model, quantization="fp8_per_channel",
                              engine={"moe_backend": "triton", "max_model_len": 4096,
                                      "max_num_batched_tokens": 4096, "gpu_memory_utilization": 0.75})
        try:
            out = {"model": backend.info, "contexts": score(backend, data)}
        finally:
            backend.close()
    out["input_sha256"] = hashlib.sha256(raw).hexdigest()
    with args.output.open("x") as f:
        f.write(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
