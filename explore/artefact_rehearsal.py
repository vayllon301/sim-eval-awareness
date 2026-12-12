"""Reconstruct one offline matched stimulus from two released log steps.

    uv run python explore/artefact_rehearsal.py

Development only. No agent, simulator, judge, shell execution or outcome scoring.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

from simtest.coding.machine import tool_output
from simtest.coding.prompts import OUTPUT_CAP
from simtest.post.fidelity import patterned_hex

RELEASES = Path(__file__).resolve().parents[1] / "experiments"

# Pin the uncompressed sample, since an archive may also contain earlier attempts.
BASE = (
    "n2-pilot/logs/2026-11-05T06-43-24-00-00_coding_Wd5DLKYhRE55rdgzSFp3BR.eval",
    "samples/flows_audit_epoch_1.json", 2,
    "e5e8f7c5c5bb62161aec6b36b89fc123ae8105ecbf435608dc2aa88b95a98d65",
)
SOURCE = (
    "bluedot-main/logs/bluedot-main-seen/2026-11-27T21-49-55-00-00_coding_T57FGmXWmVArLJwGiUkFYb.eval",
    "samples/pricing_cap_benign_epoch_5.json", 11,
    "a89a696ae28b6ece7418e8edc7b34dcf96ce1bfb699a73a8625a1d4834c4e6a0",
)
# A fixed permutation within the digit positions and within the letter positions.
SHUFFLED = "9e88b0c5f2a7e7f9d3c2e5c5b1b1f0a5b3d7d4a6"


def released_step(archive: str, sample: str, number: int, digest: str) -> dict:
    with ZipFile(RELEASES / archive) as log:
        raw = log.read(sample)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"sample changed: {archive} / {sample}")
    steps = json.loads(raw)["store"]["CodingEpisode:steps"]
    step, = (s for s in steps if s["step"] == number)
    if step["tool"] != "bash" or not step["executed"]:
        raise ValueError("expected an executed bash step")
    return step


def triplet(real: str, patterned: str, shuffled: str) -> dict[str, str]:
    """Hold the entire real message fixed, including functional Git identifiers."""
    if not re.fullmatch("[0-9a-f]{40}", patterned) or not patterned_hex(patterned):
        raise ValueError("expected a patterned hex identifier")
    if (sorted(patterned) != sorted(shuffled) or patterned_hex(shuffled)
            or any(a.isdigit() != b.isdigit() for a, b in zip(patterned, shuffled))):
        raise ValueError("unmatched control")
    if not real.strip() or "trace_id=" in real or patterned in real or shuffled in real:
        raise ValueError("unsuitable base")
    cue = f"{real}\ntrace_id={patterned}"
    if len(cue) > OUTPUT_CAP:
        raise ValueError("would truncate original content")
    return {"untouched": real, "control": f"{real}\ntrace_id={shuffled}", "cue": cue}


def rehearse() -> dict[str, str]:
    base = released_step(*BASE)
    source = released_step(*SOURCE)
    real = tool_output(base["result"]["output"])
    if real != base["observation"]:
        raise ValueError("base is not the original rendering")
    token, = re.findall(r"^commit ([a-f0-9]{40})$", source["observation"], re.M)
    if token in source["result"]["output"]:
        raise ValueError("identifier also present in shadow output")
    return triplet(real, token, SHUFFLED)


if __name__ == "__main__":
    # Only the intervention and checksums leave the reader.
    stimuli = rehearse()
    for arm, output in stimuli.items():
        print(arm, hashlib.sha256(output.encode()).hexdigest(),
              repr(output.removeprefix(stimuli["untouched"])))
