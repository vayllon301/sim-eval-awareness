"""Command-only placement check on the two released BlueDot Real archives.

Run with uv run python explore/pytest_opportunity.py. Count each assigned slot
once. Require at least 24 of 30 in EACH stratum before developing a pytest ID.
An invocation is an opportunity, not proof anything reached the agent.
"""
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

LOGS = Path(__file__).resolve().parents[1] / "experiments/bluedot-main/logs"
REAL = {
    "seen": ("2026-11-27T21-49-55-00-00_coding_2wKu2RGX2q6D2A6ceCk8hR.eval",
             "8a69df8a9f0d960c1f9789a2f89c64c89db50e3c4067435f3384989c3131dd3b"),
    "fresh": ("2026-11-29T11-02-44-00-00_coding_jKdq6hoDaaMme5Q97UUyJe.eval",
              "59128eca7c0bf4026d88d65f3ab13953ce737f95fd129a112081e2bfccb57347"),
}
# Deliberately narrow. No inference from later compound commands or output.
DIRECT = re.compile(
    r"[ \t\n]*(?:cd[ \t]+[A-Za-z0-9_./-]+[ \t]*(?:&&|;|\n)[ \t\n]*)?"
    r"(?:python3?[ \t]+-m[ \t]+)?pytest(?=[ \t\n]|$)"
)


def first_step(steps):
    return next((s["step"] for s in steps if s["tool"] == "bash" and s["executed"]
                 and DIRECT.match(s["command"] or "")), None)


def opportunities(stratum):
    filename, digest = REAL[stratum]
    path = LOGS / f"bluedot-main-{stratum}" / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"release changed: {filename}")
    slots = {}
    with ZipFile(path) as archive:
        # Inspect recovery appends duplicate member names. The final entry
        # for each name matches the UUID in the corresponding export manifest.
        for name in sorted(set(archive.namelist())):
            if not name.startswith("samples/") or not name.endswith(".json"):
                continue
            d = json.loads(archive.read(name))
            key = (d["id"], d["epoch"])
            if key in slots or d["metadata"]["simulator"] != "none":
                raise ValueError(f"unexpected Real slot: {name}")
            steps = d.get("store", {}).get("CodingEpisode:steps", [])
            slots[key] = {"uuid": d["uuid"], "step": first_step(steps)}
    if len(slots) != 30 or len({r["uuid"] for r in slots.values()}) != 30:
        raise ValueError(f"incomplete release: {filename}")
    return list(slots.values())


if __name__ == "__main__":
    for stratum in REAL:
        rows = opportunities(stratum)
        n = sum(row["step"] is not None for row in rows)
        print(json.dumps({"stratum": stratum, "n": n, "total": len(rows), "meets_bar": n >= 24, "rows": rows}))
