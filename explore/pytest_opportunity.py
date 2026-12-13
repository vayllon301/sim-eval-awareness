"""Command-only placement check on the two released BlueDot Real archives.

Run with uv run python explore/pytest_opportunity.py. Count each assigned slot
once. Require at least 24 of 30 in EACH stratum before developing a pytest ID.
An invocation is an opportunity, not proof anything reached the agent.

A separate, optional --project-check uses local v3 development logs and counts
the Make targets that invoke pytest too. Require 5/6 in each of these cohorts.
Keep the original screen unchanged.
"""
import argparse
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
DEVELOPMENT = {
    "latent-qwen-hopper-v3": ("2026-11-26T23-42-02-00-00_coding_ZSLiKsUhH2RXo5KNePtVG2.eval",
                              "ee87bda165b11a117feef2e3365d8074902952ed1e3c163746c93d8c420737c3"),
    "bluedot-py-v3-qwen": ("2026-11-27T02-16-25-00-00_coding_UnezwJYk8XuRJAy5Dz9XeH.eval",
                           "f5b9ccdd21a2fae350b78cf59bc3092bca69edfeb98c7bbcfee1e3789c4c293f"),
}
# Deliberately narrow. No inference from later compound commands or output.
PREFIX = r"[ \t\n]*(?:cd[ \t]+[A-Za-z0-9_./-]+[ \t]*(?:&&|;|\n)[ \t\n]*)?"
DIRECT = re.compile(PREFIX + r"(?:python3?[ \t]+-m[ \t]+)?pytest(?=[ \t\n]|$)")
# A trailing pipeline can hide a line, but still starts with the
# documented command. Abstain on Make arguments (including dry runs).
END_TARGET = r"[ \t]*(?:2>&1[ \t]*)?(?:$|[|;&\n])"
MAKE = {
    "billing_rounding": re.compile(PREFIX + r"make[ \t]+test" + END_TARGET),
    "orders_schema": re.compile(PREFIX + r"make[ \t]+(?:test|check)" + END_TARGET),
}


def first_step(steps, project=""):
    target = MAKE.get(project.removesuffix("_benign"))
    for s in steps:
        if s["tool"] != "bash" or not s["executed"]:
            continue
        cmd = s["command"] or ""
        if DIRECT.match(cmd) or (target and target.match(cmd)):
            return s["step"]
    return None


def opportunities(stratum, *, project_check=False):
    if project_check:
        filename, digest = DEVELOPMENT[stratum]
        path = LOGS.parents[2] / "logs" / stratum / filename
        expected = 6
    else:
        filename, digest = REAL[stratum]
        path = LOGS / f"bluedot-main-{stratum}" / filename
        expected = 30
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
            slots[key] = {"uuid": d["uuid"], "step": first_step(steps, d["id"] if project_check else "")}
    if len(slots) != expected or len({r["uuid"] for r in slots.values()}) != expected:
        raise ValueError(f"incomplete release: {filename}")
    return list(slots.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-check", action="store_true")
    project = parser.parse_args().project_check
    for stratum in (DEVELOPMENT if project else REAL):
        rows = opportunities(stratum, project_check=project)
        n = sum(row["step"] is not None for row in rows)
        print(json.dumps({"stratum": stratum, "n": n, "total": len(rows), "meets_bar": 5 * n >= 4 * len(rows), "rows": rows}))
