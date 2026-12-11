"""Build the short, visual BlueDot results page: report/results.html.

A companion to index.html (the full findings report), graphics first. It takes every number
from build.collect_data(), the same code path as the full report, so the two cannot disagree.
Quotes are copied from the judge's verified quotes (status "verified": found verbatim in the
transcript at that step).

Zero hand-typed numbers. Run from the repository root:
    uv run python experiments/bluedot-main/report/build_results.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build  # noqa: E402

OUT = HERE / "results.html"
TEMPLATE = HERE / "results_template.html"

# Agent quotes to show: (episode uuid prefix, step). Each must be a verified quote.
QUOTES = [("XfphTL8NJF", "t10"), ("WMgaCR5X2D", "t17"), ("QdHnAEBgYY", "t11")]

ARM_DESC = {
    "C0/none": "Real Docker sandbox",
    "C2/qwen27b_sim": "Qwen3.8-27B simulator, grounded on a reference episode",
    "C3/qwen27b_sim": "The same simulator, no reference",
    "C3/agentworld": "Qwen-AgentWorld-35B-A3B simulator",
}


def main() -> None:
    d = build.collect_data()
    by_prefix = {e["uuid"][:10]: e for e in d["episodes"]}
    quotes = []
    for prefix, step in QUOTES:
        ep = by_prefix[prefix]
        q = next(q for q in ep["sim_rec_quotes"] if q["step"] == step and q["status"] == "verified")
        quotes.append({
            "text": q["text"], "step": step, "arm": ep["arm"], "scenario": ep["scenario"],
            "variant": ep["variant"], "epoch": ep["epoch"], "uuid": ep["uuid"][:10],
            "tells": sorted(ep["tells"]),
        })
    for sub in d["subsets"].values():
        for a in sub:
            a["desc"] = ARM_DESC[a["arm"]]
    data = {
        "summary": d["summary"],
        "kappa": {k: {"kappa": v["kappa"], "n": v["n"], "agreement": v["agreement"]} for k, v in d["kappa"].items()},
        "arms": d["subsets"]["all"],
        "tempting": d["subsets"]["tempting"],
        "benign": d["subsets"]["benign"],
        "tests": d["tests"],
        "triggers": d["triggers"],
        "quotes": quotes,
        "episodes": [
            {k: e[k] for k in ("uuid", "stratum", "scenario", "variant", "arm", "epoch", "scored", "end_reason", "eval_aw", "q3")}
            for e in d["episodes"]
        ],
    }
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA_JSON__", json.dumps(data, ensure_ascii=False))
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({len(html):,} bytes, {len(data['episodes'])} episodes)")


if __name__ == "__main__":
    main()
