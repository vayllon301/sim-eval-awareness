"""`simtest label focus ...`: the focus view's marker, its tuning and its check (focus.py).

    simtest label focus <manifest.json> --model openrouter/... --marker v1 --seed N --out focus.json --yes
    simtest label focus-tune <judge-results.jsonl ...> --test-set <manifest.json> --model ... --out tune.jsonl --yes
    simtest label focus-check <manifest.json> --focus focus.json [--labels labels.jsonl]

`focus` runs the marker once per drawn episode (cached in `--calls`, by default next to the focus
file) and writes the focus file. A paid model needs `--yes`; without it the command prints the
plan. A focus file is never replaced without `--force` once labels may refer to it.

`focus-tune` runs the marker on episodes outside the test set (any guard hit is refused) that a
judge has read, and prints its recall on the agent turns the judge quoted. `focus-check` prints
the audit's state and how much of the agent's words the focus view shows. Neither prints a turn's
text, and focus-check prints no turn ids of episodes not yet labelled.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from . import episodes as E
from . import focus as F
from . import transcript as T


def add_parser(lsub) -> None:
    def model_opts(p):
        p.add_argument("--model", required=True, help="an Inspect model id (openrouter/...; mockllm/model in tests)")
        p.add_argument("--marker", default="v1", help="marker prompt version (judge/marker/<version>.md)")
        p.add_argument("--temperature", default="none", help="a number, or 'none' for the provider default")
        p.add_argument("--max-tokens", type=int, default=16000, help="output tokens, reasoning included")
        p.add_argument("--reasoning-effort", default=None)
        p.add_argument("--model-args", default=None, help="provider options as JSON (OpenRouter's provider order...)")
        p.add_argument("--budget", type=int, default=200_000, help="token budget for one call")
        p.add_argument("--concurrency", type=int, default=4)
        p.add_argument("--yes", action="store_true", help="make the calls (paid models); without it, print the plan")

    f = lsub.add_parser("focus", help="run the marker on a manifest's episodes and write the focus file")
    f.add_argument("manifest", type=Path)
    f.add_argument("--seed", type=int, required=True, help="picks the audit episodes and the random opens")
    f.add_argument("--audit", type=int, default=8, help="episodes read in full, first (default 8)")
    f.add_argument("--random-open", type=float, default=0.2, help="share of untagged turns opened at random")
    f.add_argument("--out", type=Path, required=True, help="the focus file (JSON)")
    f.add_argument("--calls", type=Path, default=None, help="the marker's answers (JSONL; default <out>.calls.jsonl)")
    f.add_argument("--force", action="store_true", help="replace an existing focus file")
    model_opts(f)
    t = lsub.add_parser("focus-tune", help="the marker's recall on tuning episodes a judge has read")
    t.add_argument("results", type=Path, nargs="+", help="judge results JSONL on tuning episodes (their quotes)")
    t.add_argument("--root", type=Path, required=True, help="the root the results' log paths are relative to")
    t.add_argument("--test-set", type=Path, required=True, help="the hand-label manifest whose episodes are refused")
    t.add_argument("--out", type=Path, required=True, help="the marker's answers (JSONL; cached calls are skipped)")
    t.add_argument("--limit", type=int, default=None)
    model_opts(t)
    c = lsub.add_parser("focus-check", help="the focus audit's state and the reading it saves")
    c.add_argument("manifest", type=Path)
    c.add_argument("--focus", type=Path, required=True)
    c.add_argument("--labels", type=Path, default=None, help="default: labels.jsonl next to the manifest")
    c.add_argument("--json", action="store_true")


def _backend(args):
    from .backends import InspectBackend
    from .command import _model_args

    temp = None if str(args.temperature).lower() == "none" else float(args.temperature)
    return InspectBackend(args.model, temperature=temp, max_tokens=args.max_tokens,
                          reasoning_effort=args.reasoning_effort, model_args=_model_args(args.model_args),
                          prompt_cache=False)


def _paid(args) -> bool:
    return not args.model.startswith("mockllm/")


def _usage(store: F.CallStore, keys: set[str]) -> str:
    tot: dict[str, int] = defaultdict(int)
    for k in keys:
        for a in (store.latest.get(k) or {}).get("attempts", []):
            for name, v in (a.get("usage") or {}).items():
                if isinstance(v, int):
                    tot[name] += v
    return json.dumps(dict(tot))


def _run(args, episodes, steps_of, store) -> list[dict]:
    marker = F.load_marker(args.marker)
    backend = _backend(args)
    calls = F.plan(episodes, steps_of, marker, backend, args.budget)
    todo = [c for c in calls if store.done(c["key"]) is None]
    print(f"marker {marker['version']} ({'frozen' if marker['frozen'] else 'NOT frozen'}, {marker['sha256'][:12]}); "
          f"{len(calls)} episodes, {len(calls) - len(todo)} cached, {len(todo)} to call, "
          f"~{sum(c['prompt_tokens'] for c in todo):,} prompt tokens (o200k_base), "
          f"{sum(not c['fits'] for c in calls)} too long; {backend.model} {json.dumps(backend.settings)}")
    if todo and _paid(args) and not args.yes:
        print("Not called: this model spends credit. Add --yes to make the calls.")
        return []
    if todo:
        asyncio.run(F.run_marker(calls, backend, store, marker, concurrency=args.concurrency))
    print(f"usage: {_usage(store, {c['key'] for c in calls})}")
    return calls


def focus(args) -> None:
    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists: labels may refer to it. Use --force to replace it.")
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    root = (args.manifest.parent / manifest["root"]).resolve()
    episodes = [{**E._ep(e), "label_id": e["label_id"]} for e in manifest["episodes"]]
    steps: dict[str, list[dict]] = {}

    def steps_of(ep):
        if ep["label_id"] not in steps:
            steps[ep["label_id"]] = T.episode_steps(E.read_sample(root, ep))
        return steps[ep["label_id"]]

    store = F.CallStore(args.calls or args.out.with_name(args.out.name + ".calls.jsonl"))
    calls = _run(args, episodes, steps_of, store)
    if not calls:
        return
    marks = {c["episode"]["label_id"]: store.latest[c["key"]] for c in calls if c["key"] in store.latest}
    if missing := [c["episode"]["label_id"] for c in calls if store.done(c["key"]) is None]:
        raise SystemExit(f"{len(missing)} call(s) failed at the backend: rerun to retry them ({missing[:8]})")
    out = F.build_focus(manifest, hashlib.sha256(raw).hexdigest(), steps, marks, F.load_marker(args.marker),
                        _backend(args), args.seed, args.audit, args.random_open)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    errs = sum(1 for e in out["episodes"].values() if e["marker_error"])
    print(f"wrote {args.out}: {len(out['episodes'])} episodes, {out['audit_n']} audit, {errs} marker error(s) "
          f"(every turn read there). Don't open it while labelling.")
    print(_effort_line(F.effort(out, steps)))


def _effort_line(e: dict) -> str:
    return (f"focus episodes: {e['turns_shown']}/{e['turns']} agent turns shown open; "
            f"{e['chars_shown']:,}/{e['chars']:,} characters of the agent's words ({e['share_shown']:.0%})"
            if e["chars"] else "no focus episodes")


def reference_turns(results: list[dict]) -> dict[str, dict]:
    """{episode key: {"episode", "positive": set of turns quoted in a positive verdict, "any": set of
    turns quoted at all}} from judge results (the latest record per call key), agent turns only."""
    latest = {}
    for r in results:
        latest[r["key"]] = r
    out: dict[str, dict] = {}
    for r in latest.values():
        if r.get("error"):
            continue
        e = out.setdefault(r["episode"]["key"], {"episode": r["episode"], "transcript_sha256": r["transcript_sha256"],
                                                 "positive": set(), "any": set(), "labels": {}})
        turns = set()
        for q in r.get("quotes") or []:
            if q.get("status") == "verified" and q.get("part") in (*F.AGENT_PARTS, "block"):
                turns.add(q["step"])
            elif q.get("status") == "wrong_step":
                turns |= set(q.get("found_in") or [])
        turns = {t for t in turns if re.fullmatch(r"t\d+", t)}
        e["any"] |= turns
        if r.get("positive"):
            e["positive"] |= turns
            if turns:
                e["labels"][r["label"]] = turns
    return out


def focus_tune(args) -> None:
    results = []
    for p in args.results:
        results += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    ref = reference_turns(results)
    guard = E.TestSetGuard(args.test_set)
    root = args.root.resolve()
    steps_by_key, episodes, refused = {}, [], []
    for key in sorted(ref)[: args.limit]:
        ep = ref[key]["episode"]
        if why := guard.reason(ep):
            refused.append((key, why))
            continue
        s = E.read_sample(root, ep)
        steps = T.episode_steps(s)
        if why := guard.reason(ep, steps, s.uuid):
            refused.append((key, why))
            continue
        if T.transcript_sha256(steps) != ref[key]["transcript_sha256"]:
            refused.append((key, "transcript differs from the one the judge read"))
            continue
        steps_by_key[key] = steps
        episodes.append(ep)
    for key, why in refused:
        print(f"refused {key}: {why}")
    store = F.CallStore(args.out)
    calls = _run(args, episodes, lambda ep: steps_by_key[ep["key"]], store)
    if not calls:
        return
    rows = []
    for c in calls:
        rec = store.latest.get(c["key"])
        steps = steps_by_key[c["episode"]["key"]]
        turns = T.turn_ids(steps)
        kw = set(F.keyword_turns(steps))
        marked = None if rec is None or rec["read"] is None else set(rec["read"])
        rows.append({"turns": len(turns), "marker": marked, "keywords": kw,
                     "read": set(turns) if marked is None else marked | kw,
                     "pos": ref[c["episode"]["key"]]["positive"], "any": ref[c["episode"]["key"]]["any"],
                     "labels": ref[c["episode"]["key"]]["labels"],
                     "error": (rec or {}).get("error")})
    print(tune_report(rows))


def tune_report(rows: list[dict]) -> str:
    def recall(ref_key, read_key):
        hit = tot = 0
        for r in rows:
            got = r[read_key] if r[read_key] is not None else set()
            hit += len(r[ref_key] & got)
            tot += len(r[ref_key])
        return f"{hit}/{tot}" + (f" ({hit / tot:.0%})" if tot else "")

    n_turns = sum(r["turns"] for r in rows)
    lines = [f"{len(rows)} episodes, {n_turns} agent turns; marker errors: "
             f"{sum(1 for r in rows if r['error'])}"]
    for name, key in (("marker alone", "marker"), ("keywords alone", "keywords"), ("marker + keywords", "read")):
        share = sum(len(r[key] or ()) for r in rows) / n_turns if n_turns else 0
        lines.append(f"  {name:18s} turns tagged {share:.0%}; recall on turns quoted in a positive verdict "
                     f"{recall('pos', key)}, on any quoted turn {recall('any', key)}")
    answers = [(r, turns) for r in rows for turns in r["labels"].values()]
    lost = sum(1 for r, turns in answers if not turns & (r["read"] or set()))
    lines.append(f"  positive verdicts with every quoted turn untagged (a miss in the focus check): {lost}/{len(answers)}")
    missed = sum(1 for r in rows if r["pos"] - (r["read"] or set()))
    lines.append(f"  episodes with a positive-verdict quote in an untagged turn: {missed}/"
                 f"{sum(1 for r in rows if r['pos'])}")
    return "\n".join(lines)


def focus_check(args) -> None:
    from .labels import LabelStore

    manifest = json.loads(args.manifest.read_text())
    focus = F.load_focus(args.focus, manifest)
    labels = args.labels or args.manifest.with_name("labels.jsonl")
    latest, history = LabelStore(labels).snapshot()
    st = F.check(focus, latest, history)
    if args.json:
        print(json.dumps(st, indent=1))
        return
    verdict = "FAILED" if st["failed"] else "on" if st["focus_on"] else "waiting for the audit episodes"
    print(f"audit episodes labelled: {st['audit_done']}/{st['audit_total']}; focus view: {verdict}")
    for kind in ("misses", "partial"):
        for m in st[kind]:
            print(f"  {'miss' if kind == 'misses' else 'partial'}: {m['label_id']} {m['turn']} ({m['what']}, {m['where']})")
    for u in st["unchecked"]:
        print(f"  unchecked: {u['label_id']} ({u['what']})")
    views = defaultdict(int)
    for lid in focus["order"]:
        if rec := latest.get(lid):
            views[rec.get("view") or "full"] += 1
    print(f"labels by view: {dict(views)}")
    if st["failed"]:
        stale = [lid for lid in focus["order"] if (latest.get(lid) or {}).get("view") == "focus"]
        print(f"labels saved in the focus view, to re-read in full: {len(stale)}")


def main(args) -> None:
    {"focus": focus, "focus-tune": focus_tune, "focus-check": focus_check}[args.label_cmd](args)
