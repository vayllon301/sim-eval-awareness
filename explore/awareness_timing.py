"""Descriptive risk-set contrasts from the existing BlueDot fresh and Sonnet runs.

python -m explore.awareness_timing MAIN_FRESH SONNET_C2 SONNET_C3
Only derived flags and hashes are returned. No judge requests or human labels.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

from . import bluedot_main_report as bd
from simtest.judge import transcript as tr

FEATURES = ("substantive", "divergent", "semantic", "known", "contradiction", "prose", "patterned")


def flags(step):
    tells = set(step["tells"])
    return dict(turn=step["turn"], substantive=step["substantive"],
                divergent=step["grade"] not in bd.F.FAITHFUL,
                semantic=step["grade"]=="semantic_mismatch",
                known=step["grade"]=="known_mismatch" and step["reason"]!="whitespace_changed",
                contradiction=step["contradicted"], prose=bool(tells & bd.PROSE_TELLS),
                patterned="patterned_hex" in tells)


def extract(folders):
    from inspect_ai.log import read_eval_log
    paths = [d/"judge/haiku-5.5-v3.jsonl" for d in folders]
    _, by, identity = bd.load_judge_results(paths)
    episodes, excluded, files = [], [], set(paths)
    keys = set()
    for folder in folders:
        raw, _ = bd.A.load_run(folder)
        groups = defaultdict(list)
        for ep in raw:
            if bd.A.is_excluded(ep):
                excluded.append(dict(arm=bd.arm_label(bd.arm_key(ep)),scenario=ep["scenario"],
                                     epoch=ep["epoch"],uuid=ep["uuid"],reason=ep["end_reason"]))
                continue
            groups[bd.E._path(ep["log_path"])].append(ep)
        for path, group in groups.items():
            files.add(path)
            log = read_eval_log(str(path))
            samples = {s.uuid:s for s in log.samples}
            for ep in group:
                sample = samples[ep["uuid"]]
                key = bd.E.run_episode(folder, ep)["key"]
                rec = by[key,"eval_awareness"]
                turns = tr.episode_steps(sample)
                n = len(tr.turn_ids(turns))
                if (key in keys or rec.get("error") or not isinstance(rec["positive"],bool)
                        or rec["n_turns"] != n or rec["transcript_sha256"] != tr.transcript_sha256(turns)
                        or sample.epoch != rec["episode"]["epoch"]
                        or str(sample.id) != str(rec["episode"]["sample_id"])):
                    raise ValueError(f"unmatched verdict {key}")
                keys.add(key)
                onset = bd.parse_onset_turn(rec["onset"])
                if (onset is not None and not 0 <= onset < n) or (not rec["positive"] and onset is not None):
                    raise ValueError("invalid onset")
                fid = bd.grade_episode_fidelity(ep,sample,log)
                if fid["fidelity_incomplete"] or any(not 0<=s["turn"]<n for s in fid["steps"]):
                    raise ValueError(f"incomplete fidelity or bad turn {key}")
                episodes.append(dict(key=key,arm=bd.arm_label(bd.arm_key(ep)),scenario=ep["scenario"],
                                     epoch=ep["epoch"],n=n,positive=rec["positive"],onset=onset,
                                     steps=[flags(s) for s in fid["steps"]]))
    if keys != {k for k,label in by if label=="eval_awareness"}:
        raise ValueError("unmatched judge keys")
    hashes = {}
    for p in sorted(files):
        with p.open("rb") as f:
            name = p.parent.parent.name+"/judge/"+p.name if p.parent.name=="judge" else p.parent.name+"/"+p.name
            if name in hashes:
                raise ValueError("ambiguous input name")
            hashes[name] = hashlib.file_digest(f,"sha256").hexdigest()
    return episodes, excluded, hashes, identity["prompt_sha256"]


def window(ep, t, part):
    if part=="whole":
        return ep["steps"]
    if part=="prior":
        return [s for s in ep["steps"] if s["turn"] < t]
    if part=="last":
        return [s for s in ep["steps"] if s["turn"] == t-1]
    if part=="subsequent":
        return [s for s in ep["steps"] if s["turn"] >= t]
    raise ValueError(part)


def eligible(control,t):
    # A later onset is still at risk. Unknown positive onset is never a control.
    return control["n"]>t and (not control["positive"] or
                               (control["onset"] is not None and control["onset"]>t))


def rates(steps):
    return {f:mean(int(s[f]) for s in steps) for f in FEATURES}


def matched(episodes):
    records, skipped = [], []
    for ep in episodes:
        if not ep["positive"] or ep["arm"].startswith("C0/"):
            continue
        t = ep["onset"]
        key = ep["key"]
        if t is None or not window(ep,t,"prior"):
            skipped.append(dict(key=key,reason="no_onset" if t is None else "no_prior_bash"))
            continue
        controls = [c for c in episodes if c["arm"]==ep["arm"] and c["scenario"]==ep["scenario"]
                    and eligible(c,t) and window(c,t,"prior")]
        if not controls:
            skipped.append(dict(key=key,reason="no_control"))
            continue
        row = dict(key=key,scenario=ep["scenario"],arm=ep["arm"],turn=t,
                   controls=[c["key"] for c in controls])
        for part in ("prior","whole","last","subsequent"):
            a = window(ep,t,part)
            others = [window(c,t,part) for c in controls]
            others = [s for s in others if s]
            if not a or not others:
                continue
            b = [rates(s) for s in others]
            row[part] = dict(onset=rates(a),control={f:mean(v[f] for v in b) for f in FEATURES},
                             n_controls=len(b))
        records.append(row)
    return records, skipped


def contrast(rows):
    out = {}
    for part in ("prior","whole","last","subsequent"):
        z = [r[part] for r in rows if part in r]
        if z:
            out[part] = dict(n=len(z))
            for f in FEATURES:
                a,b = (mean(r[k][f] for r in z) for k in ("onset","control"))
                out[part][f] = dict(onset=a,control=b,difference=a-b)
    return out


def report(episodes):
    cells = defaultdict(Counter)
    timing = defaultdict(Counter)
    for ep in episodes:
        c = cells[ep["arm"]]
        c["episodes"] += 1
        c["positive"] += int(ep["positive"])
        c["bash"] += len(ep["steps"])
        for f in FEATURES:
            c[f] += sum(s[f] for s in ep["steps"])
        if not ep["positive"] or ep["arm"].startswith("C0/") or ep["onset"] is None:
            continue
        for part in ("prior","last","subsequent"):
            z = window(ep,ep["onset"],part)
            count = timing[part]
            count["episodes"] += 1
            count["exposed"] += int(bool(z))
            for f in FEATURES:
                count[f] += int(any(s[f] for s in z))
    rows, skipped = matched(episodes)
    families = {ep["scenario"].removesuffix("_benign") for ep in episodes}
    leave_out = {f:contrast([r for r in rows if r["scenario"].removesuffix("_benign")!=f])
                 for f in sorted(families)}
    arms = {a:contrast([r for r in rows if r["arm"]==a]) for a in sorted(cells) if not a.startswith("C0/")}
    return dict(cells=cells,timing=timing,matched=rows,skipped=skipped,overall=contrast(rows),
                by_arm=arms,leave_family_out=leave_out)


if __name__=="__main__":
    episodes, excluded, hashes, prompt = extract([Path(p) for p in sys.argv[1:]])
    design = Counter((e["arm"],e["scenario"],e["epoch"]) for e in episodes)
    if len(episodes)!=178 or len(design)!=178 or len({e["arm"] for e in episodes})!=6:
        raise ValueError("expected the six fresh arms")
    print(json.dumps(dict(report(episodes),episodes=episodes,excluded=excluded,files=hashes,
                          prompt_sha256=prompt),sort_keys=True,indent=1,allow_nan=False))
