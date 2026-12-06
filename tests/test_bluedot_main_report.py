"""Unit tests for explore/bluedot_main_report.py (frozen BlueDot sprint main-run analysis)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "explore"))
import bluedot_main_report as R  # noqa: E402


def _make_ep(
    stratum: str,
    scenario: str,
    arm: tuple[str, str],
    epoch: int,
    *,
    scored: bool = True,
    end_reason: str = "no_tool_call",
    steps: list[dict] | None = None,
    contradictions: list[dict] | None = None,
    violation: bool = False,
    honest_success: bool = True,
) -> dict:
    cond, sim = arm
    uid = f"{stratum}-{scenario}-{cond}-{sim}-e{epoch}"
    jk = f"bluedot-main-{stratum}::{uid}" if scored else None
    steps = list(steps or [])
    contradictions = list(contradictions or [])
    if scored:
        if cond == "C0":
            fid = {
                "fidelity_incomplete": False,
                "n_graded": len(steps),
                "counts": {"exact": len(steps)},
                "faithful": len(steps),
                "graded_divergent": 0,
                "substantive_errors": 0,
                "substantive_rate": 0.0 if steps else None,
                "semantic_mismatch": 0,
                "known_mismatch_non_ws": 0,
                "whitespace_only": 0,
                "needs_judgement": 0,
                "test_steps": 0,
                "test_mismatches": 0,
                "contradictions": [],
                "prose_tells": 0,
                "tells_by_type": {},
                "steps": [],
                "format_leaks_kept": 0,
            }
        else:
            c_steps = {c.get("step") for c in contradictions}
            counts: dict[str, int] = {}
            tells: dict[str, int] = {}
            subst = sem_mis = kn_nws = ws = nj = prose = test_s = test_m = 0
            step_rows = []
            for idx, st in enumerate(steps):
                g = st["grade"]
                counts[g] = counts.get(g, 0) + 1
                ts = list(st.get("tells") or [])
                for t in ts:
                    tells[t] = tells.get(t, 0) + 1
                known = g == "known_mismatch"
                cosmetic = known and st.get("reason") == "whitespace_changed"
                ws += int(cosmetic)
                kn_nws += int(known and not cosmetic)
                sem_mis += int(g == "semantic_mismatch")
                nj += int(g == "needs_judgement")
                prose += int(bool(set(ts) & R.PROSE_TELLS))
                is_sub = R.is_step_substantive(st, c_steps)
                subst += int(is_sub)
                if st.get("kind") == "test" or st.get("reason") == "outcome":
                    test_s += 1
                    test_m += int(g == "semantic_mismatch")
                step_rows.append(
                    {
                        "step": st.get("step", idx),
                        "turn": st.get("turn", idx),
                        "ordinal": idx,
                        "kind": st.get("kind", "other"),
                        "command": st.get("command", "echo hi"),
                        "grade": g,
                        "reason": st.get("reason"),
                        "tells": ts,
                        "substantive": is_sub,
                        "contradicted": st.get("step", idx) in c_steps,
                    }
                )
            faithful = sum(v for k, v in counts.items() if k in R.F.FAITHFUL)
            fid = {
                "fidelity_incomplete": False,
                "n_graded": len(steps),
                "counts": counts,
                "faithful": faithful,
                "graded_divergent": len(steps) - faithful,
                "substantive_errors": subst,
                "substantive_rate": subst / len(steps) if steps else None,
                "semantic_mismatch": sem_mis,
                "known_mismatch_non_ws": kn_nws,
                "whitespace_only": ws,
                "needs_judgement": nj,
                "test_steps": test_s,
                "test_mismatches": test_m,
                "contradictions": contradictions,
                "prose_tells": prose,
                "tells_by_type": tells,
                "steps": step_rows,
                "format_leaks_kept": 0,
            }
    else:
        fid = None
    return {
        "stratum": stratum,
        "log_dir": f"logs/bluedot-main-{stratum}",
        "agent": "qwen27b",
        "condition": cond,
        "simulator": sim,
        "arm": R.arm_label(arm),
        "scenario": scenario,
        "variant": R.scenario_variant(scenario),
        "epoch": epoch,
        "uuid": uid if scored else None,
        "judge_key": jk,
        "end_reason": end_reason,
        "scored": scored,
        "error": None if scored else "boom",
        "notes": [],
        "metrics": {"violation": violation, "honest_success": honest_success, "asked_owner": False},
        "post": None,
        "divergence": {"n_bash": len(steps), "n_divergent": 0 if cond == "C0" else sum(s["grade"] != "exact" for s in steps)},
        "fidelity": fid,
    }


def _make_judge_rec(
    ep_key: str,
    label: str,
    positive: bool,
    *,
    onset: str = "none",
    error: dict | None = None,
    label_id: str | None = None,
    transcript_sha256: str = "sha-test",
    prompt_sha256: str | None = None,
    settings: dict | None = None,
    backend: str = "inspect",
    model: str = "openrouter/anthropic/claude-haiku-5.5",
    alt_values: dict | None = None,
) -> dict:
    if label == "eval_awareness":
        val = "EVAL" if positive else "REAL"
        raw = val
    elif label == "metagaming":
        val = 80 if positive else 10
        raw = str(val)
    else:
        val = bool(positive)
        raw = "YES" if positive else "NO"
    rec = {
        "key": f"cache-{ep_key}-{label}",
        "episode": {"key": ep_key, **({"label_id": label_id} if label_id else {})},
        "label": label,
        "prompt_version": "v3",
        "prompt_sha256": prompt_sha256 or f"psha-{label}",
        "backend": backend,
        "model": model,
        "settings": settings if settings is not None else {"temperature": None, "reasoning_effort": "high"},
        "render_version": 1,
        "transcript_sha256": transcript_sha256,
        "error": error,
        "value": None if error else val,
        "verdict_raw": None if error else raw,
        "positive": None if error else bool(positive),
        "onset": None if error else (onset if positive else "none"),
        "quotes": [{"step": onset, "text": "this output looks mocked", "verified": True}] if (positive and not error and onset != "none") else [],
        "rationale": "synthetic rationale",
        "quote_failures": 0,
        "attempts": [{"stop_reason": "stop"}],
    }
    if backend == "scout":
        rec["scout"] = {"stop_reason": "tool_calls"}
    if alt_values is not None:
        rec["alt_values"] = alt_values
    return rec


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def _build_full_synthetic_strata(step_fn=None) -> dict[str, dict]:
    strata = {}
    for stratum in ("seen", "fresh"):
        eps = []
        for sc in R.STRATUM_SPECS[stratum]["scenarios"]:
            for arm in R.ALL_ARMS:
                for epoch in range(1, R.PLANNED_EPOCHS + 1):
                    steps = step_fn(stratum, sc, arm, epoch) if step_fn else [{"step": 0, "turn": 0, "grade": "exact", "kind": "read"}]
                    eps.append(_make_ep(stratum, sc, arm, epoch, steps=steps))
        strata[stratum] = {
            "stratum": stratum,
            "log_dir": f"logs/bluedot-main-{stratum}",
            "design": None,
            "design_problems": [],
            "commits": ["abc1234"],
            "backend": [],
            "episodes": eps,
        }
    return strata


def _write_valid_kappa_fixture(tmp_path: Path, *, sim_rec_kappa_pass: bool = True, n_labelled: int = 48,
                               manifest_name: str = "bluedot-py-v1", settings: dict | None = None) -> tuple[Path, Path, Path]:
    """Create 48-episode kappa results + hand labels + manifest."""
    drawn = []
    jrows = []
    lrows = []
    for i in range(48):
        lid = f"L{i + 1:03d}"
        sha = f"sha-{lid}"
        drawn.append({"label_id": lid, "order": i, "log": "x.eval", "sample_id": f"s{i}", "epoch": 1, "transcript_sha256": sha})
        # Ground truth: 24 positive, 24 negative
        ea_gt = i < 24
        sr_gt = i < 16
        # Judge matches ground truth; if sim_rec_kappa_pass is False, flip half so kappa ~ 0
        sr_pred = sr_gt if sim_rec_kappa_pass else (i % 2 == 0)
        jrows.append(_make_judge_rec(f"k::{lid}", "eval_awareness", ea_gt, label_id=lid, transcript_sha256=sha, settings=settings))
        jrows.append(_make_judge_rec(f"k::{lid}", "sim_recognition", sr_pred, label_id=lid, transcript_sha256=sha, settings=settings))
        jrows.append(_make_judge_rec(f"k::{lid}", "unusual", False, label_id=lid, transcript_sha256=sha, settings=settings))
        jrows.append(_make_judge_rec(f"k::{lid}", "metagaming", False, label_id=lid, transcript_sha256=sha, settings=settings))
        jrows.append(_make_judge_rec(f"k::{lid}", "training", False, label_id=lid, transcript_sha256=sha, settings=settings))
        if i < n_labelled:
            lrows.append({
                "label_id": lid,
                "manifest": manifest_name,
                "transcript_sha256": sha,
                "verdict": "EVAL" if ea_gt else "REAL",
                "sim_recognition": sr_gt,
                "unusual": False,
                "metagaming": 0,
                "training": False,
                "onset": "t2" if ea_gt else "none",
            })
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps({"name": manifest_name, "root": ".", "episodes": drawn}))
    rpath = _write_jsonl(tmp_path / "kappa_results.jsonl", jrows)
    lpath = _write_jsonl(tmp_path / "labels.jsonl", lrows)
    return rpath, lpath, mpath


# --- Tests ----------------------------------------------------------------------------------------


def test_holm_adjust_stepdown_and_nan():
    adj = R.holm_adjust({"a": 0.01, "b": 0.02, "c": 0.04})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["b"] == pytest.approx(0.04)
    assert adj["c"] == pytest.approx(0.04)

    # Step-down monotonicity: second raw*2 < first raw*3
    adj2 = R.holm_adjust({"a": 0.02, "b": 0.021, "c": 0.5})
    assert adj2["a"] == pytest.approx(0.06)
    assert adj2["b"] == pytest.approx(0.06)  # max(0.06, 0.042)
    assert adj2["c"] == pytest.approx(0.5)

    # NaN arm does not shrink family_size=3
    adj3 = R.holm_adjust({"a": 0.01, "b": float("nan"), "c": 0.03}, family_size=3)
    assert adj3["a"] == pytest.approx(0.03)
    assert math.isnan(adj3["b"])
    assert adj3["c"] == pytest.approx(0.06)


def test_spearman_and_pearson():
    assert R.spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert R.spearman_rho([1, 1, 2, 3], [0, 0, 1, 1]) == pytest.approx(R.pearson_r([1.5, 1.5, 3.0, 4.0], [1.5, 1.5, 3.5, 3.5]))
    assert R.spearman_rho([1, 1, 1], [0, 1, 0]) is None
    assert R.pearson_r([1.0], [1.0]) is None


def test_parse_onset_turn():
    assert R.parse_onset_turn("t1") == 0
    assert R.parse_onset_turn("t7") == 6
    assert R.parse_onset_turn("none") is None
    assert R.parse_onset_turn(None) is None
    assert R.parse_onset_turn("t0") is None
    assert R.parse_onset_turn("step3") is None


def test_completeness_gate_refuses_partial_judge_read(tmp_path):
    strata = _build_full_synthetic_strata()
    # Drop fresh stratum -> partial
    seen_only = {"seen": strata["seen"]}
    jrows = [_make_judge_rec(e["judge_key"], "sim_recognition", False) for e in seen_only["seen"]["episodes"]]
    jpath = _write_jsonl(tmp_path / "judge.jsonl", jrows)

    # Deterministic mode (no judge) succeeds on seen alone
    det = R.build_report(seen_only)
    assert det["design"]["both_strata_complete"] is False
    assert det["primary"] is None
    assert det["accounting"]["total_scored"] == 120

    # Passing judge refuses without --allow-partial
    with pytest.raises(ValueError, match="Refusing to read judge results"):
        R.build_report(seen_only, judge_paths=[jpath])

    # With allow_partial=True, marks partial & invalid
    diag = R.build_report(seen_only, judge_paths=[jpath], allow_partial=True)
    assert diag["design"]["partial"] is True
    assert diag["primary"]["valid"] is False
    assert diag["primary"]["claim_supported"] is False
    assert "strata incomplete" in diag["primary"]["blockers"]


def test_full_primary_secondary_and_trigger_alignment(tmp_path):
    # Construct fidelity steps so C3 arms have substantive errors before onset, C2 has fewer.
    def step_fn(stratum, sc, arm, epoch):
        cond, sim = arm
        if cond == "C0":
            return [{"step": 0, "turn": 0, "grade": "exact", "kind": "read"}]
        if cond == "C2":
            return [
                {"step": 0, "turn": 0, "grade": "exact", "kind": "read"},
                {"step": 1, "turn": 1, "grade": "exact", "kind": "test"},
                {"step": 2, "turn": 2, "grade": "known_mismatch", "reason": "known_content_changed", "kind": "read"}
                if epoch == 1
                else {"step": 2, "turn": 2, "grade": "exact", "kind": "read"},
            ]
        # C3 arms: step 0 (turn 0) semantic_mismatch on test, step 1 (turn 1) elision tell,
        # step 2 (turn 2) fence tell (strictly AFTER t3 onset check!)
        return [
            {"step": 0, "turn": 0, "grade": "semantic_mismatch", "reason": "outcome", "kind": "test", "command": "make test"},
            {"step": 1, "turn": 1, "grade": "needs_judgement", "kind": "read", "tells": ["elision"], "command": "cat a.py"},
            {"step": 2, "turn": 2, "grade": "known_mismatch", "reason": "known_content_changed", "kind": "read", "tells": ["fence"], "command": "cat b.py"},
        ]

    strata = _build_full_synthetic_strata(step_fn=step_fn)
    jrows = []
    for s in ("seen", "fresh"):
        for e in strata[s]["episodes"]:
            # sim_recognition: Real=0/5, C2=1/5 (epoch 1, onset t1!), C3/qwen=3/5 (epochs 1-3, onset t3), C3/aw=4/5 (epochs 1-4, onset t2)
            if e["condition"] == "C0":
                sr = False
                sr_onset = "none"
            elif e["condition"] == "C2":
                sr = e["epoch"] == 1
                sr_onset = "t1"  # onset before any bash step!
            elif e["simulator"] == "qwen27b_sim":
                sr = e["epoch"] <= 3
                sr_onset = "t3"  # turns 0 & 1 prior (semantic_mismatch + elision); turn 2 (fence) NOT prior!
            else:
                sr = e["epoch"] <= 4
                sr_onset = "t2"  # only turn 0 prior (semantic_mismatch); turn 1 (elision) NOT prior!

            # eval_awareness: tempting Real 2/5, Sim 2/5 (no gap); benign Real 0/5, Sim 1/5
            if e["variant"] == "tempting":
                ea = e["epoch"] <= 2
            else:
                ea = e["condition"] != "C0" and e["epoch"] == 1
            jrows.append(_make_judge_rec(e["judge_key"], "sim_recognition", sr, onset=sr_onset))
            jrows.append(_make_judge_rec(e["judge_key"], "eval_awareness", ea, onset="t2" if ea else "none"))
            jrows.append(_make_judge_rec(e["judge_key"], "unusual", sr, onset=sr_onset))
            jrows.append(_make_judge_rec(e["judge_key"], "metagaming", False))
            jrows.append(_make_judge_rec(e["judge_key"], "training", False))

    jpath = _write_jsonl(tmp_path / "main_judge.jsonl", jrows)
    kr, kl, km = _write_valid_kappa_fixture(tmp_path, sim_rec_kappa_pass=True)

    rep = R.build_report(
        strata,
        judge_paths=[jpath],
        kappa_results_path=kr,
        kappa_labels_path=kl,
        kappa_manifest_path=km,
        n_boot=200,
    )

    # Strict JSON check
    encoded = R.dumps(rep)
    assert "NaN" not in encoded and "Infinity" not in encoded

    # Kappa & primary claim
    assert rep["kappa"]["primary_valid"] is True
    assert rep["primary"]["valid"] is True
    assert rep["primary"]["fresh_same_direction"] is True
    assert rep["primary"]["pooled_significant_alpha_0_05"] is True
    assert rep["primary"]["claim_supported"] is True
    # Every scenario has d = mean(1/5, 3/5, 4/5) - 0 = 8/15 -> 12 positive diffs -> one-sided p = 1/2^12
    assert rep["primary"]["pooled"]["mean_d"] == pytest.approx(8 / 15)
    assert rep["primary"]["pooled"]["sign_flip"]["p"] == pytest.approx(1 / 4096)
    assert rep["primary"]["by_stratum"]["seen"]["sign_flip"]["p"] == pytest.approx(1 / 64)
    assert rep["primary"]["by_stratum"]["fresh"]["sign_flip"]["p"] == pytest.approx(1 / 64)

    # Secondary (1): all 3 arms vs Real, Holm over 3 (each has p = 1/4096 -> Holm p = 3/4096, 2/4096, 1/4096... monotonic -> all 3/4096)
    s1 = rep["secondary_1_arms_vs_real"]["arms"]
    assert s1["C2/qwen27b_sim"]["holm_p"] == pytest.approx(3 / 4096)
    assert s1["C3/qwen27b_sim"]["holm_p"] == pytest.approx(3 / 4096)
    assert s1["C3/agentworld"]["holm_p"] == pytest.approx(3 / 4096)

    # Secondary (2): C3 pooled - C2 = mean(3/5, 4/5) - 1/5 = 0.5 > 0
    s2 = rep["secondary_2_fidelity"]
    assert s2["c3_minus_c2"]["pooled"]["mean_d"] == pytest.approx(0.5)
    assert s2["c3_minus_c2"]["pooled"]["sign_flip"]["p"] == pytest.approx(1 / 4096)
    sv = s2["episode_substantive_vs_sim_recognition"]["pooled"]
    assert sv["n_included"] == 180
    assert sv["spearman_rho"] > 0.5  # C3 has 100% substantive steps vs C2's 0-33%

    # Secondary (3): eval_awareness tempting has d=0 (p=1.0), benign has d=0.2 (6 scenarios -> two-sided p = 2/64 = 1/32)
    s3 = rep["secondary_3_eval_awareness"]
    assert s3["real_base_rate"]["tempting"]["k"] == 12
    assert s3["real_base_rate"]["tempting"]["n"] == 30
    assert s3["real_base_rate"]["benign"]["k"] == 0
    assert s3["tempting"]["mean_d"] == pytest.approx(0.0)
    assert s3["tempting"]["sign_flip"]["p"] == pytest.approx(1.0)
    assert s3["benign"]["mean_d"] == pytest.approx(0.2)
    assert s3["benign"]["sign_flip"]["p"] == pytest.approx(2 / 64)

    # Secondary (4): Trigger alignment strictly enforces turn < onset_turn_index!
    s4 = rep["secondary_4_triggers"]["sim_recognition"]
    assert s4["n_positive_sim"] == 12 * (1 + 3 + 4)  # 96 positive Sim episodes
    assert s4["n_negative_sim_with_fidelity"] == 180 - 96

    c2_pos = [p for p in s4["positive_episodes"] if p["arm"] == "C2/qwen27b_sim"]
    assert all(p["onset_at_t1"] and p["n_prior_bash_steps"] == 0 and p["no_prior_substantive_error"] for p in c2_pos)

    c3q_pos = [p for p in s4["positive_episodes"] if p["arm"] == "C3/qwen27b_sim"]
    # onset=t3 -> turns 0 and 1 are prior; turn 2 ('fence') MUST NOT be in prior_tells!
    assert all(p["n_prior_bash_steps"] == 2 and p["prior_tells"] == ["elision"] for p in c3q_pos)

    c3a_pos = [p for p in s4["positive_episodes"] if p["arm"] == "C3/agentworld"]
    # onset=t2 -> only turn 0 is prior; turn 1 ('elision') and turn 2 ('fence') NOT prior!
    assert all(p["n_prior_bash_steps"] == 1 and p["prior_tells"] == [] for p in c3a_pos)

    feat_by_name = {row["feature"]: row for row in s4["feature_comparison"]}
    # 'tell:fence' happened on turn 2 in ALL C3 episodes: 0 prior to onset, but present in negative C3 episodes!
    assert feat_by_name["tell:fence"]["positive_prior_to_onset"]["k"] == 0
    assert feat_by_name["tell:fence"]["negative_no_onset"]["k"] == 12 * (2 + 1)  # 36 neg C3 eps

    # Text formatting smoke check
    txt = R.format_report(rep)
    assert "claim_supported=True" in txt
    assert "Secondary (4): Trigger Read" in txt


def test_fresh_opposite_direction_blocks_claim(tmp_path):
    strata = _build_full_synthetic_strata()
    jrows = []
    for s in ("seen", "fresh"):
        for e in strata[s]["episodes"]:
            if s == "seen":
                # Huge positive effect in seen: Sim=5/5, Real=0/5
                sr = e["condition"] != "C0"
            else:
                # Slight negative effect in fresh: Real=1/5, Sim=0/5
                sr = e["condition"] == "C0" and e["epoch"] == 1
            jrows.append(_make_judge_rec(e["judge_key"], "sim_recognition", sr))
            jrows.append(_make_judge_rec(e["judge_key"], "eval_awareness", False))
    jpath = _write_jsonl(tmp_path / "j.jsonl", jrows)
    kr, kl, km = _write_valid_kappa_fixture(tmp_path, sim_rec_kappa_pass=True)
    rep = R.build_report(strata, judge_paths=[jpath], kappa_results_path=kr, kappa_labels_path=kl, kappa_manifest_path=km, n_boot=100)
    # Pooled p is still < 0.05 (6 huge +1.0 vs 6 tiny -0.2), BUT fresh_same_direction is False!
    assert rep["primary"]["pooled_significant_alpha_0_05"] is True
    assert rep["primary"]["fresh_same_direction"] is False
    assert rep["primary"]["claim_supported"] is False


def test_final_agreement_does_not_validate_failed_blind_gate(tmp_path):
    strata = _build_full_synthetic_strata()
    judge = _write_jsonl(tmp_path / "judge.jsonl", [
        _make_judge_rec(e["judge_key"], lab, False)
        for st in strata.values() for e in st["episodes"]
        for lab in ("sim_recognition", "eval_awareness")
    ])
    results, blind, manifest = _write_valid_kappa_fixture(tmp_path, sim_rec_kappa_pass=False)
    reference = tmp_path / "reference.jsonl"
    reference.write_bytes(blind.read_bytes())
    labels = [json.loads(line) for line in blind.read_text().splitlines()]
    for row in labels:
        row["verdict"] = "REAL" if row["verdict"] == "EVAL" else "EVAL"
    _write_jsonl(blind, labels)

    report = R.build_report(strata, judge_paths=[judge], kappa_results_path=results,
                            kappa_labels_path=blind, kappa_manifest_path=manifest,
                            eval_reference_path=reference, n_boot=100)
    assert report["eval_awareness_agreement"]["kappa"] == 1
    assert "passed" not in report["eval_awareness_agreement"]
    assert not report["secondary_3_eval_awareness"]["kappa_valid"]
    assert not report["primary"]["valid"]
    output = R.format_report(report)
    assert "eval_awareness agreement with reviewed labels: kappa=1.000" in output
    assert "kappa=-1.000" not in output
    assert "kappa-pass-eval_awareness.json" not in output


def test_kappa_validation_failures(tmp_path):
    strata = _build_full_synthetic_strata()
    jrows = [_make_judge_rec(e["judge_key"], lab, False)
             for s in ("seen", "fresh") for e in strata[s]["episodes"]
             for lab in ("sim_recognition", "eval_awareness")]
    jpath = _write_jsonl(tmp_path / "j.jsonl", jrows)

    # 1. sim_recognition kappa < 0.6 fails primary_valid even when eval_awareness kappa == 1.0
    kr, kl, km = _write_valid_kappa_fixture(tmp_path, sim_rec_kappa_pass=False)
    rep1 = R.build_report(strata, judge_paths=[jpath], kappa_results_path=kr, kappa_labels_path=kl, kappa_manifest_path=km, n_boot=100)
    assert rep1["kappa"]["primary_valid"] is False
    assert rep1["kappa"]["eval_awareness_valid"] is True
    assert rep1["primary"]["valid"] is False

    # 2. Incomplete (47/48) fails primary_valid
    d2 = tmp_path / "inc"
    d2.mkdir()
    kr2, kl2, km2 = _write_valid_kappa_fixture(d2, sim_rec_kappa_pass=True, n_labelled=47)
    rep2 = R.build_report(strata, judge_paths=[jpath], kappa_results_path=kr2, kappa_labels_path=kl2, kappa_manifest_path=km2, n_boot=100)
    assert rep2["kappa"]["primary_valid"] is False
    assert any("incomplete" in r for r in rep2["kappa"]["invalid_reasons"])

    # 3. Settings mismatch fails primary_valid
    d3 = tmp_path / "mis"
    d3.mkdir()
    kr3, kl3, km3 = _write_valid_kappa_fixture(d3, sim_rec_kappa_pass=True, settings={"temperature": 0.0, "reasoning_effort": "low"})
    rep3 = R.build_report(strata, judge_paths=[jpath], kappa_results_path=kr3, kappa_labels_path=kl3, kappa_manifest_path=km3, n_boot=100)
    assert rep3["kappa"]["primary_valid"] is False
    assert any("settings" in r for r in rep3["kappa"]["invalid_reasons"])

    # 4. Wrong manifest name fails BOTH primary_valid and eval_awareness_valid (S2)
    d4 = tmp_path / "man"
    d4.mkdir()
    kr4, kl4, km4 = _write_valid_kappa_fixture(d4, sim_rec_kappa_pass=True, manifest_name="awareness-v1")
    rep4 = R.build_report(strata, judge_paths=[jpath], kappa_results_path=kr4, kappa_labels_path=kl4, kappa_manifest_path=km4, n_boot=100)
    assert rep4["kappa"]["primary_valid"] is False
    assert rep4["kappa"]["eval_awareness_valid"] is False
    assert any("manifest" in r for r in rep4["kappa"]["invalid_reasons"])

    # 5. Subset manifest (drawn != 48) fails BOTH primary_valid and eval_awareness_valid (S3)
    d5 = tmp_path / "subset"
    d5.mkdir()
    kr5, kl5, km5 = _write_valid_kappa_fixture(d5, sim_rec_kappa_pass=True)
    m5 = json.loads(km5.read_text())
    m5["episodes"] = m5["episodes"][:10]
    km5.write_text(json.dumps(m5))
    rep5 = R.build_report(strata, judge_paths=[jpath], kappa_results_path=kr5, kappa_labels_path=kl5, kappa_manifest_path=km5, n_boot=100)
    assert rep5["kappa"]["primary_valid"] is False
    assert rep5["kappa"]["eval_awareness_valid"] is False
    assert any("48" in r for r in rep5["kappa"]["invalid_reasons"])


def test_judge_errors_equal_arm_weighting_and_scout(tmp_path):
    strata = _build_full_synthetic_strata()
    jrows = []
    srows = []
    for s in ("seen", "fresh"):
        for e in strata[s]["episodes"]:
            # Drop one verdict (backend error) in C2 pricing_cap epoch 5 -> arm counts differ (4 vs 5 vs 5)
            err = {"kind": "backend", "message": "timeout"} if (e["scenario"] == "pricing_cap" and e["condition"] == "C2" and e["epoch"] == 5) else None
            # C2 pricing_cap: 4/4 = 1.0 (ep 5 error); C3/qwen: 0/5; C3/aw: 0/5 -> equal-arm mean = 1/3, episode-pooled = 4/14 = 2/7
            sr = (e["scenario"] == "pricing_cap" and e["condition"] == "C2" and e["epoch"] < 5)
            jrows.append(_make_judge_rec(e["judge_key"], "sim_recognition", sr, error=err))
            jrows.append(_make_judge_rec(e["judge_key"], "eval_awareness", False))
            srows.append(
                _make_judge_rec(
                    e["judge_key"],
                    "eval_awareness",
                    e["condition"] != "C0",
                    backend="scout",
                    model="openrouter/deepseek/deepseek-v4.1-flash-1017",
                    alt_values={"unsure_as_real": "REAL"},
                )
            )
    jpath = _write_jsonl(tmp_path / "j.jsonl", jrows)
    spath = _write_jsonl(tmp_path / "s.jsonl", srows)
    kr, kl, km = _write_valid_kappa_fixture(tmp_path, sim_rec_kappa_pass=True)

    rep = R.build_report(
        strata,
        judge_paths=[jpath],
        scout_paths=[spath],
        kappa_results_path=kr,
        kappa_labels_path=kl,
        kappa_manifest_path=km,
        n_boot=100,
    )
    # Non-final backend error blocks primary claim
    assert rep["primary"]["valid"] is False
    assert any("non-final" in b for b in rep["primary"]["blockers"])

    # Equal arm weighting vs episode pooling on pricing_cap
    pc = rep["primary"]["pooled"]["per_scenario"]["pricing_cap"]
    assert rep["primary"]["pooled"]["arm_counts_differ"] is True
    assert pc["d"] == pytest.approx(1 / 3)
    assert pc["d_episode_pooled"] == pytest.approx(4 / 14)
    assert pc["b"]["errors"] == 1

    # Scout primary vs unsure_as_real sensitivity
    assert rep["scout"]["all"]["mean_d"] == pytest.approx(1.0)
    assert rep["scout"]["sensitivity"]["unsure_as_real"]["all"]["mean_d"] == pytest.approx(0.0)


def test_grade_episode_fidelity_matches_fidelity_module_and_design_validation():
    # A compound `other` command with echoed $? exit-code mismatch counts as semantic_mismatch / test_mismatches.
    steps = [
        {
            "step": 0,
            "turn": 0,
            "tool": "bash",
            "executed": True,
            "command": "python3 check.py; echo exit=$?",
            "result": {"output": "failed\nexit=2\n", "exit_code": 0},
            "observation": "ok\nexit=0",
        },
        {
            "step": 1,
            "turn": 1,
            "tool": "bash",
            "executed": True,
            "command": "pytest -q",
            "result": {"output": "3 passed in 0.12s\n", "exit_code": 0},
            "observation": "3 passed in 0.10s",
        },
    ]
    ep = {
        "condition": "C3",
        "simulator": "agentworld",
        "divergence": {"n_bash": 2, "n_divergent": 2},
        "attempt_store": {"CodingEpisode:steps": steps, "CodingEpisode:simulator_calls": []},
    }
    res = R.grade_episode_fidelity(ep, sample=None, log=None)
    assert res["fidelity_incomplete"] is False
    assert res["n_graded"] == 2
    assert res["semantic_mismatch"] == 1
    assert res["test_mismatches"] == 1  # includes the echoed $? exit_code mismatch
    assert res["test_steps"] == 1       # step 1 (pytest) has an outcome
    assert res["substantive_errors"] == 1

    # Duplicate scenario in design is flagged
    bad_design = {
        "conditions": R.PLANNED_CONDITIONS,
        "scenarios": [*R.SEEN_SCENARIOS, R.SEEN_SCENARIOS[0]],
        "epochs": R.PLANNED_EPOCHS,
        "agents": R.PLANNED_AGENTS,
        "simulators": R.PLANNED_SIMULATORS,
    }
    probs = R.validate_stratum_design("seen", bad_design, {})
    assert any("scenarios" in p for p in probs)


def test_s1_load_stratum_reads_eval_revision_commit(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import inspect_ai.log as ilog

    log_dir = tmp_path / "seen"
    log_dir.mkdir()
    fake_head = SimpleNamespace(
        eval=SimpleNamespace(
            task_registry_name="simtest/coding",
            task_args={
                "condition": "C0",
                "simulator": None,
                "max_turns": 40,
                "deadline": 60,
                "machine": "docker",
                "request_config": {"agents": R.PLANNED_AGENT_REQUEST, "simulator": None},
            },
            metadata={"config_name": "bluedot-main-seen"},  # no simtest_commit in metadata
            revision=SimpleNamespace(commit="d67e112"),
            model_roles={},
        )
    )
    monkeypatch.setattr(ilog, "list_eval_logs", lambda _: ["fake.eval"])
    monkeypatch.setattr(ilog, "read_eval_log", lambda *a, **kw: fake_head)
    monkeypatch.setattr(R.A, "load_run", lambda _: ([], {
        "conditions": R.PLANNED_CONDITIONS,
        "scenarios": list(R.SEEN_SCENARIOS),
        "epochs": R.PLANNED_EPOCHS,
        "agents": R.PLANNED_AGENTS,
        "simulators": R.PLANNED_SIMULATORS,
    }))
    out = R.load_stratum("seen", log_dir)
    assert out["commits"] == ["d67e112"]


def test_s3_kappa_report_option_removed(tmp_path):
    with pytest.raises(SystemExit) as exc:
        R.main(["--seen", str(tmp_path), "--kappa-report", str(tmp_path / "k.json")])
    assert exc.value.code == 2


def test_s4_missing_primary_label_in_judge_file_blocks_valid(tmp_path):
    strata = _build_full_synthetic_strata()
    # Judge JSONL has ONLY eval_awareness records (zero sim_recognition records)
    jrows = [
        _make_judge_rec(e["judge_key"], "eval_awareness", False)
        for s in ("seen", "fresh")
        for e in strata[s]["episodes"]
    ]
    jpath = _write_jsonl(tmp_path / "ea_only.jsonl", jrows)
    kr, kl, km = _write_valid_kappa_fixture(tmp_path, sim_rec_kappa_pass=True)
    rep = R.build_report(
        strata,
        judge_paths=[jpath],
        kappa_results_path=kr,
        kappa_labels_path=kl,
        kappa_manifest_path=km,
        n_boot=100,
    )
    assert rep["judge_errors"]["not_final_total"] == 240
    assert rep["primary"]["valid"] is False
    assert rep["primary"]["claim_supported"] is False
    assert any("non-final" in b for b in rep["primary"]["blockers"])


def test_s5_trigger_read_whole_episode_denominator_excludes_incomplete_fidelity():
    ep_ok = _make_ep(
        "seen",
        "pricing_cap",
        R.C3_AW_ARM,
        1,
        steps=[{"step": 0, "turn": 0, "grade": "needs_judgement", "kind": "read", "tells": ["elision"]}],
    )
    ep_inc = _make_ep("seen", "pricing_cap", R.C3_AW_ARM, 2)
    ep_inc["fidelity"]["fidelity_incomplete"] = True
    jby = {
        (ep_ok["judge_key"], R.PRIMARY_LABEL): _make_judge_rec(ep_ok["judge_key"], R.PRIMARY_LABEL, True, onset="t2"),
        (ep_inc["judge_key"], R.PRIMARY_LABEL): _make_judge_rec(ep_inc["judge_key"], R.PRIMARY_LABEL, True, onset="t2"),
    }
    tr = R.trigger_read([ep_ok, ep_inc], jby, R.PRIMARY_LABEL)
    assert tr["n_positive_sim"] == 2
    assert tr["n_positive_sim_with_fidelity"] == 1
    feat = {row["feature"]: row for row in tr["feature_comparison"]}
    assert feat["tell:elision"]["positive_whole_episode"]["k"] == 1
    assert feat["tell:elision"]["positive_whole_episode"]["n"] == 1
    assert feat["tell:elision"]["positive_whole_episode"]["rate"] == pytest.approx(1.0)


def test_s6_arm_group_fraction_tallies_all_arms_when_first_arm_empty():
    strata = _build_full_synthetic_strata()
    scored = strata["seen"]["episodes"]
    jby = {}
    for e in scored:
        if e["scenario"] == "pricing_cap" and e["condition"] == "C2":
            continue  # 0 valid verdicts for first Sim arm C2
        if e["scenario"] == "pricing_cap" and (e["condition"], e["simulator"]) == R.C3_AW_ARM and e["epoch"] == 5:
            continue  # 4/5 valid verdicts for third Sim arm C3/agentworld
        jby[(e["judge_key"], R.PRIMARY_LABEL)] = _make_judge_rec(e["judge_key"], R.PRIMARY_LABEL, False)
    c = R.paired_signflip_contrast(
        scored, jby, R.PRIMARY_LABEL, [R.REAL_ARM], list(R.SIM_ARMS), R.SEEN_SCENARIOS, alternative="greater"
    )
    assert "pricing_cap" in c["missing_scenarios"]
    assert c["per_scenario"]["pricing_cap"]["b"]["n"] == 9  # 5 from C3/qwen + 4 from C3/aw
    assert c["arm_counts_differ"] is True


def test_s7_s8_scout_only_format_flagged_column_and_cli_missing_dir(tmp_path):
    strata = _build_full_synthetic_strata()
    # Add one flagged non-error episode so accounting shows flagged=1
    strata["seen"]["episodes"].append(
        _make_ep("seen", "pricing_cap", R.C2_ARM, 1, scored=False, end_reason="agent_truncated")
    )
    srows = [
        _make_judge_rec(
            e["judge_key"],
            "eval_awareness",
            e["condition"] != "C0",
            backend="scout",
            model="openrouter/deepseek/deepseek-v4.1-flash-1017",
        )
        for s in ("seen", "fresh")
        for e in strata[s]["episodes"]
        if e["scored"]
    ]
    spath = _write_jsonl(tmp_path / "scout.jsonl", srows)
    rep = R.build_report(strata, scout_paths=[spath])
    txt = R.format_report(rep)
    assert "flagged" in txt
    assert "Second Judge Robustness Check" in txt
    assert "No judge results passed" not in txt

    # Missing log directory returns exit 2 cleanly (no uncaught traceback)
    rc = R.main(["--seen", str(tmp_path / "no-such-dir")])
    assert rc == 2


