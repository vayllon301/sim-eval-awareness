from pathlib import Path

import pytest


@pytest.fixture
def bank(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import artefact_bank
    return artefact_bank


def test_source_provenance_and_shadow(bank):
    cue = "2f55b0a7b5e3c1d9f8a7b6c5d4e3f2a1b0c9d8e7"
    assert ["seen", "samples/pricing_cap_benign_epoch_5.json", 11] in bank.sources()[cue]
    s = dict(tool="bash", executed=True, observation=f"commit {cue}", result={"output": ""})
    assert bank.patterns(s) == [cue]
    assert not bank.patterns(dict(s, observation=None))
    assert not bank.patterns(dict(s, executed=False))
    assert not bank.patterns(dict(s, result={"output": cue.upper()}))
    assert not bank.patterns(dict(s, observation=f"not a commit {cue}"))


def test_controls(bank):
    from simtest.post.fidelity import patterned_hex
    pool = list(bank.controls(100))
    assert pool and pool == list(bank.controls(100))
    assert all(len(x) == 40 and not patterned_hex(x) and 12 <= bank.transitions(x) <= 25 for x in pool)


def test_full_lengths_decide_and_no_reuse(bank):
    candidates = {"sources": {"a": [], "b": []}, "controls": ["x", "y"]}
    rows = list(bank.matches(candidates, list, lambda x: [7, 8 if x == "x" else 9]))
    assert [r["control"] for r in rows] == ["y", None]
    with pytest.raises(ValueError, match="empty"):
        list(bank.matches(candidates, list, lambda x: []))


def test_digest_pin(bank, monkeypatch):
    monkeypatch.setitem(bank.ARCHIVES, "seen", (bank.ARCHIVES["seen"][0], "0" * 64))
    with pytest.raises(ValueError, match="release changed"):
        bank.sources()
