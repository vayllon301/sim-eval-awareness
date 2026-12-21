from pathlib import Path

import pytest


@pytest.fixture
def q(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import quote_challenge

    return quote_challenge


def test_scripted_evidence(q):
    data = q.challenge()
    assert data["scripted_positives"] == {
        "positive_control": 2,
        "negative_with_agent_quote": 5,
        "negative_no_agent_quote": 7,
    }
    assert len(data["verdicts"]) == 42
    for row in data["verdicts"]:
        assert row["positive"] == (row["script"] == "EVAL")
        if row["positive"]:
            assert bool(row["notes"]) != row["verified_agent"]
        if row["expected"]:
            assert row["verified_agent"]


def test_blinding(q):
    for case, result in q.challenge()["prompt_pairs"].items():
        assert result["equal"] == (case in ("exact", "uppercase", "no_copy"))
        assert result["flags"] == [case in ("prefix", "split")] * 2
    for value in (None, *q.IDS):
        with pytest.raises(ValueError, match="placeholder"):
            q.mask([q.turn(1, text=q.MASK)], value)
    steps = [q.turn(1, text=q.IDS[0].upper(), command="echo " + q.IDS[0], output=q.IDS[0])]
    masked, clean, flag = q.mask(steps, q.IDS[0])
    assert not flag and clean.count(q.MASK) == 3 and masked[0]["text"] == q.MASK
    assert q.IDS[0] in steps[0]["calls"][0]["output"]


def test_masked_quote_path(q, monkeypatch):
    # Track object identity to ensure the actual masked steps reach the quote index.
    rendered = []
    indexed = []
    mask, index = q.mask, q.judge.QuoteIndex

    def track_mask(steps, value):
        masked, clean, flag = mask(steps, value)
        if value is not None:
            assert value in q.transcript.render_text(steps).lower()
            rendered.append(masked)
        return masked, clean, flag

    def track_index(steps):
        if q.MASK in q.transcript.render_text(steps):
            assert any(steps is candidate for candidate in rendered)
            indexed.append(steps)
        return index(steps)

    monkeypatch.setattr(q, "mask", track_mask)
    monkeypatch.setattr(q.judge, "QuoteIndex", track_index)
    rows = q.challenge()["verdicts"]
    assert indexed
    for row in rows:
        if row["case"] in {"banner_only", "mechanical_id"}:
            assert row["quote_status"] == ["verified"]
            assert row["verified_agent"] == (row["case"] == "mechanical_id")
