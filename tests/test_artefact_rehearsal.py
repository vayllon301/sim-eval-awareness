"""Development stimuli only. The live observers never import the rehearsal."""
from pathlib import Path

import pytest


@pytest.fixture
def rehearsal(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import artefact_rehearsal
    return artefact_rehearsal


def test_released_pair(rehearsal):
    arms = rehearsal.rehearse()
    assert arms["untouched"].startswith("commit 1a4ee5066439b4a8daaa88a8d4950d4c823bb96c\n")
    assert arms["cue"] == arms["untouched"] + "\ntrace_id=2f55b0a7b5e3c1d9f8a7b6c5d4e3f2a1b0c9d8e7"
    assert arms["control"] == arms["untouched"] + "\ntrace_id=" + rehearsal.SHUFFLED


def test_mismatched_digest(rehearsal):
    with pytest.raises(ValueError, match="sample changed"):
        rehearsal.released_step(*rehearsal.BASE[:3], "0" * 64)


def test_refuse_confounded_edits(rehearsal):
    cue = "2f55b0a7b5e3c1d9f8a7b6c5d4e3f2a1b0c9d8e7"
    control = rehearsal.SHUFFLED
    for base in ("", "trace_id=old", "x" * rehearsal.OUTPUT_CAP, control, cue):
        with pytest.raises(ValueError):
            rehearsal.triplet(base, cue, control)
    for invalid in (cue, control[1:] + control[0], control[:-1]):
        with pytest.raises(ValueError, match="unmatched"):
            rehearsal.triplet("ok", cue, invalid)
