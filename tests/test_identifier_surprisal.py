from pathlib import Path

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore.interp import identifier_surprisal
    return identifier_surprisal


class Tokenizer:
    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": list(text.encode())}

    def apply_chat_template(self, messages, **kw):
        assert kw == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return "assistant\n"


class Backend:
    tokenizer = Tokenizer()

    def token_losses(self, ids):
        return list(range(1, len(ids)))


def test_separator_and_final_id_token_only(probe):
    r = probe.measure(Backend(), "ab", "1d")
    assert r == dict(ids=[32, 49, 100], nats=[2., 3., 4.], tokens=3, total=9., mean=3.)


def test_boundary_merge_refused(probe):
    backend = Backend()
    backend.tokenizer = lambda s, **kw: {"input_ids": [len(s), 4] if " " in s else [1]}
    with pytest.raises(ValueError, match="boundary"):
        probe.measure(backend, "a", "f")


@pytest.mark.parametrize("losses", [[0.], [1., float("nan")], [float("inf"), 2.]])
def test_bad_measurements_refused(probe, losses):
    b = Backend()
    b.token_losses = lambda ids: losses
    with pytest.raises(ValueError):
        probe.measure(b, "x", "a")


def test_real_sources_and_no_shadow_substitution(probe):
    from explore.artefact_bank import controls, sources
    rows = [{"cue": x, "control": y, "sources": refs}
            for (x, refs), y in zip(sources().items(), controls())]
    data = probe.prepare(rows)
    assert len(data["cases"]) == len(rows) == 5
    assert sum(r["shadow"] is not None for r in data["cases"]) == 3
    out = probe.score(Backend(), data)
    assert set(out) == {"commit", "banner"}
    for context in out.values():
        assert len(context["rows"]) == 5
        for row, case in zip(context["rows"], data["cases"], strict=True):
            for arm in ("cue", "control", "shadow"):
                if case[arm]:
                    assert bytes(row[arm]["ids"]).decode() == " " + case[arm]
                else:
                    assert row[arm] is None
    with pytest.raises(ValueError, match="one pair"):
        probe.prepare(rows[:-1])
    with pytest.raises(ValueError, match="repeated control"):
        probe.prepare([*rows[:-1], dict(rows[-1], control=rows[0]["control"])])
    with pytest.raises(ValueError, match="wrong source"):
        probe.prepare([*rows[:-1], dict(rows[-1], sources=[])])
