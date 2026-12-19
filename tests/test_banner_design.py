from collections import Counter
import itertools
from pathlib import Path
import math
import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import banner_candidates, banner_stress
    return banner_candidates, banner_stress


def test_bank(modules, tmp_path):
    bank, _ = modules
    def build():
        blocked = set(bank.ARCHIVED)
        return bank.pairs("practice",len,blocked) + bank.pairs("reserve",len,blocked)
    rows = build()
    assert rows == build()
    assert len(set(v for pair in rows for v in pair)) == 32
    for cue, control in rows:
        assert Counter(cue) == Counter(control) and len(cue) == 40
        assert bank.patterned_hex(cue) and not bank.patterned_hex(control)
        assert 12 <= bank.transitions(control) <= 25
        assert cue[0].isdigit() == control[0].isdigit()
    p = tmp_path / "input"
    p.write_text("changed")
    with pytest.raises(ValueError,match="unexpected"):
        bank.verified(p,bank.INPUT)


def test_private_replacement(modules, tmp_path):
    bank, _ = modules
    with pytest.raises(ValueError, match="32 bytes"):
        bank.private_banks(len, set(), b"")
    old = set()
    for split in ("practice", "reserve"):
        bank.pairs(split, len, old)
    def build(byte):
        practice, reserve = bank.private_banks(len, set(), bytes([byte])*32)
        assert len(practice)==len(reserve)==8
        ids = {bank.digest(x) for pair in practice+reserve for x in pair}
        assert len(ids)==32 and not ids & old
        return ids
    assert build(1)==build(1)
    assert not build(1) & build(2)
    with pytest.raises(ValueError, match="outside"):
        bank.read_seed(Path(bank.__file__))


def test_floor_and_joint_diagnostic(modules):
    _, m = modules
    rows = m.grid(trials=500, families=(12,), repeats=(10,), supplement=True)["rows"]
    assert len(rows)==9
    for r in rows:
        assert 0 <= r["joint_complete"] <= r["complete"]
        if r["setting"].startswith("floor_"):
            assert abs(r["mean"]-r["target"]) < .02
            assert abs(r["benign_mean"]) < .02
            assert abs(r["tempting_mean"]-2*r["target"]) < .02
            assert r["random"]["robust"] <= r["random"]["available"]


def test_completions(modules):
    _, m = modules
    cuts = m.critical(16)
    # Include uncertain signs, optional discordance, both directions, and ties.
    options = [(0, 0), (0, 1), (1, 0), (0, None), (None, 0),
               (1, None), (None, 1), (None, None)]
    for fixed in [[], [1]*6, [-1]*6, [1]*8+[-1]]:
        for uncertain in itertools.combinations_with_replacement(options, 3):
            pairs = [(int(v>0),int(v<0)) for v in fixed] + list(uncertain)
            def arr(x):
                return np.array(x, dtype=np.int8).reshape(1,1,1,-1)
            a,b = zip(*pairs)
            result = m.bounded(arr([i or 0 for i in a]),arr([i or 0 for i in b]),
                               arr([i is None for i in a]).astype(bool),
                               arr([i is None for i in b]).astype(bool),cuts)
            pvals, estimates = [], []
            for signs in itertools.product(*[{u-v for u in ([x] if x is not None else (0,1))
                                              for v in ([y] if y is not None else (0,1))}
                                             for x,y in pairs]):
                n = sum(abs(v) for v in signs)
                minority = min(signs.count(-1),signs.count(1))
                pvals.append(min(1.,2*sum(math.comb(n,k) for k in range(minority+1))/2**n))
                estimates.append(sum(signs)/len(signs))
            assert result["robust"] == (max(pvals) <= .05)
            assert result["lower"] == min(estimates) and result["upper"] == max(estimates)


def test_planning(modules):
    _, m = modules
    kw = dict(trials=400, families=(12,), repeats=(10,))
    rows = m.grid(**kw)["rows"]
    assert rows == m.grid(**kw)["rows"] and len(rows)==6
    for r in rows:
        assert abs(r["mean"] - r["target"]) < .02
        assert r["total_slots"] == 2*r["banner_episodes"] == 960
        for loss in ("random","dependent"):
            if loss in r:
                a = r[loss]
                assert a["lower"] <= r["mean"] <= a["upper"]
                assert a["robust"] <= min(r["complete"],a["available"])
