import itertools
from pathlib import Path

import pytest


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from explore import banner_power
    return banner_power


def test_exact(mod):
    cut = mod.critical(14)
    for n in range(15):
        dist = [abs(sum(sign)) for sign in itertools.product([-1,1], repeat=n)]
        for t in set(dist):
            assert (t >= cut[n]) == (sum(x>=t for x in dist)/len(dist) <= .05)


def test_grid(mod):
    args = dict(families=(8,), repeats=(10,), trials=800, boot=199)
    x = mod.grid(**args)
    assert x == mod.grid(**args)
    for row in x["rows"]:
        assert row["banner_episodes"] == 320
        assert abs(row["mean"] - row["target"]) < .02
        if row["setting"].startswith("null"):
            assert row["rejection"] <= .08
        if "missing" in row["setting"]:
            assert row["lower_mean"] <= row["mean"] <= row["upper_mean"]
            assert abs(row["upper_mean"]-row["lower_mean"]-.04) < .005
