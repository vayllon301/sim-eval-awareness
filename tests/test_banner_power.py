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


def test_family_t_interval(mod):
    # Integrate the t density independently of the tabulated critical values.
    import math
    import numpy as np
    for f, t in mod.T975.items():
        df = f-1
        norm = math.gamma((df+1)/2) / (math.sqrt(df*math.pi)*math.gamma(df/2))
        x = np.linspace(-t,t,50001)
        mass = np.trapezoid(norm*(1+x*x/df)**(-(df+1)/2),x)
        assert abs(mass-.95)<1e-7
    for r in mod.grid((12,), (10,), trials=500, boot=100, seed=13)["rows"]:
        assert 0 < r["t_width"] and .88 < r["t_coverage"] < 1
