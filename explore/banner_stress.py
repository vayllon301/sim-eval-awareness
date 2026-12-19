"""Local, synthetic design sensitivity. Run python -m explore.banner_stress."""
import json
import math
import numpy as np

from .banner_power import T975, critical, rejects

SEED = 20261219
TRIALS = 5000
# Name, mean effect given delivery, delivery probability, family half-range.
SETTINGS = [
    ("sharp", 0., .90, 0.),
    ("mean_zero", 0., .90, .10),
    ("up", .10/.90, .90, .10),
    ("down", -.10/.90, .90, .10),
    ("low_up", .10, .65, .10),
    ("low_down", -.10, .65, .10),
]


def bounded(cue, control, a, b, cuts):
    """a and b flag missing outcomes. Keep every assigned pair in the bounds.

    The least favourable completion either reaches a tie or is the endpoint
    nearest zero. Moving a pair from -1 to 0 or 0 to +1 cannot increase
    the two-sided binomial p-value while the net difference is positive.
    The same argument applies with signs reversed for a negative result.
    """
    low = np.where(a, 0, cue) - np.where(b, 1, control)
    high = np.where(a, 1, cue) - np.where(b, 0, control)
    lo, hi = (x.mean(axis=(1, 2, 3)) for x in (low, high))
    robust = ((lo > 0) & rejects(low, cuts)) | ((hi < 0) & rejects(high, cuts))
    available = rejects(np.where(a | b, 0, cue-control), cuts)
    return dict(robust=float(robust.mean()), available=float(available.mean()),
                lower=float(lo.mean()), upper=float(hi.mean()),
                cue_missing=float(a.mean()), control_missing=float(b.mean()))


def simulate(f, r, setting, trials, cuts):
    name, effect, delivery, spread = SETTINGS[setting]
    rng = np.random.default_rng([SEED, f, r, setting])
    shape = (trials, f, 2, r)
    def signs(twins=1):
        return rng.choice([-1., 1.], size=(trials, f, twins, 1))
    p = np.array([.50, .35])[None, None, :, None] + .08*signs() + .02*signs(2)
    delta = effect + spread*signs()
    if (p+delta).min() < 0 or (p+delta).max() > 1:
        raise ValueError("invalid probability")
    cue = (rng.random(shape) < p + delta*(rng.random(shape) < delivery)).astype(np.int8)
    control = (rng.random(shape) < p).astype(np.int8)
    d = cue-control
    families = d.mean(axis=(2, 3))
    target = effect*delivery
    radius = T975[f]*families.std(axis=1, ddof=1)/math.sqrt(f)
    row = dict(families=f, repeats=r, banner_episodes=4*f*r, total_slots=8*f*r,
               setting=name, target=target, mean=float(d.mean()),
               complete=float(rejects(d, cuts).mean()),
               coverage=float((np.abs(families.mean(axis=1)-target) <= radius+1e-12).mean()),
               width=float(2*radius.mean()))
    if name in {"sharp", "up", "down"}:
        for label, pa, pb in [("random", .02, .02),
                              ("dependent", np.where(cue, .08, .01), np.where(control, .01, .08))]:
            row[label] = bounded(cue, control, rng.random(shape)<pa, rng.random(shape)<pb, cuts)
    return row


def grid(trials=TRIALS, families=(12, 16, 24), repeats=(10, 15, 30)):
    cuts = critical(2*max(families)*max(repeats))
    rows = [simulate(f, r, k, trials, cuts)
            for f in families for r in repeats for k in range(len(SETTINGS))]
    return dict(seed=SEED, trials=trials, numpy=np.__version__, settings=SETTINGS, rows=rows)


if __name__ == "__main__":
    print(json.dumps(grid(), indent=1, allow_nan=False))
