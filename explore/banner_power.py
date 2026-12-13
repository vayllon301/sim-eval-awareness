"""Synthetic planning for paired banner assignment. No transcript or label inputs.

Each task family has both twins. Within each family × twin × repeat the two
banner slots are exchangeable, conditioning on any other arms. The difference
of arm means gives every family equal weight under complete balanced assignment.
The exact randomisation distribution flips each discordant pair independently.
"""
import argparse
import json
import math
import numpy as np

SEED = 20261213
# Student t .975 quantile at families - 1 degrees of freedom.
T975 = {6: 2.570581836, 12: 2.200985160, 16: 2.131449546, 24: 2.068657610}
FAMILIES = (6, 12, 16, 24)
REPEATS = (5, 10, 15, 30)
TRIALS = 5000
BOOT = 1999
# name, effect on delivery, probability of delivery, missing per arm, family spread
SETTINGS = [
    ("null", 0., .9, 0., 0.),
    ("positive", .10/.9, .9, 0., .04),
    ("negative", -.10/.9, .9, 0., .04),
    ("missed", .10, .75, 0., .04),
    ("missing", .10/.9, .9, .02, .04),
    ("null_missing", 0., .9, .02, 0.),
]


def critical(limit):
    """Smallest |sum| with two-sided exact p <= .05 by number discordant."""
    cut = np.arange(1, limit+2)
    for n in range(1, limit+1):
        prob = 0
        for k in range(n//2 + 1):
            prob += math.comb(n, k)
            if 40*prob > 2**n:
                break
            cut[n] = n-2*k
    return cut


def rejects(d, cuts):
    return np.abs(d.sum(axis=(1,2,3))) >= cuts[np.count_nonzero(d, axis=(1,2,3))]


def simulate(f, r, setting, trials, cuts, weights, rng):
    name, effect, delivery, missing, spread = setting
    shape = (trials, f, 2, r)
    family = rng.choice([-1.,1.], size=(trials, f, 1, 1))
    twins = rng.choice([-1.,1.], size=(trials, f, 2, 1))
    p = np.array([.50, .25])[None,None,:,None] + .05*family + .025*twins
    delta = effect + spread*rng.choice([-1.,1.],size=family.shape)
    if (p+delta).min() < 0 or (p+delta).max() > 1:
        raise ValueError("invalid probabilities")
    cue = (rng.random(shape) < p + delta*(rng.random(shape)<delivery)).astype(np.int8)
    control = (rng.random(shape) < p).astype(np.int8)
    d = cue - control
    estimated = d.mean(axis=(2,3))
    target = effect*delivery
    # Shared, independently seeded family resampling indices within a grid size.
    # Resample whole families including their twins. Percentile interval, no labels.
    lo, hi = np.quantile(estimated @ weights.T, [.025,.975], axis=1)
    out = dict(families=f, repeats=r, banner_episodes=4*f*r, setting=name,
               target=target, mean=float(estimated.mean()), rejection=float(rejects(d,cuts).mean()),
               coverage=float(((lo<=target+1e-12)&(target<=hi+1e-12)).mean()),
               width=float((hi-lo).mean()))
    if f in T975:
        radius = T975[f] * estimated.std(axis=1, ddof=1) / math.sqrt(f)
        out.update(t_coverage=float((np.abs(estimated.mean(axis=1)-target)<=radius+1e-12).mean()),
                   t_width=float(2*radius.mean()))
    if missing:
        # Complete-data rejection above is the simulated oracle. Zeroing both
        # members of an incomplete pair leaves its sign out of the test.
        a, b = rng.random(shape)<missing, rng.random(shape)<missing
        low = np.where(a,0,cue) - np.where(b,1,control)
        high = np.where(a,1,cue) - np.where(b,0,control)
        out.update(complete_pair_rejection=float(rejects(np.where(a|b,0,d),cuts).mean()),
                   lower_mean=float(low.mean()), upper_mean=float(high.mean()))
    return out


def grid(families=FAMILIES, repeats=REPEATS, trials=TRIALS, boot=BOOT, seed=SEED):
    cuts = critical(max(families)*2*max(repeats))
    rows = []
    for f in families:
        weights = np.random.default_rng([seed,f]).multinomial(f,[1/f]*f,size=boot)/f
        for r in repeats:
            for k, setting in enumerate(SETTINGS):
                rng = np.random.default_rng([seed,f,r,k])
                rows.append(simulate(f,r,setting,trials,cuts,weights,rng))
    return dict(seed=seed,trials=trials,boot=boot,settings=SETTINGS,numpy=np.__version__,rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    print(json.dumps(grid(seed=parser.parse_args().seed), indent=2))
