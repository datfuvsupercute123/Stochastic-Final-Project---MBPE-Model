"""Monte Carlo simulation and the '95% uncertainty band' of Section 4.1."""
import numpy as np


def simulate(lam, p, paths=10000, seed=0, alive_after=None):
    """Exact simulation. A sum of S iid Poisson(lam) is Poisson(lam*S).
    `alive` is the survival mask after generation `alive_after` (default: last)."""
    rng = np.random.default_rng(seed)
    N = lam.shape[-1]
    cases = np.zeros((paths, N))
    undetected = np.zeros((paths, N))
    spreaders = np.ones(paths)       # single undetected index case
    traced = np.zeros(paths)
    alive = np.ones(paths, bool)
    for n in range(N):
        p1, p2, p3 = p[n]
        lam_n = lam[:, n] if lam.ndim == 2 else lam[n]   # per-path lambda allowed
        p4 = max(1 - p1 - p2 - p3, 0.0)
        quarantined = rng.poisson(lam_n * traced)
        base = lam_n * spreaders
        t, ut = rng.poisson(base * p1), rng.poisson(base * p2)
        ns, us = rng.poisson(base * p3), rng.poisson(base * p4)
        cases[:, n] = t + ut + quarantined
        undetected[:, n] = ns + us
        spreaders, traced = (ut + us).astype(float), t.astype(float)
        if alive_after is None or n == alive_after - 1:
            alive = (spreaders + traced) > 0
    return cases, undetected, alive


def uncertainty_band(cases, undetected, alive, min_paths=100, observed=None):
    """Paper rule: keep surviving paths lying wholly inside the 45-55th
    percentile band of case paths. If fewer than `min_paths` qualify, keep the
    `min_paths` closest to the observed series instead (and say so)."""
    c, u = cases[alive], undetected[alive]
    if len(c) == 0:
        raise ValueError("Every simulated path went extinct.")
    lo, hi = np.percentile(c, [45, 55], axis=0)
    inside = ((c >= lo) & (c <= hi)).all(axis=1)
    strict = int(inside.sum())
    if strict >= min_paths:
        chosen, relaxed = np.where(inside)[0], False
    else:
        target = np.median(c, axis=0) if observed is None else np.asarray(observed)
        diff = np.abs(np.log1p(c) - np.log1p(target))
        dist = np.nanmean(diff, axis=1)     # NaN = unobserved generations
        chosen, relaxed = np.argsort(dist)[:min_paths], True
    band = np.percentile(u[chosen], [2.5, 50, 97.5], axis=0)
    return {"low": band[0], "median": band[1], "high": band[2],
            "used": len(chosen), "strict": strict, "relaxed": relaxed,
            "survived": int(alive.sum()), "chosen": np.where(alive)[0][chosen]}


def path_bands(cases, chosen):
    """95% interval of the reported cases and of Tn = X_{n+1,C} / X_{n,C},
    over the same chosen paths as the undetected-cases band. A path with
    X_{n,C} = 0 has no Tn for that generation and is skipped."""
    c = cases[chosen]
    with np.errstate(divide="ignore", invalid="ignore"):
        tn = np.where(c[:, :-1] > 0, c[:, 1:] / c[:, :-1], np.nan)
    q = lambda a: np.nanpercentile(a, [2.5, 50, 97.5], axis=0)
    return {"cases": q(c), "tn": q(tn)}


def predictive_bands(lam_all, p_all, observed, paths=200_000, seed=0,
                     lam_sd=0.0, min_paths=500):
    """Simulate observed + future generations (parameters of length N + h).
    Choose the paths that follow the observed history (same rule as the band
    above), then read their cases and Tn, past and future.

    lam_sd: the future lambda is not known, so each path draws its own: the
    forecast value times exp(random walk with this standard deviation per
    generation). 0 keeps the forecast lambda fixed (only branching noise).
    Returns 2.5%, median, 97.5% arrays of shape (3, N + h) and (3, N + h - 1)."""
    N = len(observed)
    lam_all = np.asarray(lam_all, float)
    lam = np.tile(lam_all, (paths, 1))
    if lam_sd > 0 and len(lam_all) > N:
        rng = np.random.default_rng(seed + 1)
        steps = rng.normal(0, lam_sd, (paths, len(lam_all) - N))
        lam[:, N:] *= np.exp(np.cumsum(steps, axis=1))
    cases, und, alive = simulate(lam, p_all, paths, seed, alive_after=N)
    band = uncertainty_band(cases[:, :N], und[:, :N], alive,
                            min_paths=min_paths, observed=observed)
    out = path_bands(cases, band["chosen"])
    out.update(used=band["used"], relaxed=band["relaxed"])
    return out
