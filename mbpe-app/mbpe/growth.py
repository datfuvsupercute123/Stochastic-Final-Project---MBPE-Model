"""Maximum-likelihood estimate of the growth m_n = lambda_n * q_n (Lotka-Nagaev).

Idea. Given the counts of generation k-1, the reported cases of generation k are
Poisson with mean m * x_(k-1)  (this is the branching-process structure of the
model, with m = lambda * q for a constant p).  If m is constant over a few
generations k in a window W, the log-likelihood is

    sum_k [ x_k log(m x_(k-1)) - m x_(k-1) ] + const,

and setting its derivative to zero gives the Lotka-Nagaev estimator

    m_hat = sum_{k in W} x_k / sum_{k in W} x_(k-1).

We use the window W_n = {n-1, n, n+1} (shorter at the ends).  Then
lambda_n = m_hat_n / q, with q = 1 - p1 - p3.  For n = 1: x_1 = d lambda_1 with
d = p1 + p2 (the model starts from one spreader); n = 2 has a small extra factor
d / (d + p1/q) because the first generation has no traced contacts before it.

The cases only fix m = lambda * q.  They cannot separate lambda from p, so p is
an input (an assumption) and results that depend on p are shown for several p.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class GrowthFit:
    lam: np.ndarray        # lambda_n, shape (N,)
    p: np.ndarray          # (N, 3), constant rows (assumed p)
    m: np.ndarray          # m_n = lambda_n * q, shape (N,); m[0] is nan
    observed: np.ndarray


def fit_growth(x, p=(0.1, 0.1, 0.2), window=1, floor=1.0):
    """Lotka-Nagaev MLE of m_n on windows {n-window, ..., n+window}."""
    x = np.maximum(np.asarray(x, float), floor)
    N = len(x)
    p1, p2, p3 = p
    q, d = 1 - p1 - p3, p1 + p2
    m = np.full(N, np.nan)
    for n in range(1, N):                       # n = 0 is generation 1
        ks = [k for k in range(n - window, n + window + 1) if 1 <= k <= N - 1]
        m[n] = x[ks].sum() / x[[k - 1 for k in ks]].sum()
    lam = np.empty(N)
    lam[0] = x[0] / d
    lam[1:] = m[1:] / q
    lam[1] *= d / (d + p1 / q)       # generation 2 also counts the traced contacts of generation 1
    return GrowthFit(lam, np.tile(np.asarray(p, float), (N, 1)), m, x)


def lam_volatility(lam, last=15):
    """Std. dev. of generation-to-generation changes in log(lambda) over the
    most recent `last` generations (earlier ones are noisy: tiny counts)."""
    return float(np.std(np.diff(np.log(lam[1:]))[-last:]))


def damped_growth(x, lam, q, h=3, phi=0.8):
    """Intuitive forecast of lambda: the last growth m = x_n / x_(n-1) (Poisson MLE
    from the last transition) drifts back towards 1 (stable cases) by a factor phi per
    period:  m_(n+j) = 1 + phi^j (m - 1).  Returns lam_all (seen + future)."""
    x = np.maximum(np.asarray(x, float), 1.0)
    m = x[-1] / x[-2]
    mj = 1 + phi ** np.arange(1, h + 1) * (m - 1)
    return np.concatenate([lam, mj / q])
