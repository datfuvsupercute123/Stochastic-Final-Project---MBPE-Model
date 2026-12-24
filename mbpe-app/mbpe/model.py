"""MBPE model of Laha & Majumdar (2023), Section 3.2.

Each spreader of generation n-1 has Poisson(lam_n) offspring, split into
  p1: detected + traced      p2: detected, not traced
  p3: undetected non-spreader    p4 = 1-p1-p2-p3: undetected spreader
Only p2 and p4 individuals start new chains (q = p2 + p4 = 1 - p1 - p3).
A traced individual has Poisson(lam_n) offspring who are all quarantined.
Arrays are indexed 0..N-1 for generations 1..N; lam is (N,), p is (N, 3).
"""
import numpy as np


def expected(lam, p):
    """Expected counts per generation (Theorem 3.5)."""
    lam, p = np.asarray(lam, float), np.asarray(p, float)
    p1, p2, p3 = p[:, 0], p[:, 1], p[:, 2]
    p4 = 1 - p1 - p2 - p3
    q = 1 - p1 - p3
    S = np.cumprod(lam * q)                      # expected spreading chains
    A = lam * np.concatenate([[1.0], S[:-1]])    # offspring of spreaders
    quarantined = lam * np.concatenate([[0.0], (p1 * A)[:-1]])
    detected = (p1 + p2) * A
    return {
        "cases": detected + quarantined,         # E[X_n,C]
        "detected": detected,                    # E[X_n,ID]
        "quarantined": quarantined,              # E[X_n,IQ]
        "undetected_spreaders": p4 * A,
        "undetected_nonspreaders": p3 * A,
        "undetected": (p3 + p4) * A,
    }


def Tn(lam, p):
    """T_n = E[X_{n+1,C}] / E[X_{n,C}], defined for n = 1..N-1."""
    c = expected(lam, p)["cases"]
    return c[1:] / c[:-1]


def scenario(p, name):
    """The six counterfactuals of Section 4.3 (lambda is left unchanged)."""
    p = np.asarray(p, float)
    p1, p2, p3 = p[:, 0].copy(), p[:, 1].copy(), p[:, 2].copy()
    p4 = 1 - p1 - p2 - p3
    z = np.zeros_like(p1)
    if name == "1. No contact tracing":
        out = (z, p2 + p1 / 3, p3 + p1 / 3)
    elif name == "2. No partial tracing (all detected are traced)":
        out = (p1 + p2 / 3, z, p3 + p2 / 3)
    elif name == "3. All undetected are spreaders":
        out = (p1 + p3 / 3, p2 + p3 / 3, z)
    elif name == "4. All undetected are non-spreaders":
        out = (p1 + p4 / 3, p2 + p4 / 3, p3 + p4 / 3)
    elif name == "5. No tracing + all undetected spread":
        out = (z, p2 + (p1 + p3) / 2, z)
    elif name == "6. Best case":
        half = (1 - p1 - p3) / 2
        out = (p1 + half, z, p3 + half)
    else:
        raise ValueError(name)
    return np.column_stack(out)


SCENARIOS = [
    "1. No contact tracing",
    "2. No partial tracing (all detected are traced)",
    "3. All undetected are spreaders",
    "4. All undetected are non-spreaders",
    "5. No tracing + all undetected spread",
    "6. Best case",
]
