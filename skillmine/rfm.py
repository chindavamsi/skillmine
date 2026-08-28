"""
Adapted RFM scoring: a recency-frequency-monetary model in which assessed
mastery replaces monetary value, so that people are ranked by demonstrated
learning investment in a required skill set rather than by availability.

    R(e,s) = 2^(-t(e,s)/h)                recency, half-life h days
    F(e,s) = min(f(e,s), c) / c           frequency, capped at c
    M(e,s) = m(e,s) / 100                 assessed mastery, percentage scale

    Score(e,Q) = (1/|Q|) * sum_{s in Q} [ w_R R + w_F F + w_M M ]

Skills for which the store holds no evidence contribute zero, so breadth of
evidence across the required set is itself rewarded.
"""
import numpy as np

HALF_LIFE_DAYS   = 180
FREQUENCY_CAP    = 6
BASELINE_WEIGHTS = (1 / 3, 1 / 3, 1 / 3)


def build_matrices(corpus_obj, n_skills):
    """Dense per-skill evidence matrices (employees x skills). Absent = 0."""
    emp = corpus_obj.employees
    n = len(emp["skills"])
    recency   = np.zeros((n, n_skills))
    frequency = np.zeros((n, n_skills))
    mastery   = np.zeros((n, n_skills))
    has       = np.zeros((n, n_skills), dtype=bool)
    for i, sk in enumerate(emp["skills"]):
        recency[i, sk]   = emp["recency"][i]
        frequency[i, sk] = emp["frequency"][i]
        mastery[i, sk]   = emp["mastery"][i]
        has[i, sk]       = True
    return recency, frequency, mastery, has


def components(recency, frequency, mastery, has, half_life=HALF_LIFE_DAYS,
               cap=FREQUENCY_CAP):
    R = np.where(has, 2.0 ** (-recency / half_life), 0.0)
    F = np.where(has, np.minimum(frequency, cap) / cap, 0.0)
    M = np.where(has, mastery / 100.0, 0.0)
    return R, F, M


def score(R, F, M, required_skills, weights=BASELINE_WEIGHTS):
    wR, wF, wM = weights
    q = list(required_skills)
    return (wR * R[:, q] + wF * F[:, q] + wM * M[:, q]).sum(axis=1) / len(q)


def evidence_carrying(has, required_skills):
    """Employees the ranking actually orders: any evidence in any required skill."""
    return has[:, list(required_skills)].any(axis=1)


def top_k(values, mask, k=20, rng=None):
    """Indices of the k highest scores among masked candidates. Ties broken
    deterministically by index, or randomly when an rng is supplied."""
    idx = np.flatnonzero(mask)
    v = values[idx]
    if rng is not None:
        order = idx[rng.permutation(len(idx))]
        return order[:k]
    order = np.lexsort((idx, -v))
    return idx[order][:k]
