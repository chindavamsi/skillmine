"""
Evaluation harness.

Four questions any adopter of these techniques should be able to answer about
their own data, and the code to answer them:

  rule_grid          how the rule base behaves as support and confidence tighten
  ranking_stability  whether the ranking survives a different weighting judgement
  baselines          whether the composite score orders people differently from
                     each of its components alone, and from a selection made
                     without reference to learning evidence at all
  holdout            whether recommending by complementarity beats recommending
                     by popularity, tested across a temporal split

illustrative_rules pulls a spread of retained synthetic rules for presentation.
"""
from itertools import combinations
import numpy as np

from . import corpus, apriori, rfm

TOP_K = 20
OP_SUPPORT, OP_CONFIDENCE, OP_MIN_LIFT = 0.002, 0.3, 1.0


def _overlap(a, b):
    return len(set(a.tolist()) & set(b.tolist())) / len(a) * 100.0


def rule_grid(c, supports=(0.002, 0.005, 0.010, 0.020, 0.050),
              confidences=(0.3, 0.5, 0.7), min_lift=OP_MIN_LIFT):
    return apriori.grid(c.requirements, list(supports), list(confidences),
                        min_lift=min_lift)


def illustrative_rules(c, n=5):
    """A spread of retained synthetic rules: not merely the strongest five."""
    isets = apriori.frequent_itemsets(c.requirements, OP_SUPPORT)
    rs = apriori.rules(isets, len(c.requirements), OP_CONFIDENCE,
                       min_lift=OP_MIN_LIFT)
    rs.sort(key=lambda r: r["lift"])
    two = [r for r in rs if len(r["antecedent"]) == 2]
    one = [r for r in rs if len(r["antecedent"]) == 1]
    picks, seen = [], set()
    for pool, qs in ((one, (0.50, 0.90)), (two, (0.25, 0.60, 0.95))):
        for q in qs:
            r = pool[int(q * (len(pool) - 1))]
            key = (r["antecedent"], r["consequent"])
            if key not in seen:
                seen.add(key); picks.append(r)
    return sorted(picks, key=lambda r: -r["lift"])[:n], len(rs)


def ranking_stability(R, F, M, has, raw_recency, reqs):
    base = rfm.BASELINE_WEIGHTS
    vectors = [(0.20, 0.30, 0.50), (0.50, 0.30, 0.20), (0.30, 0.50, 0.20),
               (0.20, 0.50, 0.30), (0.50, 0.20, 0.30)]
    half_lives = [90, 120, 270, 365]

    per_vector = []
    for w in vectors:
        ov = []
        for q in reqs:
            mask = rfm.evidence_carrying(has, q)
            b = rfm.top_k(rfm.score(R, F, M, q, base), mask, TOP_K)
            a = rfm.top_k(rfm.score(R, F, M, q, w), mask, TOP_K)
            ov.append(_overlap(b, a))
        per_vector.append(float(np.mean(ov)))

    per_hl = []
    for hl in half_lives:
        Rh = np.where(has, 2.0 ** (-raw_recency / hl), 0.0)
        ov = []
        for q in reqs:
            mask = rfm.evidence_carrying(has, q)
            b = rfm.top_k(rfm.score(R, F, M, q, base), mask, TOP_K)
            a = rfm.top_k(rfm.score(Rh, F, M, q, base), mask, TOP_K)
            ov.append(_overlap(b, a))
        per_hl.append(float(np.mean(ov)))

    return {"weight_vectors": vectors, "weight_overlap": per_vector,
            "weight_mean": float(np.mean(per_vector)), "weight_sd": float(np.std(per_vector, ddof=1)),
            "half_lives": half_lives, "half_life_overlap": per_hl,
            "half_life_mean": float(np.mean(per_hl)), "half_life_sd": float(np.std(per_hl, ddof=1))}


def baselines(R, F, M, has, reqs):
    """Does the composite carry information its components do not?"""
    base = rfm.BASELINE_WEIGHTS
    alts = {"Mastery only (w_M = 1)":   (0.0, 0.0, 1.0),
            "Recency only (w_R = 1)":   (1.0, 0.0, 0.0),
            "Frequency only (w_F = 1)": (0.0, 1.0, 0.0)}
    rng = np.random.default_rng(11)
    rows, pool = [], []

    for name, w in alts.items():
        ov, rho = [], []
        for q in reqs:
            mask = rfm.evidence_carrying(has, q)
            sb = rfm.score(R, F, M, q, base)
            sa = rfm.score(R, F, M, q, w)
            ov.append(_overlap(rfm.top_k(sb, mask, TOP_K), rfm.top_k(sa, mask, TOP_K)))
            idx = np.flatnonzero(mask)
            rho.append(_spearman(sb[idx], sa[idx]))
        rows.append((name, float(np.mean(ov)), float(np.std(ov, ddof=1)), float(np.mean(rho))))

    ov = []
    for q in reqs:
        mask = rfm.evidence_carrying(has, q)
        sb = rfm.score(R, F, M, q, base)
        ov.append(_overlap(rfm.top_k(sb, mask, TOP_K),
                           rfm.top_k(sb, mask, TOP_K, rng=rng)))
        pool.append(int(mask.sum()))
    rows.append(("Random draw from evidence-carrying candidates",
                 float(np.mean(ov)), float(np.std(ov, ddof=1)), 0.0))
    return rows, float(np.mean(pool))


def _spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d else 0.0


def holdout(c, ks=(1, 3, 5)):
    """Temporal hold-out: mine on quarters 1-8, test on quarters 9-12.
    Does complementarity beat popularity?"""
    train = [r for r, q in zip(c.requirements, c.quarters) if q < 8]
    test  = [r for r, q in zip(c.requirements, c.quarters) if q >= 8]

    isets = apriori.frequent_itemsets(train, OP_SUPPORT)
    rs = apriori.rules(isets, len(train), OP_CONFIDENCE,
                       min_lift=OP_MIN_LIFT)
    by_ant = {}
    for r in rs:
        by_ant.setdefault(frozenset(r["antecedent"]), []).append(r)
    for k in by_ant:
        by_ant[k].sort(key=lambda r: -r["lift"])

    counts = np.zeros(corpus.N_SKILLS)
    for r in train:
        for s in r:
            counts[s] += 1
    popular = np.argsort(-counts)

    rng = np.random.default_rng(23)
    hits_rule = {k: [] for k in ks}
    hits_pop  = {k: [] for k in ks}

    for req in test:
        items = sorted(req)
        if len(items) < 3:
            continue
        n_hold = max(1, len(items) // 3)
        held = set(rng.choice(items, n_hold, replace=False).tolist())
        profile = set(items) - held

        recs = _recommend_by_lift(profile, by_ant)
        pop_recs = [int(s) for s in popular if s not in profile]

        for k in ks:
            hits_rule[k].append(1.0 if set(recs[:k]) & held else 0.0)
            hits_pop[k].append(1.0 if set(pop_recs[:k]) & held else 0.0)

    out = []
    for k in ks:
        a = np.array(hits_rule[k]); b = np.array(hits_pop[k])
        b01 = int(((a == 1) & (b == 0)).sum())   # rules hit, popularity missed
        c10 = int(((a == 0) & (b == 1)).sum())   # popularity hit, rules missed
        chi2 = (abs(b01 - c10) - 1) ** 2 / (b01 + c10) if (b01 + c10) else 0.0
        out.append((k, float(a.mean() * 100), float(b.mean() * 100), len(a),
                    b01, c10, float(chi2), _chi2_p(chi2)))
    return out


def _chi2_p(x):
    """Upper-tail p for chi-square with 1 df, via the erfc relation."""
    import math
    return math.erfc(math.sqrt(x / 2.0)) if x > 0 else 1.0


def _subsets(items, size):
    from itertools import combinations
    return combinations(sorted(items), size) if len(items) >= size else []


def _recommend_by_lift(profile, rules_by_antecedent):
    """Rank unique consequents by their strongest matching rule's lift."""
    best_lift = {}
    for size in (2, 1):
        for combo in _subsets(profile, size):
            for rule in rules_by_antecedent.get(frozenset(combo), []):
                consequent = rule["consequent"]
                lift = rule["lift"]
                if (consequent not in profile
                        and lift > best_lift.get(consequent, -np.inf)):
                    best_lift[consequent] = lift
    return [consequent for consequent, _ in
            sorted(best_lift.items(), key=lambda pair: (-pair[1], pair[0]))]
