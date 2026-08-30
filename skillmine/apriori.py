"""
Apriori frequent-itemset mining and association-rule derivation.

Self-contained (numpy only) so the deposited bundle runs without a mining
library. Itemsets are capped at size 3 because rules are restricted to
single-skill consequents with antecedents of at most two skills, which is the
form intended for presentation in the proposed employee-facing interface.
"""
from itertools import combinations
from collections import defaultdict
import numpy as np

MAX_ITEMSET = 3


def frequent_itemsets(transactions, min_support):
    """Return {frozenset: support_count} for itemsets up to MAX_ITEMSET."""
    n = len(transactions)
    min_count = min_support * n

    counts = defaultdict(int)
    for t in transactions:
        for item in t:
            counts[frozenset((item,))] += 1
    freq = {k: v for k, v in counts.items() if v >= min_count}
    all_freq = dict(freq)

    k = 2
    while freq and k <= MAX_ITEMSET:
        prev = sorted(freq, key=lambda s: sorted(s))
        items = sorted({i for s in prev for i in s})
        prev_set = set(prev)

        candidates = set()
        for a, b in combinations(prev, 2):
            union = a | b
            if len(union) != k:
                continue
            if all(frozenset(sub) in prev_set for sub in combinations(union, k - 1)):
                candidates.add(union)

        counts = defaultdict(int)
        for t in transactions:
            if len(t) < k:
                continue
            present = [i for i in t if i in items]
            if len(present) < k:
                continue
            for combo in combinations(sorted(present), k):
                cs = frozenset(combo)
                if cs in candidates:
                    counts[cs] += 1

        freq = {c: v for c, v in counts.items() if v >= min_count}
        all_freq.update(freq)
        k += 1

    return all_freq


def rules(itemsets, n_transactions, min_confidence, min_lift=1.0):
    """Derive rules with single-item consequents.

    Rules must meet ``min_confidence`` and have lift strictly greater than
    ``min_lift``. Passing ``min_lift=None`` disables the lift screen, which is
    useful when reporting the number of pre-screen candidates.
    """
    n = n_transactions
    out = []
    for iset, count in itemsets.items():
        if len(iset) < 2:
            continue
        for consequent in iset:
            antecedent = iset - frozenset((consequent,))
            a_count = itemsets.get(antecedent)
            c_count = itemsets.get(frozenset((consequent,)))
            if not a_count or not c_count:
                continue
            confidence = count / a_count
            if confidence < min_confidence:
                continue
            support = count / n
            lift = confidence / (c_count / n)
            if min_lift is not None and lift <= min_lift:
                continue
            out.append({"antecedent": tuple(sorted(antecedent)),
                        "consequent": consequent,
                        "support": support,
                        "confidence": confidence,
                        "lift": lift})
    return out


def grid(transactions, supports, confidences, min_lift=1.0):
    """Rule-base characteristics across a support x confidence grid.

    Candidate counts are measured after the support and confidence screens but
    before the lift screen. ``rules`` and ``retained_rules`` both denote the
    post-lift count; the former is retained for compatibility with v1.0.0.
    """
    n = len(transactions)
    rows = []
    for s in supports:
        isets = frequent_itemsets(transactions, s)
        for c in confidences:
            candidates = rules(isets, n, c, min_lift=None)
            rs = rules(isets, n, c, min_lift=min_lift)
            excluded = len(candidates) - len(rs)
            lifts = np.array([r["lift"] for r in rs]) if rs else np.array([np.nan])
            rows.append({
                "min_support": s, "min_confidence": c,
                "min_lift": min_lift,
                "itemsets": len(isets),
                "candidate_rules": len(candidates),
                "rules": len(rs),
                "retained_rules": len(rs),
                "excluded_low_lift": excluded,
                "excluded_low_lift_pct": (excluded / len(candidates) * 100.0
                                           if candidates else 0.0),
                "median_lift": float(np.nanmedian(lifts)),
                "p90_lift": float(np.nanpercentile(lifts, 90)),
                "max_lift": float(np.nanmax(lifts)),
                "distinct_consequents": len({r["consequent"] for r in rs}),
                "distinct_antecedents": len({r["antecedent"] for r in rs}),
            })
    return rows
