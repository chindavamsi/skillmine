"""
Reproducibility guard.

Asserts that the published figures still come out of the code. If a change to
the generator or the mining silently moves a number, this fails.

    python -m pytest tests/ -q       (or simply: python tests/test_reproducibility.py)
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from skillmine import apriori, corpus, rfm, evaluate


def test_corpus_matches_published_parameters():
    c = corpus.build()
    assert len(c.requirements) == 9996
    assert corpus.N_SKILLS == 300
    assert corpus.N_QUARTERS == 12
    assert round(float(np.mean([len(r) for r in c.requirements])), 2) == 5.57


def test_rule_grid_matches_table_4():
    c = corpus.build()
    row = evaluate.rule_grid(c, supports=[0.002], confidences=[0.3])[0]
    assert row["itemsets"] == 2612
    assert row["candidate_rules"] == 1650
    assert row["rules"] == 1383
    assert row["retained_rules"] == 1383
    assert row["excluded_low_lift"] == 267
    assert round(row["excluded_low_lift_pct"], 1) == 16.2
    assert row["distinct_consequents"] == 43
    assert row["distinct_antecedents"] == 877
    assert round(row["median_lift"], 2) == 3.91


def test_rule_lift_screen_is_strict_and_can_be_disabled():
    itemsets = {
        frozenset((0,)): 50,
        frozenset((1,)): 50,
        frozenset((2,)): 20,
        frozenset((0, 1)): 20,  # lift 0.8 in either direction
        frozenset((0, 2)): 15,  # lift 1.5 in either direction
    }
    candidates = apriori.rules(itemsets, 100, min_confidence=0.3,
                               min_lift=None)
    retained = apriori.rules(itemsets, 100, min_confidence=0.3)
    stricter = apriori.rules(itemsets, 100, min_confidence=0.3,
                             min_lift=1.5)

    assert len(candidates) == 4
    assert len(retained) == 2
    assert all(r["lift"] > 1.0 for r in retained)
    assert stricter == []  # the comparison is strict: lift must be > threshold


def test_ranking_results_match_tables_5_and_6():
    c = corpus.build()
    raw_r, raw_f, raw_m, has = rfm.build_matrices(c, corpus.N_SKILLS)
    R, F, M = rfm.components(raw_r, raw_f, raw_m, has)
    rng = np.random.default_rng(7)
    reqs = [c.requirements[i] for i in rng.choice(len(c.requirements), 200, replace=False)]

    st = evaluate.ranking_stability(R, F, M, has, raw_r, reqs)
    assert round(st["weight_mean"], 1) == 76.0
    assert round(st["half_life_mean"], 1) == 90.0

    rows, pool = evaluate.baselines(R, F, M, has, reqs)
    assert round(rows[0][1], 1) == 41.6          # mastery-only top-20 overlap
    assert round(pool) == 5892


def test_holdout_matches_table_7():
    hd = evaluate.holdout(corpus.build())
    at1 = [h for h in hd if h[0] == 1][0]
    at3 = [h for h in hd if h[0] == 3][0]
    at5 = [h for h in hd if h[0] == 5][0]
    assert round(at1[1], 1) == 18.4
    assert at1[4:6] == (460, 405)
    assert np.isclose(at1[7], 0.06634951053239195)
    assert round(at3[1], 1) == 35.6              # complementarity hit rate
    assert round(at3[2], 1) == 29.1              # popularity baseline
    assert at3[4:6] == (578, 368)
    assert np.isclose(at3[7], 1.0818028362772848e-11)
    assert round(at5[1], 1) == 39.9
    assert round(at5[2], 1) == 37.5
    assert at5[4:6] == (476, 398)
    assert np.isclose(at5[7], 0.009199127826148686)


def test_holdout_keeps_maximum_lift_for_duplicate_consequents():
    profile = {0, 1, 2}
    rules_by_antecedent = {
        frozenset((0, 1)): [
            {"consequent": 4, "lift": 2.0},
            {"consequent": 3, "lift": 3.0},
        ],
        frozenset((0, 2)): [
            {"consequent": 4, "lift": 5.0},
        ],
    }

    assert evaluate._recommend_by_lift(profile, rules_by_antecedent) == [4, 3]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("PASS", name)
    print("\nAll reproducibility checks passed.")
