"""
Reproducibility guard.

Asserts that the published figures still come out of the code. If a change to
the generator or the mining silently moves a number, this fails.

    python -m pytest tests/ -q       (or simply: python tests/test_reproducibility.py)
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from skillmine import corpus, rfm, evaluate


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
    assert row["rules"] == 1650
    assert row["distinct_consequents"] == 43
    assert round(row["median_lift"], 2) == 1.58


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
    at3 = [h for h in hd if h[0] == 3][0]
    assert round(at3[1], 1) == 35.7              # complementarity hit rate
    assert round(at3[2], 1) == 29.1              # popularity baseline
    assert at3[7] < 0.001                        # McNemar p


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("PASS", name)
    print("\nAll reproducibility checks passed.")
