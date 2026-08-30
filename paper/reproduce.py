"""
Reproduces every quantitative result in Section 6.2 of the accompanying paper.

    python paper/reproduce.py

Deterministic. Writes results/results.json and results/skill_names.csv.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from skillmine import corpus, rfm, evaluate, naming

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RNG_SAMPLE, N_REQ_SAMPLE = 7, 200


def main():
    os.makedirs(OUT, exist_ok=True)
    c = corpus.build()
    raw_r, raw_f, raw_m, has = rfm.build_matrices(c, corpus.N_SKILLS)
    R, F, M = rfm.components(raw_r, raw_f, raw_m, has)

    rng = np.random.default_rng(RNG_SAMPLE)
    reqs = [c.requirements[i] for i in
            rng.choice(len(c.requirements), N_REQ_SAMPLE, replace=False)]

    sizes = np.array([len(r) for r in c.requirements])
    print(f"\nCORPUS  {len(c.requirements):,} requirements · {corpus.N_SKILLS} skills · "
          f"{corpus.N_QUARTERS} quarters · mean {sizes.mean():.2f} skills/requirement · "
          f"{corpus.N_EMPLOYEES:,} employees · seed {corpus.SEED}")

    grid = evaluate.rule_grid(c)
    print("\nTABLE 4  Rule base as a function of support and confidence thresholds")
    print(f"{'sup':>7}{'conf':>6}{'itemsets':>10}{'candidate':>11}{'retained':>10}"
          f"{'excluded':>10}{'consq':>7}{'medLift':>9}{'max':>8}")
    for r in grid:
        print(f"{r['min_support']:>7.3f}{r['min_confidence']:>6.1f}{r['itemsets']:>10,}"
              f"{r['candidate_rules']:>11,}{r['retained_rules']:>10,}"
              f"{r['excluded_low_lift']:>10,}{r['distinct_consequents']:>7}"
              f"{r['median_lift']:>9.2f}{r['max_lift']:>8.2f}")

    operating_point = next(r for r in grid
                           if r["min_support"] == evaluate.OP_SUPPORT
                           and r["min_confidence"] == evaluate.OP_CONFIDENCE)

    picks, n_rules = evaluate.illustrative_rules(c)
    names = naming.build(c)
    with open(os.path.join(OUT, "skill_names.csv"), "w") as fh:
        fh.write("skill_id,cluster,label\n")
        for s in range(corpus.N_SKILLS):
            fh.write(f'{s},{c.cluster_of_skill[s]},"{names[s]}"\n')
    print(f"\nTABLE 2  Five retained synthetic rules at sigma={evaluate.OP_SUPPORT}, "
          f"gamma={evaluate.OP_CONFIDENCE}, lift>{evaluate.OP_MIN_LIFT} "
          f"(of {n_rules:,} retained)")
    for r in picks:
        print("   " + " + ".join(names[s] for s in r["antecedent"]))
        print(f"      => {names[r['consequent']]}   |  supp {r['support']:.4f}"
              f"  conf {r['confidence']:.2f}  lift {r['lift']:.2f}")

    st = evaluate.ranking_stability(R, F, M, has, raw_r, reqs)
    print(f"\nTABLE 5  Ranking stability (top-{evaluate.TOP_K}, {N_REQ_SAMPLE} requirements)")
    print(f"   weight vectors spanning 0.20-0.50 : mean {st['weight_mean']:.1f}%  SD {st['weight_sd']:.1f}")
    print(f"   recency half-life 90-365 days     : mean {st['half_life_mean']:.1f}%  SD {st['half_life_sd']:.1f}")

    rows, pool = evaluate.baselines(R, F, M, has, reqs)
    print("\nTABLE 6  Composite against component-only and status-quo baselines")
    print(f"   mean candidates carrying evidence: {pool:,.0f} of {corpus.N_EMPLOYEES:,}")
    print(f"   {'comparison ranking':<46}{'top-20 overlap':>16}{'SD':>7}{'Spearman':>10}")
    for name, mean, sd, rho in rows:
        print(f"   {name:<46}{mean:>15.1f}%{sd:>7.1f}{rho:>10.2f}")

    hd = evaluate.holdout(c)
    print("\nTABLE 7  Temporal hold-out: rules mined on Q1-Q8, tested on Q9-Q12")
    print(f"   {'k':>3}{'complementarity':>17}{'popularity':>13}{'margin':>9}{'chi2':>8}{'p':>11}{'n':>8}")
    for k, rule, pop, n, b01, c10, chi2, p in hd:
        print(f"   {k:>3}{rule:>16.1f}%{pop:>12.1f}%{rule-pop:>+8.1f}{chi2:>8.1f}{p:>11.2e}{n:>8,}")

    json.dump({"rule_filter": {
                   "criterion": "lift > min_lift",
                   "min_lift": evaluate.OP_MIN_LIFT,
                   "min_support": evaluate.OP_SUPPORT,
                   "min_confidence": evaluate.OP_CONFIDENCE,
                   "candidate_rules": operating_point["candidate_rules"],
                   "retained_rules": operating_point["retained_rules"],
                   "excluded_low_lift": operating_point["excluded_low_lift"],
                   "excluded_low_lift_pct": operating_point["excluded_low_lift_pct"],
               },
               "grid": grid, "stability": st,
               "baselines": [{"ranking": n, "overlap": m, "sd": s, "spearman": r} for n, m, s, r in rows],
               "candidate_pool_mean": pool,
               "holdout": [{"k": k, "rule_hit_rate": a, "popularity_hit_rate": b, "n": n,
                            "rule_only": b01, "pop_only": c10, "mcnemar_chi2": x, "p": p}
                           for k, a, b, n, b01, c10, x, p in hd],
               "illustrative_rules": picks},
              open(os.path.join(OUT, "results.json"), "w"), indent=2, default=str)
    print("\nwritten -> paper/results/results.json")


if __name__ == "__main__":
    main()
