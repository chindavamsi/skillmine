"""
Synthetic workforce corpus generator.

Produces a requirement corpus (roles defined as skill sets, over time) and a
matching employee corpus (per-skill learning recency, learning frequency and
assessment scores). Useful for developing and benchmarking skill-demand mining
and candidate-ranking methods without touching real HR data.

Defaults reproduce the corpus used in the accompanying paper:
  - 9,996 requirement records over 12 quarters
  - a taxonomy of 300 skills
  - a mean of 5.56 skills per requirement
  - heavy-tailed skill popularity
  - latent competency clusters producing realistic co-occurrence structure
  - per-cluster demand drift across quarters (some clusters rise, some fall)
  - 10,000 employee records carrying, per skill, learning recency, learning
    frequency and an assessment score

Deterministic under a fixed seed. numpy only.
"""
import numpy as np

N_REQUIREMENTS = 9996
N_SKILLS       = 300
N_QUARTERS     = 12
MEAN_SKILLS    = 5.58   # Poisson target; realised mean is reported by the run
N_CLUSTERS     = 20
N_EMPLOYEES    = 10000
SEED           = 20260829

# Two structural parameters, stated here because they govern the co-occurrence
# structure the mining recovers and should be inspected rather than buried.
#
# CLUSTER_AFFINITY: the probability that a skill added to a requirement is drawn
#   from that requirement's primary competency cluster rather than from the
#   taxonomy at large. Set at 0.55 because IT services requirements are
#   family-centred but not family-pure: a backend role asks for Java and Spring
#   alongside SQL, Agile delivery and a cloud platform, which sit in different
#   families. Values near 1.0 produce an unrealistically clean block structure
#   and correspondingly inflated lift.
# ZIPF_EXPONENT: the exponent of the heavy-tailed skill popularity distribution
#   over the whole taxonomy. Set at 1.1 so that a small number of skills appear
#   in a large share of requirements, as ubiquitous skills do in practice.
CLUSTER_AFFINITY = 0.55
ZIPF_EXPONENT    = 1.1


class Corpus:
    def __init__(self, requirements, quarters, employees, skill_cluster,
                 cluster_of_skill, skill_popularity):
        self.requirements     = requirements      # list[frozenset[int]]
        self.quarters         = quarters          # np.ndarray[int]  (0..11)
        self.employees        = employees         # dict: recency/frequency/mastery/evidence
        self.skill_cluster    = skill_cluster     # list[list[int]] cluster -> skills
        self.cluster_of_skill = cluster_of_skill  # np.ndarray[int]
        self.skill_popularity = skill_popularity


def build(seed: int = SEED) -> Corpus:
    rng = np.random.default_rng(seed)

    # ---- taxonomy: 300 skills partitioned into 20 latent competency clusters ----
    perm = rng.permutation(N_SKILLS)
    skill_cluster = [sorted(perm[i::N_CLUSTERS].tolist()) for i in range(N_CLUSTERS)]
    cluster_of_skill = np.empty(N_SKILLS, dtype=int)
    for c, members in enumerate(skill_cluster):
        for s in members:
            cluster_of_skill[s] = c

    # ---- heavy-tailed popularity over the whole taxonomy (Zipf-like) ----
    popularity_rank = rng.permutation(N_SKILLS)
    skill_popularity = 1.0 / (popularity_rank + 1.0) ** ZIPF_EXPONENT
    global_p = skill_popularity / skill_popularity.sum()

    # ---- cluster demand: heavy-tailed base share, with per-cluster drift ----
    base = 1.0 / np.arange(1, N_CLUSTERS + 1) ** 0.9
    base = base[rng.permutation(N_CLUSTERS)]
    drift = rng.uniform(-0.06, 0.06, N_CLUSTERS)          # per-quarter log drift
    cluster_share = np.empty((N_QUARTERS, N_CLUSTERS))
    for q in range(N_QUARTERS):
        w = base * np.exp(drift * q)
        cluster_share[q] = w / w.sum()

    # ---- requirements ----
    per_quarter = np.full(N_QUARTERS, N_REQUIREMENTS // N_QUARTERS)
    per_quarter[: N_REQUIREMENTS % N_QUARTERS] += 1

    requirements, quarters = [], []
    for q in range(N_QUARTERS):
        for _ in range(per_quarter[q]):
            k = max(2, min(12, int(rng.poisson(MEAN_SKILLS - 2)) + 2))
            primary = rng.choice(N_CLUSTERS, p=cluster_share[q])
            picked = set()
            while len(picked) < k:
                if rng.random() < CLUSTER_AFFINITY:
                    members = skill_cluster[primary]
                    w = skill_popularity[members]
                    picked.add(int(rng.choice(members, p=w / w.sum())))
                else:
                    picked.add(int(rng.choice(N_SKILLS, p=global_p)))
            requirements.append(frozenset(picked))
            quarters.append(q)

    # ---- employees ----
    # Each employee has evidence in ~18 skills concentrated in one or two clusters,
    # which is what produces a realistic candidate pool per requirement.
    ev_skills, recency, frequency, mastery = [], [], [], []
    for _ in range(N_EMPLOYEES):
        home = rng.choice(N_CLUSTERS)
        n_ev = max(4, int(rng.normal(18, 6)))
        picked = set()
        while len(picked) < n_ev:
            c = home if rng.random() < 0.70 else rng.integers(N_CLUSTERS)
            members = skill_cluster[c]
            w = skill_popularity[members]
            picked.add(int(rng.choice(members, p=w / w.sum())))
        picked = sorted(picked)
        ev_skills.append(np.array(picked, dtype=np.int32))
        recency.append(rng.integers(1, 900, len(picked)).astype(np.float64))          # days
        frequency.append(rng.geometric(0.45, len(picked)).astype(np.float64))         # engagements
        mastery.append(np.clip(rng.normal(62, 17, len(picked)), 0, 100))              # percent

    employees = {"skills": ev_skills, "recency": recency,
                 "frequency": frequency, "mastery": mastery}

    return Corpus(requirements, np.array(quarters), employees,
                  skill_cluster, cluster_of_skill, skill_popularity)


if __name__ == "__main__":
    c = build()
    sizes = np.array([len(r) for r in c.requirements])
    cov = np.array([len(s) for s in c.employees["skills"]])
    print(f"requirements      {len(c.requirements):,}")
    print(f"skills            {N_SKILLS}")
    print(f"quarters          {N_QUARTERS}")
    print(f"mean skills/req   {sizes.mean():.2f}")
    print(f"mean evidence/emp {cov.mean():.1f}")
