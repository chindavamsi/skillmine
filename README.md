# skillmine

Version: **1.1.0**.

Mining skill demand from an organisation's own requirement records, and ranking
people on demonstrated learning investment rather than on availability.

Two mature, interpretable techniques applied to workforce competency data, with
a synthetic corpus generator so both can be developed and benchmarked without
touching real HR data.

```bash
pip install numpy
python paper/reproduce.py      # ~20 seconds
python tests/test_reproducibility.py
```

## What is in it

| Module | What it does |
|---|---|
| `skillmine.corpus` | Generates a synthetic workforce corpus: requirement records (roles as skill sets, over quarters, with heavy-tailed skill popularity, latent competency clusters and per-cluster demand drift) and a matching employee corpus (per-skill learning recency, learning frequency, assessment scores) |
| `skillmine.apriori` | Apriori frequent-itemset mining and association-rule derivation with support, confidence and a strict lift screen. No mining library required |
| `skillmine.rfm` | The adapted RFM model: recency of relevant learning, capped frequency of engagement, and assessed mastery in place of monetary value, combined as a weighted mean over a required skill set |
| `skillmine.evaluate` | Four questions any adopter should be able to answer, and the code to answer them — see below |
| `skillmine.naming` | Readable labels for generated skill identifiers, for exposition |

## The four evaluation questions

Applying either technique to people raises the same four questions, whatever the
data. `skillmine.evaluate` implements them so they can be asked of any corpus.

- **`rule_grid`** — how does the rule base behave as support and confidence
  tighten? Candidate, retained and low-lift exclusion counts; lift distribution;
  and how many distinct skills can be recommended at all. The last of these is
  the one most often missed: a large rule base can still resolve to a handful of
  consequents.
- **`ranking_stability`** — does the ranking survive a different weighting
  judgement? Top-k persistence under perturbation of the component weights and
  of the recency half-life.
- **`baselines`** — does the composite score order people differently from each
  of its components used alone, and from a selection made with no reference to
  learning evidence at all? A ranking that reproduces one component is that
  component wearing a costume.
- **`holdout`** — does recommending by complementarity beat recommending by
  popularity? Mine on early periods, test on later ones, retain the maximum lift
  when multiple matching antecedents recommend the same consequent, and compare
  hit rates against a popularity baseline with a McNemar test.

## Association-rule screen

The paper operating point is support >= 0.002, confidence >= 0.30 and
**lift > 1.0**. `apriori.rules` and all paper-facing evaluation functions apply
that strict lift screen by default. Pass `min_lift=None` to `apriori.rules` only
when pre-screen candidates are needed for diagnostics. The result grid reports
both candidate and retained counts so exclusions can be audited directly.

## Using it on your own data

`corpus.Corpus` is a plain container. Supply your own requirements as a list of
`frozenset` skill identifiers with a parallel array of period indices, and your
own employee evidence as per-skill recency, frequency and mastery arrays, and
every function in `apriori`, `rfm` and `evaluate` works unchanged.

The two structural parameters of the generator — `CLUSTER_AFFINITY` and
`ZIPF_EXPONENT` in `corpus.py` — are stated with the reasoning behind their
values. They are what to vary first when asking how a finding would transfer.

## Provenance

This package accompanies a manuscript on a two-sided decision support system
for demand-aware competency development being prepared for the *Journal of
Decision Systems*. The manuscript's reported computational results use only
the deterministic synthetic workforce corpus in this repository.

`paper/reproduce.py` regenerates Tables 2, 4, 5, 6 and 7 of that paper from a
fixed seed; `tests/test_reproducibility.py` asserts the published figures still
come out of the code. No employee or organisational records are included in or
used by this reproducibility package; all generated results use the deterministic
synthetic workforce corpus.

**What the synthetic results do and do not establish.** The corpus is generated,
not observed. Its generative structure is known, so the rules recovered are
rules the generator planted; the absolute magnitudes of lift are properties of
the generator rather than of any organisation. What the results establish is
that the pipeline behaves as claimed — that it recovers structure where
structure exists, degrades predictably as thresholds tighten, and produces a
ranking driven by the underlying evidence rather than by a particular
parameterisation of it.

## Licence

MIT. If you use this in published work, please cite the paper and the software
(see `CITATION.cff`).

See `CHANGELOG.md` for release notes.
