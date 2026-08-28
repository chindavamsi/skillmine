"""
skillmine — mining skill demand and ranking people on demonstrated learning.

Two interpretable techniques, applied to workforce competency data:

  * association rule mining over requirement records, treating each requirement's
    skill set as a transaction basket, to find which skills an organisation
    demands together;
  * an adapted recency-frequency-monetary model in which assessed mastery
    replaces monetary value, to rank candidates by demonstrated learning
    investment in a required skill set.

Plus a synthetic corpus generator, so both can be developed and benchmarked
without real HR data, and an evaluation harness covering threshold sensitivity,
ranking stability, component baselines and temporal hold-out.
"""
from . import corpus, apriori, rfm, evaluate, naming

__version__ = "1.0.0"
__all__ = ["corpus", "apriori", "rfm", "evaluate", "naming"]
