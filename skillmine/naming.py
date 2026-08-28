"""
Readable labels for generated skill identifiers.

The corpus generator produces integer skill identifiers with no semantics. For
exposition, each latent competency cluster is given a competency-family name and
each skill within it an aspect, yielding 300 distinct labels. The labels carry no
information beyond cluster membership: they are a presentation device so that a
mined rule reads as a sentence rather than as a pair of integers. The mapping is
deterministic under the corpus seed and is written to results/skill_names.csv.
"""
FAMILIES = [
    "Java and middleware", "Python engineering", "Cloud platform", "DevOps and CI/CD",
    "Data engineering", "Machine learning", "Front-end engineering", "Mobile engineering",
    "Database administration", "Network engineering", "Cybersecurity", "Test automation",
    "Business analysis", "Agile delivery", "ERP functional", "Mainframe and legacy",
    "Integration and APIs", "Site reliability", "Product and UX", "Programme governance",
]
ASPECTS = [
    "fundamentals", "architecture", "automation", "security", "performance tuning",
    "migration", "monitoring", "testing", "integration", "governance",
    "cost optimisation", "troubleshooting", "deployment", "design patterns",
    "advanced practice",
]


def build(corpus_obj):
    """skill id -> label, assigned by cluster membership and within-cluster order."""
    names = {}
    for c, members in enumerate(corpus_obj.skill_cluster):
        family = FAMILIES[c % len(FAMILIES)]
        for i, s in enumerate(sorted(members)):
            names[s] = f"{family} {ASPECTS[i % len(ASPECTS)]}"
    return names
