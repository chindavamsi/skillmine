# Changelog

## 1.1.0 — 2026-08-30

- Behavioural change: enforce the documented association-rule screen of lift >
  1.0 in the rule grid, illustrative rules and temporal hold-out evaluation.
- Expose `min_lift` in the rule API. The default is 1.0; `None` explicitly
  disables the screen for pre-filter diagnostics or v1.0.0-compatible output.
- Report candidate, retained and excluded-low-lift counts in generated results.
- At the paper operating point, retain 1,383 of 1,650 candidates and exclude
  267 (16.2%) with lift <= 1.0.
- In temporal hold-out recommendations, aggregate duplicate consequents using
  the maximum lift across all matching antecedents before ranking.
- Regenerate the paper results and update reproducibility tests for the screened
  rule set.
- Correct the project homepage and clarify that package results use synthetic
  data only.

## 1.0.0 — 2026-08-29

- Initial public release.
