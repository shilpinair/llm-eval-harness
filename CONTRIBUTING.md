# Contributing

1. Open an issue describing the metric, system adapter, or dataset change.
2. Branch from `main`; keep changes focused.
3. Add or update tests — new metrics need a case that fails without them.
4. Run `python -m unittest discover -s tests` and the example regression
   gate (see README) before opening a PR.
5. PRs require green CI and code-owner approval. Disclose what an AI agent
   generated vs. what a human verified.

Reviewer checklist: metric definitions are documented and deterministic;
judge changes include calibration evidence; no secrets or real user data in
datasets or reports; schema changes keep legacy reports readable; baseline
report regenerated only with an explanation of why scores moved and, where
governance applies, a new approved baseline manifest.
