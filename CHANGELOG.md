# Changelog

## 0.5.0 — final polish: redaction, schema, judge-in-run, ranking/budgets

- Report schema versioning (schema 1) with legacy schema-0 reports still
  comparable, ingestible, and exportable; future schemas refused. Dataset
  rows may declare `schema_version`.
- Report redaction (`--redact-answers` on run, `--redact` on ingest/export)
  for PII/secret patterns before persistence, with retention limits
  documented in ARCHITECTURE.md.
- Judge integrated into `llm-eval run`: advisory by default; `--judge-gate`
  requires promotion-ready calibration and is refused otherwise.
- Retrieval ranking metrics (MRR, recall@5, nDCG@5, graded relevance),
  provider-reported token usage with separate input/output pricing, and
  latency/cost/token budget gates in `compare`.
- Architecture/threat-model documentation; security, contributing, and
  package metadata refreshed.

## 0.4.0 — P2-lite platform core and eval breadth

- SQLite trend store with idempotent report ingest and trend queries by
  system, team, environment, model, prompt, and dataset fingerprint.
- Report exports for CI and experiment trackers: JSONL, CSV, JUnit XML,
  and generic tracker JSON (params/metrics/tags), with no vendor SDKs.
- Tag and language slice regression gates with minimum-case and
  paired-bootstrap significance rules.
- Baseline governance manifests binding report/dataset hashes, approver,
  reason, and expiry; optional HMAC-SHA256 signing via
  `LLM_EVAL_BASELINE_KEY`, with unsigned manifests explicitly labeled.
- Multi-turn conversation evaluation (per-turn correctness/faithfulness,
  retention, abstention, final outcome) and agent-trajectory evaluation
  (expected/forbidden tools, ordering, loops, step/cost budgets, goal
  completion, safety findings).
- Deterministic safety pack in every run: PII/secret leakage, prompt
  disclosure, configured forbidden content, safety pass-rate gating, and
  slice-disparity auditing.
- Multilingual support for English, Spanish, French, German, Portuguese,
  and Hindi: Unicode tokenization, localized abstention, language slices,
  and lint warnings for uncalibrated languages.

## 0.3.0 — judge calibration, provenance, dataset governance

- Judge layer (`lexical`, `http` LLM-as-judge) with calibration against
  human labels: accuracy, unfaithful precision/recall, Cohen's kappa,
  false-pass/false-block listing, and a promotion bar (kappa >= 0.6 and
  unfaithful recall >= 0.8) before a judge may gate. The lexical judge
  scores kappa 0.17 on the committed calibration set — advisory only,
  by measurement.
- Run provenance in every report: harness version, system, model,
  prompt version, git commit, workers, pricing.
- Dataset governance lint (`llm-eval lint`): PII patterns, duplicate
  questions, impossible must_include facts, missing tags/relevant docs,
  ownership and review-by staleness.

## 0.2.0 — production hardening

- Dataset fingerprint (SHA-256) bound into every report; `compare`
  refuses cross-dataset comparisons unless explicitly allowed.
- Slice reporting by tag in summary and Markdown report.
- Paired-bootstrap significance in the regression gate: regressions beyond
  tolerance fail only when the 95% CI excludes zero, else warn.
- Retrieval metrics: context precision/recall against `relevant_doc_ids`.
- Hardened HTTP adapter: retries with exponential backoff on 429/5xx and
  network errors (no retry on other 4xx), per-case timeout, concurrent
  evaluation via `--workers`.

## 0.1.0

- Golden-dataset loader with validation (duplicate IDs, missing fields).
- Deterministic metrics: faithfulness with unsupported-claim listing,
  relevance, correctness, abstention accuracy, citation validity,
  hallucination rate, latency p50/p95, token/cost estimates.
- Reference systems: grounded extractive baseline, hallucinating and
  verbose variants for regression demonstration, OpenAI-compatible HTTP
  adapter.
- Regression gate (`llm-eval compare`) with per-metric tolerances, wired
  into CI against a committed baseline report.
