# Architecture and threat model

## Shape

`llm-eval-harness` is a zero-runtime-dependency Python CLI. Datasets,
reports, calibration sets, conversation cases, and trajectories are plain
JSON/JSONL files designed to live in version control. The trend store is a
single SQLite file. The only network calls are to endpoints the operator
configures: the optional HTTP system under test and the optional HTTP judge.

```mermaid
flowchart LR
    D[Golden dataset<br/>schema-versioned JSONL] --> R[Runner]
    S[System under test<br/>reference or HTTP] --> R
    J[Judge<br/>advisory or calibrated-gated] --> R
    R --> M[Deterministic metrics<br/>quality · retrieval · safety · cost]
    M --> P[Report<br/>schema v1 · provenance · optional redaction]
    P --> G[Regression gate<br/>aggregate · slices · budgets · baseline manifest]
    P --> T[SQLite trend store]
    P --> E[Exports<br/>JSONL · CSV · JUnit · tracker JSON]
```

## Trust boundaries

- **Dataset authors** are trusted to label cases, but not assumed careful:
  lint checks PII patterns, impossible facts, duplicates, ownership, and
  staleness before data is committed.
- **Systems under test and judges** are untrusted producers of text. Their
  output is scored, safety-checked, and optionally redacted before
  persistence; it is never executed.
- **Baselines** are approval artifacts. A manifest binds the report hash,
  dataset fingerprint, approver, reason, and expiry; HMAC signing is
  available when `LLM_EVAL_BASELINE_KEY` is configured. An unsigned
  manifest is tamper-evident only if stored/reviewed separately.
- **Operators** control endpoints and credentials through environment
  variables. API keys and signing keys are never written to reports.

## Data handling

Golden datasets and reports should be treated as production data. Reports
contain answers verbatim by default because failing-case review needs them;
use `--redact-answers` on `run`, or `--redact` on `ingest`/`export`, when
retention policy requires pattern redaction of emails, phone numbers,
SSN/card-like numbers, API keys, bearer tokens, and password assignments.
Redaction is a retention control, not a guarantee: free-text names,
addresses, and context-specific identifiers can survive it. Access control,
encryption at rest, retention periods, and deletion remain the deploying
organization's responsibility; the local SQLite store provides none of them.

## Known limits

- Lexical metrics gate relative regressions; absolute semantic judgment
  requires a judge calibrated against human labels, and the harness refuses
  judge gating below the promotion bar.
- Deterministic safety checks are high-precision guardrails, not a
  toxicity/bias classifier.
- This is a pilot platform core, not a hosted multi-tenant service: no
  SSO/RBAC, tenant isolation, audit retention, HA, or support SLOs.
