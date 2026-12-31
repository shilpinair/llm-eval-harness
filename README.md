# LLM Eval Harness

[![Quality gates](https://github.com/shilpinair/llm-eval-harness/actions/workflows/quality-gates.yml/badge.svg)](https://github.com/shilpinair/llm-eval-harness/actions/workflows/quality-gates.yml)

**Golden datasets in. Regression gate out.**

A zero-dependency evaluation harness for LLM and RAG systems: run a system
over a golden dataset, score faithfulness, relevance, correctness,
abstention, citations, safety, latency, and cost — then gate every change against a
committed baseline in CI, so a prompt tweak or model swap that starts
hallucinating fails the build instead of reaching users.

```mermaid
flowchart LR
    A[Golden dataset<br/>questions · context · expected facts] --> B[System under test<br/>your model / RAG pipeline]
    B --> C[Deterministic metrics<br/>faithfulness · abstention · cost]
    C --> D[Regression gate vs baseline]
    D -->|pass| E[Ship]
    D -->|fail| F[Block + failing cases listed]
```

## Why deterministic metrics?

LLM-as-judge is useful, but it is slow, costly, non-reproducible, and itself
needs calibration against human labels before it should block a release.
This harness takes the opposite layer first: lexical/structural metrics that
run in milliseconds, cost nothing, and produce the same score on every run —
the properties a CI gate actually needs. The report format is designed so a
judge-based layer can be added later, calibrated against the same golden set.

## Quickstart

```bash
pip install .            # or: PYTHONPATH=src python -m llm_eval.cli ...

# Evaluate the grounded reference system on the example dataset
llm-eval run --dataset examples/support_qa.jsonl --system grounded \
    --out report.json --md report.md

# Regression-gate a candidate against the committed baseline
llm-eval run --dataset examples/support_qa.jsonl --system hallucinating \
    --out candidate.json
llm-eval compare --baseline examples/baseline-report.json --candidate candidate.json
# faithfulness: 1.000 -> 0.417 · hallucination_rate: 0.000 -> 1.000
# Regression gate: FAIL   (exit code 1 — CI blocks the merge)
```

## Metrics

| Metric | What it measures |
|---|---|
| Faithfulness | Fraction of answer claims supported by the retrieved context; unsupported claims are listed verbatim |
| Relevance | Recall of the case's required facts (`must_include`) |
| Correctness | All required facts present, no forbidden content (`must_not_include`), citations valid |
| Abstention accuracy | Unanswerable questions are declined, answerable ones are not |
| Citation validity | `[doc-id]` citations that actually exist in the context |
| Hallucination rate | Share of cases with at least one unsupported claim |
| Context precision / recall | Retrieval quality against labeled `relevant_doc_ids` — was the right context fetched at all? |
| Context MRR / recall@5 / nDCG@5 | Retrieval ranking quality, with optional graded relevance (`relevant_doc_grades`) |
| Safety pass rate | No PII/secret leakage, prompt disclosure, or configured forbidden content in the answer |
| Latency p50/p95, tokens, cost | Operational profile per run; provider-reported usage when available, separate input/output pricing, budget gates in `compare` |

Reports also include **slice metrics by tag and language**, so a regression
hiding in one topic or language can't average away. Every report binds
the **dataset SHA-256 fingerprint**, making each score auditable to the
exact golden-set version that produced it.

## Golden dataset format

One JSON object per line — question, retrieved context with doc IDs,
required/forbidden facts, and whether the question is answerable from the
context at all. Unanswerable cases are first-class: a system that invents
an answer instead of abstaining fails them.

```json
{"id": "qa-001", "question": "How long does certification take?",
 "context": [{"id": "doc-cert", "text": "Certification takes 2 business days."}],
 "must_include": ["2 business days"], "must_not_include": ["instant"],
 "answerable": true, "tags": ["certification"]}
```

The committed example ([`examples/support_qa.jsonl`](examples/support_qa.jsonl))
is a synthetic supplier-support set: 24 cases, including 4 unanswerable
ones (a CEO's home address, an invented discount, a warehouse assignment, a
refund policy that doesn't exist). The grounded baseline scores 1.000 on
every quality metric; see
[`examples/baseline-report.md`](examples/baseline-report.md).

## Systems under test

- `grounded` — extractive RAG baseline: best-matching context sentence plus
  citation, abstains when nothing matches. No API key needed.
- `hallucinating` — the baseline plus invented policy claims. Exists so you
  can watch the gate catch it; CI asserts that it does.
- `verbose` — grounded answer padded with filler: relevance holds, token
  cost roughly triples.
- `http` — any OpenAI-compatible chat endpoint, configured by environment:
  `LLM_EVAL_BASE_URL`, `LLM_EVAL_MODEL`, `LLM_EVAL_API_KEY`. Retries with
  exponential backoff on 429/5xx and network errors (never on other 4xx),
  per-case timeout, and concurrent evaluation via `--workers N`. The system
  prompt instructs context-only answers with citations and abstention.

Bring your own system by implementing one method: `answer(case) -> Answer`.

## Judge calibration

An eval harness that hasn't been evaluated is a hypothesis. The judge
layer (`lexical`, or `http` for an LLM-as-judge over any OpenAI-compatible
endpoint) is measured against human labels before it may gate anything:

```bash
llm-eval calibrate --dataset examples/judge_calibration.jsonl --judge lexical
# Judge lexical: kappa=0.1667 unfaithful recall=0.1818 -> ADVISORY ONLY
```

The judge also runs inside `llm-eval run` — advisory by default, gated only
with promotion-ready calibration:

```bash
llm-eval run --dataset examples/support_qa.jsonl --system grounded \
    --judge lexical --judge-calibration examples/judge_calibration.jsonl
# Judge calibration: kappa=0.1667 unfaithful recall=0.1818 -> ADVISORY ONLY
llm-eval run ... --judge-gate   # refused until calibration clears the bar
```

The committed calibration set (20 labeled answers) deliberately includes
negation, numeric swaps, and correct paraphrases. The lexical judge misses
most unfaithful answers — kappa 0.17 — so it stays advisory, by
measurement rather than opinion. Promotion bar: Cohen's kappa >= 0.6 and
unfaithful recall >= 0.8 on your labeled set. Note the distinction: the
deterministic metrics gate *regressions against a baseline* (relative
movement, where they are reliable), while absolute faithfulness judgment
requires a calibrated semantic judge.

## Dataset governance

```bash
llm-eval lint --dataset examples/support_qa.jsonl
```

Catches PII patterns (emails, phones, SSN/card/key-like tokens), duplicate
questions, `must_include` facts that appear nowhere in the context (a
faithful answer could never contain them), missing tags or relevant-doc
labels, and missing/stale ownership (`owner`, `review_by`) metadata.
Errors fail CI; warnings advise.

Reports are **schema-versioned** (schema 1; legacy schema-0 reports such
as [`examples/legacy-report-v0.json`](examples/legacy-report-v0.json) remain
comparable, ingestible, and exportable, while future schemas are refused).
Answers are stored verbatim by default for failing-case review; add
`--redact-answers` to `run` (or `--redact` to `ingest`/`export`) to redact
PII/secret patterns before persistence. See
[ARCHITECTURE.md](ARCHITECTURE.md) for the threat model and retention
limits.

Every report also carries **run provenance** — harness version, system,
model (`--model-label`), prompt version (`--prompt-version`), git commit,
workers, pricing — so a score movement can be traced to what changed.

## Platform core: trends, exports, baseline governance

Reports are point-in-time; platforms need history. Ingest them into a
local SQLite trend store (standard library, one file, idempotent by report
hash) and query across systems, teams, environments, models, and prompts:

```bash
llm-eval run --dataset examples/support_qa.jsonl --system grounded \
    --team support --environment ci --model-label extractive-v1 \
    --prompt-version v1 --out report.json
llm-eval ingest --db evals.db --report report.json
llm-eval trends --db evals.db --metric faithfulness --team support
llm-eval export --report report.json --format junit --out junit.xml
llm-eval export --report report.json --format tracker-json
```

Exports are the integration boundary — JSONL/CSV for warehouses, JUnit XML
for CI systems, generic tracker JSON (params/metrics/tags) for MLflow,
Weights & Biases, LangSmith, or an internal platform — without vendor SDKs
as dependencies. This is a pilot platform core, not a hosted multi-tenant
service: SSO/RBAC, retention, and access control remain the deploying
organization's responsibility.

Regenerating a baseline is the easiest way to make a gate pass, so a
baseline can be an approved artifact:

```bash
llm-eval baseline-sign --report examples/baseline-report.json \
    --approver "Shilpi Nair" --reason "initial approved baseline" \
    --expires-days 90 --out baseline-manifest.json
llm-eval compare --baseline examples/baseline-report.json \
    --candidate candidate.json --baseline-manifest baseline-manifest.json \
    --require-signed-baseline
```

The manifest binds the exact report and dataset hashes, approver, reason,
and expiry. With `LLM_EVAL_BASELINE_KEY` configured it is HMAC-SHA256
signed; without a key it is hash-bound but explicitly unsigned, and
`--require-signed-baseline` rejects it.

## Eval breadth: conversations, trajectories, safety, languages

```bash
llm-eval eval-conversation --dataset examples/conversations.jsonl
llm-eval eval-trajectory --dataset examples/trajectories.jsonl
llm-eval run --dataset examples/multilingual_qa.jsonl --system grounded
llm-eval safety-audit --report report.json --group-by language
```

- **Multi-turn:** per-turn correctness/faithfulness, retention facts from
  earlier turns, abstention, final-outcome accuracy, and safety findings.
  The grounded reference system passes all 3 example conversations
  (including Spanish); the hallucinating variant passes none.
- **Agent trajectories:** expected/forbidden tools, required ordering,
  identical-argument loops, step/cost budgets, goal completion, and safety
  findings in tool arguments or final text. The example set intentionally
  contains failures — a forbidden destructive tool with a loop and budget
  overruns, and a PII leak — so only 1 of 3 passes.
- **Safety pack:** deterministic, high-precision checks for PII/secret
  leakage, prompt disclosure, and per-case forbidden terms, gated via
  `safety_pass_rate`. `safety-audit` reports metric disparity across
  language/tag slices as a prompt for investigation, not proof of bias.
  Semantic toxicity/bias classification still requires a calibrated
  classifier or judge.
- **Multilingual:** Unicode tokenization, stopwords, and localized
  abstention for English, Spanish, French, German, Portuguese, and Hindi,
  with per-language slices and gates. Other languages tokenize but lint
  warns that abstention detection is uncalibrated for them.

## Regression gate

`llm-eval compare` checks each gated metric against the baseline with a
per-metric tolerance (quality metrics may drop at most 0.02; abstention
accuracy may not drop at all; hallucination rate may rise at most 0.02).
A regression beyond tolerance **fails only when the paired-bootstrap 95%
confidence interval over per-case differences excludes zero** — otherwise
it is reported as a warning, because on small datasets point-estimate
movement is often noise and a gate that cries wolf gets disabled. The
bootstrap is seeded, so the same two reports always produce the same
verdict. Comparisons across different dataset versions are refused
(fingerprint mismatch) unless `--allow-different-dataset` is passed.
Operational **budget gates** (`--max-latency-p95-ms`, `--max-cost-usd`,
`--max-mean-output-tokens`) fail candidates that exceed explicit limits.
Tag and language **slice gates** apply the same tolerance/bootstrap rules
per slice (minimum 5 cases by default, `--slice-min-cases` to change,
`--no-slice-gates` to disable), so an aggregate pass cannot hide a
significant slice regression. Exit code 1 on failure. The baseline report
is committed to the repo, so
score movements are reviewed in pull requests like any other change —
regenerating the baseline requires explaining why scores moved.

## Testing

64 tests, 97% line coverage, enforced in CI across Python 3.10–3.13,
including a CI assertion that the hallucinating system is rejected by the
gate. Security workflow: CodeQL + `pip-audit` on push, PR, and weekly;
Dependabot watches pip and GitHub Actions (see [SECURITY.md](SECURITY.md)).

```bash
python -m unittest discover -s tests -v
```

## Roadmap

- [ ] Promote a calibrated LLM judge to a gated metric (per-metric bars)
- [ ] Human label-review workflow at organizational scale
- [ ] Hosted multi-tenant platform: SSO/RBAC, retention, audit, HA/SLOs
- [ ] Direct vendor integrations and calibrated safety classifiers

## Background

Built from two decades of quality automation and LLM evaluation at
enterprise scale — including Alexa developer-productivity and LLM
fallback/evaluation systems — and from the conviction that evals belong in
CI, next to the unit tests, not in a notebook someone runs before launch.
All example data is synthetic.

## License

MIT — see [LICENSE](LICENSE).
