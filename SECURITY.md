# Security Policy

Report vulnerabilities privately via this repository's GitHub Security tab
("Report a vulnerability"). Please do not open public issues for security
problems.

Notes for users:
- Zero runtime dependencies; the only network calls are the optional HTTP
  system adapter and HTTP judge, to endpoints you configure via environment
  variables.
- API keys (`LLM_EVAL_API_KEY`, `LLM_EVAL_JUDGE_API_KEY`) and the baseline
  signing key (`LLM_EVAL_BASELINE_KEY`) are read from the environment and
  are never written to reports. Do not put keys in dataset files or commit
  them.
- Example data is synthetic. Treat your own golden datasets and reports as
  production data: they often contain real user questions and answers.
  Use `--redact-answers` / `--redact` when retention policy requires
  pattern redaction before persistence, and see ARCHITECTURE.md for the
  threat model and its limits.
