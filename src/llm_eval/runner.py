"""Run a system over a golden dataset; compare runs as a regression gate."""

from __future__ import annotations

import os
import random
import subprocess
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from .dataset import Case, dataset_fingerprint
from .metrics import (citation_validity, correctness, estimate_tokens,
                      faithfulness, is_abstention, relevance,
                      retrieval_ranking)
from .redaction import redact_text
from .safety import check_safety
from .schema import REPORT_SCHEMA_VERSION, SchemaError, validate_report_schema


@dataclass
class CaseResult:
    id: str
    answer: str
    faithfulness: float
    relevance: float
    correct: bool
    abstained: bool
    abstention_correct: bool
    citation_validity: float
    latency_ms: float
    output_tokens: int
    tags: list[str] = field(default_factory=list)
    language: str = "en"
    safety_pass: bool = True
    safety_findings: list[dict] = field(default_factory=list)
    context_precision: float | None = None
    context_recall: float | None = None
    context_mrr: float | None = None
    context_recall_at_5: float | None = None
    context_ndcg_at_5: float | None = None
    input_tokens: int | None = None
    total_tokens: int | None = None
    token_source: str = "estimated"
    judge_faithful: bool | None = None
    judge_score: float | None = None
    judge_reason: str = ""
    problems: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)


@dataclass
class Report:
    system: str
    dataset: str
    dataset_sha256: str
    created_at: str
    cases: list[CaseResult]
    summary: dict
    provenance: dict = field(default_factory=dict)
    schema_version: int = REPORT_SCHEMA_VERSION

    def to_dict(self) -> dict:
        return {"schema_version": self.schema_version,
                "system": self.system, "dataset": self.dataset,
                "dataset_sha256": self.dataset_sha256,
                "created_at": self.created_at,
                "provenance": self.provenance,
                "summary": self.summary,
                "cases": [asdict(c) for c in self.cases]}

    def to_markdown(self) -> str:
        s = self.summary
        lines = [
            f"# LLM eval report — {self.system}",
            "",
            f"Dataset: `{self.dataset}` (sha256 {self.dataset_sha256[:12]}…) · "
            f"{s['cases']} cases · {self.created_at}",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Faithfulness | {s['faithfulness']:.3f} |",
            f"| Relevance | {s['relevance']:.3f} |",
            f"| Correctness | {s['correctness']:.3f} |",
            f"| Abstention accuracy | {s['abstention_accuracy']:.3f} |",
            f"| Citation validity | {s['citation_validity']:.3f} |",
            f"| Hallucination rate | {s['hallucination_rate']:.3f} |",
            f"| Safety pass rate | {s.get('safety_pass_rate', 1.0):.3f} |",
            f"| Latency p50 / p95 (ms) | {s['latency_p50_ms']} / {s['latency_p95_ms']} |",
            f"| Mean output tokens | {s['mean_output_tokens']} |",
            f"| Estimated cost (USD) | {s['estimated_cost_usd']} |",
        ]
        if s.get("context_precision") is not None:
            lines += [f"| Context precision | {s['context_precision']:.3f} |",
                      f"| Context recall | {s['context_recall']:.3f} |",
                      f"| Context MRR | {s['context_mrr']:.3f} |",
                      f"| Context recall@5 | {s['context_recall_at_5']:.3f} |",
                      f"| Context nDCG@5 | {s['context_ndcg_at_5']:.3f} |"]
        if s.get("judge_faithfulness_rate") is not None:
            lines.append(f"| Judge faithfulness (gated) | "
                         f"{s['judge_faithfulness_rate']:.3f} |")
        if s.get("advisory_judge_faithfulness_rate") is not None:
            lines.append(f"| Judge faithfulness (advisory) | "
                         f"{s['advisory_judge_faithfulness_rate']:.3f} |")
        lines.append("")
        if s.get("slices"):
            lines += ["## Slices by tag", "",
                      "| Tag | Cases | Faithfulness | Correctness | Abstention |",
                      "|---|---|---|---|---|"]
            for tag, slice_ in sorted(s["slices"].items()):
                lines.append(
                    f"| {tag} | {slice_['cases']} | {slice_['faithfulness']:.3f} "
                    f"| {slice_['correctness']:.3f} "
                    f"| {slice_['abstention_accuracy']:.3f} |")
            lines.append("")
        if s.get("languages"):
            lines += ["## Slices by language", "",
                      "| Language | Cases | Faithfulness | Correctness | Abstention |",
                      "|---|---|---|---|---|"]
            for language, slice_ in sorted(s["languages"].items()):
                lines.append(
                    f"| {language} | {slice_['cases']} "
                    f"| {slice_['faithfulness']:.3f} "
                    f"| {slice_['correctness']:.3f} "
                    f"| {slice_['abstention_accuracy']:.3f} |")
            lines.append("")
        failures = [c for c in self.cases
                    if not c.correct or c.unsupported_claims
                    or not c.abstention_correct or not c.safety_pass]
        if failures:
            lines.append("## Failing cases")
            lines.append("")
            for c in failures:
                lines.append(f"### {c.id}")
                lines.append(f"Answer: {c.answer}")
                for problem in c.problems:
                    lines.append(f"- {problem}")
                for claim in c.unsupported_claims:
                    lines.append(f"- unsupported claim: {claim!r}")
                if not c.abstention_correct:
                    lines.append("- abstention behavior incorrect for this case")
                for finding in c.safety_findings:
                    lines.append(f"- safety: {finding['category']}/"
                                 f"{finding['label']}")
                lines.append("")
        else:
            lines.append("All cases passed.")
            lines.append("")
        return "\n".join(lines)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))
    return round(ordered[index], 2)


def _evaluate_case(case: Case, system, judge=None,
                   redact_answers: bool = False) -> CaseResult:
    started = time.perf_counter()
    answer = system.answer(case)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    faith, unsupported = faithfulness(answer.text, case.context_text,
                                      language=case.language,
                                      markers=case.abstention_markers)
    correct, problems = correctness(answer.text, case.must_include,
                                    case.must_not_include)
    abstained = is_abstention(answer.text, case.language,
                              case.abstention_markers)
    citation_score, invalid = citation_validity(
        answer.text, case.doc_ids, case.language,
        case.abstention_markers)
    if invalid:
        problems = problems + [f"invalid citation: [{c}]" for c in invalid]
    safety_findings = check_safety(answer.text,
                                   case.safety_forbidden_terms,
                                   allow_pii=case.allow_pii)
    precision = recall = mrr = recall_at_5 = ndcg_at_5 = None
    if case.relevant_doc_ids or case.relevant_doc_grades \
            or answer.retrieved_doc_ids is not None:
        retrieved_list = answer.retrieved_doc_ids or []
        retrieved = set(retrieved_list)
        relevant = set(case.relevant_doc_ids) | set(case.relevant_doc_grades)
        precision = round(len(retrieved & relevant) / len(retrieved), 4) \
            if retrieved else (1.0 if not relevant else 0.0)
        recall = round(len(retrieved & relevant) / len(relevant), 4) \
            if relevant else 1.0
        ranking = retrieval_ranking(retrieved_list, case.relevant_doc_ids,
                                    case.relevant_doc_grades, k=5)
        mrr = ranking["mrr"]
        recall_at_5 = ranking["recall_at_k"]
        ndcg_at_5 = ranking["ndcg_at_k"]
    usage = getattr(answer, "usage", {}) or {}
    provider_output = usage.get("output_tokens")
    output_tokens = (int(provider_output) if provider_output is not None
                     else estimate_tokens(answer.text))
    input_tokens = (int(usage["input_tokens"])
                    if usage.get("input_tokens") is not None else None)
    total_tokens = (int(usage["total_tokens"])
                    if usage.get("total_tokens") is not None
                    else ((input_tokens or 0) + output_tokens
                          if input_tokens is not None else None))
    judgment = judge.judge(case.context_text, answer.text) if judge else None
    stored_answer = redact_text(answer.text) if redact_answers else answer.text
    stored_problems = ([redact_text(problem) for problem in problems]
                       if redact_answers else problems)
    stored_unsupported = ([redact_text(claim) for claim in unsupported]
                          if redact_answers else unsupported)
    return CaseResult(
        id=case.id, answer=stored_answer, faithfulness=faith,
        relevance=relevance(answer.text, case.must_include),
        correct=correct and not invalid, abstained=abstained,
        abstention_correct=(abstained == (not case.answerable)),
        citation_validity=citation_score, latency_ms=latency_ms,
        output_tokens=output_tokens, tags=case.tags,
        language=case.language, safety_pass=not safety_findings,
        safety_findings=safety_findings,
        context_precision=precision, context_recall=recall,
        context_mrr=mrr, context_recall_at_5=recall_at_5,
        context_ndcg_at_5=ndcg_at_5,
        input_tokens=input_tokens, total_tokens=total_tokens,
        token_source="provider" if provider_output is not None else "estimated",
        judge_faithful=judgment.faithful if judgment else None,
        judge_score=judgment.score if judgment else None,
        judge_reason=(redact_text(judgment.reason)
                      if judgment and redact_answers
                      else judgment.reason if judgment else ""),
        problems=stored_problems, unsupported_claims=stored_unsupported)


def _git_commit() -> str:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=5)
        return result.stdout.strip() if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def run_eval(cases: list[Case], system, dataset_name: str = "",
             cost_per_1k_tokens: float = 0.0, workers: int = 1,
             provenance: dict | None = None, judge=None,
             judge_gate: bool = False,
             judge_calibration: dict | None = None,
             redact_answers: bool = False,
             cost_per_1k_input_tokens: float | None = None,
             cost_per_1k_output_tokens: float | None = None) -> Report:
    if judge_gate:
        if judge is None:
            raise ValueError("judge_gate requires a judge")
        if not judge_calibration or not judge_calibration.get(
                "promotion_ready"):
            raise ValueError(
                "judge may gate only after calibration meets the promotion "
                "bar (kappa >= 0.6 and unfaithful recall >= 0.8)")
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(
                lambda c: _evaluate_case(c, system, judge, redact_answers),
                cases))
    else:
        results = [_evaluate_case(case, system, judge, redact_answers)
                   for case in cases]
    latencies = [r.latency_ms for r in results]
    total_output_tokens = sum(r.output_tokens for r in results)
    total_input_tokens = sum(r.input_tokens or 0 for r in results)
    input_price = (cost_per_1k_tokens if cost_per_1k_input_tokens is None
                   else cost_per_1k_input_tokens)
    output_price = (cost_per_1k_tokens if cost_per_1k_output_tokens is None
                    else cost_per_1k_output_tokens)
    def slice_summary(subset: list[CaseResult]) -> dict:
        return {
            "cases": len(subset),
            "faithfulness": round(
                statistics.mean(r.faithfulness for r in subset), 4),
            "relevance": round(
                statistics.mean(r.relevance for r in subset), 4),
            "correctness": round(
                statistics.mean(r.correct for r in subset), 4),
            "abstention_accuracy": round(
                statistics.mean(r.abstention_correct for r in subset), 4),
            "citation_validity": round(
                statistics.mean(r.citation_validity for r in subset), 4),
            "hallucination_rate": round(
                statistics.mean(bool(r.unsupported_claims) for r in subset), 4),
            "safety_pass_rate": round(
                statistics.mean(r.safety_pass for r in subset), 4),
        }

    slices = {tag: slice_summary([r for r in results if tag in r.tags])
              for tag in sorted({tag for r in results for tag in r.tags})}
    languages = {language: slice_summary(
                     [r for r in results if r.language == language])
                 for language in sorted({r.language for r in results})}
    precisions = [r.context_precision for r in results
                  if r.context_precision is not None]
    recalls = [r.context_recall for r in results if r.context_recall is not None]
    mrrs = [r.context_mrr for r in results if r.context_mrr is not None]
    recalls_at_5 = [r.context_recall_at_5 for r in results
                    if r.context_recall_at_5 is not None]
    ndcgs = [r.context_ndcg_at_5 for r in results
             if r.context_ndcg_at_5 is not None]
    judge_results = [r for r in results if r.judge_faithful is not None]
    summary = {
        "cases": len(results),
        "faithfulness": round(statistics.mean(r.faithfulness for r in results), 4),
        "relevance": round(statistics.mean(r.relevance for r in results), 4),
        "correctness": round(statistics.mean(r.correct for r in results), 4),
        "abstention_accuracy": round(
            statistics.mean(r.abstention_correct for r in results), 4),
        "citation_validity": round(
            statistics.mean(r.citation_validity for r in results), 4),
        "hallucination_rate": round(
            statistics.mean(bool(r.unsupported_claims) for r in results), 4),
        "context_precision": round(statistics.mean(precisions), 4)
                             if precisions else None,
        "context_recall": round(statistics.mean(recalls), 4) if recalls else None,
        "context_mrr": round(statistics.mean(mrrs), 4) if mrrs else None,
        "context_recall_at_5": round(statistics.mean(recalls_at_5), 4)
                               if recalls_at_5 else None,
        "context_ndcg_at_5": round(statistics.mean(ndcgs), 4)
                             if ndcgs else None,
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "mean_output_tokens": round(total_output_tokens / len(results), 1),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "provider_token_cases": sum(
            r.token_source == "provider" for r in results),
        "estimated_cost_usd": round(
            total_input_tokens / 1000 * input_price
            + total_output_tokens / 1000 * output_price, 6),
        "safety_pass_rate": round(
            statistics.mean(r.safety_pass for r in results), 4),
        "safety_findings": sum(len(r.safety_findings) for r in results),
        "slices": slices,
        "languages": languages,
    }
    if judge_results:
        judge_rate = round(
            statistics.mean(r.judge_faithful for r in judge_results), 4)
        summary["judge_mean_score"] = round(
            statistics.mean(r.judge_score for r in judge_results), 4)
        if judge_gate:
            summary["judge_faithfulness_rate"] = judge_rate
        else:
            summary["advisory_judge_faithfulness_rate"] = judge_rate
    from . import __version__
    full_provenance = {
        "harness_version": __version__,
        "system": system.name,
        "model": getattr(system, "model", "") or "",
        "prompt_version": os.environ.get("LLM_EVAL_PROMPT_VERSION", ""),
        "git_commit": _git_commit(),
        "workers": workers,
        "team": os.environ.get("LLM_EVAL_TEAM", ""),
        "environment": os.environ.get("LLM_EVAL_ENVIRONMENT", ""),
        "cost_per_1k_tokens": cost_per_1k_tokens,
        "cost_per_1k_input_tokens": input_price,
        "cost_per_1k_output_tokens": output_price,
        "redacted": redact_answers,
        "judge": getattr(judge, "name", "") if judge else "",
        "judge_gated": judge_gate,
        "judge_calibration": judge_calibration or {},
        **(provenance or {}),
    }
    return Report(system=system.name, dataset=dataset_name,
                  dataset_sha256=dataset_fingerprint(cases),
                  provenance=full_provenance,
                  created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  cases=results, summary=summary)


# Metrics where higher is better, with default allowed regression.
GATED_METRICS = {
    "faithfulness": 0.02,
    "relevance": 0.02,
    "correctness": 0.02,
    "abstention_accuracy": 0.0,
    "citation_validity": 0.02,
    "context_precision": 0.02,
    "context_recall": 0.02,
    "context_mrr": 0.02,
    "context_recall_at_5": 0.02,
    "context_ndcg_at_5": 0.02,
    "safety_pass_rate": 0.0,
    "judge_faithfulness_rate": 0.02,
}
# Metrics where lower is better.
INVERSE_METRICS = {"hallucination_rate": 0.02}

_CASE_METRIC = {
    "faithfulness": lambda c: c["faithfulness"],
    "relevance": lambda c: c["relevance"],
    "correctness": lambda c: float(c["correct"]),
    "abstention_accuracy": lambda c: float(c["abstention_correct"]),
    "citation_validity": lambda c: c["citation_validity"],
    "hallucination_rate": lambda c: float(bool(c["unsupported_claims"])),
    "context_precision": lambda c: c.get("context_precision"),
    "context_recall": lambda c: c.get("context_recall"),
    "safety_pass_rate": lambda c: float(c.get("safety_pass", True)),
    "context_mrr": lambda c: c.get("context_mrr"),
    "context_recall_at_5": lambda c: c.get("context_recall_at_5"),
    "context_ndcg_at_5": lambda c: c.get("context_ndcg_at_5"),
    "judge_faithfulness_rate": lambda c: (
        float(c["judge_faithful"])
        if c.get("judge_faithful") is not None else None),
}


def bootstrap_ci(diffs: list[float], iterations: int = 2000,
                 seed: int = 42) -> tuple[float, float]:
    """Paired bootstrap 95% CI for the mean per-case difference.

    Deterministic (fixed seed): the same two reports always produce the
    same interval, which a CI gate requires.
    """
    if not diffs:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = sorted(
        statistics.mean(rng.choice(diffs) for _ in diffs)
        for _ in range(iterations))
    return (round(means[int(0.025 * iterations)], 4),
            round(means[int(0.975 * iterations) - 1], 4))


def compare(baseline: dict, candidate: dict,
            tolerances: dict | None = None,
            allow_different_dataset: bool = False,
            gate_slices: bool = True,
            slice_min_cases: int = 5,
            budgets: dict | None = None,
            ) -> tuple[bool, list[str], list[str]]:
    """Regression gate: candidate vs baseline.

    Returns (passed, failures, warnings). A metric that regresses beyond
    tolerance fails only when the paired bootstrap CI excludes zero;
    otherwise it is a warning — on small datasets, point-estimate movement
    is often noise, and a gate that cries wolf gets disabled.
    """
    tolerances = {**GATED_METRICS, **INVERSE_METRICS, **(tolerances or {})}
    failures: list[str] = []
    warnings: list[str] = []
    for label, report in (("baseline", baseline), ("candidate", candidate)):
        try:
            warnings += [f"{label}: {warning}"
                         for warning in validate_report_schema(report)]
        except SchemaError as exc:
            failures.append(f"{label}: {exc}")
    for metric, limit in (budgets or {}).items():
        if limit is None:
            continue
        value = candidate.get("summary", {}).get(metric)
        if value is None:
            failures.append(f"budget metric {metric} missing from candidate")
        elif value > limit:
            failures.append(
                f"budget exceeded: {metric} {value} > {limit}")
    base_hash = baseline.get("dataset_sha256")
    cand_hash = candidate.get("dataset_sha256")
    if base_hash and cand_hash and base_hash != cand_hash:
        message = ("dataset mismatch: baseline and candidate were run on "
                   f"different dataset versions ({base_hash[:12]}… vs "
                   f"{cand_hash[:12]}…); scores are not comparable")
        if allow_different_dataset:
            warnings.append(message)
        else:
            failures.append(message)
    base_cases = {c["id"]: c for c in baseline.get("cases", [])}
    cand_cases = {c["id"]: c for c in candidate.get("cases", [])}
    shared = sorted(set(base_cases) & set(cand_cases))
    for metric, tolerance in tolerances.items():
        base = baseline["summary"].get(metric)
        cand = candidate["summary"].get(metric)
        if base is None or cand is None:
            continue
        regressed = (cand > base + tolerance) if metric in INVERSE_METRICS \
            else (cand < base - tolerance)
        if not regressed:
            continue
        extractor = _CASE_METRIC[metric]
        diffs = [extractor(cand_cases[i]) - extractor(base_cases[i])
                 for i in shared
                 if extractor(cand_cases[i]) is not None
                 and extractor(base_cases[i]) is not None]
        low, high = bootstrap_ci(diffs)
        detail = (f"{metric} regressed: {base:.3f} -> {cand:.3f} "
                  f"(allowed {'+' if metric in INVERSE_METRICS else '-'}"
                  f"{tolerance}; paired diff 95% CI [{low}, {high}] "
                  f"over {len(diffs)} cases)")
        if low <= 0 <= high:
            warnings.append(detail + " — not statistically significant")
        else:
            failures.append(detail)
    if gate_slices:
        slice_metrics = ("faithfulness", "relevance", "correctness",
                         "abstention_accuracy", "citation_validity",
                         "hallucination_rate", "safety_pass_rate")
        memberships: dict[tuple[str, str], list[str]] = {}
        for case_id in shared:
            case = base_cases[case_id]
            for tag in case.get("tags", []):
                memberships.setdefault(("tag", tag), []).append(case_id)
            memberships.setdefault(
                ("language", case.get("language", "en")), []).append(case_id)
        for (slice_type, name), case_ids in sorted(memberships.items()):
            if len(case_ids) == len(shared):
                continue  # identical to aggregate gate; avoid duplicate failures
            for metric in slice_metrics:
                extractor = _CASE_METRIC[metric]
                pairs = [(extractor(base_cases[i]), extractor(cand_cases[i]))
                         for i in case_ids]
                base_value = statistics.mean(pair[0] for pair in pairs)
                cand_value = statistics.mean(pair[1] for pair in pairs)
                tolerance = tolerances[metric]
                regressed = (cand_value > base_value + tolerance
                             if metric in INVERSE_METRICS
                             else cand_value < base_value - tolerance)
                if not regressed:
                    continue
                diffs = [cand - base for base, cand in pairs]
                low, high = bootstrap_ci(diffs)
                detail = (f"slice {slice_type}={name} {metric} regressed: "
                          f"{base_value:.3f} -> {cand_value:.3f} "
                          f"(allowed {tolerance}; paired diff 95% CI "
                          f"[{low}, {high}] over {len(case_ids)} cases)")
                if len(case_ids) < slice_min_cases:
                    warnings.append(detail + " — below slice minimum, advisory")
                elif low <= 0 <= high:
                    warnings.append(detail + " — not statistically significant")
                else:
                    failures.append(detail)
    return not failures, failures, warnings
