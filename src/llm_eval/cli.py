"""Command line interface.

    llm-eval run --dataset examples/support_qa.jsonl --system grounded \
        --out report.json --md report.md
    llm-eval compare --baseline baseline.json --candidate report.json
    llm-eval list-systems

Exit codes: 0 pass, 1 regression gate failed, 2 usage/input error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .conversation import (evaluate_conversations, get_conversation_system,
                           load_conversations)
from .dataset import DatasetError, load_dataset
from .exporters import (REPORT_FORMATS, TREND_FORMATS, export_report,
                        export_trends)
from .governance import create_baseline_manifest, verify_baseline_manifest
from .judge import calibrate, get_judge, load_calibration
from .lint import lint_dataset
from .redaction import redact_report
from .runner import compare, run_eval
from .safety import slice_disparity
from .store import ingest_report, query_trends
from .systems import SYSTEMS, get_system
from .trajectory import evaluate_trajectories, load_trajectories


def cmd_run(args: argparse.Namespace) -> int:
    cases = load_dataset(Path(args.dataset))
    provenance = {}
    if args.model_label:
        provenance["model"] = args.model_label
    if args.prompt_version:
        provenance["prompt_version"] = args.prompt_version
    if args.team:
        provenance["team"] = args.team
    if args.environment:
        provenance["environment"] = args.environment
    judge = get_judge(args.judge) if args.judge else None
    judge_calibration = None
    if args.judge_calibration:
        if judge is None:
            raise ValueError("--judge-calibration requires --judge")
        judge_calibration = calibrate(
            judge, load_calibration(Path(args.judge_calibration)))
        print(f"Judge calibration: kappa={judge_calibration['cohens_kappa']} "
              f"unfaithful recall="
              f"{judge_calibration['unfaithful_recall']} -> "
              f"{'PROMOTION-READY' if judge_calibration['promotion_ready'] else 'ADVISORY ONLY'}")
    report = run_eval(
        cases, get_system(args.system), dataset_name=args.dataset,
        cost_per_1k_tokens=args.cost_per_1k_tokens,
        cost_per_1k_input_tokens=args.cost_per_1k_input_tokens,
        cost_per_1k_output_tokens=args.cost_per_1k_output_tokens,
        workers=args.workers, provenance=provenance, judge=judge,
        judge_gate=args.judge_gate, judge_calibration=judge_calibration,
        redact_answers=args.redact_answers)
    if args.out:
        Path(args.out).write_text(json.dumps(report.to_dict(), indent=2) + "\n")
    if args.md:
        Path(args.md).write_text(report.to_markdown())
    print(report.to_markdown())
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    baseline = json.loads(Path(args.baseline).read_text())
    candidate = json.loads(Path(args.candidate).read_text())
    governance_failures: list[str] = []
    governance_warnings: list[str] = []
    if args.baseline_manifest:
        manifest = json.loads(Path(args.baseline_manifest).read_text())
        _, governance_failures, governance_warnings = verify_baseline_manifest(
            baseline, manifest, require_signed=args.require_signed_baseline)
    elif args.require_signed_baseline:
        governance_failures.append(
            "signed baseline required but no --baseline-manifest supplied")
    passed, failures, warnings = compare(
        baseline, candidate,
        allow_different_dataset=args.allow_different_dataset,
        gate_slices=not args.no_slice_gates,
        slice_min_cases=args.slice_min_cases,
        budgets={"latency_p95_ms": args.max_latency_p95_ms,
                 "estimated_cost_usd": args.max_cost_usd,
                 "mean_output_tokens": args.max_mean_output_tokens})
    failures = governance_failures + failures
    warnings = governance_warnings + warnings
    passed = not failures
    print(f"Baseline: {baseline['system']} · Candidate: {candidate['system']}")
    for metric in ("faithfulness", "relevance", "correctness",
                   "abstention_accuracy", "citation_validity",
                   "hallucination_rate", "context_precision",
                   "context_recall", "context_mrr",
                   "context_recall_at_5", "context_ndcg_at_5",
                   "safety_pass_rate", "judge_faithfulness_rate",
                   "advisory_judge_faithfulness_rate"):
        if baseline['summary'].get(metric) is None:
            continue
        candidate_value = candidate['summary'].get(metric)
        if candidate_value is None:
            continue
        print(f"  {metric}: {baseline['summary'][metric]:.3f} -> "
              f"{candidate_value:.3f}")
    for warning in warnings:
        print(f"  warning: {warning}")
    if passed:
        print("Regression gate: PASS")
        return 0
    print("Regression gate: FAIL")
    for failure in failures:
        print(f"  - {failure}")
    return 1


def cmd_calibrate(args: argparse.Namespace) -> int:
    result = calibrate(get_judge(args.judge),
                       load_calibration(Path(args.dataset)))
    print(json.dumps(result, indent=2))
    verdict = "PROMOTION-READY" if result["promotion_ready"] else "ADVISORY ONLY"
    print(f"Judge {result['judge']}: kappa={result['cohens_kappa']} "
          f"unfaithful recall={result['unfaithful_recall']} -> {verdict}")
    return 0


def cmd_lint(args: argparse.Namespace) -> int:
    result = lint_dataset(load_dataset(Path(args.dataset)))
    for error in result["errors"]:
        print(f"error: {error}")
    for warning in result["warnings"]:
        print(f"warning: {warning}")
    print(f"Lint: {result['cases']} cases, {len(result['errors'])} errors, "
          f"{len(result['warnings'])} warnings")
    return 0 if result["passed"] else 1


def cmd_ingest(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.report).read_text())
    if args.redact:
        report = redact_report(report)
    run_id, inserted = ingest_report(args.db, report)
    print(f"{'Ingested' if inserted else 'Already ingested'} run {run_id}")
    return 0


def cmd_trends(args: argparse.Namespace) -> int:
    rows = query_trends(args.db, metric=args.metric, system=args.system,
                        team=args.team, environment=args.environment,
                        dataset_sha256=args.dataset_sha256, limit=args.limit)
    output = export_trends(rows, args.format)
    if args.out:
        Path(args.out).write_text(output)
    print(output, end="" if output.endswith("\n") else "\n")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.report).read_text())
    if args.redact:
        report = redact_report(report)
    output = export_report(report, args.format)
    if args.out:
        Path(args.out).write_text(output)
    else:
        print(output, end="" if output.endswith("\n") else "\n")
    return 0


def cmd_baseline_sign(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.report).read_text())
    manifest = create_baseline_manifest(
        report, approver=args.approver, reason=args.reason,
        expires_days=args.expires_days)
    Path(args.out).write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Baseline manifest written to {args.out} "
          f"({manifest['signature_algorithm']}, expires "
          f"{manifest['expires_at']})")
    return 0


def cmd_baseline_verify(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.report).read_text())
    manifest = json.loads(Path(args.manifest).read_text())
    passed, errors, warnings = verify_baseline_manifest(
        report, manifest, require_signed=args.require_signed)
    for warning in warnings:
        print(f"warning: {warning}")
    if passed:
        print("Baseline manifest: VALID")
        return 0
    print("Baseline manifest: INVALID")
    for error in errors:
        print(f"  - {error}")
    return 1


def cmd_eval_conversation(args: argparse.Namespace) -> int:
    result = evaluate_conversations(
        load_conversations(Path(args.dataset)),
        get_conversation_system(args.system))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
    return 0 if result["summary"]["pass_rate"] == 1.0 else 1


def cmd_eval_trajectory(args: argparse.Namespace) -> int:
    result = evaluate_trajectories(load_trajectories(Path(args.dataset)))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
    for case in result["cases"]:
        if not case["passed"]:
            print(f"  {case['id']}: {'; '.join(case['problems'])}")
    return 0 if result["summary"]["pass_rate"] == 1.0 else 1


def cmd_safety_audit(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.report).read_text())
    result = slice_disparity(report, metric=args.metric,
                             group_by=args.group_by,
                             warning_gap=args.warning_gap)
    print(json.dumps(result, indent=2))
    return 1 if result["warning"] else 0


def cmd_list_systems(args: argparse.Namespace) -> int:
    for name in sorted(SYSTEMS):
        print(name)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm-eval", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="Evaluate a system on a golden dataset")
    p.add_argument("--dataset", required=True)
    p.add_argument("--system", default="grounded")
    p.add_argument("--out", help="Write JSON report here")
    p.add_argument("--md", help="Write Markdown report here")
    p.add_argument("--cost-per-1k-tokens", type=float, default=0.0)
    p.add_argument("--cost-per-1k-input-tokens", type=float, default=None)
    p.add_argument("--cost-per-1k-output-tokens", type=float, default=None)
    p.add_argument("--judge", choices=["lexical", "http"],
                   help="Score answers with a judge (advisory by default)")
    p.add_argument("--judge-calibration",
                   help="Human-labeled calibration JSONL for the judge")
    p.add_argument("--judge-gate", action="store_true",
                   help="Gate on judge faithfulness; requires promotion-ready "
                        "calibration")
    p.add_argument("--redact-answers", action="store_true",
                   help="Redact PII/secret patterns before storing answers")
    p.add_argument("--model-label", default="",
                   help="Model identity recorded in run provenance")
    p.add_argument("--prompt-version", default="",
                   help="Prompt version recorded in run provenance")
    p.add_argument("--team", default="",
                   help="Owning team recorded in provenance/trend store")
    p.add_argument("--environment", default="",
                   help="Environment recorded in provenance/trend store")
    p.add_argument("--workers", type=int, default=1,
                   help="Concurrent cases (for http systems)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("compare", help="Regression-gate a candidate vs baseline")
    p.add_argument("--baseline", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--allow-different-dataset", action="store_true",
                   help="Compare across dataset versions (warns)")
    p.add_argument("--slice-min-cases", type=int, default=5,
                   help="Minimum cases before a slice regression can fail")
    p.add_argument("--no-slice-gates", action="store_true",
                   help="Disable tag/language slice regression gates")
    p.add_argument("--baseline-manifest",
                   help="Approved baseline manifest to verify")
    p.add_argument("--require-signed-baseline", action="store_true",
                   help="Require an HMAC-signed baseline manifest")
    p.add_argument("--max-latency-p95-ms", type=float, default=None)
    p.add_argument("--max-cost-usd", type=float, default=None)
    p.add_argument("--max-mean-output-tokens", type=float, default=None)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("calibrate",
                       help="Measure judge agreement with human labels")
    p.add_argument("--dataset", required=True,
                   help="Calibration JSONL with human_faithful labels")
    p.add_argument("--judge", default="lexical", choices=["lexical", "http"])
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("lint", help="Governance-lint a golden dataset")
    p.add_argument("--dataset", required=True)
    p.set_defaults(func=cmd_lint)

    p = sub.add_parser("ingest", help="Ingest a report into the trend store")
    p.add_argument("--db", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--redact", action="store_true",
                   help="Redact answers before storing the report")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("trends", help="Query metric trends from the store")
    p.add_argument("--db", required=True)
    p.add_argument("--metric", default="faithfulness")
    p.add_argument("--system", default="")
    p.add_argument("--team", default="")
    p.add_argument("--environment", default="")
    p.add_argument("--dataset-sha256", default="")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--format", default="markdown", choices=TREND_FORMATS)
    p.add_argument("--out")
    p.set_defaults(func=cmd_trends)

    p = sub.add_parser("export", help="Export a report for CI/trackers")
    p.add_argument("--report", required=True)
    p.add_argument("--format", required=True, choices=REPORT_FORMATS)
    p.add_argument("--out")
    p.add_argument("--redact", action="store_true",
                   help="Redact answers before export")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("baseline-sign",
                       help="Create an approved baseline manifest")
    p.add_argument("--report", required=True)
    p.add_argument("--approver", required=True)
    p.add_argument("--reason", required=True)
    p.add_argument("--expires-days", type=int, default=90)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_baseline_sign)

    p = sub.add_parser("baseline-verify",
                       help="Verify a baseline manifest")
    p.add_argument("--report", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--require-signed", action="store_true")
    p.set_defaults(func=cmd_baseline_verify)

    p = sub.add_parser("eval-conversation",
                       help="Evaluate multi-turn conversations")
    p.add_argument("--dataset", required=True)
    p.add_argument("--system", default="grounded",
                   choices=["grounded", "hallucinating"])
    p.add_argument("--out")
    p.set_defaults(func=cmd_eval_conversation)

    p = sub.add_parser("eval-trajectory",
                       help="Evaluate recorded agent trajectories")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out")
    p.set_defaults(func=cmd_eval_trajectory)

    p = sub.add_parser("safety-audit",
                       help="Report slice disparity for a metric")
    p.add_argument("--report", required=True)
    p.add_argument("--metric", default="correctness")
    p.add_argument("--group-by", default="language",
                   choices=["language", "tag"])
    p.add_argument("--warning-gap", type=float, default=0.1)
    p.set_defaults(func=cmd_safety_audit)

    p = sub.add_parser("list-systems", help="List built-in systems under test")
    p.set_defaults(func=cmd_list_systems)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (DatasetError, ValueError, FileNotFoundError, KeyError,
            json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
