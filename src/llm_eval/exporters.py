"""Report and trend exporters for CI and experiment trackers.

Vendor SDKs are intentionally not dependencies. These stable file formats
are the integration boundary: JSONL/CSV for warehouses and trackers, a
generic tracker JSON payload (params/metrics/tags), and JUnit XML for CI
systems that render test results.
"""

from __future__ import annotations

import csv
import io
import json
from xml.sax.saxutils import escape

from .schema import validate_report_schema

REPORT_FORMATS = ("jsonl", "csv", "junit", "tracker-json")
TREND_FORMATS = ("json", "jsonl", "csv", "markdown")


def flatten_report(report: dict) -> dict:
    provenance = report.get("provenance", {})
    row = {
        "created_at": report.get("created_at", ""),
        "system": report.get("system", ""),
        "dataset": report.get("dataset", ""),
        "dataset_sha256": report.get("dataset_sha256", ""),
        "team": provenance.get("team", ""),
        "environment": provenance.get("environment", ""),
        "model": provenance.get("model", ""),
        "prompt_version": provenance.get("prompt_version", ""),
        "git_commit": provenance.get("git_commit", ""),
        "harness_version": provenance.get("harness_version", ""),
    }
    for metric, value in report.get("summary", {}).items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            row[metric] = value
    return row


def _csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _junit(report: dict) -> str:
    cases = report.get("cases", [])
    failures = []
    for case in cases:
        problems = list(case.get("problems", []))
        problems += [f"unsupported claim: {claim}"
                     for claim in case.get("unsupported_claims", [])]
        if not case.get("abstention_correct", True):
            problems.append("abstention behavior incorrect")
        problems += [f"safety: {finding['category']}/{finding['label']}"
                     for finding in case.get("safety_findings", [])]
        if problems or not case.get("correct", True):
            failures.append((case, problems or ["case incorrect"]))
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             f'<testsuite name="llm-eval:{escape(str(report.get("system", "")))}" '
             f'tests="{len(cases)}" failures="{len(failures)}">']
    failed_ids = {case["id"] for case, _ in failures}
    for case in cases:
        name = escape(str(case["id"]), {'"': "&quot;"})
        if case["id"] in failed_ids:
            problems = next(p for c, p in failures if c["id"] == case["id"])
            lines.append(f'  <testcase classname="llm-eval" name="{name}">')
            lines.append(f'    <failure message="{escape(problems[0], {chr(34): "&quot;"})}">'
                         f'{escape(chr(10).join(problems))}</failure>')
            lines.append("  </testcase>")
        else:
            lines.append(f'  <testcase classname="llm-eval" name="{name}"/>')
    lines.append("</testsuite>")
    return "\n".join(lines) + "\n"


def export_report(report: dict, format_name: str) -> str:
    validate_report_schema(report)
    if format_name == "jsonl":
        return json.dumps(flatten_report(report), sort_keys=True) + "\n"
    if format_name == "csv":
        return _csv([flatten_report(report)])
    if format_name == "junit":
        return _junit(report)
    if format_name == "tracker-json":
        row = flatten_report(report)
        metrics = {k: v for k, v in row.items()
                   if isinstance(v, (int, float))}
        params = {k: v for k, v in row.items() if k not in metrics}
        return json.dumps({"params": params, "metrics": metrics,
                           "tags": {"system": row["system"],
                                    "dataset_sha256": row["dataset_sha256"]}},
                          indent=2, sort_keys=True) + "\n"
    raise ValueError(f"unknown report format {format_name!r}; "
                     f"choose from {REPORT_FORMATS}")


def export_trends(rows: list[dict], format_name: str) -> str:
    if format_name == "json":
        return json.dumps(rows, indent=2) + "\n"
    if format_name == "jsonl":
        return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    if format_name == "csv":
        return _csv(rows)
    if format_name == "markdown":
        if not rows:
            return "No trend points found.\n"
        lines = ["| Created | System | Model | Prompt | Metric | Value |",
                 "|---|---|---|---|---|---|"]
        for row in rows:
            lines.append(
                f"| {row['created_at']} | {row['system']} | {row['model']} "
                f"| {row['prompt_version']} | {row['metric']} "
                f"| {row['value']:.4f} |")
        return "\n".join(lines) + "\n"
    raise ValueError(f"unknown trend format {format_name!r}; "
                     f"choose from {TREND_FORMATS}")
