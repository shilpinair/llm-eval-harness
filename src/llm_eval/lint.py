"""Golden-dataset governance lint.

Golden sets become production data. This lint catches the governance
failures before they are committed: PII patterns, missing ownership or
review dates, stale cases, duplicate questions, and label mistakes
(required facts that appear nowhere in the context can never pass).
Errors fail; warnings advise.
"""

from __future__ import annotations

import re
from datetime import date

from .dataset import Case
from .metrics import SUPPORTED_LANGUAGES

PII_PATTERNS = {
    "email address": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "phone number": re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
    "SSN-like number": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "card-like number": re.compile(r"\b(?:\d{4}[- ]){3}\d{4}\b"),
    "api key-like token": re.compile(r"\b(?:sk|pk|api)[-_][A-Za-z0-9]{16,}\b"),
}


def lint_dataset(cases: list[Case], today: date | None = None) -> dict:
    today = today or date.today()
    errors: list[str] = []
    warnings: list[str] = []
    seen_questions: dict[str, str] = {}
    for case in cases:
        blob = case.question + "\n" + case.context_text + "\n" + case.expected
        for label, pattern in PII_PATTERNS.items():
            if pattern.search(blob):
                errors.append(f"{case.id}: possible {label} in dataset content")
        normalized = re.sub(r"\W+", " ", case.question.lower()).strip()
        if normalized in seen_questions:
            warnings.append(
                f"{case.id}: duplicate question of {seen_questions[normalized]}")
        seen_questions[normalized] = case.id
        if case.answerable and not case.must_include:
            warnings.append(f"{case.id}: answerable case has no must_include facts")
        context_lower = case.context_text.lower()
        for fact in case.must_include:
            if fact.lower() not in context_lower:
                warnings.append(
                    f"{case.id}: must_include {fact!r} appears nowhere in "
                    "context — a faithful answer can never contain it")
        if case.language not in SUPPORTED_LANGUAGES:
            warnings.append(
                f"{case.id}: language {case.language!r} has no calibrated "
                "abstention markers; add abstention_markers or expect "
                "degraded abstention detection")
        if not case.tags:
            warnings.append(f"{case.id}: no tags (slice reporting will miss it)")
        if case.answerable and not case.relevant_doc_ids:
            warnings.append(f"{case.id}: no relevant_doc_ids "
                            "(retrieval metrics will be incomplete)")
        unknown_relevant = set(case.relevant_doc_ids) - case.doc_ids
        if unknown_relevant:
            errors.append(f"{case.id}: relevant_doc_ids not in context: "
                          f"{sorted(unknown_relevant)}")
        if not case.owner:
            warnings.append(f"{case.id}: no owner")
        if case.review_by:
            try:
                if date.fromisoformat(case.review_by) < today:
                    warnings.append(f"{case.id}: review_by {case.review_by} "
                                    "has passed — case may be stale")
            except ValueError:
                errors.append(f"{case.id}: review_by {case.review_by!r} "
                              "is not an ISO date")
        else:
            warnings.append(f"{case.id}: no review_by date")
    return {"cases": len(cases), "errors": errors, "warnings": warnings,
            "passed": not errors}
