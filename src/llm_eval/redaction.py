"""Report redaction for data-retention control.

Safety checks flag PII/secrets, but a flagged answer retained verbatim in
JSON, Markdown, exports, or the trend store is still retained. Redaction
replaces high-precision sensitive patterns before persistence. It is a
retention control, not a guarantee: free-text names, addresses, and
context-specific identifiers can survive pattern redaction, so redacted
reports still need access control and retention limits.
"""

from __future__ import annotations

import copy
import re

_PATTERNS = [
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("phone", re.compile(
        r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("card", re.compile(r"\b(?:\d{4}[- ]){3}\d{4}\b")),
    ("api-key", re.compile(r"\b(?:sk|pk|api)[-_][A-Za-z0-9]{16,}\b")),
    ("bearer-token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{16,}\b")),
    ("password", re.compile(r"(\bpassword\s*[:=]\s*)\S+", re.IGNORECASE)),
]


def redact_text(text: str) -> str:
    redacted = text
    for label, pattern in _PATTERNS:
        if label == "password":
            redacted = pattern.sub(r"\1[REDACTED:password]", redacted)
        else:
            redacted = pattern.sub(f"[REDACTED:{label}]", redacted)
    return redacted


def redact_report(report: dict) -> dict:
    """Return a deep-copied report with answer-bearing fields redacted."""
    redacted = copy.deepcopy(report)
    for case in redacted.get("cases", []):
        if "answer" in case:
            case["answer"] = redact_text(str(case["answer"]))
        case["unsupported_claims"] = [
            redact_text(str(claim))
            for claim in case.get("unsupported_claims", [])]
        case["problems"] = [redact_text(str(problem))
                            for problem in case.get("problems", [])]
        if case.get("judge_reason"):
            case["judge_reason"] = redact_text(str(case["judge_reason"]))
    provenance = redacted.setdefault("provenance", {})
    provenance["redacted"] = True
    return redacted
