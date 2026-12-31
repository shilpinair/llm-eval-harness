"""Baseline-change governance.

Regenerating a baseline is the easiest way to make a regression gate pass,
so a baseline should be an approved artifact, not just a JSON file. A
manifest binds the exact report hash, dataset fingerprint, approver,
reason, and expiry. With LLM_EVAL_BASELINE_KEY configured it is
HMAC-SHA256 signed; without a key the hash is tamper-evident only when the
manifest itself is stored/reviewed separately — it does not prove who
approved it, and verification says so.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from datetime import datetime, timedelta, timezone

from .store import report_id


def _canonical(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def _sign(payload: dict, key: str) -> tuple[str, str]:
    if key:
        return "HMAC-SHA256", hmac.new(
            key.encode(), _canonical(payload), hashlib.sha256).hexdigest()
    return "SHA256", hashlib.sha256(_canonical(payload)).hexdigest()


def create_baseline_manifest(report: dict, approver: str, reason: str,
                             expires_days: int = 90, key: str | None = None,
                             now: datetime | None = None) -> dict:
    if not approver.strip() or not reason.strip():
        raise ValueError("baseline approval requires an approver and a reason")
    if expires_days <= 0:
        raise ValueError("expires_days must be positive")
    created = now or datetime.now(timezone.utc)
    payload = {
        "schema_version": 1,
        "report_sha256": report_id(report),
        "dataset_sha256": report.get("dataset_sha256", ""),
        "system": report.get("system", ""),
        "approver": approver,
        "reason": reason,
        "created_at": created.isoformat(timespec="seconds"),
        "expires_at": (created + timedelta(days=expires_days)).isoformat(
            timespec="seconds"),
    }
    algorithm, signature = _sign(
        payload, os.environ.get("LLM_EVAL_BASELINE_KEY", "") if key is None else key)
    return {**payload, "signature_algorithm": algorithm,
            "signature": signature}


def verify_baseline_manifest(report: dict, manifest: dict,
                             require_signed: bool = False,
                             key: str | None = None,
                             now: datetime | None = None,
                             ) -> tuple[bool, list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    payload = {k: manifest.get(k) for k in (
        "schema_version", "report_sha256", "dataset_sha256", "system",
        "approver", "reason", "created_at", "expires_at")}
    if payload["report_sha256"] != report_id(report):
        errors.append("baseline manifest does not match the baseline report")
    if payload["dataset_sha256"] != report.get("dataset_sha256", ""):
        errors.append("baseline manifest dataset fingerprint mismatch")
    algorithm = manifest.get("signature_algorithm", "")
    signing_key = (os.environ.get("LLM_EVAL_BASELINE_KEY", "")
                   if key is None else key)
    if algorithm == "HMAC-SHA256":
        if not signing_key:
            errors.append("baseline is HMAC-signed but "
                          "LLM_EVAL_BASELINE_KEY is not configured")
        else:
            _, expected = _sign(payload, signing_key)
            if not hmac.compare_digest(expected, manifest.get("signature", "")):
                errors.append("baseline manifest signature verification failed")
    elif algorithm == "SHA256":
        _, expected = _sign(payload, "")
        if not hmac.compare_digest(expected, manifest.get("signature", "")):
            errors.append("baseline manifest hash verification failed")
        message = ("baseline manifest is hash-bound but unsigned; it does "
                   "not prove approver identity")
        (errors if require_signed else warnings).append(message)
    else:
        errors.append(f"unknown baseline signature algorithm {algorithm!r}")
    try:
        expires = datetime.fromisoformat(str(payload["expires_at"]))
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if expires <= (now or datetime.now(timezone.utc)):
            errors.append(f"baseline approval expired at {payload['expires_at']}")
    except ValueError:
        errors.append("baseline manifest expires_at is not an ISO timestamp")
    return not errors, errors, warnings
