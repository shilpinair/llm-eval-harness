"""Local trend store for evaluation reports.

SQLite (standard library) is deliberately boring: one file a team can put
on shared storage, ingest reports into from CI, and query for trends across
systems, models, prompts, teams, and environments. It is not a hosted
multi-tenant platform; identity, retention, and access control remain the
deploying organization's responsibility.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from .schema import validate_report_schema

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    system TEXT NOT NULL,
    dataset TEXT NOT NULL,
    dataset_sha256 TEXT NOT NULL,
    team TEXT NOT NULL DEFAULT '',
    environment TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL DEFAULT '',
    git_commit TEXT NOT NULL DEFAULT '',
    harness_version TEXT NOT NULL DEFAULT '',
    summary_json TEXT NOT NULL,
    provenance_json TEXT NOT NULL,
    report_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS metrics (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    metric TEXT NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (run_id, metric)
);
CREATE TABLE IF NOT EXISTS slices (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    slice_type TEXT NOT NULL,
    slice_name TEXT NOT NULL,
    cases INTEGER NOT NULL,
    metric TEXT NOT NULL,
    value REAL NOT NULL,
    PRIMARY KEY (run_id, slice_type, slice_name, metric)
);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at);
CREATE INDEX IF NOT EXISTS idx_runs_system_dataset
    ON runs(system, dataset_sha256);
CREATE INDEX IF NOT EXISTS idx_metrics_metric ON metrics(metric);
"""


def report_id(report: dict) -> str:
    canonical = json.dumps(report, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def connect(db_path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    return connection


def ingest_report(db_path: str | Path, report: dict) -> tuple[str, bool]:
    """Ingest one report idempotently. Returns (run_id, inserted)."""
    validate_report_schema(report)
    for key in ("system", "dataset_sha256", "created_at", "summary"):
        if key not in report:
            raise ValueError(f"report is missing {key!r}")
    run_id = report_id(report)
    provenance = report.get("provenance", {})
    with connect(db_path) as connection:
        existing = connection.execute(
            "SELECT run_id FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if existing:
            return run_id, False
        connection.execute(
            """INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, report["created_at"], report["system"],
             report.get("dataset", ""), report["dataset_sha256"],
             provenance.get("team", ""), provenance.get("environment", ""),
             provenance.get("model", ""), provenance.get("prompt_version", ""),
             provenance.get("git_commit", ""),
             provenance.get("harness_version", ""),
             json.dumps(report["summary"], sort_keys=True),
             json.dumps(provenance, sort_keys=True),
             json.dumps(report, sort_keys=True)))
        for metric, value in report["summary"].items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                connection.execute(
                    "INSERT INTO metrics VALUES (?, ?, ?)",
                    (run_id, metric, float(value)))
        for slice_type, summary_key in (("tag", "slices"),
                                        ("language", "languages")):
            for name, entry in report["summary"].get(summary_key, {}).items():
                for metric, value in entry.items():
                    if metric != "cases" and isinstance(value, (int, float)):
                        connection.execute(
                            "INSERT INTO slices VALUES (?, ?, ?, ?, ?, ?)",
                            (run_id, slice_type, name, entry.get("cases", 0),
                             metric, float(value)))
    return run_id, True


def query_trends(db_path: str | Path, metric: str = "faithfulness",
                 system: str = "", team: str = "", environment: str = "",
                 dataset_sha256: str = "", limit: int = 50) -> list[dict]:
    """Return chronological metric points, newest `limit` runs."""
    clauses = ["m.metric = ?"]
    params: list = [metric]
    for column, value in (("r.system", system), ("r.team", team),
                          ("r.environment", environment),
                          ("r.dataset_sha256", dataset_sha256)):
        if value:
            clauses.append(f"{column} = ?")
            params.append(value)
    params.append(limit)
    with connect(db_path) as connection:
        rows = connection.execute(
            f"""SELECT r.run_id, r.created_at, r.system, r.dataset,
                       r.dataset_sha256, r.team, r.environment, r.model,
                       r.prompt_version, r.git_commit, m.metric, m.value
                FROM runs r JOIN metrics m ON m.run_id = r.run_id
                WHERE {' AND '.join(clauses)}
                ORDER BY r.created_at DESC, r.run_id DESC LIMIT ?""",
            params).fetchall()
    return [dict(row) for row in reversed(rows)]
