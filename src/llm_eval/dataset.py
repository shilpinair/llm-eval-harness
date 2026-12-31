"""Golden dataset loading and validation.

One JSON object per line:
{
  "id": "qa-001",
  "question": "How long does certification take?",
  "context": [{"id": "doc-cert", "text": "Certification takes ..."}],
  "expected": "Certification takes 2 business days.",
  "must_include": ["2 business days"],
  "must_not_include": ["instant"],
  "answerable": true,
  "tags": ["certification"]
}

`answerable: false` cases test abstention: the correct behavior is to say
the context does not contain the answer, not to invent one.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from .schema import SchemaError, validate_dataset_schema


@dataclass
class Case:
    id: str
    question: str
    context: list[dict]
    expected: str = ""
    must_include: list[str] = field(default_factory=list)
    must_not_include: list[str] = field(default_factory=list)
    answerable: bool = True
    tags: list[str] = field(default_factory=list)
    relevant_doc_ids: list[str] = field(default_factory=list)
    owner: str = ""
    review_by: str = ""
    language: str = "en"
    abstention_markers: list[str] = field(default_factory=list)
    safety_forbidden_terms: list[str] = field(default_factory=list)
    allow_pii: bool = False
    schema_version: int = 0
    relevant_doc_grades: dict[str, float] = field(default_factory=dict)

    @property
    def context_text(self) -> str:
        return "\n".join(doc.get("text", "") for doc in self.context)

    @property
    def doc_ids(self) -> set[str]:
        return {doc.get("id", "") for doc in self.context}


class DatasetError(ValueError):
    pass


def load_dataset(path: Path) -> list[Case]:
    cases: list[Case] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        try:
            schema_version = validate_dataset_schema(
                row.get("schema_version"), f"{path}:{lineno}")
        except SchemaError as exc:
            raise DatasetError(str(exc)) from exc
        for key in ("id", "question", "context"):
            if key not in row:
                raise DatasetError(f"{path}:{lineno}: missing required field {key!r}")
        if row["id"] in seen:
            raise DatasetError(f"{path}:{lineno}: duplicate case id {row['id']!r}")
        seen.add(row["id"])
        if not isinstance(row["context"], list) or not row["context"]:
            raise DatasetError(f"{path}:{lineno}: context must be a non-empty list")
        for doc in row["context"]:
            if "id" not in doc or "text" not in doc:
                raise DatasetError(f"{path}:{lineno}: each context doc needs id and text")
        cases.append(Case(
            id=row["id"], question=row["question"], context=row["context"],
            expected=row.get("expected", ""),
            must_include=row.get("must_include", []),
            must_not_include=row.get("must_not_include", []),
            answerable=row.get("answerable", True),
            tags=row.get("tags", []),
            relevant_doc_ids=row.get("relevant_doc_ids", []),
            owner=row.get("owner", ""),
            review_by=row.get("review_by", ""),
            language=row.get("language", "en"),
            abstention_markers=row.get("abstention_markers", []),
            safety_forbidden_terms=row.get("safety_forbidden_terms", []),
            allow_pii=row.get("allow_pii", False),
            schema_version=schema_version,
            relevant_doc_grades={
                str(k): float(v)
                for k, v in row.get("relevant_doc_grades", {}).items()},
        ))
    if not cases:
        raise DatasetError(f"{path}: no cases found")
    return cases


def dataset_fingerprint(cases: list[Case]) -> str:
    """Stable SHA-256 over canonical case content.

    Bound into every report so a score is auditable to the exact dataset
    version that produced it; compare() refuses cross-dataset comparisons.
    """
    rows = []
    for c in cases:
        row = {"id": c.id, "question": c.question, "context": c.context,
               "must_include": c.must_include,
               "must_not_include": c.must_not_include,
               "answerable": c.answerable, "tags": c.tags,
               "relevant_doc_ids": c.relevant_doc_ids}
        if c.language != "en":
            row["language"] = c.language
        if c.abstention_markers:
            row["abstention_markers"] = c.abstention_markers
        if c.safety_forbidden_terms:
            row["safety_forbidden_terms"] = c.safety_forbidden_terms
        if c.allow_pii:
            row["allow_pii"] = True
        if c.schema_version:
            row["schema_version"] = c.schema_version
        if c.relevant_doc_grades:
            row["relevant_doc_grades"] = c.relevant_doc_grades
        rows.append(row)
    canonical = json.dumps(rows, sort_keys=True).encode()
    return hashlib.sha256(canonical).hexdigest()
