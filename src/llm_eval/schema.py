"""Schema versioning and backward-compatibility checks.

Reports and datasets are long-lived artifacts: baselines are committed,
trend stores accumulate history, and gates compare across harness versions.
Every new report carries `schema_version`; legacy reports without one are
accepted as schema 0 with a warning, and future schemas are refused rather
than silently misread.
"""

from __future__ import annotations

REPORT_SCHEMA_VERSION = 1
DATASET_SCHEMA_VERSION = 1
SUPPORTED_REPORT_SCHEMAS = (0, 1)
SUPPORTED_DATASET_SCHEMAS = (0, 1)


class SchemaError(ValueError):
    pass


def validate_report_schema(report: dict) -> list[str]:
    """Return compatibility warnings; raise SchemaError if unsupported."""
    version = report.get("schema_version", 0)
    if not isinstance(version, int) or isinstance(version, bool):
        raise SchemaError(f"report schema_version must be an integer, "
                          f"got {version!r}")
    if version not in SUPPORTED_REPORT_SCHEMAS:
        raise SchemaError(
            f"unsupported report schema_version {version}; this harness "
            f"supports {SUPPORTED_REPORT_SCHEMAS}")
    if version == 0:
        return ["legacy report without schema_version; treating as schema 0"]
    return []


def validate_dataset_schema(version: object, location: str) -> int:
    if version is None:
        return 0
    if not isinstance(version, int) or isinstance(version, bool):
        raise SchemaError(f"{location}: schema_version must be an integer")
    if version not in SUPPORTED_DATASET_SCHEMAS:
        raise SchemaError(
            f"{location}: unsupported dataset schema_version {version}; "
            f"this harness supports {SUPPORTED_DATASET_SCHEMAS}")
    return version
