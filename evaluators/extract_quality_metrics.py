from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any
import sys
csv.field_size_limit(2147483647) 


IDENTIFIER_COLUMNS = ("test_case", "llm_provider")
JSON_METRIC_COLUMNS = ("quality_scores_json", "evaluator_costs_json")
DIRECT_METRIC_SUFFIXES = ("_score", "_tokens", "_cost", "_duration", "_seconds")
DIRECT_METRIC_NAMES = {
    "latency",
    "elapsed",
    "duration",
    "input_tokens",
    "output_tokens",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "input_cost",
    "output_cost",
    "prompt_cost",
    "completion_cost",
    "total_cost",
    "cost",
}
TEST_ID_RE = re.compile(r"^(?:ST|MT)-\d+$", re.IGNORECASE)


def _slug(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def _load_json_object(value: str) -> dict[str, Any]:
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _flatten_metrics(prefix: str, value: Any) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            name = _slug(f"{prefix}_{key}" if prefix else str(key))
            metrics.update(_flatten_metrics(name, item))
        return metrics
    if isinstance(value, list):
        return {}
    if value not in (None, ""):
        metrics[prefix] = value
    return metrics


def _is_direct_metric_column(name: str) -> bool:
    normalized = _slug(name)
    return normalized in DIRECT_METRIC_NAMES or normalized.endswith(DIRECT_METRIC_SUFFIXES)


def _parse_datetime(value: str) -> datetime | None:
    if not value:
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = f"{normalized[:-1]}+00:00"
    try:
        return datetime.fromisoformat(normalized)
    except ValueError:
        return None


def _duration_seconds(row: dict[str, str]) -> str:
    start = _parse_datetime(row.get("target_start_time", ""))
    end = _parse_datetime(row.get("target_end_time", ""))
    if not start or not end:
        return ""
    return f"{(end - start).total_seconds():.3f}"


def _valid_source_row(row: dict[str, str]) -> bool:
    return bool(TEST_ID_RE.match(str(row.get("test_id") or "").strip()))


def _json_metrics(column: str, value: str) -> dict[str, Any]:
    parsed = _load_json_object(value)
    if column == "evaluator_costs_json":
        return _flatten_metrics("", parsed)
    if column == "quality_scores_json":
        return {
            f"{_slug(key)}_score": item
            for key, item in parsed.items()
            if item not in (None, "", [], {})
        }
    return _flatten_metrics(column.removesuffix("_json"), parsed)


def _output_path_for(input_path: Path) -> Path:
    return input_path.with_name(f"metrics_{input_path.name}")


def extract_metrics(input_path: Path, output_path: Path) -> int:
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{input_path} has no CSV header")

        extracted_rows: list[dict[str, Any]] = []
        metric_columns: list[str] = []

        def add_metric_column(column: str) -> None:
            if column not in metric_columns and column not in IDENTIFIER_COLUMNS:
                metric_columns.append(column)

        skipped_rows = 0
        for row in reader:
            if not _valid_source_row(row):
                skipped_rows += 1
                continue

            extracted: dict[str, Any] = {
                "test_case": row.get("test_id") or row.get("test_number") or "",
                "llm_provider": row.get("model") or row.get("llm_provider") or "",
            }

            for column in reader.fieldnames:
                if column in JSON_METRIC_COLUMNS:
                    continue
                if _is_direct_metric_column(column) and row.get(column) not in (None, ""):
                    metric_name = _slug(column)
                    extracted[metric_name] = row[column]
                    add_metric_column(metric_name)

            for column in JSON_METRIC_COLUMNS:
                for metric_name, metric_value in _json_metrics(column, row.get(column, "")).items():
                    if metric_name in extracted:
                        continue
                    extracted[metric_name] = metric_value
                    add_metric_column(metric_name)

            duration = _duration_seconds(row)
            if duration:
                extracted["target_duration_seconds"] = duration
                add_metric_column("target_duration_seconds")

            extracted_rows.append(extracted)

    if skipped_rows:
        print(
            f"Skipped {skipped_rows} malformed row(s) in {input_path}; "
            "expected test_id values like ST-001 or MT-001.",
            file=sys.stderr,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [*IDENTIFIER_COLUMNS, *metric_columns]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(extracted_rows)

    return len(extracted_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract test case, LLM provider, and recorded metrics from a quality_*.csv file."
    )
    parser.add_argument("csv_file", help="Input quality_*.csv file")
    parser.add_argument(
        "-o",
        "--output",
        default="",
        help="Output CSV path. Defaults to <input>_metrics.csv beside the input file.",
    )
    args = parser.parse_args()

    input_path = Path(args.csv_file)
    if not input_path.is_file():
        raise SystemExit(f"Input CSV not found: {input_path}")

    output_path = Path(args.output) if args.output else _output_path_for(input_path)
    if output_path.resolve() == input_path.resolve():
        raise SystemExit(
            "Output path must be different from the input CSV path. "
            "Use --output with a different file name."
        )
    row_count = extract_metrics(input_path, output_path)
    print(f"Saved {row_count} row(s) to {output_path}")


if __name__ == "__main__":
    main()
