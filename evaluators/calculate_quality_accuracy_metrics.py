from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
csv.field_size_limit(2147483647) 

try:
    from evaluators.tool_metrics import (
        coerce_tool_name,
        valid_tool_name,
        tool_ordering_score,
        tool_precision_score,
        tool_recall_score,
        tool_selection_score,
    )
except ModuleNotFoundError:
    from tool_metrics import (  # type: ignore[no-redef]
        coerce_tool_name,
        valid_tool_name,
        tool_ordering_score,
        tool_precision_score,
        tool_recall_score,
        tool_selection_score,
    )


DEFAULT_PATTERN = str(Path(__file__).with_name("quality_*.csv"))
GENERATED_PREFIXES = ("accuracy_", "metrics_", "qa_")
GENERATED_SUFFIXES = ("_accuracy", "_metrics", "_answers")
TEST_ID_RE = re.compile(r"^(?:ST|MT)-\d+$", re.IGNORECASE)

FIELDNAMES = [
    "source_file",
    "suite",
    "turn_type",
    "test_number",
    "test_id",
    "llm_provider",
    "tool_selection",
    "tool_precision",
    "tool_recall",
    "tool_ordering",
    "latency_seconds",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_cost_usd",
    "completion_cost_usd",
    "cost_usd",
    "called_tools_json",
    "required_tools_json",
    "optional_tools_json",
    "required_tool_groups_json",
]

SUMMARY_FIELDNAMES = [
    "source_file",
    "rows",
    "llm_provider",
    "avg_tool_selection",
    "avg_tool_precision",
    "avg_tool_recall",
    "avg_tool_ordering",
    "avg_latency_seconds",
    "sum_prompt_tokens",
    "sum_completion_tokens",
    "sum_total_tokens",
    "sum_prompt_cost_usd",
    "sum_completion_cost_usd",
    "sum_cost_usd",
]

METRIC_DEFINITIONS = {
    "tool_selection": (
        "Required-tool coverage. After aliasing and filtering to valid tools, "
        "score = matched required tools / total required tools. Required one-of "
        "groups count as matched when any valid tool in the group was called. "
        "If there are no required tools or required groups, score is 1.0."
    ),
    "tool_precision": (
        "Called-tool correctness. After aliasing and filtering to valid tools, "
        "score = called tools that are in required_tools or optional_tools / all called tools. "
        "If no valid tools were called, score is 1.0."
    ),
    "tool_recall": (
        "Expected-tool coverage. Without required groups, score = called tools that are in "
        "required_tools or optional_tools / all required+optional tools. With required groups, "
        "the required portion uses tool_selection; if optional tools are also present, the final "
        "score is the average of required coverage and optional coverage. If neither expected "
        "nor called valid tools exist, score is 1.0; if expected tools exist but none match, score is 0.0."
    ),
    "tool_ordering": (
        "Required-tool order check. Score is binary: 1 when each valid required tool appears in "
        "called_tools_json in the same relative order, otherwise 0. Required one-of groups only "
        "need at least one valid group member to be called. If order_matters is false, score is forced to 1."
    ),
    "latency_seconds": (
        "Elapsed target-run time in seconds, calculated as target_end_time - target_start_time. "
        "Blank when either timestamp is missing or unparsable."
    ),
    "total_tokens": (
        "Token count copied from evaluator_costs_json.total_tokens in the quality CSV. "
        "This is the recorded evaluator/quality cost field available in the CSV."
    ),
    "prompt_tokens": (
        "Prompt/input token count copied from evaluator_costs_json.prompt_tokens, "
        "falling back to evaluator_costs_json.input_tokens."
    ),
    "completion_tokens": (
        "Completion/output token count copied from evaluator_costs_json.completion_tokens, "
        "falling back to evaluator_costs_json.output_tokens."
    ),
    "cost_usd": (
        "Cost copied from evaluator_costs_json.total_cost, falling back to evaluator_costs_json.cost. "
        "This is the recorded evaluator/quality cost field available in the CSV."
    ),
    "prompt_cost_usd": (
        "Prompt/input cost copied from evaluator_costs_json.prompt_cost, "
        "falling back to evaluator_costs_json.input_cost."
    ),
    "completion_cost_usd": (
        "Completion/output cost copied from evaluator_costs_json.completion_cost, "
        "falling back to evaluator_costs_json.output_cost."
    ),
}


def _load_json(value: str) -> Any:
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _load_list(value: str) -> list[Any]:
    parsed = _load_json(value)
    return parsed if isinstance(parsed, list) else []


def _load_costs(value: str) -> dict[str, Any]:
    parsed = _load_json(value)
    return parsed if isinstance(parsed, dict) else {}


def _truthy(value: str) -> bool:
    return str(value or "").strip().lower() not in {"", "0", "false", "no", "none"}


def _parse_datetime(value: str) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _latency_seconds(row: dict[str, str]) -> str:
    start = _parse_datetime(row.get("target_start_time", ""))
    end = _parse_datetime(row.get("target_end_time", ""))
    if not start or not end:
        return ""
    return f"{(end - start).total_seconds():.3f}"


def _number(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_number(value: float | None) -> str:
    if value is None:
        return ""
    if value.is_integer():
        return str(int(value))
    return f"{value:.12g}"


def _valid_source_row(row: dict[str, str]) -> bool:
    return bool(TEST_ID_RE.match(str(row.get("test_id") or "").strip()))


def _cost_or_tokens(row: dict[str, str], *keys: str) -> str:
    costs = _load_costs(row.get("evaluator_costs_json", ""))
    for key in keys:
        value = _number(costs.get(key))
        if value is not None:
            return _format_number(value)
    return ""


def _output_path_for(input_path: Path, output_dir: Path | None) -> Path:
    output_name = f"accuracy_{input_path.name}"
    return (output_dir / output_name) if output_dir else input_path.with_name(output_name)


def _expand_inputs(patterns: Iterable[str], *, exclude_combined: bool) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if not matches and Path(pattern).is_file():
            matches = [pattern]
        for match in matches:
            path = Path(match)
            if not path.is_file():
                continue
            if exclude_combined and path.name == "quality_results_review_combined.csv":
                continue
            if path.stem.endswith(GENERATED_SUFFIXES) or path.name.startswith(GENERATED_PREFIXES):
                continue
            if path not in paths:
                paths.append(path)
    return sorted(paths)


def calculate_file(input_path: Path, output_path: Path) -> tuple[int, dict[str, str]]:
    if output_path.resolve() == input_path.resolve():
        raise ValueError("Output path must be different from the input CSV path.")

    output_rows: list[dict[str, str]] = []
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{input_path} has no CSV header")

        skipped_rows = 0
        for row in reader:
            if not _valid_source_row(row):
                skipped_rows += 1
                continue

            called_tools = [
                tool_name
                for tool in _load_list(row.get("called_tools_json", ""))
                if (tool_name := valid_tool_name(tool))
            ]
            required_tools = [
                tool_name
                for tool in _load_list(row.get("required_tools_json", ""))
                if (tool_name := valid_tool_name(tool))
            ]
            optional_tools = [
                tool_name
                for tool in _load_list(row.get("optional_tools_json", ""))
                if (tool_name := valid_tool_name(tool))
            ]
            required_groups = [
                [tool_name for tool in group if (tool_name := valid_tool_name(tool))]
                for group in _load_list(row.get("required_tool_groups_json", ""))
                if isinstance(group, list)
            ]
            required_groups = [group for group in required_groups if group]
            order_matters = _truthy(row.get("order_matters", "True"))

            output_rows.append(
                {
                    "source_file": str(input_path),
                    "suite": row.get("suite", ""),
                    "turn_type": row.get("turn_type", ""),
                    "test_number": row.get("test_number", ""),
                    "test_id": row.get("test_id", ""),
                    "llm_provider": row.get("model", ""),
                    "tool_selection": _format_number(
                        tool_selection_score(called_tools, required_tools, required_groups)
                    ),
                    "tool_precision": _format_number(
                        tool_precision_score(called_tools, required_tools, optional_tools)
                    ),
                    "tool_recall": _format_number(
                        tool_recall_score(called_tools, required_tools, optional_tools, required_groups)
                    ),
                    "tool_ordering": str(
                        1
                        if not order_matters
                        else tool_ordering_score(called_tools, required_tools, optional_tools, required_groups)
                    ),
                    "latency_seconds": _latency_seconds(row),
                    "prompt_tokens": _cost_or_tokens(row, "prompt_tokens", "input_tokens"),
                    "completion_tokens": _cost_or_tokens(row, "completion_tokens", "output_tokens"),
                    "total_tokens": _cost_or_tokens(row, "total_tokens"),
                    "prompt_cost_usd": _cost_or_tokens(row, "prompt_cost", "input_cost"),
                    "completion_cost_usd": _cost_or_tokens(row, "completion_cost", "output_cost"),
                    "cost_usd": _cost_or_tokens(row, "total_cost", "cost"),
                    "called_tools_json": json.dumps(called_tools, ensure_ascii=False),
                    "required_tools_json": json.dumps(required_tools, ensure_ascii=False),
                    "optional_tools_json": json.dumps(optional_tools, ensure_ascii=False),
                    "required_tool_groups_json": json.dumps(required_groups, ensure_ascii=False),
                }
            )

    if skipped_rows:
        print(
            f"Skipped {skipped_rows} malformed row(s) in {input_path}; "
            "expected test_id values like ST-001 or MT-001.",
            file=sys.stderr,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(output_rows)

    return len(output_rows), summarize_rows(input_path, output_rows)


def _average(rows: list[dict[str, str]], key: str) -> str:
    values = [_number(row.get(key)) for row in rows]
    numbers = [value for value in values if value is not None]
    if not numbers:
        return ""
    return _format_number(sum(numbers) / len(numbers))


def _sum(rows: list[dict[str, str]], key: str) -> str:
    values = [_number(row.get(key)) for row in rows]
    numbers = [value for value in values if value is not None]
    if not numbers:
        return ""
    return _format_number(sum(numbers))


def summarize_rows(input_path: Path, rows: list[dict[str, str]]) -> dict[str, str]:
    providers = sorted({row.get("llm_provider", "") for row in rows if row.get("llm_provider", "")})
    return {
        "source_file": str(input_path),
        "rows": str(len(rows)),
        "llm_provider": ",".join(providers),
        "avg_tool_selection": _average(rows, "tool_selection"),
        "avg_tool_precision": _average(rows, "tool_precision"),
        "avg_tool_recall": _average(rows, "tool_recall"),
        "avg_tool_ordering": _average(rows, "tool_ordering"),
        "avg_latency_seconds": _average(rows, "latency_seconds"),
        "sum_prompt_tokens": _sum(rows, "prompt_tokens"),
        "sum_completion_tokens": _sum(rows, "completion_tokens"),
        "sum_total_tokens": _sum(rows, "total_tokens"),
        "sum_prompt_cost_usd": _sum(rows, "prompt_cost_usd"),
        "sum_completion_cost_usd": _sum(rows, "completion_cost_usd"),
        "sum_cost_usd": _sum(rows, "cost_usd"),
    }


def write_summary(path: Path, summaries: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)


def print_metric_definitions() -> None:
    print("Metric definitions used by calculate_quality_accuracy_metrics.py:")
    print()
    for name, definition in METRIC_DEFINITIONS.items():
        print(f"{name}:")
        print(f"  {definition}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate run_evals.py-style accuracy metrics from quality_*.csv files."
    )
    parser.add_argument(
        "csv_files",
        nargs="*",
        help="Input quality_*.csv files or glob patterns. Defaults to evaluators/quality_*.csv.",
    )
    parser.add_argument(
        "-f",
        "--file",
        action="append",
        default=[],
        help="Input quality CSV file to process. Can be used more than once.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="",
        help="Output CSV path. Only valid when one input CSV is selected.",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Directory for generated CSVs. Defaults to writing beside each input CSV.",
    )
    parser.add_argument(
        "--summary-output",
        default="",
        help="Optional summary CSV path with averages and sums per source file.",
    )
    parser.add_argument(
        "--exclude-combined",
        action="store_true",
        help="Skip quality_results_review_combined.csv when using the default quality_*.csv glob.",
    )
    parser.add_argument(
        "--print-definitions",
        action="store_true",
        help="Print metric definitions and exit without reading or writing CSV files.",
    )
    args = parser.parse_args()

    if args.print_definitions:
        print_metric_definitions()
        return

    input_patterns = [*args.file, *args.csv_files] or [DEFAULT_PATTERN]
    input_paths = _expand_inputs(input_patterns, exclude_combined=args.exclude_combined)
    if not input_paths:
        raise SystemExit("No source quality CSV files matched.")
    if args.output and len(input_paths) != 1:
        raise SystemExit("--output can only be used with one input CSV.")

    output_dir = Path(args.output_dir) if args.output_dir else None
    summaries: list[dict[str, str]] = []
    for input_path in input_paths:
        output_path = Path(args.output) if args.output else _output_path_for(input_path, output_dir)
        row_count, summary = calculate_file(input_path, output_path)
        summaries.append(summary)
        print(f"Saved {row_count} row(s) to {output_path}")

    if args.summary_output:
        summary_path = Path(args.summary_output)
        write_summary(summary_path, summaries)
        print(f"Saved {len(summaries)} summary row(s) to {summary_path}")


if __name__ == "__main__":
    main()
