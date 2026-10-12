from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path
from typing import Iterable
import sys
csv.field_size_limit(2147483647) 


FIELDNAMES = ("test_number", "llm_provider", "user_question", "final_answer")
DEFAULT_PATTERN = str(Path(__file__).with_name("quality_*.csv"))
GENERATED_PREFIXES = ("metrics_", "qa_")
GENERATED_SUFFIXES = ("_metrics", "_answers")


def _expand_inputs(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if not matches and Path(pattern).is_file():
            matches = [pattern]
        for match in matches:
            path = Path(match)
            if not path.is_file():
                continue
            if path.stem.endswith(GENERATED_SUFFIXES) or path.name.startswith(GENERATED_PREFIXES):
                continue
            if path not in paths:
                paths.append(path)
    return sorted(paths)


def _default_output_path(input_path: Path, output_dir: Path | None) -> Path:
    output_name = f"qa_{input_path.name}"
    return (output_dir / output_name) if output_dir else input_path.with_name(output_name)


def extract_answers(input_path: Path, output_path: Path) -> int:
    if output_path.resolve() == input_path.resolve():
        raise ValueError(
            "Output path must be different from the input CSV path. "
            "Use --output or --output-dir with a different file name."
        )

    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{input_path} has no CSV header")

        rows = []
        for row in reader:
            final_answer = row.get("final_answer") or row.get("target_error") or ""
            rows.append(
                {
                    "test_number": row.get("test_number") or "",
                    "llm_provider": row.get("model") or row.get("llm_provider") or "",
                    "user_question": row.get("user_query") or "",
                    "final_answer": final_answer,
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Extract test number, LLM provider, user question, and final answer "
            "from quality_*.csv files."
        )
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
    args = parser.parse_args()

    input_patterns = [*args.file, *args.csv_files] or [DEFAULT_PATTERN]
    input_paths = _expand_inputs(input_patterns)
    if not input_paths:
        raise SystemExit("No source quality CSV files matched.")
    if args.output and len(input_paths) != 1:
        raise SystemExit("--output can only be used with one input CSV.")

    output_dir = Path(args.output_dir) if args.output_dir else None
    for input_path in input_paths:
        output_path = Path(args.output) if args.output else _default_output_path(input_path, output_dir)
        row_count = extract_answers(input_path, output_path)
        print(f"Saved {row_count} row(s) to {output_path}")


if __name__ == "__main__":
    main()
