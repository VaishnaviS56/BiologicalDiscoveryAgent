from __future__ import annotations

import argparse
import csv
import glob
import random
from pathlib import Path
from typing import Iterable


DEFAULT_PATTERN = str(Path(__file__).with_name("qa_*.csv"))
DEFAULT_OUTPUT = str(Path(__file__).with_name("combined_qa_random.csv"))


def _expand_inputs(patterns: Iterable[str], output_path: Path) -> list[Path]:
    paths: list[Path] = []
    output_resolved = output_path.resolve()
    for pattern in patterns:
        matches = glob.glob(pattern)
        if not matches and Path(pattern).is_file():
            matches = [pattern]
        for match in matches:
            path = Path(match)
            if not path.is_file():
                continue
            if path.resolve() == output_resolved:
                continue
            if path not in paths:
                paths.append(path)
    return sorted(paths)


def combine_qa_files(input_paths: list[Path], output_path: Path, seed: int | None) -> int:
    rows: list[dict[str, str]] = []
    fieldnames: list[str] = []

    for path in input_paths:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                continue
            for field in reader.fieldnames:
                if field not in fieldnames:
                    fieldnames.append(field)
            rows.extend(dict(row) for row in reader)

    rng = random.Random(seed)
    rng.shuffle(rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine qa_*.csv files into one randomly shuffled CSV."
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Input qa_*.csv files or glob patterns. Defaults to evaluators/qa_*.csv.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_OUTPUT,
        help="Output CSV path. Defaults to evaluators/combined_qa_random.csv.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for a reproducible shuffle.",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    input_paths = _expand_inputs(args.files or [DEFAULT_PATTERN], output_path)
    if not input_paths:
        raise SystemExit("No QA CSV files matched.")

    row_count = combine_qa_files(input_paths, output_path, args.seed)
    print(f"Combined {len(input_paths)} file(s), saved {row_count} shuffled row(s) to {output_path}")


if __name__ == "__main__":
    main()
