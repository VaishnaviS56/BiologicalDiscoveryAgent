from __future__ import annotations

import argparse
from pathlib import Path

try:
    from dotenv import find_dotenv, load_dotenv
except Exception:  # pragma: no cover - optional dependency
    def find_dotenv(*args, **kwargs) -> str:
        return ""

    def load_dotenv(*args, **kwargs) -> bool:
        return False

from evaluators.all_metrics import run_all_metrics_suite
from evaluators.single_turn import run_single_turn_example
from evaluators.utils import (
    SINGLE_TURN_DATASET,
    load_single_turn_specs,
)


DEFAULT_RESULTS_FILE = Path(__file__).with_name("singleturn_all_metrics_results.csv")


def main() -> None:
    load_dotenv(find_dotenv(usecwd=True), override=False)

    parser = argparse.ArgumentParser(
        description="Run single-turn cases with quality, tool accuracy, cost, and latency metrics."
    )
    parser.add_argument("--no-seed", action="store_true", help="Use the existing LangSmith dataset as-is.")
    parser.add_argument("--max-concurrency", type=int, default=0, help="LangSmith evaluation concurrency.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Examples per LangSmith experiment. Default 0 puts all selected cases in one experiment.",
    )
    parser.add_argument("--results-file", default=str(DEFAULT_RESULTS_FILE), help="CSV results output path.")
    parser.add_argument("--case", help="Run one case, such as ST-003.")
    parser.add_argument("--from-case", help="Run from this case onward, such as ST-003.")
    parser.add_argument(
        "--experiment-prefix",
        default="target-discovery-single-turn-all-metrics",
        help="LangSmith experiment prefix.",
    )
    parser.add_argument(
        "--add-to-human-review",
        action="store_true",
        help="Add each completed experiment to the annotation queue.",
    )
    args = parser.parse_args()

    if args.case and args.from_case:
        parser.error("Use either --case or --from-case, not both.")
    if args.case and not args.case.strip().upper().startswith("ST-"):
        parser.error("--case must be a single-turn id such as ST-003.")
    if args.from_case and not args.from_case.strip().upper().startswith("ST-"):
        parser.error("--from-case must be a single-turn id such as ST-003.")
    if args.batch_size < 0:
        parser.error("--batch-size cannot be negative.")

    results = run_all_metrics_suite(
        suite_name="single-turn",
        target=run_single_turn_example,
        dataset_name=SINGLE_TURN_DATASET,
        seed_specs=load_single_turn_specs(),
        seed_dataset=not args.no_seed,
        experiment_prefix=args.experiment_prefix,
        max_concurrency=args.max_concurrency,
        batch_size=args.batch_size,
        results_file=args.results_file,
        results_format="csv",
        add_to_human_review=args.add_to_human_review,
        case_id=args.case,
        from_case_id=args.from_case,
    )
    print(f"Single-turn experiments: {', '.join(result.experiment_name for result in results)}")
    print(f"Results checkpoint: {args.results_file}")


if __name__ == "__main__":
    main()
