from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from dotenv import find_dotenv, load_dotenv
except Exception:  # pragma: no cover - optional dependency
    def find_dotenv(*args, **kwargs) -> str:
        return ""

    def load_dotenv(*args, **kwargs) -> bool:
        return False


def _case_prefix(case_id: str) -> str:
    return case_id.strip().split("-", 1)[0].upper()


def _load_case(case_id: str, *, seed_dataset: bool) -> Any:
    from evaluators.utils import (
        SINGLE_TURN_DATASET,
        ensure_dataset,
        example_identifier,
        list_dataset_examples,
        load_single_turn_specs,
    )

    if _case_prefix(case_id) != "ST":
        raise ValueError("--case must be a single-turn case id like ST-003.")

    if seed_dataset:
        ensure_dataset(SINGLE_TURN_DATASET, load_single_turn_specs())

    wanted = case_id.strip().lower()
    for example in list_dataset_examples(SINGLE_TURN_DATASET):
        if example_identifier(example).lower() == wanted:
            return example
    raise ValueError(f"No single-turn dataset example found with id {case_id!r}.")


def _row_value(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(key, default)
    return getattr(row, key, default)


def _result_value(result: Any, key: str, default: Any = None) -> Any:
    if isinstance(result, dict):
        return result.get(key, default)
    return getattr(result, key, default)


def _outputs_from_run(run: Any) -> dict[str, Any]:
    outputs = getattr(run, "outputs", None)
    if isinstance(outputs, dict):
        nested = outputs.get("output")
        return nested if isinstance(nested, dict) else outputs
    return {}


def _query_from_example(example: Any) -> str:
    inputs = getattr(example, "inputs", {}) or {}
    return str(inputs.get("query") or "")


def _answer_from_outputs(outputs: dict[str, Any]) -> str:
    answer = str(outputs.get("answer") or "").strip()
    if answer:
        return answer

    nested = outputs.get("output")
    if isinstance(nested, dict):
        answer = str(nested.get("answer") or "").strip()
        if answer:
            return answer

    for message in reversed(list(outputs.get("messages") or [])):
        if isinstance(message, dict) and message.get("content"):
            return str(message["content"]).strip()
    return ""


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


def _metric_lines(result_row: Any) -> list[str]:
    from evaluators.single_turn import _trace_usage

    run = _row_value(result_row, "run")
    evaluation_results = _row_value(result_row, "evaluation_results")
    metrics: dict[str, Any] = {}

    for result in _row_value(evaluation_results, "results", []) or []:
        key = str(_result_value(result, "key", "") or "")
        if not key:
            continue
        metrics[key] = _result_value(result, "score", "")
        comment = _result_value(result, "comment", "")
        if comment:
            metrics[f"{key}_comment"] = comment

    usage = _trace_usage(run)
    metrics.setdefault("prompt_tokens", usage.get("prompt_tokens", ""))
    metrics.setdefault("completion_tokens", usage.get("completion_tokens", ""))
    metrics.setdefault("total_tokens", usage.get("total_tokens", ""))
    metrics.setdefault("prompt_cost_usd", usage.get("prompt_cost", ""))
    metrics.setdefault("completion_cost_usd", usage.get("completion_cost", ""))
    metrics.setdefault("cost_usd", usage.get("total_cost", metrics.get("cost_usd", "")))

    ordered_keys = [
        "tool_selection",
        "tool_precision",
        "tool_recall",
        "tool_ordering",
        "response_groundedness",
        "response_groundedness_comment",
        "evidence_validity",
        "evidence_validity_comment",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_cost_usd",
        "completion_cost_usd",
        "cost_usd",
        "latency_seconds",
    ]
    return [f"{key}: {_format_value(metrics.get(key, ''))}" for key in ordered_keys]


def _report_text(case_id: str, example: Any, result_row: Any, experiment_name: str, output_path: Path) -> str:
    run = _row_value(result_row, "run")
    outputs = _outputs_from_run(run)

    lines = [
        f"Single-turn case report: {case_id}",
        f"Generated at: {datetime.now(timezone.utc).isoformat()}",
        f"Experiment: {experiment_name}",
        f"Output file: {output_path}",
        "",
        "Synthesized answer",
        "",
        f"Query: {_query_from_example(example)}",
        "Answer:",
        _answer_from_outputs(outputs),
        "",
        "Metrics",
        "",
    ]
    lines.extend(_metric_lines(result_row))
    lines.append("")
    return "\n".join(lines)


def _default_output_path(case_id: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    name = f"singleturn_case_report_{case_id.lower()}_{timestamp}.txt"
    return Path(__file__).with_name("final") / name


def main() -> None:
    load_dotenv(find_dotenv(usecwd=True), override=False)

    parser = argparse.ArgumentParser(
        description=(
            "Run one single-turn evaluation case, print the final synthesized answer, "
            "and save the answer plus metrics to a text report."
        )
    )
    parser.add_argument("--case", required=True, help="Single-turn case id to run, such as ST-003.")
    parser.add_argument("--provider", help="Optional LLM_PROVIDER override for the target agent.")
    parser.add_argument(
        "--output",
        default="",
        help="Text report path. Defaults to evaluators/final/singleturn_case_report_<case>_<timestamp>.txt.",
    )
    parser.add_argument("--no-seed", action="store_true", help="Use the existing LangSmith dataset as-is.")
    parser.add_argument("--max-concurrency", type=int, default=0, help="LangSmith evaluate concurrency.")
    parser.add_argument(
        "--experiment-prefix",
        default="target-discovery-single-turn-case-report",
        help="LangSmith experiment prefix for this one-case run.",
    )
    args = parser.parse_args()

    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider.strip().lower()

    from langsmith.evaluation import evaluate

    from evaluators.run_quality_evals import QUALITY_EVALUATORS
    from evaluators.single_turn import TOOL_EVALUATORS, run_single_turn_example

    case_id = args.case.strip().upper()
    example = _load_case(case_id, seed_dataset=not args.no_seed)
    output_path = Path(args.output) if args.output else _default_output_path(case_id)

    results = evaluate(
        run_single_turn_example,
        data=[example],
        evaluators=[*TOOL_EVALUATORS, *QUALITY_EVALUATORS],
        experiment_prefix=f"{args.experiment_prefix}-{case_id.lower()}",
        max_concurrency=args.max_concurrency,
    )
    rows = list(results)
    if not rows:
        raise RuntimeError(f"LangSmith evaluate returned no rows for {case_id}.")

    report = _report_text(case_id, example, rows[0], str(getattr(results, "experiment_name", "") or ""), output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Failed: {exc}", file=sys.stderr)
        raise
