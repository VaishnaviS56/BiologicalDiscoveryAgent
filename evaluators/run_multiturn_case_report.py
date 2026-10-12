from __future__ import annotations

import argparse
import os
import sys
import uuid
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


def _dedupe_tool_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in history:
        key = repr(
            (
                row.get("tool") or row.get("tool_name") or row.get("name"),
                row.get("args"),
                row.get("result"),
            )
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped


def _answer_from_state(state: dict[str, Any]) -> str:
    answer = str(state.get("answer") or "").strip()
    if answer:
        return answer

    for message in reversed(list(state.get("messages") or [])):
        content = getattr(message, "content", None)
        if content:
            return str(content).strip()
        if isinstance(message, dict) and message.get("content"):
            return str(message["content"]).strip()
    return ""


def run_multi_turn_case_with_turn_answers(inputs: dict[str, Any]) -> dict[str, Any]:
    """Replay a multi-turn example and retain the synthesized answer for every turn."""

    from evaluators.multi_turn import get_compiled_graph
    from evaluators.utils import coerce_human_message, sanitize_agent_output

    messages = [coerce_human_message(message) for message in inputs.get("messages", [])]
    thread_id = str(uuid.uuid4())
    history = []
    cumulative_tool_history: list[dict[str, Any]] = []
    final_state: dict[str, Any] = {}
    turn_answers: list[dict[str, str]] = []

    for turn_number, message in enumerate(messages, start=1):
        history.append(message)
        final_state = get_compiled_graph().invoke(
            {
                "query": str(message.content),
                "messages": list(history),
                "tool_history": list(cumulative_tool_history),
                "memory_summary": "",
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        history = list(final_state.get("messages") or history)
        cumulative_tool_history = _dedupe_tool_history(
            list(final_state.get("tool_history") or cumulative_tool_history)
        )
        turn_answers.append(
            {
                "turn": str(turn_number),
                "query": str(message.content),
                "answer": _answer_from_state(final_state),
            }
        )

    final_state = {**final_state, "tool_history": cumulative_tool_history}
    output = sanitize_agent_output(final_state)
    output["per_turn_answers"] = turn_answers
    return output


def _case_prefix(case_id: str) -> str:
    return case_id.strip().split("-", 1)[0].upper()


def _load_case(case_id: str, *, seed_dataset: bool) -> Any:
    from evaluators.utils import (
        MULTI_TURN_DATASET,
        ensure_dataset,
        example_identifier,
        list_dataset_examples,
        load_multi_turn_specs,
    )

    if _case_prefix(case_id) != "MT":
        raise ValueError("--case must be a multi-turn case id like MT-003.")

    if seed_dataset:
        ensure_dataset(MULTI_TURN_DATASET, load_multi_turn_specs())

    wanted = case_id.strip().lower()
    for example in list_dataset_examples(MULTI_TURN_DATASET):
        if example_identifier(example).lower() == wanted:
            return example
    raise ValueError(f"No multi-turn dataset example found with id {case_id!r}.")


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


def _report_text(case_id: str, result_row: Any, experiment_name: str, output_path: Path) -> str:
    run = _row_value(result_row, "run")
    outputs = _outputs_from_run(run)
    per_turn_answers = outputs.get("per_turn_answers")
    if not isinstance(per_turn_answers, list):
        per_turn_answers = []

    lines = [
        f"Multi-turn case report: {case_id}",
        f"Generated at: {datetime.now(timezone.utc).isoformat()}",
        f"Experiment: {experiment_name}",
        f"Output file: {output_path}",
        "",
        "Per-turn synthesized answers",
        "",
    ]

    for item in per_turn_answers:
        if not isinstance(item, dict):
            continue
        lines.extend(
            [
                f"Turn {item.get('turn')}",
                f"Query: {item.get('query') or ''}",
                "Answer:",
                str(item.get("answer") or "").strip(),
                "",
            ]
        )

    if not per_turn_answers:
        lines.extend(["No per-turn answers were captured.", ""])

    lines.extend(["Metrics", ""])
    lines.extend(_metric_lines(result_row))
    lines.append("")
    return "\n".join(lines)


def _default_output_path(case_id: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    name = f"multiturn_case_report_{case_id.lower()}_{timestamp}.txt"
    return Path(__file__).with_name("final") / name


def main() -> None:
    load_dotenv(find_dotenv(usecwd=True), override=False)

    parser = argparse.ArgumentParser(
        description=(
            "Run one multi-turn evaluation case, print every turn's final synthesized answer, "
            "and save answers plus metrics to a text report."
        )
    )
    parser.add_argument("--case", required=True, help="Multi-turn case id to run, such as MT-003.")
    parser.add_argument("--provider", help="Optional LLM_PROVIDER override for the target agent.")
    parser.add_argument(
        "--output",
        default="",
        help="Text report path. Defaults to evaluators/multiturn_case_report_<case>_<timestamp>.txt.",
    )
    parser.add_argument("--no-seed", action="store_true", help="Use the existing LangSmith dataset as-is.")
    parser.add_argument("--max-concurrency", type=int, default=1, help="LangSmith evaluate concurrency.")
    parser.add_argument(
        "--experiment-prefix",
        default="target-discovery-multi-turn-case-report",
        help="LangSmith experiment prefix for this one-case run.",
    )
    args = parser.parse_args()

    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider.strip().lower()

    from langsmith.evaluation import evaluate

    from evaluators.run_quality_evals import QUALITY_EVALUATORS
    from evaluators.single_turn import TOOL_EVALUATORS

    case_id = args.case.strip().upper()
    example = _load_case(case_id, seed_dataset=not args.no_seed)
    output_path = Path(args.output) if args.output else _default_output_path(case_id)

    results = evaluate(
        run_multi_turn_case_with_turn_answers,
        data=[example],
        evaluators=[*TOOL_EVALUATORS, *QUALITY_EVALUATORS],
        experiment_prefix=f"{args.experiment_prefix}-{case_id.lower()}",
        max_concurrency=args.max_concurrency,
    )
    rows = list(results)
    if not rows:
        raise RuntimeError(f"LangSmith evaluate returned no rows for {case_id}.")

    report = _report_text(case_id, rows[0], str(getattr(results, "experiment_name", "") or ""), output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Failed: {exc}", file=sys.stderr)
        raise
