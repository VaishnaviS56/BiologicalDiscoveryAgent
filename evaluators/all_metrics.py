from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable

from langsmith.evaluation import evaluate

from evaluators.hallucination import (
    evaluate_evidence_validity,
    evaluate_response_groundedness,
)
from evaluators.human_review import add_experiment_to_queue
from evaluators.single_turn import (
    evaluate_cost,
    evaluate_latency,
    evaluate_tool_ordering,
    evaluate_tool_precision,
    evaluate_tool_recall,
    evaluate_tool_selection,
    evaluate_total_tokens,
    _trace_usage,
)
from evaluators.utils import (
    append_batch_results,
    chunked,
    ensure_dataset,
    extract_tool_calls,
    list_dataset_examples,
    select_dataset_examples,
)


CSV_FIELDNAMES = [
    "suite",
    "batch_number",
    "dataset_position",
    "test_id",
    "experiment",
    "target_run_id",
    "target_trace_id",
    "target_status",
    "target_error",
    "target_start_time",
    "target_end_time",
    "user_query",
    "messages_json",
    "final_answer",
    "called_tools_json",
    "tool_history_json",
    "required_tools_json",
    "optional_tools_json",
    "required_tool_groups_json",
    "order_matters",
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


def evaluate_prompt_tokens(run: Any, example: Any) -> dict[str, Any]:
    return {"key": "prompt_tokens", "score": _trace_usage(run).get("prompt_tokens")}


def evaluate_completion_tokens(run: Any, example: Any) -> dict[str, Any]:
    return {"key": "completion_tokens", "score": _trace_usage(run).get("completion_tokens")}


def evaluate_prompt_cost(run: Any, example: Any) -> dict[str, Any]:
    return {"key": "prompt_cost_usd", "score": _trace_usage(run).get("prompt_cost")}


def evaluate_completion_cost(run: Any, example: Any) -> dict[str, Any]:
    return {"key": "completion_cost_usd", "score": _trace_usage(run).get("completion_cost")}


ALL_METRIC_EVALUATORS = [
    evaluate_tool_selection,
    evaluate_tool_precision,
    evaluate_tool_recall,
    evaluate_tool_ordering,
    evaluate_response_groundedness,
    evaluate_evidence_validity,
    evaluate_prompt_tokens,
    evaluate_completion_tokens,
    evaluate_total_tokens,
    evaluate_prompt_cost,
    evaluate_completion_cost,
    evaluate_cost,
    evaluate_latency,
]


def _value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _compact_json(value: Any) -> str:
    if value in (None, "", [], {}):
        return ""
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def _target_output(run: Any) -> dict[str, Any]:
    outputs = _value(run, "outputs", {})
    if not isinstance(outputs, dict):
        return {}
    nested = outputs.get("output")
    return nested if isinstance(nested, dict) else outputs


def _final_answer(outputs: dict[str, Any]) -> str:
    for key in ("answer", "final_answer", "response", "result"):
        value = outputs.get(key)
        if value not in (None, "", [], {}):
            return str(value)

    for message in reversed(list(outputs.get("messages") or [])):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or message.get("type") or "").lower()
        if role in {"assistant", "ai"} and message.get("content"):
            return str(message["content"])
    return ""


def _user_query(inputs: dict[str, Any]) -> str:
    if inputs.get("query"):
        return str(inputs["query"])
    messages = inputs.get("messages")
    if not isinstance(messages, list):
        return str(messages or "")
    queries: list[str] = []
    for message in messages:
        if isinstance(message, str):
            queries.append(message)
        elif isinstance(message, dict):
            content = message.get("content") or message.get("text")
            if content:
                queries.append(str(content))
        else:
            content = getattr(message, "content", None)
            if content:
                queries.append(str(content))
    return "\n\n".join(queries)


def _csv_row(
    result_row: Any,
    *,
    suite_name: str,
    experiment_name: str,
    batch_number: int,
    dataset_position: int,
) -> dict[str, Any]:
    example = _value(result_row, "example")
    run = _value(result_row, "run")
    evaluation_results = _value(result_row, "evaluation_results")
    example_inputs = _value(example, "inputs", {}) or {}
    example_outputs = _value(example, "outputs", {}) or {}
    example_metadata = _value(example, "metadata", {}) or {}
    outputs = _target_output(run)
    tool_history = list(outputs.get("tool_history") or [])

    metrics: dict[str, Any] = {}
    for result in _value(evaluation_results, "results", []) or []:
        key = str(_value(result, "key", "") or "")
        if not key:
            continue
        metrics[key] = _value(result, "score", "")
        comment = _value(result, "comment", "")
        if comment:
            metrics[f"{key}_comment"] = comment

    return {
        "suite": suite_name,
        "batch_number": batch_number,
        "dataset_position": dataset_position,
        "test_id": str(example_metadata.get("id") or _value(example, "id", "")),
        "experiment": experiment_name,
        "target_run_id": str(_value(run, "id", "") or ""),
        "target_trace_id": str(_value(run, "trace_id", "") or ""),
        "target_status": str(_value(run, "status", "") or ""),
        "target_error": str(_value(run, "error", "") or ""),
        "target_start_time": str(_value(run, "start_time", "") or ""),
        "target_end_time": str(_value(run, "end_time", "") or ""),
        "user_query": _user_query(example_inputs),
        "messages_json": _compact_json(example_inputs.get("messages")),
        "final_answer": _final_answer(outputs),
        "called_tools_json": _compact_json(extract_tool_calls(run)),
        "tool_history_json": _compact_json(tool_history),
        "required_tools_json": _compact_json(example_outputs.get("required_tools")),
        "optional_tools_json": _compact_json(example_outputs.get("optional_tools")),
        "required_tool_groups_json": _compact_json(example_outputs.get("required_tool_groups")),
        "order_matters": example_outputs.get("order_matters", ""),
        "tool_selection": metrics.get("tool_selection", ""),
        "tool_precision": metrics.get("tool_precision", ""),
        "tool_recall": metrics.get("tool_recall", ""),
        "tool_ordering": metrics.get("tool_ordering", ""),
        "response_groundedness": metrics.get("response_groundedness", ""),
        "response_groundedness_comment": metrics.get("response_groundedness_comment", ""),
        "evidence_validity": metrics.get("evidence_validity", ""),
        "evidence_validity_comment": metrics.get("evidence_validity_comment", ""),
        "prompt_tokens": metrics.get("prompt_tokens", ""),
        "completion_tokens": metrics.get("completion_tokens", ""),
        "total_tokens": metrics.get("total_tokens", ""),
        "prompt_cost_usd": metrics.get("prompt_cost_usd", ""),
        "completion_cost_usd": metrics.get("completion_cost_usd", ""),
        "cost_usd": metrics.get("cost_usd", ""),
        "latency_seconds": metrics.get("latency_seconds", ""),
    }


def _initialize_csv(path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES).writeheader()
    return output_path


def _append_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        writer.writerows(rows)


def run_all_metrics_suite(
    *,
    suite_name: str,
    target: Callable[[dict[str, Any]], dict[str, Any]],
    dataset_name: str,
    seed_specs: list[dict[str, Any]],
    seed_dataset: bool,
    experiment_prefix: str,
    max_concurrency: int,
    batch_size: int,
    results_file: str | Path,
    results_format: str = "text",
    add_to_human_review: bool = False,
    case_id: str | None = None,
    from_case_id: str | None = None,
):
    """Run one suite with every tool, quality, usage, cost, and latency evaluator."""

    if seed_dataset:
        ensure_dataset(dataset_name, seed_specs)

    all_examples = list_dataset_examples(dataset_name)
    examples, first_position = select_dataset_examples(
        all_examples,
        case_id=case_id,
        from_case_id=from_case_id,
    )
    if not examples:
        raise ValueError(f"No examples selected from dataset {dataset_name!r}.")

    if results_format not in {"text", "csv"}:
        raise ValueError("results_format must be either 'text' or 'csv'.")
    csv_path = _initialize_csv(results_file) if results_format == "csv" else None

    effective_batch_size = batch_size if batch_size > 0 else len(examples)
    results = []
    for batch_number, batch in enumerate(chunked(examples, effective_batch_size), start=1):
        suffix = f"-batch-{batch_number}" if batch_size > 0 else ""
        batch_results = evaluate(
            target,
            data=batch,
            evaluators=ALL_METRIC_EVALUATORS,
            experiment_prefix=f"{experiment_prefix}{suffix}",
            max_concurrency=max_concurrency,
        )
        rows = list(batch_results)
        batch_start = first_position + ((batch_number - 1) * effective_batch_size)
        batch_end = batch_start + len(batch) - 1
        if csv_path is not None:
            _append_csv_rows(
                csv_path,
                [
                    _csv_row(
                        row,
                        suite_name=suite_name,
                        experiment_name=batch_results.experiment_name,
                        batch_number=batch_number,
                        dataset_position=batch_start + row_offset,
                    )
                    for row_offset, row in enumerate(rows)
                ],
            )
        else:
            append_batch_results(
                results_file=results_file,
                suite_name=f"{suite_name}-all-metrics",
                experiment_name=batch_results.experiment_name,
                batch_number=batch_number,
                batch_start=batch_start,
                batch_end=batch_end,
                total_examples=len(all_examples),
                rows=rows,
            )
        if add_to_human_review:
            add_experiment_to_queue(batch_results.experiment_name)
        results.append(batch_results)

    return results
