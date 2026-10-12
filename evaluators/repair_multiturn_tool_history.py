from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Any, Iterable

try:
    from evaluators.tool_metrics import valid_tool_name
except ModuleNotFoundError:
    from tool_metrics import valid_tool_name  # type: ignore[no-redef]


TOOL_HISTORY_FIELDS = ("called_tools_json", "tool_history_json", "tool_outputs_text")


def _load_json(value: str) -> Any:
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _compact_json(value: Any) -> str:
    if value in (None, "", [], {}):
        return ""
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _expand_patterns(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if not matches and Path(pattern).is_file():
            matches = [pattern]
        for match in matches:
            path = Path(match)
            if path.is_file() and path not in paths:
                paths.append(path)
    return sorted(paths)


def _trace_paths_from_rows(rows: list[dict[str, str]]) -> list[Path]:
    paths: list[Path] = []
    for row in rows:
        raw = str(row.get("source_trace_file") or "").strip()
        if not raw:
            continue
        path = Path(raw)
        if path.is_file() and path not in paths:
            paths.append(path)
    return sorted(paths)


def _sort_key(run: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(run.get("dotted_order") or ""),
        str(run.get("start_time") or ""),
        str(run.get("id") or ""),
    )


def _run_id(run: dict[str, Any]) -> str:
    return str(run.get("id") or run.get("run_id") or "").strip()


def _trace_id(run: dict[str, Any]) -> str:
    return str(run.get("trace_id") or "").strip()


def _parent_id(run: dict[str, Any]) -> str:
    return str(run.get("parent_run_id") or run.get("parent_run_ids") or "").strip()


def _iter_nested_runs(value: Any):
    if isinstance(value, dict):
        yield value
        for key in ("child_runs", "children", "runs"):
            for child in _as_list(value.get(key)):
                yield from _iter_nested_runs(child)
        for key in ("inputs", "outputs", "extra"):
            nested = value.get(key)
            if isinstance(nested, (dict, list)):
                yield from _iter_nested_runs(nested)
    elif isinstance(value, list):
        for item in value:
            yield from _iter_nested_runs(item)


def _tool_name_from_run(run: dict[str, Any]) -> str:
    run_type = str(run.get("run_type") or run.get("type") or "").lower()
    name = str(run.get("name") or "").strip()
    if run_type == "tool":
        return valid_tool_name(name)
    return valid_tool_name(name)


def _tool_result_from_run(run: dict[str, Any]) -> Any:
    outputs = run.get("outputs")
    if outputs not in (None, "", [], {}):
        return outputs
    return run.get("error") or ""


def _tool_history_from_output(value: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            for row in _as_list(item.get("tool_history")):
                if isinstance(row, dict):
                    found.append(row)
            for key in ("meta", "output", "outputs"):
                nested = item.get(key)
                if isinstance(nested, (dict, list)):
                    visit(nested)
        elif isinstance(item, list):
            for nested in item:
                visit(nested)

    visit(value)
    return found


def _canonical_tool_history(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        name = valid_tool_name(row.get("tool") or row.get("tool_name") or row.get("name") or "")
        if not name:
            continue
        normalized = {
            "tool": name,
            "args": row.get("args") or row.get("inputs") or {},
            "result": row.get("result") or row.get("outputs") or row.get("error") or "",
        }
        key = repr((normalized["tool"], normalized["args"], normalized["result"]))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(normalized)
    return deduped


def _called_tools(tool_history: list[dict[str, Any]]) -> list[str]:
    called: list[str] = []
    for row in tool_history:
        name = valid_tool_name(row.get("tool") or row.get("tool_name") or row.get("name") or "")
        if name and name not in called:
            called.append(name)
    return called


def _tool_outputs_text(tool_history: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for row in tool_history:
        chunks.append(f"Tool: {row.get('tool') or ''}\nOutput:\n{row.get('result') or ''}")
    return "\n\n".join(chunks)


class TraceIndex:
    def __init__(self) -> None:
        self.by_run_id: dict[str, dict[str, Any]] = {}
        self.by_trace_id: dict[str, list[dict[str, Any]]] = {}

    def add(self, run: dict[str, Any]) -> None:
        for nested in _iter_nested_runs(run):
            if not isinstance(nested, dict):
                continue
            run_id = _run_id(nested)
            trace_id = _trace_id(nested)
            if run_id:
                self.by_run_id[run_id] = nested
            if trace_id:
                self.by_trace_id.setdefault(trace_id, []).append(nested)

    @classmethod
    def from_files(cls, trace_paths: list[Path]) -> "TraceIndex":
        index = cls()
        for path in trace_paths:
            with path.open("r", encoding="utf-8-sig") as handle:
                for line_number, line in enumerate(handle, start=1):
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        run = json.loads(raw)
                    except json.JSONDecodeError as exc:
                        print(f"Skipping invalid JSON at {path}:{line_number}: {exc}", flush=True)
                        continue
                    if isinstance(run, dict):
                        index.add(run)
        for trace_runs in index.by_trace_id.values():
            trace_runs.sort(key=_sort_key)
        return index

    def recover_tool_history(self, row: dict[str, str]) -> list[dict[str, Any]]:
        target_run_id = str(row.get("target_run_id") or "").strip()
        target_trace_id = str(row.get("target_trace_id") or "").strip()
        candidates: list[dict[str, Any]] = []

        if target_trace_id:
            candidates.extend(self.by_trace_id.get(target_trace_id, []))

        target_run = self.by_run_id.get(target_run_id) if target_run_id else None
        if target_run:
            candidates.extend(list(_iter_nested_runs(target_run)))
            candidates.extend(_tool_history_from_output(target_run.get("outputs")))

        history: list[dict[str, Any]] = []
        for run in sorted(candidates, key=_sort_key):
            if not isinstance(run, dict):
                continue
            name = _tool_name_from_run(run)
            if not name:
                continue
            history.append(
                {
                    "tool": name,
                    "args": run.get("inputs") or {},
                    "result": _tool_result_from_run(run),
                }
            )

        for item in candidates:
            history.extend(_tool_history_from_output(item))

        return _canonical_tool_history(history)


def repair_csv(
    csv_path: Path,
    output_path: Path,
    trace_index: TraceIndex,
    *,
    multi_only: bool,
) -> tuple[int, int, int]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    for field in TOOL_HISTORY_FIELDS:
        if field not in fieldnames:
            fieldnames.append(field)

    repaired = skipped = unchanged = 0
    for row in rows:
        is_multi = str(row.get("turn_type") or "").lower() == "multi" or str(row.get("test_id") or "").startswith("MT-")
        if multi_only and not is_multi:
            skipped += 1
            continue

        recovered = trace_index.recover_tool_history(row)
        if not recovered:
            skipped += 1
            continue

        old_called = _load_json(row.get("called_tools_json", "")) or []
        new_called = _called_tools(recovered)
        if old_called == new_called and row.get("tool_history_json"):
            unchanged += 1
            continue

        row["called_tools_json"] = _compact_json(new_called)
        row["tool_history_json"] = _compact_json(recovered)
        row["tool_outputs_text"] = _tool_outputs_text(recovered)
        repaired += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    return repaired, skipped, unchanged


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Repair quality CSV tool_history/called_tools from downloaded LangSmith JSONL traces. "
            "This cannot recover missing earlier-turn tools from the CSV alone."
        )
    )
    parser.add_argument("csv_file", help="quality_*.csv file to repair")
    parser.add_argument(
        "--trace-files",
        nargs="*",
        default=[],
        help="Downloaded LangSmith JSONL trace files or glob patterns. Defaults to source_trace_file paths in the CSV.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="",
        help="Output CSV path. Defaults to repaired_<input name> beside the input.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the input CSV after repair.",
    )
    parser.add_argument(
        "--all-rows",
        action="store_true",
        help="Repair all rows, not just multi-turn/MT rows.",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv_file)
    if not csv_path.is_file():
        raise SystemExit(f"CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    trace_paths = _expand_patterns(args.trace_files) if args.trace_files else _trace_paths_from_rows(rows)
    if not trace_paths:
        raise SystemExit(
            "No trace JSONL files found. Download traces first, or pass --trace-files. "
            "The CSV alone does not contain enough information to recover missing earlier-turn tools."
        )

    output_path = csv_path if args.in_place else Path(args.output or csv_path.with_name(f"repaired_{csv_path.name}"))
    if output_path.resolve() == csv_path.resolve() and not args.in_place:
        raise SystemExit("Refusing to overwrite input without --in-place.")

    trace_index = TraceIndex.from_files(trace_paths)
    repaired, skipped, unchanged = repair_csv(
        csv_path,
        output_path,
        trace_index,
        multi_only=not args.all_rows,
    )
    print(
        f"Saved {output_path}. repaired={repaired}, skipped_no_trace_or_non_multi={skipped}, unchanged={unchanged}, "
        f"trace_files={len(trace_paths)}"
    )


if __name__ == "__main__":
    main()
