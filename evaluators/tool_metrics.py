from __future__ import annotations

from typing import Any, Iterable


TOOL_NAME_ALIASES = {
    "run_deg_r_analysis": "deg_analysis",
    "enrichr_pathways": "pathway",
    "build_weighted_graph_from_string_files": "rwr_analysis",
    "top_rwr_genes": "rwr_analysis",
    "fetch_openalex_papers_and_genes": "literature",
    "run_literature_agent": "research_literature",
    "primekg": "primekg_query",
}

VALID_TOOL_NAMES = {
    "literature",
    "research_literature",
    "deg_analysis",
    "srp_metadata",
    "rwr_analysis",
    "pathway",
    "hypothesis",
    "primekg_query",
    "opentargets_association",
    "l1000cds2_query",
    "pubchem_drug_lookup",
    "druggability",
}


def coerce_tool_name(value: Any) -> str:
    name = str(value or "").strip().strip('"').strip("'")
    return TOOL_NAME_ALIASES.get(name, name)


def valid_tool_name(value: Any) -> str:
    name = coerce_tool_name(value)
    return name if name in VALID_TOOL_NAMES else ""


def normalize_tools(tools: list[str]) -> set[str]:
    return {valid_tool_name(tool) for tool in tools or [] if valid_tool_name(tool)}


def normalize_tool_groups(groups: Iterable[Iterable[str]] | None) -> list[set[str]]:
    normalized: list[set[str]] = []
    for group in groups or []:
        tools = normalize_tools(list(group))
        if tools:
            normalized.append(tools)
    return normalized


def tool_selection_score(
    called_tools: list[str],
    required_tools: list[str],
    required_tool_groups: list[list[str]] | None = None,
) -> float:
    called = normalize_tools(called_tools)
    required = normalize_tools(required_tools)
    required_groups = normalize_tool_groups(required_tool_groups)

    denominator = len(required) + len(required_groups)
    if not denominator:
        return 1.0

    matched = len(called & required)
    matched += sum(1 for group in required_groups if called & group)
    return matched / denominator


def tool_precision_score(
    called_tools: list[str],
    required_tools: list[str],
    optional_tools: list[str],
) -> float:
    called = normalize_tools(called_tools)
    allowed = normalize_tools(required_tools) | normalize_tools(optional_tools)

    if not called:
        return 1.0

    return len(called & allowed) / len(called)


def tool_recall_score(
    called_tools: list[str],
    required_tools: list[str],
    optional_tools: list[str],
    required_tool_groups: list[list[str]] | None = None,
) -> float:
    called = normalize_tools(called_tools)
    allowed = normalize_tools(required_tools) | normalize_tools(optional_tools)
    required_groups = normalize_tool_groups(required_tool_groups)

    if required_groups:
        required_score = tool_selection_score(called_tools, required_tools, required_tool_groups)
        optional = normalize_tools(optional_tools)
        if optional:
            return (required_score + (len(called & optional) / len(optional))) / 2
        return required_score

    if not allowed and not called:
        return 1.0
    if not allowed:
        return 0.0

    return len(called & allowed) / len(allowed)


def tool_ordering_score(
    called_tools: list[str],
    required_tools: list[str],
    optional_tools: list[str],
    required_tool_groups: list[list[str]] | None = None,
) -> int:
    required_groups = normalize_tool_groups(required_tool_groups)
    if not required_tools and not required_groups and not (
        normalize_tools(required_tools) | normalize_tools(optional_tools)
    ):
        return 1

    canonical_called = [name for tool in called_tools if (name := valid_tool_name(tool))]
    current_position = -1
    for required_tool in required_tools:
        tool = valid_tool_name(required_tool)
        if not tool:
            continue
        found = False
        for index in range(current_position + 1, len(canonical_called)):
            if canonical_called[index] == tool:
                current_position = index
                found = True
                break
        if not found:
            return 0

    called = normalize_tools(called_tools)
    for group in required_groups:
        if not called & group:
            return 0

    return 1
