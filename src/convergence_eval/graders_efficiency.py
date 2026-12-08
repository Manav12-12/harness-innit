from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

from convergence_eval.models import EfficiencyGrade


def _as_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    return int(value)


def _clean_id(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _extract_winner_id(trace_dict: Mapping[str, Any]) -> str | None:
    report = trace_dict.get("report")
    if isinstance(report, Mapping) and "winner_id" in report:
        return _clean_id(report.get("winner_id"))
    return _clean_id(trace_dict.get("winner_id"))


def _extract_cycle_top_id(cycle: Mapping[str, Any]) -> str | None:
    top_id = _clean_id(cycle.get("top_candidate_id"))
    if top_id is not None:
        return top_id
    ranking = cycle.get("ranking")
    if isinstance(ranking, Sequence) and not isinstance(ranking, (str, bytes)) and ranking:
        return _clean_id(ranking[0])
    return None


def _is_adversarial_phase(phase: str) -> bool:
    normalized = phase.strip().lower()
    if not normalized or normalized.startswith(("no_", "non_", "no-", "non-")):
        return False
    return (
        "adversarial" in normalized
        or "counter_search" in normalized
        or "counter-search" in normalized
        or "red_team" in normalized
        or "red-team" in normalized
    )


def _compute_stabilization_cycle(
    cycles: Sequence[Mapping[str, Any]],
    winner_id: str | None,
) -> int:
    if not cycles or winner_id is None:
        return 0

    stabilized_index: int | None = None
    for idx in range(len(cycles) - 1, -1, -1):
        if _extract_cycle_top_id(cycles[idx]) == winner_id:
            stabilized_index = idx
        else:
            break

    if stabilized_index is None:
        return 0
    return stabilized_index + 1


def _count_wasted_cycles(
    cycles: Sequence[Mapping[str, Any]],
    stabilization_cycle: int,
) -> int:
    if stabilization_cycle <= 0 or stabilization_cycle >= len(cycles):
        return 0

    wasted = 0
    prev_unknown = _as_int(cycles[stabilization_cycle - 1].get("unknown_critical_cells"))

    for idx in range(stabilization_cycle, len(cycles)):
        cycle = cycles[idx]
        ranking_flipped = bool(cycle.get("ranking_flipped", False))
        new_candidates_added = _as_int(cycle.get("new_candidates_added"))
        cur_unknown = _as_int(cycle.get("unknown_critical_cells"))
        objections_resolved = _as_int(cycle.get("objections_resolved"))

        unknown_decreased = cur_unknown < prev_unknown
        if (
            not ranking_flipped
            and new_candidates_added <= 0
            and not unknown_decreased
            and objections_resolved <= 0
        ):
            wasted += 1

        prev_unknown = cur_unknown

    return wasted


def _is_premature_stop(
    cycles: Sequence[Mapping[str, Any]],
    verdict_correct: bool,
) -> bool:
    if verdict_correct:
        return False
    if len(cycles) <= 1:
        return True

    has_adversarial = any(
        _is_adversarial_phase(str(cycle.get("phase", ""))) for cycle in cycles
    )
    last_cycle = cycles[-1]
    open_objections = _as_int(
        last_cycle.get("open_high_objections", last_cycle.get("open_objections"))
    )
    unknown_cells = _as_int(last_cycle.get("unknown_critical_cells"))
    return (not has_adversarial) and (open_objections > 0 or unknown_cells > 0)


def _extract_total_tokens(
    trace_dict: Mapping[str, Any],
    cycles: Sequence[Mapping[str, Any]],
) -> int:
    if "total_prompt_tokens" in trace_dict or "total_completion_tokens" in trace_dict:
        prompt_tokens = _as_int(trace_dict.get("total_prompt_tokens"))
        completion_tokens = _as_int(trace_dict.get("total_completion_tokens"))
        return max(0, prompt_tokens + completion_tokens)
    if "total_tokens" in trace_dict:
        return max(0, _as_int(trace_dict.get("total_tokens")))
    total = sum(
        _as_int(cycle.get("prompt_tokens")) + _as_int(cycle.get("completion_tokens"))
        for cycle in cycles
    )
    return max(0, total)


def _extract_search_calls(
    trace_dict: Mapping[str, Any],
    cycles: Sequence[Mapping[str, Any]],
) -> int:
    if "total_search_calls" in trace_dict:
        return max(0, _as_int(trace_dict.get("total_search_calls")))
    if "search_calls" in trace_dict:
        return max(0, _as_int(trace_dict.get("search_calls")))
    total = 0
    for cycle in cycles:
        queries = cycle.get("queries_issued")
        if isinstance(queries, Sequence) and not isinstance(queries, (str, bytes)):
            total += len(queries)
    return max(0, total)


def _extract_wall_clock_ms(
    trace_dict: Mapping[str, Any],
    cycles: Sequence[Mapping[str, Any]],
) -> int:
    if "total_duration_ms" in trace_dict:
        return max(0, _as_int(trace_dict.get("total_duration_ms")))
    if "wall_clock_ms" in trace_dict:
        return max(0, _as_int(trace_dict.get("wall_clock_ms")))
    total = sum(_as_int(cycle.get("duration_ms")) for cycle in cycles)
    return max(0, total)


def grade_efficiency(
    trace_dict: Mapping[str, Any],
    quality_score: float,
    verdict_correct: bool,
) -> EfficiencyGrade:
    """Grade meta-convergence efficiency for a schema-v1 RunTrace dict."""
    raw_cycles = trace_dict.get("cycles") or []
    cycles: list[Mapping[str, Any]] = [
        cycle for cycle in raw_cycles if isinstance(cycle, Mapping)
    ]

    cycles_total = len(cycles)
    winner_id = _extract_winner_id(trace_dict)
    stabilization_cycle = _compute_stabilization_cycle(cycles, winner_id)
    wasted_cycles = _count_wasted_cycles(cycles, stabilization_cycle)
    premature_stop = _is_premature_stop(cycles, bool(verdict_correct))

    total_tokens = _extract_total_tokens(trace_dict, cycles)
    search_calls = _extract_search_calls(trace_dict, cycles)
    wall_clock_ms = _extract_wall_clock_ms(trace_dict, cycles)

    score = float(quality_score)
    if math.isnan(score):
        raise ValueError("quality_score must not be NaN")

    quality_per_1k_tokens = (
        (score * 1000.0) / float(total_tokens) if total_tokens > 0 else 0.0
    )

    return EfficiencyGrade(
        cycles_total=cycles_total,
        stabilization_cycle=stabilization_cycle,
        wasted_cycles=wasted_cycles,
        premature_stop=premature_stop,
        total_tokens=total_tokens,
        search_calls=search_calls,
        wall_clock_ms=wall_clock_ms,
        quality_per_1k_tokens=quality_per_1k_tokens,
    )


@dataclass(frozen=True)
class _ParetoPoint:
    config_name: str
    avg_quality: float
    avg_tokens: float
    avg_cycles: float


def _extract_pareto_point(item: Mapping[str, Any] | Any) -> _ParetoPoint:
    if isinstance(item, Mapping):
        config_name = str(item["config_name"])
        avg_quality = float(item["avg_quality"])
        avg_tokens = float(item["avg_tokens"])
        avg_cycles = float(item["avg_cycles"])
    else:
        config_name = str(item.config_name)
        avg_quality = float(item.avg_quality)
        avg_tokens = float(item.avg_tokens)
        avg_cycles = float(item.avg_cycles)

    if any(math.isnan(v) for v in (avg_quality, avg_tokens, avg_cycles)):
        raise ValueError(
            f"Config {config_name!r} contains NaN in Pareto objective values"
        )

    return _ParetoPoint(
        config_name=config_name,
        avg_quality=avg_quality,
        avg_tokens=avg_tokens,
        avg_cycles=avg_cycles,
    )


def _dominates(candidate: _ParetoPoint, target: _ParetoPoint) -> bool:
    no_worse = (
        candidate.avg_quality >= target.avg_quality
        and candidate.avg_tokens <= target.avg_tokens
        and candidate.avg_cycles <= target.avg_cycles
    )
    strictly_better = (
        candidate.avg_quality > target.avg_quality
        or candidate.avg_tokens < target.avg_tokens
        or candidate.avg_cycles < target.avg_cycles
    )
    return no_worse and strictly_better


def compute_pareto_frontier(config_points: Sequence[Mapping[str, Any] | Any]) -> list[str]:
    """Return non-dominated config_name IDs maximizing quality while minimizing tokens and cycles."""
    points = [_extract_pareto_point(item) for item in config_points]
    if not points:
        return []

    frontier: list[str] = []
    seen: set[str] = set()
    for idx, point in enumerate(points):
        is_dominated = any(
            _dominates(other, point)
            for other_idx, other in enumerate(points)
            if other_idx != idx
        )
        if not is_dominated and point.config_name not in seen:
            seen.add(point.config_name)
            frontier.append(point.config_name)

    return frontier


__all__ = [
    "compute_pareto_frontier",
    "grade_efficiency",
]
