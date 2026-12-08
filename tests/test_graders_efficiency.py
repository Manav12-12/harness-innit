from __future__ import annotations

import pytest

from convergence_eval.graders_efficiency import (
    compute_pareto_frontier,
    grade_efficiency,
)
from convergence_eval.models import EfficiencyGrade, SuiteResult


def _make_cycle(
    cycle_index: int,
    *,
    phase: str = "adversarial",
    top_candidate_id: str | None = "cand-a",
    ranking: list[str] | None = None,
    ranking_flipped: bool = False,
    new_candidates_added: int = 0,
    unknown_critical_cells: int = 0,
    open_high_objections: int = 0,
    objections_resolved: int = 0,
    queries_issued: list[str] | None = None,
    prompt_tokens: int = 400,
    completion_tokens: int = 100,
    duration_ms: int = 150,
) -> dict:
    effective_ranking = (
        list(ranking)
        if ranking is not None
        else ([top_candidate_id] if top_candidate_id is not None else [])
    )
    return {
        "cycle_index": cycle_index,
        "phase": phase,
        "ranking": effective_ranking,
        "top_candidate_id": top_candidate_id,
        "ranking_flipped": ranking_flipped,
        "new_candidates_added": new_candidates_added,
        "unknown_critical_cells": unknown_critical_cells,
        "open_high_objections": open_high_objections,
        "objections_resolved": objections_resolved,
        "queries_issued": list(queries_issued or [f"query-{cycle_index}"]),
        "retrieved_urls": [],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "duration_ms": duration_ms,
    }


def _make_trace(
    *,
    winner_id: str | None = "cand-a",
    cycles: list[dict] | None = None,
    total_prompt_tokens: int = 1200,
    total_completion_tokens: int = 300,
    total_search_calls: int = 3,
    total_duration_ms: int = 450,
    stop_reason: str = "converged",
) -> dict:
    return {
        "schema_version": 1,
        "run_id": "run-test",
        "query": "test query",
        "mode": "full_convergence",
        "model_name": "mock",
        "cycles": list(cycles) if cycles is not None else [],
        "retrieved_evidence": [],
        "report": {
            "winner_id": winner_id,
            "winner_name": winner_id or "",
            "playbook_steps": [],
            "cited_urls": [],
            "unverified_citations": [],
            "unknowns": [],
        },
        "stop_reason": stop_reason,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_search_calls": total_search_calls,
        "total_duration_ms": total_duration_ms,
    }


def test_efficiency_grader_distinguishes_oscillation_wasted_cycles_and_premature_stop() -> None:
    # A -> A -> A with no gap reduction after cycle 1 -> stabilization_cycle=1, wasted_cycles=2
    trace_aaa = _make_trace(
        winner_id="A",
        cycles=[
            _make_cycle(1, phase="diverge", top_candidate_id="A", unknown_critical_cells=0),
            _make_cycle(2, phase="adversarial", top_candidate_id="A", unknown_critical_cells=0),
            _make_cycle(3, phase="adversarial", top_candidate_id="A", unknown_critical_cells=0),
        ],
        total_prompt_tokens=1500,
        total_completion_tokens=500,
        total_search_calls=4,
        total_duration_ms=600,
    )
    wasted = grade_efficiency(trace_aaa, quality_score=0.9, verdict_correct=True)
    assert isinstance(wasted, EfficiencyGrade)
    assert wasted.cycles_total == 3
    assert wasted.stabilization_cycle == 1
    assert wasted.wasted_cycles == 2
    assert wasted.premature_stop is False
    assert wasted.total_tokens == 2000
    assert wasted.search_calls == 4
    assert wasted.wall_clock_ms == 600
    assert wasted.quality_per_1k_tokens == pytest.approx(0.45)

    # A -> A where cycle 2 resolves a substantive objection (objections_resolved=1) -> useful, wasted_cycles=0
    trace_aa_resolved_objection = _make_trace(
        winner_id="A",
        cycles=[
            _make_cycle(
                1,
                phase="diverge",
                top_candidate_id="A",
                open_high_objections=1,
                objections_resolved=0,
            ),
            _make_cycle(
                2,
                phase="adversarial",
                top_candidate_id="A",
                ranking_flipped=False,
                new_candidates_added=0,
                unknown_critical_cells=0,
                open_high_objections=0,
                objections_resolved=1,
            ),
        ],
    )
    obj_resolved = grade_efficiency(
        trace_aa_resolved_objection, quality_score=0.92, verdict_correct=True
    )
    assert obj_resolved.cycles_total == 2
    assert obj_resolved.stabilization_cycle == 1
    assert obj_resolved.wasted_cycles == 0
    assert obj_resolved.premature_stop is False

    # A -> B -> A (oscillated back to A on cycle 3) -> stabilization_cycle=3, wasted_cycles=0
    trace_aba = _make_trace(
        winner_id="A",
        cycles=[
            _make_cycle(1, phase="diverge", top_candidate_id="A"),
            _make_cycle(2, phase="adversarial", top_candidate_id="B", ranking_flipped=True),
            _make_cycle(3, phase="adversarial", top_candidate_id="A", ranking_flipped=True),
        ],
    )
    osc = grade_efficiency(trace_aba, quality_score=0.9, verdict_correct=True)
    assert osc.cycles_total == 3
    assert osc.stabilization_cycle == 3
    assert osc.wasted_cycles == 0
    assert osc.premature_stop is False

    # Stopped at cycle 1 with wrong answer -> premature_stop=True
    trace_single_wrong = _make_trace(
        winner_id="trap",
        cycles=[
            _make_cycle(1, phase="single_step", top_candidate_id="trap"),
        ],
    )
    early = grade_efficiency(trace_single_wrong, quality_score=0.2, verdict_correct=False)
    assert early.cycles_total == 1
    assert early.stabilization_cycle == 1
    assert early.wasted_cycles == 0
    assert early.premature_stop is True


def test_wasted_cycles_credits_unknown_reduction_new_candidates_and_ranking_flip() -> None:
    # Cycle 2 reduces unknown cells (2 -> 1), cycle 3 reduces again (1 -> 0): neither wasted.
    trace_unknowns = _make_trace(
        winner_id="A",
        cycles=[
            _make_cycle(1, phase="diverge", top_candidate_id="A", unknown_critical_cells=2),
            _make_cycle(2, phase="adversarial", top_candidate_id="A", unknown_critical_cells=1),
            _make_cycle(3, phase="adversarial", top_candidate_id="A", unknown_critical_cells=0),
        ],
    )
    grade_unknowns = grade_efficiency(trace_unknowns, quality_score=0.9, verdict_correct=True)
    assert grade_unknowns.stabilization_cycle == 1
    assert grade_unknowns.wasted_cycles == 0

    # Cycle 2 adds a new candidate, cycle 3 flips secondary ranking: neither wasted.
    trace_progress = _make_trace(
        winner_id="A",
        cycles=[
            _make_cycle(1, phase="diverge", top_candidate_id="A"),
            _make_cycle(2, phase="adversarial", top_candidate_id="A", new_candidates_added=1),
            _make_cycle(3, phase="adversarial", top_candidate_id="A", ranking_flipped=True),
        ],
    )
    grade_progress = grade_efficiency(trace_progress, quality_score=0.88, verdict_correct=True)
    assert grade_progress.stabilization_cycle == 1
    assert grade_progress.wasted_cycles == 0

    # Cycle 2 resolves objection (useful), cycle 3 makes zero progress (wasted).
    trace_useful_then_wasted = _make_trace(
        winner_id="A",
        cycles=[
            _make_cycle(1, phase="diverge", top_candidate_id="A", open_high_objections=1),
            _make_cycle(2, phase="adversarial", top_candidate_id="A", objections_resolved=1),
            _make_cycle(3, phase="adversarial", top_candidate_id="A", objections_resolved=0),
        ],
    )
    grade_mixed_1 = grade_efficiency(
        trace_useful_then_wasted, quality_score=0.9, verdict_correct=True
    )
    assert grade_mixed_1.stabilization_cycle == 1
    assert grade_mixed_1.wasted_cycles == 1

    # Cycle 2 makes zero progress (wasted), cycle 3 resolves objection (useful).
    trace_wasted_then_useful = _make_trace(
        winner_id="A",
        cycles=[
            _make_cycle(1, phase="diverge", top_candidate_id="A", open_high_objections=1),
            _make_cycle(2, phase="adversarial", top_candidate_id="A", open_high_objections=1),
            _make_cycle(3, phase="adversarial", top_candidate_id="A", objections_resolved=1),
        ],
    )
    grade_mixed_2 = grade_efficiency(
        trace_wasted_then_useful, quality_score=0.9, verdict_correct=True
    )
    assert grade_mixed_2.stabilization_cycle == 1
    assert grade_mixed_2.wasted_cycles == 1


def test_premature_stop_distinguishes_missing_adversarial_gaps_and_correct_single_cycle() -> None:
    # Stopped after 2 non-adversarial cycles with open high objection and wrong verdict -> premature
    trace_no_adv_open_obj = _make_trace(
        winner_id="wrong",
        cycles=[
            _make_cycle(1, phase="diverge", top_candidate_id="wrong", open_high_objections=1),
            _make_cycle(2, phase="no_adversarial", top_candidate_id="wrong", open_high_objections=1),
        ],
    )
    assert (
        grade_efficiency(trace_no_adv_open_obj, quality_score=0.4, verdict_correct=False).premature_stop
        is True
    )

    # Stopped after 2 non-adversarial cycles with unknown critical cells and wrong verdict -> premature
    trace_no_adv_unknowns = _make_trace(
        winner_id="wrong",
        cycles=[
            _make_cycle(1, phase="diverge", top_candidate_id="wrong", unknown_critical_cells=2),
            _make_cycle(2, phase="refine", top_candidate_id="wrong", unknown_critical_cells=1),
        ],
    )
    assert (
        grade_efficiency(trace_no_adv_unknowns, quality_score=0.4, verdict_correct=False).premature_stop
        is True
    )

    # Ran adversarial cycle, still wrong verdict -> not premature_stop (adversarial verification ran)
    trace_with_adv_wrong = _make_trace(
        winner_id="wrong",
        cycles=[
            _make_cycle(1, phase="diverge", top_candidate_id="wrong", open_high_objections=1),
            _make_cycle(2, phase="adversarial", top_candidate_id="wrong", open_high_objections=1),
        ],
    )
    assert (
        grade_efficiency(trace_with_adv_wrong, quality_score=0.4, verdict_correct=False).premature_stop
        is False
    )

    # Single cycle that got the verdict right -> not premature_stop
    trace_single_right = _make_trace(
        winner_id="A",
        cycles=[_make_cycle(1, phase="single_step", top_candidate_id="A")],
    )
    assert (
        grade_efficiency(trace_single_right, quality_score=0.85, verdict_correct=True).premature_stop
        is False
    )

    # Zero cycles with wrong verdict -> premature_stop
    trace_empty = _make_trace(winner_id=None, cycles=[])
    empty_grade = grade_efficiency(trace_empty, quality_score=0.0, verdict_correct=False)
    assert empty_grade.cycles_total == 0
    assert empty_grade.stabilization_cycle == 0
    assert empty_grade.wasted_cycles == 0
    assert empty_grade.premature_stop is True


def test_stabilization_cycle_edge_cases_and_zero_token_guard() -> None:
    # Converges at cycle 2, wastes cycle 3: B -> A -> A
    trace_baa = _make_trace(
        winner_id="A",
        cycles=[
            _make_cycle(1, phase="diverge", top_candidate_id="B"),
            _make_cycle(2, phase="adversarial", top_candidate_id="A", ranking_flipped=True),
            _make_cycle(3, phase="adversarial", top_candidate_id="A"),
        ],
        total_prompt_tokens=0,
        total_completion_tokens=0,
    )
    grade_baa = grade_efficiency(trace_baa, quality_score=0.95, verdict_correct=True)
    assert grade_baa.stabilization_cycle == 2
    assert grade_baa.wasted_cycles == 1
    assert grade_baa.total_tokens == 0
    assert grade_baa.quality_per_1k_tokens == 0.0

    # Final cycle does not match report winner_id -> stabilization_cycle=0, wasted_cycles=0
    trace_mismatch = _make_trace(
        winner_id="A",
        cycles=[
            _make_cycle(1, phase="diverge", top_candidate_id="A"),
            _make_cycle(2, phase="adversarial", top_candidate_id="B"),
        ],
    )
    grade_mismatch = grade_efficiency(trace_mismatch, quality_score=0.5, verdict_correct=False)
    assert grade_mismatch.stabilization_cycle == 0
    assert grade_mismatch.wasted_cycles == 0


def test_efficiency_grader_falls_back_to_cycle_totals_when_top_level_missing() -> None:
    trace_minimal = {
        "cycles": [
            {
                "cycle_index": 1,
                "phase": "diverge",
                "ranking": ["A", "B"],
                "prompt_tokens": 600,
                "completion_tokens": 200,
                "queries_issued": ["q1", "q2"],
                "duration_ms": 120,
            },
            {
                "cycle_index": 2,
                "phase": "adversarial",
                "ranking": ["A", "B"],
                "objections_resolved": 1,
                "prompt_tokens": 500,
                "completion_tokens": 200,
                "queries_issued": ["q3"],
                "duration_ms": 180,
            },
        ],
        "report": {"winner_id": "A"},
    }
    grade = grade_efficiency(trace_minimal, quality_score=0.9, verdict_correct=True)
    assert grade.cycles_total == 2
    assert grade.stabilization_cycle == 1
    assert grade.wasted_cycles == 0
    assert grade.total_tokens == 1500
    assert grade.search_calls == 3
    assert grade.wall_clock_ms == 300
    assert grade.quality_per_1k_tokens == pytest.approx(0.6)


def test_pareto_frontier_selects_non_dominated_configs() -> None:
    points = [
        {"config_name": "fast-cheap", "avg_quality": 0.72, "avg_tokens": 1200, "avg_cycles": 1.0},
        {"config_name": "full-conv", "avg_quality": 0.94, "avg_tokens": 3500, "avg_cycles": 2.4},
        {"config_name": "bloated", "avg_quality": 0.85, "avg_tokens": 8000, "avg_cycles": 4.5},
    ]
    frontier = compute_pareto_frontier(points)
    assert frontier == ["fast-cheap", "full-conv"]
    assert set(frontier) == {"fast-cheap", "full-conv"}


def test_pareto_frontier_handles_ties_tradeoffs_empty_and_suite_results() -> None:
    assert compute_pareto_frontier([]) == []
    assert compute_pareto_frontier(
        [{"config_name": "solo", "avg_quality": 0.8, "avg_tokens": 1000, "avg_cycles": 2.0}]
    ) == ["solo"]

    # Trade-off between tokens and cycles at equal quality, plus a strictly dominated config, plus an exact tie
    points = [
        {"config_name": "low-tokens", "avg_quality": 0.85, "avg_tokens": 1500, "avg_cycles": 3.0},
        {"config_name": "low-cycles", "avg_quality": 0.85, "avg_tokens": 2500, "avg_cycles": 1.5},
        {"config_name": "low-cycles-tie", "avg_quality": 0.85, "avg_tokens": 2500, "avg_cycles": 1.5},
        {"config_name": "worse-tokens-only", "avg_quality": 0.85, "avg_tokens": 2600, "avg_cycles": 1.5},
    ]
    assert compute_pareto_frontier(points) == ["low-tokens", "low-cycles", "low-cycles-tie"]

    # Also supports SuiteResult instances directly
    suites = [
        SuiteResult(
            config_name="single_step",
            dataset_version="v1",
            trials_per_case=1,
            avg_quality=0.70,
            avg_tokens=1000.0,
            avg_cycles=1.0,
        ),
        SuiteResult(
            config_name="full_convergence",
            dataset_version="v1",
            trials_per_case=1,
            avg_quality=0.95,
            avg_tokens=3000.0,
            avg_cycles=2.2,
        ),
        SuiteResult(
            config_name="dominated",
            dataset_version="v1",
            trials_per_case=1,
            avg_quality=0.80,
            avg_tokens=4000.0,
            avg_cycles=3.0,
        ),
    ]
    assert compute_pareto_frontier(suites) == ["single_step", "full_convergence"]


def test_efficiency_grader_and_pareto_reject_nan_and_handle_none_fields() -> None:
    trace_with_nulls = {
        "cycles": [
            {
                "cycle_index": 1,
                "phase": "diverge",
                "top_candidate_id": "A",
                "unknown_critical_cells": None,
                "open_high_objections": None,
                "objections_resolved": None,
                "new_candidates_added": None,
            },
            {
                "cycle_index": 2,
                "phase": "adversarial",
                "top_candidate_id": "A",
                "unknown_critical_cells": None,
                "objections_resolved": None,
                "new_candidates_added": None,
            },
        ],
        "report": {"winner_id": "A"},
        "total_prompt_tokens": None,
        "total_completion_tokens": None,
        "total_search_calls": None,
        "total_duration_ms": None,
    }
    grade = grade_efficiency(trace_with_nulls, quality_score=0.8, verdict_correct=True)
    assert grade.stabilization_cycle == 1
    assert grade.wasted_cycles == 1
    assert grade.total_tokens == 0
    assert grade.search_calls == 0
    assert grade.wall_clock_ms == 0
    assert grade.quality_per_1k_tokens == 0.0

    with pytest.raises(ValueError, match="NaN"):
        grade_efficiency(trace_with_nulls, quality_score=float("nan"), verdict_correct=True)

    with pytest.raises(ValueError, match="NaN"):
        compute_pareto_frontier(
            [{"config_name": "bad", "avg_quality": float("nan"), "avg_tokens": 1000, "avg_cycles": 1.0}]
        )

