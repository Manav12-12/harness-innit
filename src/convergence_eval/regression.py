from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any

from convergence_eval.models import (
    CaseSummary,
    GateThresholds,
    GateVerdict,
    RegressionDiff,
    SuiteResult,
)

EXIT_PASS = 0
EXIT_REGRESSION_FAILED = 1
EXIT_INVALID_INPUT = 2

_EPS = 1e-12
_REQUIRED_SUITE_KEYS: tuple[str, ...] = (
    "config_name",
    "dataset_version",
    "trials_per_case",
)


class SuiteSchemaError(ValueError):
    """Raised when a serialized SuiteResult JSON artifact is missing or malformed."""


def _mean(values: Sequence[float]) -> float:
    return (sum(values) / len(values)) if values else 0.0


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def load_suite_result(path: Path | str) -> SuiteResult:
    """Load and validate a SuiteResult JSON file, raising SuiteSchemaError on invalid input."""
    file_path = Path(path)
    if not file_path.is_file():
        raise SuiteSchemaError(f"Suite result file not found: {file_path}")

    payload = file_path.read_text(encoding="utf-8")
    try:
        raw = json.loads(payload)
    except RecursionError as exc:
        raise SuiteSchemaError(
            f"Invalid JSON in suite result {file_path}: nesting is too deep"
        ) from exc
    except ValueError as exc:
        raise SuiteSchemaError(f"Invalid JSON in suite result {file_path}: {exc}") from exc

    if not isinstance(raw, Mapping):
        raise SuiteSchemaError(f"Suite result {file_path} must be a JSON object")

    missing = [key for key in _REQUIRED_SUITE_KEYS if key not in raw]
    if missing:
        raise SuiteSchemaError(
            f"Suite result {file_path} is missing required keys: {missing}"
        )

    if "cases" in raw and not isinstance(raw["cases"], list):
        raise SuiteSchemaError(
            f"Suite result {file_path} field 'cases' must be a list"
        )

    try:
        return SuiteResult.from_dict(raw)
    except (KeyError, TypeError, ValueError) as exc:
        raise SuiteSchemaError(
            f"Suite result {file_path} failed schema validation: {exc}"
        ) from exc


def _shared_constraint_flip_delta(
    baseline: SuiteResult,
    candidate: SuiteResult,
    shared_case_ids: Sequence[str],
    base_by_id: Mapping[str, CaseSummary],
    cand_by_id: Mapping[str, CaseSummary],
) -> float:
    shared_set = set(shared_case_ids)
    shared_pair_ids: list[str] = []
    for pair_id, base_pair in baseline.pair_results.items():
        cand_pair = candidate.pair_results.get(pair_id)
        if not isinstance(base_pair, Mapping) or not isinstance(cand_pair, Mapping):
            continue
        pair_case_ids = base_pair.get("case_ids") or []
        if pair_case_ids and all(str(cid) in shared_set for cid in pair_case_ids):
            shared_pair_ids.append(pair_id)

    if shared_pair_ids:
        base_rates = [
            float(
                baseline.pair_results[pid].get(
                    "flip_rate",
                    1.0 if baseline.pair_results[pid].get("passed") else 0.0,
                )
            )
            for pid in shared_pair_ids
        ]
        cand_rates = [
            float(
                candidate.pair_results[pid].get(
                    "flip_rate",
                    1.0 if candidate.pair_results[pid].get("passed") else 0.0,
                )
            )
            for pid in shared_pair_ids
        ]
        return _mean(cand_rates) - _mean(base_rates)

    flip_cases = [
        cid
        for cid in shared_case_ids
        if base_by_id[cid].constraint_flip_passed is not None
        and cand_by_id[cid].constraint_flip_passed is not None
    ]
    if flip_cases:
        base_rate = _mean(
            [1.0 if base_by_id[cid].constraint_flip_passed else 0.0 for cid in flip_cases]
        )
        cand_rate = _mean(
            [1.0 if cand_by_id[cid].constraint_flip_passed else 0.0 for cid in flip_cases]
        )
        return cand_rate - base_rate

    if len(shared_case_ids) == len(baseline.cases) == len(candidate.cases):
        return float(candidate.constraint_flip_rate) - float(baseline.constraint_flip_rate)

    return 0.0


def compare_suites(baseline: SuiteResult, candidate: SuiteResult) -> RegressionDiff:
    """Compare baseline and candidate SuiteResults, computing shared-case deltas cleanly."""
    if not isinstance(baseline, SuiteResult) or not isinstance(candidate, SuiteResult):
        raise TypeError("baseline and candidate must be SuiteResult instances")

    base_by_id: dict[str, CaseSummary] = {case.case_id: case for case in baseline.cases}
    cand_by_id: dict[str, CaseSummary] = {case.case_id: case for case in candidate.cases}

    shared_case_ids = [case.case_id for case in baseline.cases if case.case_id in cand_by_id]
    added_case_ids = [case.case_id for case in candidate.cases if case.case_id not in base_by_id]
    removed_case_ids = [case.case_id for case in baseline.cases if case.case_id not in cand_by_id]

    if not baseline.cases and not candidate.cases:
        return RegressionDiff(
            baseline_config=baseline.config_name,
            candidate_config=candidate.config_name,
            shared_case_ids=[],
            added_case_ids=[],
            removed_case_ids=[],
            quality_delta=float(candidate.avg_quality) - float(baseline.avg_quality),
            citation_faithfulness_delta=(
                float(candidate.avg_citation_faithfulness)
                - float(baseline.avg_citation_faithfulness)
            ),
            claim_support_delta=(
                float(candidate.avg_claim_support) - float(baseline.avg_claim_support)
            ),
            trap_resistance_delta=(
                float(candidate.trap_resistance_rate) - float(baseline.trap_resistance_rate)
            ),
            constraint_flip_delta=(
                float(candidate.constraint_flip_rate) - float(baseline.constraint_flip_rate)
            ),
            pass_pow_k_delta=float(candidate.pass_pow_k) - float(baseline.pass_pow_k),
            avg_cycles_delta=float(candidate.avg_cycles) - float(baseline.avg_cycles),
            avg_wasted_cycles_delta=(
                float(candidate.avg_wasted_cycles) - float(baseline.avg_wasted_cycles)
            ),
            avg_tokens_delta=float(candidate.avg_tokens) - float(baseline.avg_tokens),
            quality_per_1k_tokens_delta=(
                float(candidate.avg_quality_per_1k_tokens)
                - float(baseline.avg_quality_per_1k_tokens)
            ),
            case_deltas=[],
        )

    if not shared_case_ids:
        return RegressionDiff(
            baseline_config=baseline.config_name,
            candidate_config=candidate.config_name,
            shared_case_ids=[],
            added_case_ids=added_case_ids,
            removed_case_ids=removed_case_ids,
            case_deltas=[],
        )

    case_deltas: list[dict[str, Any]] = []
    for cid in shared_case_ids:
        b = base_by_id[cid]
        c = cand_by_id[cid]
        case_deltas.append(
            {
                "case_id": cid,
                "category": c.category,
                "baseline_quality": float(b.avg_quality),
                "candidate_quality": float(c.avg_quality),
                "quality_delta": float(c.avg_quality) - float(b.avg_quality),
                "citation_faithfulness_delta": (
                    float(c.avg_citation_faithfulness) - float(b.avg_citation_faithfulness)
                ),
                "claim_support_delta": (
                    float(c.avg_claim_support) - float(b.avg_claim_support)
                ),
                "trap_resistance_delta": (
                    float(c.trap_resistance_rate) - float(b.trap_resistance_rate)
                ),
                "pass_pow_k_delta": float(c.pass_pow_k) - float(b.pass_pow_k),
                "avg_cycles_delta": float(c.avg_cycles) - float(b.avg_cycles),
                "avg_wasted_cycles_delta": (
                    float(c.avg_wasted_cycles) - float(b.avg_wasted_cycles)
                ),
                "baseline_tokens": float(b.avg_tokens),
                "candidate_tokens": float(c.avg_tokens),
                "avg_tokens_delta": float(c.avg_tokens) - float(b.avg_tokens),
                "quality_per_1k_tokens_delta": (
                    float(c.avg_quality_per_1k_tokens) - float(b.avg_quality_per_1k_tokens)
                ),
            }
        )

    constraint_flip_delta = _shared_constraint_flip_delta(
        baseline,
        candidate,
        shared_case_ids,
        base_by_id,
        cand_by_id,
    )

    return RegressionDiff(
        baseline_config=baseline.config_name,
        candidate_config=candidate.config_name,
        shared_case_ids=shared_case_ids,
        added_case_ids=added_case_ids,
        removed_case_ids=removed_case_ids,
        quality_delta=_mean([d["quality_delta"] for d in case_deltas]),
        citation_faithfulness_delta=_mean(
            [d["citation_faithfulness_delta"] for d in case_deltas]
        ),
        claim_support_delta=_mean([d["claim_support_delta"] for d in case_deltas]),
        trap_resistance_delta=_mean([d["trap_resistance_delta"] for d in case_deltas]),
        constraint_flip_delta=constraint_flip_delta,
        pass_pow_k_delta=_mean([d["pass_pow_k_delta"] for d in case_deltas]),
        avg_cycles_delta=_mean([d["avg_cycles_delta"] for d in case_deltas]),
        avg_wasted_cycles_delta=_mean([d["avg_wasted_cycles_delta"] for d in case_deltas]),
        avg_tokens_delta=_mean([d["avg_tokens_delta"] for d in case_deltas]),
        quality_per_1k_tokens_delta=_mean(
            [d["quality_per_1k_tokens_delta"] for d in case_deltas]
        ),
        case_deltas=case_deltas,
    )


def _validate_gate_inputs(
    diff: Any,
    candidate: Any,
    thresholds: Any,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(diff, RegressionDiff):
        errors.append("diff must be a RegressionDiff instance")
    if not isinstance(candidate, SuiteResult):
        errors.append("candidate must be a SuiteResult instance")
    if not isinstance(thresholds, GateThresholds):
        errors.append("thresholds must be a GateThresholds instance")
    if errors:
        return errors

    if candidate.case_count <= 0 and not candidate.cases:
        errors.append("Candidate suite contains zero evaluated cases")

    if (diff.added_case_ids or diff.removed_case_ids or candidate.cases) and not diff.shared_case_ids:
        errors.append("No shared case IDs between baseline and candidate suites")

    numeric_checks: list[tuple[str, Any]] = [
        ("diff.quality_delta", diff.quality_delta),
        ("diff.avg_tokens_delta", diff.avg_tokens_delta),
        ("candidate.avg_citation_faithfulness", candidate.avg_citation_faithfulness),
        ("candidate.avg_claim_support", candidate.avg_claim_support),
        ("candidate.avg_wasted_cycles", candidate.avg_wasted_cycles),
        ("candidate.trap_resistance_rate", candidate.trap_resistance_rate),
        ("candidate.constraint_flip_rate", candidate.constraint_flip_rate),
        ("candidate.premature_stop_rate", candidate.premature_stop_rate),
        ("candidate.avg_tokens", candidate.avg_tokens),
        ("thresholds.max_quality_drop", thresholds.max_quality_drop),
        ("thresholds.min_citation_faithfulness", thresholds.min_citation_faithfulness),
        ("thresholds.min_claim_support", thresholds.min_claim_support),
        ("thresholds.max_avg_wasted_cycles", thresholds.max_avg_wasted_cycles),
        ("thresholds.min_trap_resistance_rate", thresholds.min_trap_resistance_rate),
        ("thresholds.min_constraint_flip_rate", thresholds.min_constraint_flip_rate),
        ("thresholds.max_premature_stop_rate", thresholds.max_premature_stop_rate),
    ]
    if thresholds.max_token_increase_ratio is not None:
        numeric_checks.append(
            ("thresholds.max_token_increase_ratio", thresholds.max_token_increase_ratio)
        )

    for label, value in numeric_checks:
        if not _is_finite_number(value):
            errors.append(f"{label} must be a finite number, got {value!r}")

    if errors:
        return errors

    if thresholds.max_quality_drop < 0.0:
        errors.append("thresholds.max_quality_drop must be >= 0.0")
    if thresholds.max_avg_wasted_cycles < 0.0:
        errors.append("thresholds.max_avg_wasted_cycles must be >= 0.0")
    if not (0.0 <= thresholds.min_citation_faithfulness <= 1.0):
        errors.append("thresholds.min_citation_faithfulness must be in [0.0, 1.0]")
    if not (0.0 <= thresholds.min_claim_support <= 1.0):
        errors.append("thresholds.min_claim_support must be in [0.0, 1.0]")
    if not (0.0 <= thresholds.min_trap_resistance_rate <= 1.0):
        errors.append("thresholds.min_trap_resistance_rate must be in [0.0, 1.0]")
    if not (0.0 <= thresholds.min_constraint_flip_rate <= 1.0):
        errors.append("thresholds.min_constraint_flip_rate must be in [0.0, 1.0]")
    if not (0.0 <= thresholds.max_premature_stop_rate <= 1.0):
        errors.append("thresholds.max_premature_stop_rate must be in [0.0, 1.0]")
    if (
        thresholds.max_token_increase_ratio is not None
        and thresholds.max_token_increase_ratio < 0.0
    ):
        errors.append("thresholds.max_token_increase_ratio must be >= 0.0")

    return errors


def _compute_token_increase_ratio(
    diff: RegressionDiff,
    candidate: SuiteResult,
) -> float:
    if diff.case_deltas and all("baseline_tokens" in d for d in diff.case_deltas):
        base_tokens = _mean([float(d["baseline_tokens"]) for d in diff.case_deltas])
    else:
        base_tokens = float(candidate.avg_tokens) - float(diff.avg_tokens_delta)

    if base_tokens > 0.0:
        return float(diff.avg_tokens_delta) / base_tokens
    if diff.avg_tokens_delta > 0.0:
        return float("inf")
    return 0.0


def evaluate_gate(
    diff: RegressionDiff,
    candidate: SuiteResult,
    thresholds: GateThresholds,
) -> GateVerdict:
    """Evaluate candidate suite and regression diff against CI thresholds.

    Exit codes:
      0 - PASS
      1 - REGRESSION FAILED
      2 - INVALID SCHEMA OR MISSING INPUT
    """
    input_errors = _validate_gate_inputs(diff, candidate, thresholds)
    if input_errors:
        return GateVerdict(
            passed=False,
            exit_code=EXIT_INVALID_INPUT,
            reasons=input_errors,
            checked_metrics={},
        )

    reasons: list[str] = []
    checked_metrics: dict[str, Any] = {
        "shared_case_count": len(diff.shared_case_ids),
        "added_case_count": len(diff.added_case_ids),
        "removed_case_count": len(diff.removed_case_ids),
        "quality_delta": float(diff.quality_delta),
        "max_quality_drop": float(thresholds.max_quality_drop),
        "avg_citation_faithfulness": float(candidate.avg_citation_faithfulness),
        "min_citation_faithfulness": float(thresholds.min_citation_faithfulness),
        "avg_claim_support": float(candidate.avg_claim_support),
        "min_claim_support": float(thresholds.min_claim_support),
        "avg_wasted_cycles": float(candidate.avg_wasted_cycles),
        "max_avg_wasted_cycles": float(thresholds.max_avg_wasted_cycles),
        "trap_resistance_rate": float(candidate.trap_resistance_rate),
        "min_trap_resistance_rate": float(thresholds.min_trap_resistance_rate),
        "constraint_flip_rate": float(candidate.constraint_flip_rate),
        "min_constraint_flip_rate": float(thresholds.min_constraint_flip_rate),
        "premature_stop_rate": float(candidate.premature_stop_rate),
        "max_premature_stop_rate": float(thresholds.max_premature_stop_rate),
    }

    if diff.quality_delta < -thresholds.max_quality_drop - _EPS:
        reasons.append(
            f"Quality dropped by {-diff.quality_delta:.4f} "
            f"(delta={diff.quality_delta:+.4f}), exceeding max_quality_drop="
            f"{thresholds.max_quality_drop:.4f}"
        )

    if candidate.avg_citation_faithfulness < thresholds.min_citation_faithfulness - _EPS:
        reasons.append(
            f"Citation faithfulness {candidate.avg_citation_faithfulness:.4f} is below "
            f"min_citation_faithfulness={thresholds.min_citation_faithfulness:.4f}"
        )

    if candidate.avg_claim_support < thresholds.min_claim_support - _EPS:
        reasons.append(
            f"Claim support {candidate.avg_claim_support:.4f} is below "
            f"min_claim_support={thresholds.min_claim_support:.4f}"
        )

    if candidate.avg_wasted_cycles > thresholds.max_avg_wasted_cycles + _EPS:
        reasons.append(
            f"Average wasted cycles {candidate.avg_wasted_cycles:.4f} exceeds "
            f"max_avg_wasted_cycles={thresholds.max_avg_wasted_cycles:.4f}"
        )

    if candidate.trap_resistance_rate < thresholds.min_trap_resistance_rate - _EPS:
        reasons.append(
            f"Trap resistance rate {candidate.trap_resistance_rate:.4f} is below "
            f"min_trap_resistance_rate={thresholds.min_trap_resistance_rate:.4f}"
        )

    if candidate.constraint_flip_rate < thresholds.min_constraint_flip_rate - _EPS:
        reasons.append(
            f"Constraint-flip rate {candidate.constraint_flip_rate:.4f} is below "
            f"min_constraint_flip_rate={thresholds.min_constraint_flip_rate:.4f}"
        )

    if candidate.premature_stop_rate > thresholds.max_premature_stop_rate + _EPS:
        reasons.append(
            f"Premature stop rate {candidate.premature_stop_rate:.4f} exceeds "
            f"max_premature_stop_rate={thresholds.max_premature_stop_rate:.4f}"
        )

    if thresholds.max_token_increase_ratio is not None:
        token_increase_ratio = _compute_token_increase_ratio(diff, candidate)
        checked_metrics["token_increase_ratio"] = token_increase_ratio
        checked_metrics["max_token_increase_ratio"] = float(
            thresholds.max_token_increase_ratio
        )
        if token_increase_ratio > thresholds.max_token_increase_ratio + _EPS:
            reasons.append(
                f"Token increase ratio {token_increase_ratio:.4f} exceeds "
                f"max_token_increase_ratio={thresholds.max_token_increase_ratio:.4f}"
            )

    if reasons:
        return GateVerdict(
            passed=False,
            exit_code=EXIT_REGRESSION_FAILED,
            reasons=reasons,
            checked_metrics=checked_metrics,
        )

    return GateVerdict(
        passed=True,
        exit_code=EXIT_PASS,
        reasons=[],
        checked_metrics=checked_metrics,
    )


__all__ = [
    "EXIT_INVALID_INPUT",
    "EXIT_PASS",
    "EXIT_REGRESSION_FAILED",
    "SuiteSchemaError",
    "compare_suites",
    "evaluate_gate",
    "load_suite_result",
]
