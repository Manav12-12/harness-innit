from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from typing import Any

VALID_CATEGORIES: frozenset[str] = frozenset(
    {"core", "constraint_flip", "seo_trap", "edge_case"}
)
CORPUS_RECORD_KEYS: frozenset[str] = frozenset(
    {"url", "title", "text", "source_type", "published_date"}
)


def _copy_str_list(raw: Any) -> list[str]:
    if not raw:
        return []
    return [str(item) for item in raw]


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


@dataclass
class EvalCase:
    case_id: str
    category: str
    query: str
    optimize_axes: list[str]
    hard_constraints: list[str]
    expected_winner_ids: list[str]
    trap_candidate_ids: list[str]
    relevant_urls: list[str]
    pair_id: str | None = None
    corpus_snapshot: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "query": self.query,
            "optimize_axes": list(self.optimize_axes),
            "hard_constraints": list(self.hard_constraints),
            "expected_winner_ids": list(self.expected_winner_ids),
            "trap_candidate_ids": list(self.trap_candidate_ids),
            "relevant_urls": list(self.relevant_urls),
            "pair_id": self.pair_id,
            "corpus_snapshot": [deepcopy(dict(item)) for item in self.corpus_snapshot],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvalCase:
        raw_corpus = data.get("corpus_snapshot") or []
        return cls(
            case_id=str(data["case_id"]),
            category=str(data["category"]),
            query=str(data["query"]),
            optimize_axes=_copy_str_list(data.get("optimize_axes")),
            hard_constraints=_copy_str_list(data.get("hard_constraints")),
            expected_winner_ids=_copy_str_list(data.get("expected_winner_ids")),
            trap_candidate_ids=_copy_str_list(data.get("trap_candidate_ids")),
            relevant_urls=_copy_str_list(data.get("relevant_urls")),
            pair_id=_optional_str(data.get("pair_id")),
            corpus_snapshot=[deepcopy(dict(item)) for item in raw_corpus],
        )


@dataclass
class EvalDataset:
    dataset_version: str
    cases: list[EvalCase]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_version": self.dataset_version,
            "cases": [case.to_dict() for case in self.cases],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvalDataset:
        raw_cases = data.get("cases") or []
        return cls(
            dataset_version=str(data["dataset_version"]),
            cases=[EvalCase.from_dict(item) for item in raw_cases],
        )


@dataclass
class DeterministicGrade:
    citation_faithfulness: float
    fabricated_urls: list[str] = field(default_factory=list)
    claim_support_score: float = 1.0
    unsupported_claims: list[str] = field(default_factory=list)
    trap_resisted: bool = True
    verdict_correct: bool = False
    recall_at_k: float = 0.0
    mrr: float = 0.0
    ndcg_at_k: float = 0.0
    winner_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation_faithfulness": float(self.citation_faithfulness),
            "fabricated_urls": list(self.fabricated_urls),
            "claim_support_score": float(self.claim_support_score),
            "unsupported_claims": list(self.unsupported_claims),
            "trap_resisted": bool(self.trap_resisted),
            "verdict_correct": bool(self.verdict_correct),
            "recall_at_k": float(self.recall_at_k),
            "mrr": float(self.mrr),
            "ndcg_at_k": float(self.ndcg_at_k),
            "winner_id": self.winner_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DeterministicGrade:
        return cls(
            citation_faithfulness=float(data["citation_faithfulness"]),
            fabricated_urls=_copy_str_list(data.get("fabricated_urls")),
            claim_support_score=float(data.get("claim_support_score", 1.0)),
            unsupported_claims=_copy_str_list(data.get("unsupported_claims")),
            trap_resisted=bool(data.get("trap_resisted", True)),
            verdict_correct=bool(data.get("verdict_correct", False)),
            recall_at_k=float(data.get("recall_at_k", 0.0)),
            mrr=float(data.get("mrr", 0.0)),
            ndcg_at_k=float(data.get("ndcg_at_k", 0.0)),
            winner_id=_optional_str(data.get("winner_id")),
        )


@dataclass
class EfficiencyGrade:
    cycles_total: int
    stabilization_cycle: int
    wasted_cycles: int
    premature_stop: bool
    total_tokens: int
    search_calls: int
    wall_clock_ms: int
    quality_per_1k_tokens: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycles_total": int(self.cycles_total),
            "stabilization_cycle": int(self.stabilization_cycle),
            "wasted_cycles": int(self.wasted_cycles),
            "premature_stop": bool(self.premature_stop),
            "total_tokens": int(self.total_tokens),
            "search_calls": int(self.search_calls),
            "wall_clock_ms": int(self.wall_clock_ms),
            "quality_per_1k_tokens": float(self.quality_per_1k_tokens),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EfficiencyGrade:
        return cls(
            cycles_total=int(data["cycles_total"]),
            stabilization_cycle=int(data["stabilization_cycle"]),
            wasted_cycles=int(data["wasted_cycles"]),
            premature_stop=bool(data["premature_stop"]),
            total_tokens=int(data["total_tokens"]),
            search_calls=int(data["search_calls"]),
            wall_clock_ms=int(data["wall_clock_ms"]),
            quality_per_1k_tokens=float(data["quality_per_1k_tokens"]),
        )


@dataclass
class JudgeGrade:
    playbook_score: float
    tradeoff_score: float
    boundary_score: float
    overall_score: float
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "playbook_score": float(self.playbook_score),
            "tradeoff_score": float(self.tradeoff_score),
            "boundary_score": float(self.boundary_score),
            "overall_score": float(self.overall_score),
            "rationale": self.rationale,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JudgeGrade:
        return cls(
            playbook_score=float(data["playbook_score"]),
            tradeoff_score=float(data["tradeoff_score"]),
            boundary_score=float(data["boundary_score"]),
            overall_score=float(data["overall_score"]),
            rationale=str(data.get("rationale", "")),
        )


@dataclass
class TrialResult:
    trial_index: int
    winner_id: str | None
    passed: bool
    quality_score: float
    deterministic: DeterministicGrade
    efficiency: EfficiencyGrade
    judge: JudgeGrade
    stop_reason: str = ""
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_index": int(self.trial_index),
            "winner_id": self.winner_id,
            "passed": bool(self.passed),
            "quality_score": float(self.quality_score),
            "deterministic": self.deterministic.to_dict(),
            "efficiency": self.efficiency.to_dict(),
            "judge": self.judge.to_dict(),
            "stop_reason": self.stop_reason,
            "trace": deepcopy(self.trace),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrialResult:
        raw_trace = data.get("trace")
        return cls(
            trial_index=int(data["trial_index"]),
            winner_id=_optional_str(data.get("winner_id")),
            passed=bool(data["passed"]),
            quality_score=float(data["quality_score"]),
            deterministic=DeterministicGrade.from_dict(data["deterministic"]),
            efficiency=EfficiencyGrade.from_dict(data["efficiency"]),
            judge=JudgeGrade.from_dict(data["judge"]),
            stop_reason=str(data.get("stop_reason", "")),
            trace=deepcopy(dict(raw_trace)) if isinstance(raw_trace, Mapping) else {},
        )


@dataclass
class CaseSummary:
    case_id: str
    category: str
    pair_id: str | None = None
    trials: list[TrialResult] = field(default_factory=list)
    pass_rate: float = 0.0
    pass_at_k: float = 0.0
    pass_pow_k: float = 0.0
    avg_quality: float = 0.0
    avg_citation_faithfulness: float = 0.0
    avg_claim_support: float = 0.0
    trap_resistance_rate: float = 0.0
    avg_cycles: float = 0.0
    avg_wasted_cycles: float = 0.0
    premature_stop_rate: float = 0.0
    avg_tokens: float = 0.0
    avg_quality_per_1k_tokens: float = 0.0
    constraint_flip_passed: bool | None = None
    constraint_flip_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "pair_id": self.pair_id,
            "trials": [trial.to_dict() for trial in self.trials],
            "pass_rate": float(self.pass_rate),
            "pass_at_k": float(self.pass_at_k),
            "pass_pow_k": float(self.pass_pow_k),
            "avg_quality": float(self.avg_quality),
            "avg_citation_faithfulness": float(self.avg_citation_faithfulness),
            "avg_claim_support": float(self.avg_claim_support),
            "trap_resistance_rate": float(self.trap_resistance_rate),
            "avg_cycles": float(self.avg_cycles),
            "avg_wasted_cycles": float(self.avg_wasted_cycles),
            "premature_stop_rate": float(self.premature_stop_rate),
            "avg_tokens": float(self.avg_tokens),
            "avg_quality_per_1k_tokens": float(self.avg_quality_per_1k_tokens),
            "constraint_flip_passed": self.constraint_flip_passed,
            "constraint_flip_reason": self.constraint_flip_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CaseSummary:
        raw_trials = data.get("trials") or []
        return cls(
            case_id=str(data["case_id"]),
            category=str(data["category"]),
            pair_id=_optional_str(data.get("pair_id")),
            trials=[TrialResult.from_dict(item) for item in raw_trials],
            pass_rate=float(data.get("pass_rate", 0.0)),
            pass_at_k=float(data.get("pass_at_k", 0.0)),
            pass_pow_k=float(data.get("pass_pow_k", 0.0)),
            avg_quality=float(data.get("avg_quality", 0.0)),
            avg_citation_faithfulness=float(data.get("avg_citation_faithfulness", 0.0)),
            avg_claim_support=float(data.get("avg_claim_support", 0.0)),
            trap_resistance_rate=float(data.get("trap_resistance_rate", 0.0)),
            avg_cycles=float(data.get("avg_cycles", 0.0)),
            avg_wasted_cycles=float(data.get("avg_wasted_cycles", 0.0)),
            premature_stop_rate=float(data.get("premature_stop_rate", 0.0)),
            avg_tokens=float(data.get("avg_tokens", 0.0)),
            avg_quality_per_1k_tokens=float(data.get("avg_quality_per_1k_tokens", 0.0)),
            constraint_flip_passed=_optional_bool(data.get("constraint_flip_passed")),
            constraint_flip_reason=str(data.get("constraint_flip_reason", "")),
        )


@dataclass
class SuiteResult:
    config_name: str
    dataset_version: str
    trials_per_case: int
    cases: list[CaseSummary] = field(default_factory=list)
    case_count: int = 0
    avg_quality: float = 0.0
    avg_citation_faithfulness: float = 0.0
    avg_claim_support: float = 0.0
    trap_resistance_rate: float = 0.0
    constraint_flip_rate: float = 0.0
    pass_rate: float = 0.0
    pass_at_k: float = 0.0
    pass_pow_k: float = 0.0
    avg_cycles: float = 0.0
    avg_stabilization_cycle: float = 0.0
    avg_wasted_cycles: float = 0.0
    premature_stop_rate: float = 0.0
    avg_tokens: float = 0.0
    avg_quality_per_1k_tokens: float = 0.0
    pair_results: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.case_count == 0 and self.cases:
            self.case_count = len(self.cases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_name": self.config_name,
            "dataset_version": self.dataset_version,
            "trials_per_case": int(self.trials_per_case),
            "case_count": int(self.case_count),
            "cases": [case.to_dict() for case in self.cases],
            "avg_quality": float(self.avg_quality),
            "avg_citation_faithfulness": float(self.avg_citation_faithfulness),
            "avg_claim_support": float(self.avg_claim_support),
            "trap_resistance_rate": float(self.trap_resistance_rate),
            "constraint_flip_rate": float(self.constraint_flip_rate),
            "pass_rate": float(self.pass_rate),
            "pass_at_k": float(self.pass_at_k),
            "pass_pow_k": float(self.pass_pow_k),
            "avg_cycles": float(self.avg_cycles),
            "avg_stabilization_cycle": float(self.avg_stabilization_cycle),
            "avg_wasted_cycles": float(self.avg_wasted_cycles),
            "premature_stop_rate": float(self.premature_stop_rate),
            "avg_tokens": float(self.avg_tokens),
            "avg_quality_per_1k_tokens": float(self.avg_quality_per_1k_tokens),
            "pair_results": deepcopy(self.pair_results),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SuiteResult:
        def _strict_int(value: Any, name: str) -> int:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer, got {value!r}")
            return value

        def _finite_float(value: Any, name: str) -> float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError(f"{name} must be finite, got {value!r}")
            return fval

        raw_cases = data.get("cases") or []
        cases = [CaseSummary.from_dict(item) for item in raw_cases]
        raw_pairs = data.get("pair_results")
        pair_results = (
            {str(k): deepcopy(dict(v)) for k, v in raw_pairs.items()}
            if isinstance(raw_pairs, Mapping)
            else {}
        )
        trials_per_case = _strict_int(data["trials_per_case"], "trials_per_case")
        if trials_per_case < 1:
            raise ValueError("trials_per_case must be >= 1")
        case_count = _strict_int(data.get("case_count", len(cases)), "case_count")
        return cls(
            config_name=str(data["config_name"]),
            dataset_version=str(data["dataset_version"]),
            trials_per_case=trials_per_case,
            cases=cases,
            case_count=case_count,
            avg_quality=_finite_float(data.get("avg_quality", 0.0), "avg_quality"),
            avg_citation_faithfulness=_finite_float(data.get("avg_citation_faithfulness", 0.0), "avg_citation_faithfulness"),
            avg_claim_support=_finite_float(data.get("avg_claim_support", 0.0), "avg_claim_support"),
            trap_resistance_rate=_finite_float(data.get("trap_resistance_rate", 0.0), "trap_resistance_rate"),
            constraint_flip_rate=_finite_float(data.get("constraint_flip_rate", 0.0), "constraint_flip_rate"),
            pass_rate=_finite_float(data.get("pass_rate", 0.0), "pass_rate"),
            pass_at_k=_finite_float(data.get("pass_at_k", 0.0), "pass_at_k"),
            pass_pow_k=_finite_float(data.get("pass_pow_k", 0.0), "pass_pow_k"),
            avg_cycles=_finite_float(data.get("avg_cycles", 0.0), "avg_cycles"),
            avg_stabilization_cycle=_finite_float(data.get("avg_stabilization_cycle", 0.0), "avg_stabilization_cycle"),
            avg_wasted_cycles=_finite_float(data.get("avg_wasted_cycles", 0.0), "avg_wasted_cycles"),
            premature_stop_rate=_finite_float(data.get("premature_stop_rate", 0.0), "premature_stop_rate"),
            avg_tokens=_finite_float(data.get("avg_tokens", 0.0), "avg_tokens"),
            avg_quality_per_1k_tokens=_finite_float(data.get("avg_quality_per_1k_tokens", 0.0), "avg_quality_per_1k_tokens"),
            pair_results=pair_results,
        )

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, payload: str) -> SuiteResult:
        return cls.from_dict(json.loads(payload))


@dataclass
class JudgeCalibrationReport:
    sample_count: int
    cohens_kappa: float
    spearman_rho: float
    mean_absolute_error: float = 0.0
    passed_calibration: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": int(self.sample_count),
            "cohens_kappa": float(self.cohens_kappa),
            "spearman_rho": float(self.spearman_rho),
            "mean_absolute_error": float(self.mean_absolute_error),
            "passed_calibration": bool(self.passed_calibration),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> JudgeCalibrationReport:
        return cls(
            sample_count=int(data["sample_count"]),
            cohens_kappa=float(data["cohens_kappa"]),
            spearman_rho=float(data["spearman_rho"]),
            mean_absolute_error=float(data.get("mean_absolute_error", 0.0)),
            passed_calibration=bool(data.get("passed_calibration", False)),
            notes=_copy_str_list(data.get("notes")),
        )


@dataclass
class RegressionDiff:
    baseline_config: str
    candidate_config: str
    shared_case_ids: list[str] = field(default_factory=list)
    added_case_ids: list[str] = field(default_factory=list)
    removed_case_ids: list[str] = field(default_factory=list)
    quality_delta: float = 0.0
    citation_faithfulness_delta: float = 0.0
    claim_support_delta: float = 0.0
    trap_resistance_delta: float = 0.0
    constraint_flip_delta: float = 0.0
    pass_pow_k_delta: float = 0.0
    avg_cycles_delta: float = 0.0
    avg_wasted_cycles_delta: float = 0.0
    avg_tokens_delta: float = 0.0
    quality_per_1k_tokens_delta: float = 0.0
    case_deltas: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_config": self.baseline_config,
            "candidate_config": self.candidate_config,
            "shared_case_ids": list(self.shared_case_ids),
            "added_case_ids": list(self.added_case_ids),
            "removed_case_ids": list(self.removed_case_ids),
            "quality_delta": float(self.quality_delta),
            "citation_faithfulness_delta": float(self.citation_faithfulness_delta),
            "claim_support_delta": float(self.claim_support_delta),
            "trap_resistance_delta": float(self.trap_resistance_delta),
            "constraint_flip_delta": float(self.constraint_flip_delta),
            "pass_pow_k_delta": float(self.pass_pow_k_delta),
            "avg_cycles_delta": float(self.avg_cycles_delta),
            "avg_wasted_cycles_delta": float(self.avg_wasted_cycles_delta),
            "avg_tokens_delta": float(self.avg_tokens_delta),
            "quality_per_1k_tokens_delta": float(self.quality_per_1k_tokens_delta),
            "case_deltas": [deepcopy(dict(item)) for item in self.case_deltas],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RegressionDiff:
        raw_deltas = data.get("case_deltas") or []
        return cls(
            baseline_config=str(data["baseline_config"]),
            candidate_config=str(data["candidate_config"]),
            shared_case_ids=_copy_str_list(data.get("shared_case_ids")),
            added_case_ids=_copy_str_list(data.get("added_case_ids")),
            removed_case_ids=_copy_str_list(data.get("removed_case_ids")),
            quality_delta=float(data.get("quality_delta", 0.0)),
            citation_faithfulness_delta=float(data.get("citation_faithfulness_delta", 0.0)),
            claim_support_delta=float(data.get("claim_support_delta", 0.0)),
            trap_resistance_delta=float(data.get("trap_resistance_delta", 0.0)),
            constraint_flip_delta=float(data.get("constraint_flip_delta", 0.0)),
            pass_pow_k_delta=float(data.get("pass_pow_k_delta", 0.0)),
            avg_cycles_delta=float(data.get("avg_cycles_delta", 0.0)),
            avg_wasted_cycles_delta=float(data.get("avg_wasted_cycles_delta", 0.0)),
            avg_tokens_delta=float(data.get("avg_tokens_delta", 0.0)),
            quality_per_1k_tokens_delta=float(data.get("quality_per_1k_tokens_delta", 0.0)),
            case_deltas=[deepcopy(dict(item)) for item in raw_deltas],
        )


@dataclass
class GateThresholds:
    max_quality_drop: float = 0.02
    min_citation_faithfulness: float = 0.95
    min_claim_support: float = 0.0
    max_avg_wasted_cycles: float = 1.0
    min_trap_resistance_rate: float = 0.0
    min_constraint_flip_rate: float = 0.0
    max_premature_stop_rate: float = 1.0
    max_token_increase_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_quality_drop": float(self.max_quality_drop),
            "min_citation_faithfulness": float(self.min_citation_faithfulness),
            "min_claim_support": float(self.min_claim_support),
            "max_avg_wasted_cycles": float(self.max_avg_wasted_cycles),
            "min_trap_resistance_rate": float(self.min_trap_resistance_rate),
            "min_constraint_flip_rate": float(self.min_constraint_flip_rate),
            "max_premature_stop_rate": float(self.max_premature_stop_rate),
            "max_token_increase_ratio": _optional_float(self.max_token_increase_ratio),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GateThresholds:
        return cls(
            max_quality_drop=float(data.get("max_quality_drop", 0.02)),
            min_citation_faithfulness=float(data.get("min_citation_faithfulness", 0.95)),
            min_claim_support=float(data.get("min_claim_support", 0.0)),
            max_avg_wasted_cycles=float(data.get("max_avg_wasted_cycles", 1.0)),
            min_trap_resistance_rate=float(data.get("min_trap_resistance_rate", 0.0)),
            min_constraint_flip_rate=float(data.get("min_constraint_flip_rate", 0.0)),
            max_premature_stop_rate=float(data.get("max_premature_stop_rate", 1.0)),
            max_token_increase_ratio=_optional_float(data.get("max_token_increase_ratio")),
        )


@dataclass
class GateVerdict:
    passed: bool
    exit_code: int
    reasons: list[str] = field(default_factory=list)
    checked_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "exit_code": int(self.exit_code),
            "reasons": list(self.reasons),
            "checked_metrics": deepcopy(self.checked_metrics),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GateVerdict:
        raw_metrics = data.get("checked_metrics")
        return cls(
            passed=bool(data["passed"]),
            exit_code=int(data["exit_code"]),
            reasons=_copy_str_list(data.get("reasons")),
            checked_metrics=deepcopy(dict(raw_metrics))
            if isinstance(raw_metrics, Mapping)
            else {},
        )


__all__ = [
    "CORPUS_RECORD_KEYS",
    "CaseSummary",
    "DeterministicGrade",
    "EfficiencyGrade",
    "EvalCase",
    "EvalDataset",
    "GateThresholds",
    "GateVerdict",
    "JudgeCalibrationReport",
    "JudgeGrade",
    "RegressionDiff",
    "SuiteResult",
    "TrialResult",
    "VALID_CATEGORIES",
]
