from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from typing import Any, TypeVar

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


_T = TypeVar("_T")
_MISSING = object()


def _object(value: object, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be an object")
    return value


def _list(value: object, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{path} must be a list")
    return value


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{path} must be a string")
    return value


def _string_list(value: Any, path: str) -> list[str]:
    return [_string(item, f"{path}[{i}]") for i, item in enumerate(_list(value, path))]


def _bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{path} must be a boolean")
    return value


def _int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{path} must be an integer")
    return value


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{path} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{path} must be a finite number")
    return number


def _nullable_string(value: Any, path: str) -> str | None:
    return None if value is None else _string(value, path)


def _nullable_bool(value: Any, path: str) -> bool | None:
    return None if value is None else _bool(value, path)


class _ResultFields:
    def __init__(self, data: object, path: str) -> None:
        self.data = _object(data, path or "suite")
        self.path = path

    def read(
        self, key: str, validate: Callable[[Any, str], _T], default: Any = _MISSING
    ) -> _T:
        path = f"{self.path}.{key}" if self.path else key
        value = self.data.get(key, default)
        if value is _MISSING:
            raise ValueError(f"{path} is required")
        return validate(value, path)


def _pair_results(value: object, path: str) -> dict[str, dict[str, Any]]:
    pairs: dict[str, dict[str, Any]] = {}
    for pair_id, pair in _object(value, path).items():
        fields = _ResultFields(pair, f"{path}.{pair_id}")
        fields.read("case_ids", _string_list, [])
        fields.read("passed", _bool, False)
        fields.read("flip_rate", _number, 0.0)
        fields.read("reason", _string, "")
        for i, trial in enumerate(fields.read("trials", _list, [])):
            trial_fields = _ResultFields(trial, f"{fields.path}.trials[{i}]")
            trial_fields.read("trial_index", _int, 0)
            trial_fields.read("passed", _bool, False)
            trial_fields.read("reason", _string, "")
            trial_fields.read("winner_a", _nullable_string, None)
            trial_fields.read("winner_b", _nullable_string, None)
        pairs[pair_id] = deepcopy(dict(fields.data))
    return pairs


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
    def from_dict(
        cls, data: object, path: str = "deterministic"
    ) -> DeterministicGrade:
        fields = _ResultFields(data, path)
        return cls(
            citation_faithfulness=fields.read("citation_faithfulness", _number),
            fabricated_urls=fields.read("fabricated_urls", _string_list, []),
            claim_support_score=fields.read("claim_support_score", _number, 1.0),
            unsupported_claims=fields.read("unsupported_claims", _string_list, []),
            trap_resisted=fields.read("trap_resisted", _bool, True),
            verdict_correct=fields.read("verdict_correct", _bool, False),
            recall_at_k=fields.read("recall_at_k", _number, 0.0),
            mrr=fields.read("mrr", _number, 0.0),
            ndcg_at_k=fields.read("ndcg_at_k", _number, 0.0),
            winner_id=fields.read("winner_id", _nullable_string, None),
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
    def from_dict(
        cls, data: object, path: str = "efficiency"
    ) -> EfficiencyGrade:
        fields = _ResultFields(data, path)
        return cls(
            cycles_total=fields.read("cycles_total", _int),
            stabilization_cycle=fields.read("stabilization_cycle", _int),
            wasted_cycles=fields.read("wasted_cycles", _int),
            premature_stop=fields.read("premature_stop", _bool),
            total_tokens=fields.read("total_tokens", _int),
            search_calls=fields.read("search_calls", _int),
            wall_clock_ms=fields.read("wall_clock_ms", _int),
            quality_per_1k_tokens=fields.read("quality_per_1k_tokens", _number),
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
    def from_dict(
        cls, data: object, path: str = "judge"
    ) -> JudgeGrade:
        fields = _ResultFields(data, path)
        return cls(
            playbook_score=fields.read("playbook_score", _number),
            tradeoff_score=fields.read("tradeoff_score", _number),
            boundary_score=fields.read("boundary_score", _number),
            overall_score=fields.read("overall_score", _number),
            rationale=fields.read("rationale", _string, ""),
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
    def from_dict(
        cls, data: object, path: str = "trial"
    ) -> TrialResult:
        fields = _ResultFields(data, path)
        return cls(
            trial_index=fields.read("trial_index", _int),
            winner_id=fields.read("winner_id", _nullable_string, None),
            passed=fields.read("passed", _bool),
            quality_score=fields.read("quality_score", _number),
            deterministic=fields.read("deterministic", DeterministicGrade.from_dict),
            efficiency=fields.read("efficiency", EfficiencyGrade.from_dict),
            judge=fields.read("judge", JudgeGrade.from_dict),
            stop_reason=fields.read("stop_reason", _string, ""),
            trace=deepcopy(dict(fields.read("trace", _object, {}))),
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
    def from_dict(
        cls, data: object, path: str = "case"
    ) -> CaseSummary:
        fields = _ResultFields(data, path)
        return cls(
            case_id=fields.read("case_id", _string),
            category=fields.read("category", _string),
            pair_id=fields.read("pair_id", _nullable_string, None),
            trials=fields.read(
                "trials",
                lambda value, path: [
                    TrialResult.from_dict(item, path=f"{path}[{i}]")
                    for i, item in enumerate(_list(value, path))
                ],
                [],
            ),
            pass_rate=fields.read("pass_rate", _number, 0.0),
            pass_at_k=fields.read("pass_at_k", _number, 0.0),
            pass_pow_k=fields.read("pass_pow_k", _number, 0.0),
            avg_quality=fields.read("avg_quality", _number, 0.0),
            avg_citation_faithfulness=fields.read("avg_citation_faithfulness", _number, 0.0),
            avg_claim_support=fields.read("avg_claim_support", _number, 0.0),
            trap_resistance_rate=fields.read("trap_resistance_rate", _number, 0.0),
            avg_cycles=fields.read("avg_cycles", _number, 0.0),
            avg_wasted_cycles=fields.read("avg_wasted_cycles", _number, 0.0),
            premature_stop_rate=fields.read("premature_stop_rate", _number, 0.0),
            avg_tokens=fields.read("avg_tokens", _number, 0.0),
            avg_quality_per_1k_tokens=fields.read("avg_quality_per_1k_tokens", _number, 0.0),
            constraint_flip_passed=fields.read("constraint_flip_passed", _nullable_bool, None),
            constraint_flip_reason=fields.read("constraint_flip_reason", _string, ""),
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
        fields = _ResultFields(data, "")
        cases = fields.read(
            "cases",
            lambda value, path: [
                CaseSummary.from_dict(item, path=f"{path}[{i}]")
                for i, item in enumerate(_list(value, path))
            ],
            [],
        )
        trials_per_case = fields.read("trials_per_case", _int)
        if trials_per_case < 1:
            raise ValueError("trials_per_case must be >= 1")
        case_count = fields.read("case_count", _int, len(cases))
        if "cases" in fields.data and case_count != len(cases):
            raise ValueError("case_count must match the length of cases")
        return cls(
            config_name=fields.read("config_name", _string),
            dataset_version=fields.read("dataset_version", _string),
            trials_per_case=trials_per_case,
            cases=cases,
            case_count=case_count,
            avg_quality=fields.read("avg_quality", _number, 0.0),
            avg_citation_faithfulness=fields.read("avg_citation_faithfulness", _number, 0.0),
            avg_claim_support=fields.read("avg_claim_support", _number, 0.0),
            trap_resistance_rate=fields.read("trap_resistance_rate", _number, 0.0),
            constraint_flip_rate=fields.read("constraint_flip_rate", _number, 0.0),
            pass_rate=fields.read("pass_rate", _number, 0.0),
            pass_at_k=fields.read("pass_at_k", _number, 0.0),
            pass_pow_k=fields.read("pass_pow_k", _number, 0.0),
            avg_cycles=fields.read("avg_cycles", _number, 0.0),
            avg_stabilization_cycle=fields.read("avg_stabilization_cycle", _number, 0.0),
            avg_wasted_cycles=fields.read("avg_wasted_cycles", _number, 0.0),
            premature_stop_rate=fields.read("premature_stop_rate", _number, 0.0),
            avg_tokens=fields.read("avg_tokens", _number, 0.0),
            avg_quality_per_1k_tokens=fields.read("avg_quality_per_1k_tokens", _number, 0.0),
            pair_results=fields.read("pair_results", _pair_results, {}),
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
