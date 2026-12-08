from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from convergence_eval.models import (
    CORPUS_RECORD_KEYS,
    EvalCase,
    EvalDataset,
    VALID_CATEGORIES,
)

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[2] / "datasets" / "efficiency_bench_v1.json"
)


class DatasetValidationError(ValueError):
    """Raised when a benchmark dataset fails schema or invariant validation."""


def _require_str_list(
    raw: Any,
    *,
    field_name: str,
    case_id: str,
    allow_empty: bool = True,
) -> list[str]:
    if not isinstance(raw, list):
        raise DatasetValidationError(
            f"Case {case_id!r} field {field_name!r} must be a list of strings"
        )
    result: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise DatasetValidationError(
                f"Case {case_id!r} field {field_name!r}[{idx}] must be a non-empty string"
            )
        result.append(item.strip())
    if not allow_empty and not result:
        raise DatasetValidationError(
            f"Case {case_id!r} field {field_name!r} cannot be empty"
        )
    return result


def _validate_corpus_snapshot(raw: Any, *, case_id: str) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise DatasetValidationError(
            f"Case {case_id!r} field 'corpus_snapshot' must be a non-empty list of corpus records"
        )
    validated: list[dict[str, Any]] = []
    for idx, record in enumerate(raw):
        if not isinstance(record, dict):
            raise DatasetValidationError(
                f"Case {case_id!r} corpus_snapshot[{idx}] must be a JSON object"
            )
        missing = sorted(CORPUS_RECORD_KEYS.difference(record.keys()))
        if missing:
            raise DatasetValidationError(
                f"Case {case_id!r} corpus_snapshot[{idx}] is missing required keys: {missing}"
            )
        url = record.get("url")
        title = record.get("title")
        text = record.get("text")
        source_type = record.get("source_type")
        published_date = record.get("published_date")
        for key, value in (
            ("url", url),
            ("title", title),
            ("text", text),
            ("source_type", source_type),
        ):
            if not isinstance(value, str) or not value.strip():
                raise DatasetValidationError(
                    f"Case {case_id!r} corpus_snapshot[{idx}].{key} must be a non-empty string"
                )
        if published_date is not None and (
            not isinstance(published_date, str) or not published_date.strip()
        ):
            raise DatasetValidationError(
                f"Case {case_id!r} corpus_snapshot[{idx}].published_date must be null or a non-empty string"
            )
        validated.append(
            {
                "url": url.strip(),
                "title": title.strip(),
                "text": text.strip(),
                "source_type": source_type.strip(),
                "published_date": None if published_date is None else published_date.strip(),
            }
        )
    return validated


def load_dataset(path: Path | str) -> EvalDataset:
    """Load and strictly validate a versioned benchmark dataset JSON file."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    try:
        payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(
            f"Invalid JSON in dataset {dataset_path}: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise DatasetValidationError(
            f"Dataset {dataset_path} must be a JSON object"
        )

    raw_version = payload.get("dataset_version")
    if not isinstance(raw_version, str) or not raw_version.strip():
        raise DatasetValidationError("Dataset field 'dataset_version' must be a non-empty string")
    dataset_version = raw_version.strip()

    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise DatasetValidationError("Dataset field 'cases' must be a non-empty list")

    cases: list[EvalCase] = []
    seen_case_ids: set[str] = set()
    pairs: dict[str, list[EvalCase]] = {}

    for idx, raw_case in enumerate(raw_cases):
        if not isinstance(raw_case, dict):
            raise DatasetValidationError(f"cases[{idx}] must be a JSON object")

        raw_case_id = raw_case.get("case_id")
        if not isinstance(raw_case_id, str) or not raw_case_id.strip():
            raise DatasetValidationError(f"cases[{idx}].case_id must be a non-empty string")
        case_id = raw_case_id.strip()
        if case_id in seen_case_ids:
            raise DatasetValidationError(f"Duplicate case_id detected: {case_id!r}")
        seen_case_ids.add(case_id)

        raw_category = raw_case.get("category")
        if not isinstance(raw_category, str) or raw_category not in VALID_CATEGORIES:
            raise DatasetValidationError(
                f"Invalid category {raw_category!r} for case {case_id!r}; "
                f"expected one of {sorted(VALID_CATEGORIES)}"
            )

        raw_query = raw_case.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            raise DatasetValidationError(f"Case {case_id!r} field 'query' must be a non-empty string")

        optimize_axes = _require_str_list(
            raw_case.get("optimize_axes"),
            field_name="optimize_axes",
            case_id=case_id,
            allow_empty=False,
        )
        hard_constraints = _require_str_list(
            raw_case.get("hard_constraints", []),
            field_name="hard_constraints",
            case_id=case_id,
            allow_empty=True,
        )
        expected_winner_ids = _require_str_list(
            raw_case.get("expected_winner_ids"),
            field_name="expected_winner_ids",
            case_id=case_id,
            allow_empty=False,
        )
        trap_candidate_ids = _require_str_list(
            raw_case.get("trap_candidate_ids", []),
            field_name="trap_candidate_ids",
            case_id=case_id,
            allow_empty=True,
        )
        relevant_urls = _require_str_list(
            raw_case.get("relevant_urls", []),
            field_name="relevant_urls",
            case_id=case_id,
            allow_empty=True,
        )

        if not set(expected_winner_ids).isdisjoint(set(trap_candidate_ids)):
            raise DatasetValidationError(
                f"Case {case_id!r} has overlapping expected_winner_ids and trap_candidate_ids"
            )

        raw_pair_id = raw_case.get("pair_id")
        pair_id: str | None
        if raw_pair_id is None:
            pair_id = None
        elif isinstance(raw_pair_id, str) and raw_pair_id.strip():
            pair_id = raw_pair_id.strip()
        else:
            raise DatasetValidationError(
                f"Case {case_id!r} field 'pair_id' must be null or a non-empty string"
            )

        if raw_category == "constraint_flip" and pair_id is None:
            raise DatasetValidationError(
                f"Constraint-flip case {case_id!r} must define a non-empty pair_id"
            )

        corpus_snapshot = _validate_corpus_snapshot(
            raw_case.get("corpus_snapshot"),
            case_id=case_id,
        )

        case = EvalCase(
            case_id=case_id,
            category=raw_category,
            query=raw_query.strip(),
            optimize_axes=optimize_axes,
            hard_constraints=hard_constraints,
            expected_winner_ids=expected_winner_ids,
            trap_candidate_ids=trap_candidate_ids,
            relevant_urls=relevant_urls,
            pair_id=pair_id,
            corpus_snapshot=corpus_snapshot,
        )
        cases.append(case)
        if pair_id is not None:
            pairs.setdefault(pair_id, []).append(case)

    for pair_id, pair_cases in pairs.items():
        if len(pair_cases) != 2:
            raise DatasetValidationError(
                f"pair_id {pair_id!r} must have exactly 2 cases (found {len(pair_cases)})"
            )
        winners_a = set(pair_cases[0].expected_winner_ids)
        winners_b = set(pair_cases[1].expected_winner_ids)
        if not winners_a.isdisjoint(winners_b):
            overlap = sorted(winners_a.intersection(winners_b))
            raise DatasetValidationError(
                f"pair_id {pair_id!r} cases must have disjoint expected_winner_ids "
                f"(overlapping: {overlap})"
            )

    return EvalDataset(dataset_version=dataset_version, cases=cases)


__all__ = [
    "DEFAULT_DATASET_PATH",
    "DatasetValidationError",
    "load_dataset",
]
