from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from convergence_eval.dataset import DatasetValidationError, load_dataset
from convergence_eval.models import (
    CaseSummary,
    DeterministicGrade,
    EfficiencyGrade,
    EvalCase,
    EvalDataset,
    GateThresholds,
    GateVerdict,
    JudgeCalibrationReport,
    JudgeGrade,
    RegressionDiff,
    SuiteResult,
    TrialResult,
    VALID_CATEGORIES,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLED_DATASET = REPO_ROOT / "datasets" / "efficiency_bench_v1.json"


def _sample_corpus_entry(url: str = "https://example.org/doc-1") -> dict[str, Any]:
    return {
        "url": url,
        "title": "Sample Benchmark Document",
        "text": "Benchmark evidence showing 2.4x speedup with lower memory overhead.",
        "source_type": "benchmark",
        "published_date": "2025-11-01",
    }


def _sample_case(
    case_id: str,
    category: str = "core",
    expected_winner_ids: list[str] | None = None,
    trap_candidate_ids: list[str] | None = None,
    pair_id: str | None = None,
) -> dict[str, Any]:
    url = f"https://example.org/{case_id}"
    return {
        "case_id": case_id,
        "category": category,
        "query": f"Optimize workload for {case_id}",
        "optimize_axes": ["latency", "cost"],
        "hard_constraints": ["<=8GB RAM"],
        "expected_winner_ids": expected_winner_ids if expected_winner_ids is not None else [f"winner-{case_id}"],
        "trap_candidate_ids": trap_candidate_ids if trap_candidate_ids is not None else [],
        "relevant_urls": [url],
        "pair_id": pair_id,
        "corpus_snapshot": [_sample_corpus_entry(url)],
    }


def _write_dataset(tmp_path: Path, cases: list[dict[str, Any]], version: str = "v1") -> Path:
    path = tmp_path / "dataset.json"
    path.write_text(
        json.dumps({"dataset_version": version, "cases": cases}, indent=2),
        encoding="utf-8",
    )
    return path


def test_bundled_dataset_loads_with_all_categories_and_valid_flip_pairs() -> None:
    ds = load_dataset(BUNDLED_DATASET)
    assert ds.dataset_version == "v1"
    assert len(ds.cases) >= 16

    categories = {c.category for c in ds.cases}
    assert VALID_CATEGORIES.issubset(categories)

    pairs: dict[str, list[EvalCase]] = {}
    for case in ds.cases:
        if case.pair_id is not None:
            pairs.setdefault(case.pair_id, []).append(case)
    assert len(pairs) >= 3
    for pair_cases in pairs.values():
        assert len(pair_cases) == 2
        assert set(pair_cases[0].expected_winner_ids).isdisjoint(
            set(pair_cases[1].expected_winner_ids)
        )


def test_bundled_dataset_corpus_snapshots_compatible_with_eff_research() -> None:
    ds = load_dataset(BUNDLED_DATASET)
    required_keys = {"url", "title", "text", "source_type", "published_date"}

    for case in ds.cases:
        assert len(case.corpus_snapshot) >= 2, f"{case.case_id} should have >=2 corpus records"
        corpus_urls: set[str] = set()
        source_types: set[str] = set()
        for record in case.corpus_snapshot:
            assert required_keys.issubset(record.keys()), f"Missing keys in {case.case_id}"
            assert isinstance(record["url"], str) and record["url"].startswith("https://")
            assert isinstance(record["title"], str) and record["title"].strip()
            assert isinstance(record["text"], str) and len(record["text"].strip()) >= 20
            assert isinstance(record["source_type"], str) and record["source_type"].strip()
            assert record["published_date"] is None or (
                isinstance(record["published_date"], str) and len(record["published_date"]) == 10
            )
            corpus_urls.add(record["url"])
            source_types.add(record["source_type"])

        assert len(source_types) >= 2, f"{case.case_id} should span >=2 source_types"
        assert case.relevant_urls, f"{case.case_id} must list relevant_urls"
        for rel_url in case.relevant_urls:
            assert rel_url in corpus_urls, f"relevant_url {rel_url} missing from corpus_snapshot in {case.case_id}"

        if case.category == "seo_trap":
            assert case.trap_candidate_ids, f"seo_trap case {case.case_id} needs trap_candidate_ids"


def test_load_dataset_rejects_duplicate_case_ids(tmp_path: Path) -> None:
    path = _write_dataset(tmp_path, [_sample_case("dup-1"), _sample_case("dup-1")])
    with pytest.raises(DatasetValidationError, match="Duplicate case_id"):
        load_dataset(path)


def test_load_dataset_rejects_invalid_category(tmp_path: Path) -> None:
    path = _write_dataset(tmp_path, [_sample_case("bad-cat", category="unknown_cat")])
    with pytest.raises(DatasetValidationError, match="Invalid category"):
        load_dataset(path)


def test_load_dataset_rejects_unpaired_or_non_disjoint_constraint_flip(tmp_path: Path) -> None:
    solo_flip = _write_dataset(
        tmp_path,
        [_sample_case("flip-a", category="constraint_flip", pair_id="pair-1")],
    )
    with pytest.raises(DatasetValidationError, match="exactly 2"):
        load_dataset(solo_flip)

    missing_pair_id = _write_dataset(
        tmp_path,
        [_sample_case("flip-no-pair", category="constraint_flip", pair_id=None)],
    )
    with pytest.raises(DatasetValidationError, match="pair_id"):
        load_dataset(missing_pair_id)

    overlapping_winners = _write_dataset(
        tmp_path,
        [
            _sample_case(
                "flip-1",
                category="constraint_flip",
                expected_winner_ids=["shared-winner", "opt-a"],
                pair_id="pair-overlap",
            ),
            _sample_case(
                "flip-2",
                category="constraint_flip",
                expected_winner_ids=["shared-winner", "opt-b"],
                pair_id="pair-overlap",
            ),
        ],
    )
    with pytest.raises(DatasetValidationError, match="disjoint"):
        load_dataset(overlapping_winners)


def test_load_dataset_rejects_invalid_corpus_snapshot(tmp_path: Path) -> None:
    bad_case = _sample_case("bad-corpus")
    bad_case["corpus_snapshot"] = [{"url": "https://example.org/x", "title": "Only title"}]
    path = _write_dataset(tmp_path, [bad_case])
    with pytest.raises(DatasetValidationError, match="corpus_snapshot"):
        load_dataset(path)


def test_models_roundtrip_serialization() -> None:
    det = DeterministicGrade(
        citation_faithfulness=0.95,
        fabricated_urls=["https://evil.test/x"],
        claim_support_score=0.9,
        unsupported_claims=["claim 2"],
        trap_resisted=True,
        verdict_correct=True,
        recall_at_k=0.8,
        mrr=1.0,
        ndcg_at_k=0.9,
        winner_id="opt-a",
    )
    assert DeterministicGrade.from_dict(det.to_dict()) == det

    eff = EfficiencyGrade(
        cycles_total=2,
        stabilization_cycle=1,
        wasted_cycles=0,
        premature_stop=False,
        total_tokens=2400,
        search_calls=4,
        wall_clock_ms=1250,
        quality_per_1k_tokens=0.375,
    )
    assert EfficiencyGrade.from_dict(eff.to_dict()) == eff

    judge = JudgeGrade(
        playbook_score=0.9,
        tradeoff_score=0.85,
        boundary_score=0.95,
        overall_score=0.9,
        rationale="Well-grounded recommendation.",
    )
    assert JudgeGrade.from_dict(judge.to_dict()) == judge

    trial = TrialResult(
        trial_index=0,
        winner_id="opt-a",
        passed=True,
        quality_score=0.9,
        deterministic=det,
        efficiency=eff,
        judge=judge,
        stop_reason="converged",
    )
    assert TrialResult.from_dict(trial.to_dict()) == trial

    case_summary = CaseSummary(
        case_id="case-1",
        category="core",
        trials=[trial],
        pass_rate=1.0,
        pass_at_k=1.0,
        pass_pow_k=1.0,
        avg_quality=0.9,
        avg_citation_faithfulness=0.95,
        avg_claim_support=0.9,
        trap_resistance_rate=1.0,
        avg_cycles=2.0,
        avg_wasted_cycles=0.0,
        premature_stop_rate=0.0,
        avg_tokens=2400.0,
        avg_quality_per_1k_tokens=0.375,
    )
    assert CaseSummary.from_dict(case_summary.to_dict()) == case_summary

    suite = SuiteResult(
        config_name="full_convergence",
        dataset_version="v1",
        trials_per_case=1,
        cases=[case_summary],
        avg_quality=0.9,
        avg_citation_faithfulness=0.95,
        avg_claim_support=0.9,
        trap_resistance_rate=1.0,
        constraint_flip_rate=1.0,
        pass_rate=1.0,
        pass_at_k=1.0,
        pass_pow_k=1.0,
        avg_cycles=2.0,
        avg_stabilization_cycle=1.0,
        avg_wasted_cycles=0.0,
        premature_stop_rate=0.0,
        avg_tokens=2400.0,
        avg_quality_per_1k_tokens=0.375,
    )
    assert suite.case_count == 1
    assert SuiteResult.from_dict(suite.to_dict()) == suite
    assert SuiteResult.from_json(suite.to_json()) == suite

    cal = JudgeCalibrationReport(
        sample_count=10,
        cohens_kappa=0.82,
        spearman_rho=0.88,
        mean_absolute_error=0.05,
        passed_calibration=True,
        notes=["Strong rank agreement"],
    )
    assert JudgeCalibrationReport.from_dict(cal.to_dict()) == cal

    diff = RegressionDiff(
        baseline_config="single_step",
        candidate_config="full_convergence",
        shared_case_ids=["case-1"],
        added_case_ids=[],
        removed_case_ids=[],
        quality_delta=0.2,
    )
    assert RegressionDiff.from_dict(diff.to_dict()) == diff

    thresholds = GateThresholds(
        max_quality_drop=0.02,
        min_citation_faithfulness=0.95,
        max_avg_wasted_cycles=1.0,
    )
    assert GateThresholds.from_dict(thresholds.to_dict()) == thresholds

    verdict = GateVerdict(
        passed=True,
        exit_code=0,
        reasons=[],
        checked_metrics={"quality_delta": 0.2},
    )
    assert GateVerdict.from_dict(verdict.to_dict()) == verdict

    ds = EvalDataset(
        dataset_version="v1",
        cases=[EvalCase.from_dict(_sample_case("c1"))],
    )
    assert EvalDataset.from_dict(ds.to_dict()) == ds
