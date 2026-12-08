from __future__ import annotations

import os
from pathlib import Path

from convergence_eval.dataset import DEFAULT_DATASET_PATH, load_dataset
from convergence_eval.graders_judge import MockJudge
from convergence_eval.models import EvalDataset, GateThresholds
from convergence_eval.regression import EXIT_PASS, compare_suites, evaluate_gate
from convergence_eval.runner import (
    DEFAULT_EFF_RESEARCH_BINARY,
    EfficiencyAgentCLIAdapter,
    EvalRunner,
)


def _locate_eff_research_bin() -> Path:
    raw = os.environ.get("EFF_RESEARCH_BIN", "").strip() or DEFAULT_EFF_RESEARCH_BINARY
    path = Path(raw)
    assert path.is_file(), (
        f"Real eff-research CLI binary not found at {path}. "
        "Set EFF_RESEARCH_BIN if installed elsewhere."
    )
    return path


def test_e2e_runs_real_eff_research_cli_end_to_end(tmp_path: Path) -> None:
    binary = _locate_eff_research_bin()
    full_dataset = load_dataset(DEFAULT_DATASET_PATH)
    subset = EvalDataset(
        dataset_version=full_dataset.dataset_version,
        cases=full_dataset.cases[:2],
    )

    adapter = EfficiencyAgentCLIAdapter(
        binary=str(binary),
        mode="full_convergence",
        provider="mock",
        work_dir=tmp_path / "runs",
    )
    suite = EvalRunner(
        subset,
        adapter,
        MockJudge(),
        trials_per_case=1,
    ).run("full_convergence")

    assert suite.case_count == 2
    assert suite.avg_citation_faithfulness >= 0.9
    assert suite.avg_tokens > 0.0
    assert suite.avg_cycles >= 1.0

    for case_summary in suite.cases:
        assert len(case_summary.trials) == 1
        trial = case_summary.trials[0]
        trace = trial.trace
        assert trace["schema_version"] == 1
        assert trace["mode"] == "full_convergence"
        assert isinstance(trace["cycles"], list) and len(trace["cycles"]) >= 1
        assert isinstance(trace["retrieved_evidence"], list) and len(trace["retrieved_evidence"]) >= 1
        assert isinstance(trace["report"], dict)
        assert trace["stop_reason"]
        assert trial.efficiency.cycles_total >= 1
        assert trial.efficiency.total_tokens > 0
        assert trial.efficiency.search_calls >= 1
        assert trial.deterministic.citation_faithfulness >= 0.9
        assert 0.0 <= trial.deterministic.claim_support_score <= 1.0
        assert 0.0 <= trial.judge.overall_score <= 1.0

    # Verify real trace.json and report.md artifacts were emitted by eff-research subprocesses
    emitted_traces = list((tmp_path / "runs").rglob("trace.json"))
    emitted_reports = list((tmp_path / "runs").rglob("report.md"))
    assert len(emitted_traces) == 2
    assert len(emitted_reports) == 2


def test_e2e_eff_research_cli_single_step_vs_full_convergence_diff(tmp_path: Path) -> None:
    binary = _locate_eff_research_bin()
    full_dataset = load_dataset(DEFAULT_DATASET_PATH)
    subset = EvalDataset(
        dataset_version=full_dataset.dataset_version,
        cases=full_dataset.cases[:2],
    )

    single_suite = EvalRunner(
        subset,
        EfficiencyAgentCLIAdapter(
            binary=str(binary),
            mode="single_step",
            provider="mock",
            work_dir=tmp_path / "single",
        ),
        MockJudge(),
        trials_per_case=1,
    ).run("single_step")

    full_suite = EvalRunner(
        subset,
        EfficiencyAgentCLIAdapter(
            binary=str(binary),
            mode="full_convergence",
            provider="mock",
            work_dir=tmp_path / "full",
        ),
        MockJudge(),
        trials_per_case=1,
    ).run("full_convergence")

    assert single_suite.case_count == 2
    assert full_suite.case_count == 2
    assert all(c.trials[0].efficiency.cycles_total == 1 for c in single_suite.cases)
    assert full_suite.avg_cycles >= single_suite.avg_cycles

    diff = compare_suites(single_suite, full_suite)
    assert diff.shared_case_ids == [c.case_id for c in subset.cases]
    assert len(diff.case_deltas) == 2

    verdict = evaluate_gate(
        diff,
        full_suite,
        GateThresholds(
            max_quality_drop=0.25,
            min_citation_faithfulness=0.9,
            max_avg_wasted_cycles=5.0,
        ),
    )
    assert verdict.passed is True
    assert verdict.exit_code == EXIT_PASS
