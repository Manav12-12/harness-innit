from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from convergence_eval.dataset import DEFAULT_DATASET_PATH, load_dataset
from convergence_eval.graders_judge import MockJudge
from convergence_eval.models import (
    CaseSummary,
    EvalCase,
    EvalDataset,
    GateThresholds,
    RegressionDiff,
    SuiteResult,
)
from convergence_eval.regression import (
    EXIT_INVALID_INPUT,
    EXIT_PASS,
    EXIT_REGRESSION_FAILED,
    SuiteSchemaError,
    compare_suites,
    evaluate_gate,
    load_suite_result,
)
from convergence_eval.runner import (
    AgentAdapter,
    EfficiencyAgentCLIAdapter,
    EvalRunner,
    SimulatedModeAdapter,
    TraceReplayAdapter,
    resolve_eff_research_binary,
    resolve_eff_research_command,
)


def test_runner_compares_single_step_vs_full_convergence_and_gates_regressions() -> None:
    ds = load_dataset(DEFAULT_DATASET_PATH)
    single = EvalRunner(
        ds,
        SimulatedModeAdapter("single_step"),
        MockJudge(),
        trials_per_case=2,
    ).run("single_step")
    no_adv = EvalRunner(
        ds,
        SimulatedModeAdapter("no_adversarial"),
        MockJudge(),
        trials_per_case=2,
    ).run("no_adversarial")
    full = EvalRunner(
        ds,
        SimulatedModeAdapter("full_convergence"),
        MockJudge(),
        trials_per_case=2,
    ).run("full_convergence")

    assert single.case_count == len(ds.cases)
    assert full.case_count == len(ds.cases)
    assert full.avg_quality > single.avg_quality
    assert full.trap_resistance_rate > single.trap_resistance_rate
    assert full.constraint_flip_rate > single.constraint_flip_rate
    assert full.avg_citation_faithfulness == pytest.approx(1.0)
    assert full.avg_claim_support == pytest.approx(1.0)
    assert full.avg_wasted_cycles == pytest.approx(0.0)
    assert full.premature_stop_rate == pytest.approx(0.0)
    assert single.premature_stop_rate > 0.0
    assert single.constraint_flip_rate == pytest.approx(0.0)

    assert full.avg_quality > no_adv.avg_quality
    assert full.trap_resistance_rate > no_adv.trap_resistance_rate
    assert len(full.pair_results) >= 3
    assert all(pair["passed"] for pair in full.pair_results.values())

    thresholds = GateThresholds(
        max_quality_drop=0.02,
        min_citation_faithfulness=0.95,
        max_avg_wasted_cycles=1.0,
    )

    diff_good = compare_suites(single, full)
    assert diff_good.quality_delta > 0.0
    assert diff_good.added_case_ids == []
    assert diff_good.removed_case_ids == []
    assert len(diff_good.shared_case_ids) == len(ds.cases)
    verdict_pass = evaluate_gate(diff_good, full, thresholds)
    assert verdict_pass.passed is True
    assert verdict_pass.exit_code == EXIT_PASS
    assert verdict_pass.reasons == []

    diff_bad = compare_suites(full, single)
    assert diff_bad.quality_delta < -0.02
    verdict_fail = evaluate_gate(diff_bad, single, thresholds)
    assert verdict_fail.passed is False
    assert verdict_fail.exit_code == EXIT_REGRESSION_FAILED
    assert verdict_fail.reasons


def test_runner_computes_pass_at_k_and_pass_pow_k_for_flaky_adapter() -> None:
    ds = load_dataset(DEFAULT_DATASET_PATH)
    subset = EvalDataset(dataset_version=ds.dataset_version, cases=[ds.cases[0]])

    class FlakyAdapter:
        def __init__(self) -> None:
            self._good = SimulatedModeAdapter("full_convergence")
            self._bad = SimulatedModeAdapter("single_step")

        def run_case(
            self,
            case: EvalCase,
            config_name: str,
            trial_index: int,
        ) -> dict[str, Any]:
            if trial_index < 2:
                return self._good.run_case(case, config_name, trial_index)
            trace = self._bad.run_case(case, config_name, trial_index)
            trace["report"]["winner_id"] = case.trap_candidate_ids[0]
            return trace

    adapter = FlakyAdapter()
    assert isinstance(adapter, AgentAdapter)

    suite = EvalRunner(subset, adapter, MockJudge(), trials_per_case=3).run("flaky")
    assert suite.case_count == 1
    summary = suite.cases[0]
    assert summary.pass_rate == pytest.approx(2.0 / 3.0)
    assert summary.pass_at_k == pytest.approx(1.0)
    assert summary.pass_pow_k == pytest.approx(0.0)
    assert suite.pass_at_k == pytest.approx(1.0)
    assert suite.pass_pow_k == pytest.approx(0.0)


def test_trace_replay_adapter_replays_and_validates_schema(tmp_path: Path) -> None:
    ds = load_dataset(DEFAULT_DATASET_PATH)
    subset = EvalDataset(dataset_version=ds.dataset_version, cases=ds.cases[:2])
    sim = SimulatedModeAdapter("full_convergence")

    config_dir = tmp_path / "replay_cfg"
    config_dir.mkdir(parents=True)
    for case in subset.cases:
        for trial_idx in range(2):
            trace = sim.run_case(case, "replay_cfg", trial_idx)
            out_path = config_dir / f"{case.case_id}_trial_{trial_idx}.json"
            out_path.write_text(json.dumps(trace), encoding="utf-8")

    replay = TraceReplayAdapter(tmp_path)
    suite = EvalRunner(subset, replay, MockJudge(), trials_per_case=2).run("replay_cfg")
    assert suite.case_count == 2
    assert suite.avg_citation_faithfulness == pytest.approx(1.0)
    assert suite.pass_pow_k == pytest.approx(1.0)

    # Missing trace raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        replay.run_case(ds.cases[5], "replay_cfg", 0)

    # Bad schema_version raises ValueError
    bad_path = config_dir / f"{ds.cases[5].case_id}.json"
    bad_path.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        replay.run_case(ds.cases[5], "replay_cfg", 0)


def test_compare_suites_handles_partial_case_overlap_cleanly() -> None:
    def _make_case(cid: str, quality: float, tokens: float, wasted: float = 0.0) -> CaseSummary:
        return CaseSummary(
            case_id=cid,
            category="core",
            avg_quality=quality,
            avg_citation_faithfulness=1.0,
            avg_claim_support=1.0,
            trap_resistance_rate=1.0,
            pass_pow_k=1.0,
            avg_cycles=2.0,
            avg_wasted_cycles=wasted,
            avg_tokens=tokens,
            avg_quality_per_1k_tokens=(quality * 1000.0) / tokens,
        )

    baseline = SuiteResult(
        config_name="base",
        dataset_version="v1",
        trials_per_case=1,
        cases=[
            _make_case("case-removed", 0.20, 1000.0),
            _make_case("case-shared-1", 0.80, 2000.0),
            _make_case("case-shared-2", 0.90, 2000.0),
        ],
        avg_quality=0.6333,
        avg_citation_faithfulness=1.0,
        avg_claim_support=1.0,
        trap_resistance_rate=1.0,
        avg_tokens=1666.67,
    )
    candidate = SuiteResult(
        config_name="cand",
        dataset_version="v1",
        trials_per_case=1,
        cases=[
            _make_case("case-shared-1", 0.70, 2500.0),
            _make_case("case-shared-2", 0.80, 2500.0),
            _make_case("case-added", 1.00, 1000.0),
        ],
        avg_quality=0.8333,
        avg_citation_faithfulness=1.0,
        avg_claim_support=1.0,
        trap_resistance_rate=1.0,
        avg_tokens=2000.0,
    )

    diff = compare_suites(baseline, candidate)
    assert diff.shared_case_ids == ["case-shared-1", "case-shared-2"]
    assert diff.added_case_ids == ["case-added"]
    assert diff.removed_case_ids == ["case-removed"]
    # On shared cases only, quality dropped by -0.10 even though overall average rose!
    assert diff.quality_delta == pytest.approx(-0.10)
    assert diff.avg_tokens_delta == pytest.approx(500.0)
    assert len(diff.case_deltas) == 2

    verdict = evaluate_gate(
        diff,
        candidate,
        GateThresholds(max_quality_drop=0.05, max_token_increase_ratio=0.20),
    )
    assert verdict.passed is False
    assert verdict.exit_code == EXIT_REGRESSION_FAILED
    assert any("Quality dropped" in reason for reason in verdict.reasons)
    assert any("Token increase ratio" in reason for reason in verdict.reasons)


def test_evaluate_gate_returns_exit_code_2_for_invalid_or_missing_inputs() -> None:
    base = SuiteResult(
        config_name="base",
        dataset_version="v1",
        trials_per_case=1,
        cases=[CaseSummary(case_id="only-base", category="core", avg_quality=0.9)],
        avg_quality=0.9,
        avg_citation_faithfulness=1.0,
    )
    cand = SuiteResult(
        config_name="cand",
        dataset_version="v1",
        trials_per_case=1,
        cases=[CaseSummary(case_id="only-cand", category="core", avg_quality=0.9)],
        avg_quality=0.9,
        avg_citation_faithfulness=1.0,
    )
    disjoint_diff = compare_suites(base, cand)
    assert disjoint_diff.shared_case_ids == []

    verdict_disjoint = evaluate_gate(disjoint_diff, cand, GateThresholds())
    assert verdict_disjoint.passed is False
    assert verdict_disjoint.exit_code == EXIT_INVALID_INPUT

    empty_suite = SuiteResult(
        config_name="empty",
        dataset_version="v1",
        trials_per_case=1,
        cases=[],
        case_count=0,
    )
    verdict_empty = evaluate_gate(
        RegressionDiff(baseline_config="base", candidate_config="empty"),
        empty_suite,
        GateThresholds(),
    )
    assert verdict_empty.passed is False
    assert verdict_empty.exit_code == EXIT_INVALID_INPUT

    nan_diff = RegressionDiff(
        baseline_config="base",
        candidate_config="cand",
        shared_case_ids=["only-cand"],
        quality_delta=math.nan,
    )
    verdict_nan = evaluate_gate(nan_diff, cand, GateThresholds())
    assert verdict_nan.passed is False
    assert verdict_nan.exit_code == EXIT_INVALID_INPUT

    verdict_bad_threshold = evaluate_gate(
        RegressionDiff(
            baseline_config="base",
            candidate_config="cand",
            shared_case_ids=["only-cand"],
        ),
        cand,
        GateThresholds(max_quality_drop=-0.1),
    )
    assert verdict_bad_threshold.passed is False
    assert verdict_bad_threshold.exit_code == EXIT_INVALID_INPUT


def test_load_suite_result_roundtrip_and_schema_errors(tmp_path: Path) -> None:
    ds = load_dataset(DEFAULT_DATASET_PATH)
    subset = EvalDataset(dataset_version=ds.dataset_version, cases=ds.cases[:2])
    suite = EvalRunner(
        subset,
        SimulatedModeAdapter("full_convergence"),
        MockJudge(),
        trials_per_case=1,
    ).run("full_convergence")

    saved = tmp_path / "suite.json"
    saved.write_text(suite.to_json(), encoding="utf-8")
    loaded = load_suite_result(saved)
    assert loaded.config_name == "full_convergence"
    assert loaded.case_count == 2
    assert loaded.avg_quality == pytest.approx(suite.avg_quality)

    with pytest.raises(SuiteSchemaError):
        load_suite_result(tmp_path / "missing.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(SuiteSchemaError):
        load_suite_result(bad_json)

    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps({"config_name": "only-name"}), encoding="utf-8")
    with pytest.raises(SuiteSchemaError):
        load_suite_result(incomplete)


def test_runner_and_adapter_reject_invalid_arguments(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ds = load_dataset(DEFAULT_DATASET_PATH)
    with pytest.raises(ValueError):
        SimulatedModeAdapter("unknown_mode")
    with pytest.raises(ValueError):
        EfficiencyAgentCLIAdapter(mode="unknown_mode")
    with pytest.raises(ValueError):
        EvalRunner(ds, SimulatedModeAdapter("full_convergence"), MockJudge(), trials_per_case=0)

    monkeypatch.delenv("EFF_RESEARCH_PROJECT", raising=False)
    monkeypatch.setenv("EFF_RESEARCH_BIN", "/custom/bin/eff-research")
    assert resolve_eff_research_binary() == "/custom/bin/eff-research"
    assert resolve_eff_research_binary("/explicit/bin/eff-research") == "/explicit/bin/eff-research"
    assert resolve_eff_research_command() == ["/custom/bin/eff-research"]

    custom_project = tmp_path / "eff-checkout"
    custom_project.mkdir()
    monkeypatch.setenv("EFF_RESEARCH_PROJECT", str(custom_project))
    cmd = resolve_eff_research_command()
    assert cmd[1:] == ["run", "--locked", "--project", str(custom_project.resolve()), "eff-research"]
    explicit_cmd = resolve_eff_research_command(project=custom_project)
    assert explicit_cmd[1:] == ["run", "--locked", "--project", str(custom_project.resolve()), "eff-research"]

    failing_script = tmp_path / "fail_cli.sh"
    failing_script.write_text("#!/bin/sh\necho 'boom' >&2\nexit 1\n", encoding="utf-8")
    failing_script.chmod(0o755)
    bad_adapter = EfficiencyAgentCLIAdapter(binary=failing_script, mode="single_step")
    with pytest.raises(RuntimeError, match="eff-research CLI failed"):
        bad_adapter.run_case(ds.cases[0], "single_step", 0)


def test_evaluate_gate_checks_all_threshold_dimensions() -> None:
    shared_case = CaseSummary(case_id="c1", category="core", avg_quality=0.85, avg_tokens=2000.0)
    cand = SuiteResult(
        config_name="cand",
        dataset_version="v1",
        trials_per_case=2,
        cases=[shared_case],
        avg_quality=0.85,
        avg_citation_faithfulness=0.90,
        avg_claim_support=0.70,
        trap_resistance_rate=0.50,
        constraint_flip_rate=0.50,
        avg_wasted_cycles=1.5,
        premature_stop_rate=0.40,
        avg_tokens=2000.0,
    )
    diff = RegressionDiff(
        baseline_config="base",
        candidate_config="cand",
        shared_case_ids=["c1"],
        quality_delta=0.0,
    )
    verdict = evaluate_gate(
        diff,
        cand,
        GateThresholds(
            max_quality_drop=0.02,
            min_citation_faithfulness=0.95,
            min_claim_support=0.80,
            max_avg_wasted_cycles=1.0,
            min_trap_resistance_rate=0.80,
            min_constraint_flip_rate=0.80,
            max_premature_stop_rate=0.20,
        ),
    )
    assert verdict.passed is False
    assert verdict.exit_code == EXIT_REGRESSION_FAILED
    assert len(verdict.reasons) == 6

