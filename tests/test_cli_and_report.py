from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

from convergence_eval.cli import main
from convergence_eval.dataset import DEFAULT_DATASET_PATH, load_dataset
from convergence_eval.graders_judge import MockJudge
from convergence_eval.models import (
    CaseSummary,
    EvalDataset,
    GateThresholds,
    SuiteResult,
)
from convergence_eval.regression import (
    EXIT_INVALID_INPUT,
    EXIT_PASS,
    EXIT_REGRESSION_FAILED,
    compare_suites,
    evaluate_gate,
    load_suite_result,
)
from convergence_eval.report import render_pareto_svg, render_suite_markdown
from convergence_eval.runner import (
    DEFAULT_EFF_RESEARCH_BINARY,
    DEFAULT_EFF_RESEARCH_PROJECT,
    resolve_eff_research_project,
    EvalRunner,
    SimulatedModeAdapter,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]


def _build_simulated_suites(trials: int = 2) -> tuple[SuiteResult, SuiteResult, SuiteResult]:
    ds = load_dataset(DEFAULT_DATASET_PATH)
    single = EvalRunner(
        ds, SimulatedModeAdapter("single_step"), MockJudge(), trials_per_case=trials
    ).run("single_step")
    no_adv = EvalRunner(
        ds, SimulatedModeAdapter("no_adversarial"), MockJudge(), trials_per_case=trials
    ).run("no_adversarial")
    full = EvalRunner(
        ds, SimulatedModeAdapter("full_convergence"), MockJudge(), trials_per_case=trials
    ).run("full_convergence")
    return single, no_adv, full


def test_render_suite_markdown_contains_all_required_tables_and_diff() -> None:
    single, no_adv, full = _build_simulated_suites(trials=2)
    diff = compare_suites(single, full)
    verdict = evaluate_gate(
        diff,
        full,
        GateThresholds(
            max_quality_drop=0.02,
            min_citation_faithfulness=0.95,
            max_avg_wasted_cycles=1.0,
        ),
    )

    md = render_suite_markdown(
        [single, no_adv, full],
        diff=diff,
        gate_verdict=verdict,
        pareto_svg_path="pareto.svg",
    )

    assert "single_step" in md
    assert "no_adversarial" in md
    assert "full_convergence" in md
    assert "Claim Support" in md
    assert "Citation Faithfulness" in md
    assert "Constraint Flip" in md
    assert "pass^k" in md
    assert "Wasted Cycles" in md
    assert "Quality / 1k Tokens" in md
    assert "Pareto" in md
    assert "Constraint-Flip Pairs" in md
    assert "Regression Diff" in md
    assert "CI Gate Verdict" in md
    assert "PASS" in md
    assert "pareto.svg" in md
    # Ensure no em dash characters are emitted
    assert "\u2014" not in md


def test_render_pareto_svg_produces_valid_self_contained_svg() -> None:
    single, no_adv, full = _build_simulated_suites(trials=1)
    svg = render_pareto_svg([single, no_adv, full])

    assert "<svg" in svg
    assert "</svg>" in svg
    assert "single_step" in svg
    assert "no_adversarial" in svg
    assert "full_convergence" in svg
    assert "Average Tokens" in svg
    assert "Average Quality" in svg
    assert "\u2014" not in svg

    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    circles = [el for el in root.iter() if el.tag.endswith("circle")]
    assert len(circles) >= 3


def test_render_pareto_svg_handles_edge_cases() -> None:
    # Empty suites
    empty_svg = render_pareto_svg([])
    assert ET.fromstring(empty_svg).tag.endswith("svg")

    # Single suite with XML-special characters in config name and zero tokens
    single = SuiteResult(
        config_name="cfg<alpha>&1",
        dataset_version="v1",
        trials_per_case=1,
        case_count=1,
        avg_quality=0.8,
        avg_tokens=0.0,
        avg_cycles=1.0,
    )
    single_svg = render_pareto_svg([single])
    root = ET.fromstring(single_svg)
    assert root.tag.endswith("svg")
    assert "cfg&lt;alpha&gt;&amp;1" in single_svg

    # Identical coordinates across two configs (zero span on both axes)
    twin_a = SuiteResult(
        config_name="twin_a",
        dataset_version="v1",
        trials_per_case=1,
        case_count=1,
        avg_quality=0.75,
        avg_tokens=1500.0,
        avg_cycles=2.0,
    )
    twin_b = SuiteResult(
        config_name="twin_b",
        dataset_version="v1",
        trials_per_case=1,
        case_count=1,
        avg_quality=0.75,
        avg_tokens=1500.0,
        avg_cycles=2.0,
    )
    twin_svg = render_pareto_svg([twin_a, twin_b])
    assert ET.fromstring(twin_svg).tag.endswith("svg")


def test_cli_run_compare_and_gate_exit_codes(tmp_path: Path) -> None:
    out_dir = tmp_path / "ablation"
    run_rc = main(
        [
            "run",
            "--dataset",
            str(DEFAULT_DATASET_PATH),
            "--adapter",
            "simulated",
            "--configs",
            "single_step,full_convergence",
            "--trials",
            "2",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert run_rc == EXIT_PASS
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "pareto.svg").is_file()
    assert (out_dir / "single_step.json").is_file()
    assert (out_dir / "full_convergence.json").is_file()

    svg = (out_dir / "pareto.svg").read_text(encoding="utf-8")
    assert "<svg" in svg and "full_convergence" in svg
    assert ET.fromstring(svg).tag.endswith("svg")

    report_md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "single_step" in report_md
    assert "full_convergence" in report_md
    assert "pass^k" in report_md

    # Reload emitted suite JSON files via strict validator
    single_loaded = load_suite_result(out_dir / "single_step.json")
    full_loaded = load_suite_result(out_dir / "full_convergence.json")
    assert single_loaded.config_name == "single_step"
    assert full_loaded.config_name == "full_convergence"

    # Compare subcommand
    diff_md_path = tmp_path / "diff.md"
    diff_json_path = tmp_path / "diff.json"
    compare_rc = main(
        [
            "compare",
            "--baseline",
            str(out_dir / "single_step.json"),
            "--candidate",
            str(out_dir / "full_convergence.json"),
            "--out",
            str(diff_md_path),
            "--json-out",
            str(diff_json_path),
        ]
    )
    assert compare_rc == EXIT_PASS
    assert diff_md_path.is_file()
    assert diff_json_path.is_file()
    diff_payload = json.loads(diff_json_path.read_text(encoding="utf-8"))
    assert diff_payload["baseline_config"] == "single_step"
    assert diff_payload["candidate_config"] == "full_convergence"
    assert diff_payload["quality_delta"] > 0.0

    # Gate: single_step -> full_convergence passes (exit 0)
    gate_out = tmp_path / "verdict_pass.json"
    gate_pass_rc = main(
        [
            "gate",
            "--baseline",
            str(out_dir / "single_step.json"),
            "--candidate",
            str(out_dir / "full_convergence.json"),
            "--max-quality-drop",
            "0.02",
            "--min-citation-faithfulness",
            "0.95",
            "--max-wasted-cycles",
            "1.0",
            "--out",
            str(gate_out),
        ]
    )
    assert gate_pass_rc == EXIT_PASS
    assert json.loads(gate_out.read_text(encoding="utf-8"))["passed"] is True

    # Gate: full_convergence -> single_step fails regression (exit 1)
    gate_fail_rc = main(
        [
            "gate",
            "--baseline",
            str(out_dir / "full_convergence.json"),
            "--candidate",
            str(out_dir / "single_step.json"),
            "--max-quality-drop",
            "0.02",
            "--min-citation-faithfulness",
            "0.95",
            "--max-wasted-cycles",
            "1.0",
        ]
    )
    assert gate_fail_rc == EXIT_REGRESSION_FAILED

    # Gate: missing input file returns exit 2
    gate_missing_rc = main(
        [
            "gate",
            "--baseline",
            str(tmp_path / "does_not_exist.json"),
            "--candidate",
            str(out_dir / "full_convergence.json"),
        ]
    )
    assert gate_missing_rc == EXIT_INVALID_INPUT

    # Gate: malformed JSON file returns exit 2
    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    gate_corrupt_rc = main(
        [
            "gate",
            "--baseline",
            str(bad_json),
            "--candidate",
            str(out_dir / "full_convergence.json"),
        ]
    )
    assert gate_corrupt_rc == EXIT_INVALID_INPUT

    # Gate: invalid threshold value returns exit 2
    gate_bad_thresh_rc = main(
        [
            "gate",
            "--baseline",
            str(out_dir / "single_step.json"),
            "--candidate",
            str(out_dir / "full_convergence.json"),
            "--max-quality-drop",
            "-0.5",
        ]
    )
    assert gate_bad_thresh_rc == EXIT_INVALID_INPUT

    # Gate: zero shared case IDs returns exit 2
    disjoint_a = SuiteResult(
        config_name="base",
        dataset_version="v1",
        trials_per_case=1,
        cases=[CaseSummary(case_id="case_a", category="core", avg_quality=0.8)],
        case_count=1,
        avg_quality=0.8,
        avg_citation_faithfulness=1.0,
    )
    disjoint_b = SuiteResult(
        config_name="cand",
        dataset_version="v1",
        trials_per_case=1,
        cases=[CaseSummary(case_id="case_b", category="core", avg_quality=0.9)],
        case_count=1,
        avg_quality=0.9,
        avg_citation_faithfulness=1.0,
    )
    disjoint_a_path = tmp_path / "disjoint_a.json"
    disjoint_b_path = tmp_path / "disjoint_b.json"
    disjoint_a_path.write_text(disjoint_a.to_json(), encoding="utf-8")
    disjoint_b_path.write_text(disjoint_b.to_json(), encoding="utf-8")
    gate_disjoint_rc = main(
        [
            "gate",
            "--baseline",
            str(disjoint_a_path),
            "--candidate",
            str(disjoint_b_path),
        ]
    )
    assert gate_disjoint_rc == EXIT_INVALID_INPUT


def test_cli_calibrate_pass_fail_and_invalid(tmp_path: Path) -> None:
    human_path = tmp_path / "human.json"
    judge_good_path = tmp_path / "judge_good.json"
    judge_bad_path = tmp_path / "judge_bad.json"
    out_path = tmp_path / "calibration.json"

    human_records = [
        {"case_id": "c1", "score": 0.90, "label": 4},
        {"case_id": "c2", "score": 0.75, "label": 3},
        {"case_id": "c3", "score": 0.50, "label": 2},
        {"case_id": "c4", "score": 0.25, "label": 1},
    ]
    judge_good_records = [
        {"case_id": "c1", "overall_score": 0.88, "label": 4},
        {"case_id": "c2", "overall_score": 0.74, "label": 3},
        {"case_id": "c3", "overall_score": 0.52, "label": 2},
        {"case_id": "c4", "overall_score": 0.24, "label": 1},
    ]
    judge_bad_records = [
        {"case_id": "c1", "overall_score": 0.20, "label": 1},
        {"case_id": "c2", "overall_score": 0.30, "label": 1},
        {"case_id": "c3", "overall_score": 0.85, "label": 4},
        {"case_id": "c4", "overall_score": 0.95, "label": 4},
    ]

    human_path.write_text(json.dumps(human_records), encoding="utf-8")
    judge_good_path.write_text(json.dumps(judge_good_records), encoding="utf-8")
    judge_bad_path.write_text(json.dumps(judge_bad_records), encoding="utf-8")

    pass_rc = main(
        [
            "calibrate",
            "--human",
            str(human_path),
            "--judge",
            str(judge_good_path),
            "--out",
            str(out_path),
        ]
    )
    assert pass_rc == EXIT_PASS
    cal_payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert cal_payload["passed_calibration"] is True
    assert cal_payload["cohens_kappa"] == pytest.approx(1.0)
    assert cal_payload["spearman_rho"] == pytest.approx(1.0)

    fail_rc = main(
        [
            "calibrate",
            "--human",
            str(human_path),
            "--judge",
            str(judge_bad_path),
        ]
    )
    assert fail_rc == EXIT_REGRESSION_FAILED

    invalid_rc = main(
        [
            "calibrate",
            "--human",
            str(tmp_path / "missing_human.json"),
            "--judge",
            str(judge_good_path),
        ]
    )
    assert invalid_rc == EXIT_INVALID_INPUT


def test_cli_run_with_replay_adapter_and_invalid_inputs(tmp_path: Path) -> None:
    ds = load_dataset(DEFAULT_DATASET_PATH)
    subset = EvalDataset(dataset_version=ds.dataset_version, cases=ds.cases[:2])
    subset_path = tmp_path / "subset.json"
    subset_path.write_text(json.dumps(subset.to_dict(), indent=2), encoding="utf-8")

    # Record traces for replay
    trace_dir = tmp_path / "traces"
    sim = SimulatedModeAdapter("full_convergence")
    cfg_dir = trace_dir / "full_convergence"
    cfg_dir.mkdir(parents=True)
    for case in subset.cases:
        trace = sim.run_case(case, "full_convergence", 0)
        (cfg_dir / f"{case.case_id}_trial_0.json").write_text(
            json.dumps(trace, indent=2), encoding="utf-8"
        )

    out_dir = tmp_path / "replay_out"
    rc = main(
        [
            "run",
            "--dataset",
            str(subset_path),
            "--adapter",
            "replay",
            "--trace-dir",
            str(trace_dir),
            "--configs",
            "full_convergence",
            "--trials",
            "1",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == EXIT_PASS
    assert (out_dir / "full_convergence.json").is_file()
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "pareto.svg").is_file()

    # Missing --trace-dir for replay returns exit 2
    rc_missing_trace = main(
        [
            "run",
            "--dataset",
            str(subset_path),
            "--adapter",
            "replay",
            "--configs",
            "full_convergence",
            "--out-dir",
            str(tmp_path / "bad_replay"),
        ]
    )
    assert rc_missing_trace == EXIT_INVALID_INPUT

    # Invalid trials returns exit 2
    rc_bad_trials = main(
        [
            "run",
            "--dataset",
            str(subset_path),
            "--adapter",
            "simulated",
            "--configs",
            "full_convergence",
            "--trials",
            "0",
            "--out-dir",
            str(tmp_path / "bad_trials"),
        ]
    )
    assert rc_bad_trials == EXIT_INVALID_INPUT


def test_cli_run_with_real_eff_research_cli_adapter(tmp_path: Path) -> None:
    env_project = os.environ.get("EFF_RESEARCH_PROJECT", "").strip()
    env_bin = os.environ.get("EFF_RESEARCH_BIN", "").strip()
    target_args: list[str]
    if env_project:
        project_path = Path(env_project).expanduser().resolve()
        assert (project_path / "uv.lock").is_file(), f"eff-research uv checkout not found at {project_path}"
        target_args = ["--eff-research-project", str(project_path)]
    elif env_bin:
        assert Path(env_bin).is_file(), f"eff-research CLI binary not found at {env_bin}"
        target_args = ["--eff-research-bin", env_bin]
    else:
        project_path = resolve_eff_research_project()
        assert project_path is not None and (project_path / "uv.lock").is_file(), (
            f"eff-research uv checkout not found at {DEFAULT_EFF_RESEARCH_PROJECT}"
        )
        target_args = ["--eff-research-project", str(project_path)]

    out_dir = tmp_path / "cli_out"
    rc = main(
        [
            "run",
            "--dataset",
            str(DEFAULT_DATASET_PATH),
            "--adapter",
            "cli",
            *target_args,
            "--configs",
            "single_step,full_convergence",
            "--trials",
            "1",
            "--limit",
            "1",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == EXIT_PASS
    assert (out_dir / "single_step.json").is_file()
    assert (out_dir / "full_convergence.json").is_file()
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "pareto.svg").is_file()


def test_cli_subprocess_exit_codes(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(WORKSPACE_ROOT / "src")

    out_dir = tmp_path / "subproc_out"
    run_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "convergence_eval.cli",
            "run",
            "--dataset",
            str(DEFAULT_DATASET_PATH),
            "--adapter",
            "simulated",
            "--configs",
            "single_step,full_convergence",
            "--trials",
            "1",
            "--out-dir",
            str(out_dir),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == EXIT_PASS, run_proc.stderr

    pass_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "convergence_eval.cli",
            "gate",
            "--baseline",
            str(out_dir / "single_step.json"),
            "--candidate",
            str(out_dir / "full_convergence.json"),
            "--max-quality-drop",
            "0.02",
            "--max-wasted-cycles",
            "1.0",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pass_proc.returncode == EXIT_PASS, pass_proc.stderr

    fail_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "convergence_eval.cli",
            "gate",
            "--baseline",
            str(out_dir / "full_convergence.json"),
            "--candidate",
            str(out_dir / "single_step.json"),
            "--max-quality-drop",
            "0.02",
            "--max-wasted-cycles",
            "1.0",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_proc.returncode == EXIT_REGRESSION_FAILED

    invalid_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "convergence_eval.cli",
            "gate",
            "--baseline",
            str(tmp_path / "missing.json"),
            "--candidate",
            str(out_dir / "full_convergence.json"),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid_proc.returncode == EXIT_INVALID_INPUT


def test_gate_rejects_fractional_and_infinite_trials_per_case_with_exit_2(tmp_path):
    bad_float = tmp_path / "bad_float.json"
    bad_inf = tmp_path / "bad_inf.json"
    valid = tmp_path / "valid.json"
    base_obj = {
        "config_name": "a",
        "dataset_version": "v1",
        "trials_per_case": 2,
        "cases": [],
        "case_count": 0,
    }
    valid.write_text(json.dumps(base_obj), encoding="utf-8")
    bad_float.write_text(json.dumps({**base_obj, "trials_per_case": 1.5}), encoding="utf-8")
    bad_inf.write_text('{"config_name":"a","dataset_version":"v1","trials_per_case":1e999,"cases":[]}', encoding="utf-8")

    assert main(["gate", "--baseline", str(valid), "--candidate", str(bad_float)]) == 2
    assert main(["gate", "--baseline", str(valid), "--candidate", str(bad_inf)]) == 2


@pytest.mark.parametrize(
    ("evidence", "supported", "unsupported"),
    [
        (
            "Caching increases latency.",
            "Caching raises latency.",
            "Caching reduces latency.",
        ),
        (
            "Caching improves throughput. Batching reduces latency.",
            "Batching lowers latency.",
            "Caching reduces latency.",
        ),
        (
            "Alpha serves 90 requests/sec, while Beta serves 120 requests/sec.",
            "Alpha serves 90 requests/sec.",
            "Alpha serves 120 requests/sec.",
        ),
        (
            "Alpha serves 90 requests/sec. Beta serves 120 requests/sec.",
            "Alpha serves 90 requests/sec.",
            "Alpha serves 120 requests/sec.",
        ),
        (
            "Alpha's revenue change was \u22125 percent.",
            "Alpha's revenue change was -5%.",
            "Alpha's revenue change was +5%.",
        ),
        (
            "Alpha's revenue change was +5 percent.",
            "Alpha's revenue change was 5%.",
            "Alpha's revenue change was -5%.",
        ),
        (
            "SQLite WAL mode enables concurrent readers and a single writer.",
            "SQLite WAL mode enables a single writer and concurrent readers.",
            "SQLite WAL mode enables a single reader and concurrent writers.",
        ),
        (
            "SQLite WAL mode enables concurrent readers and a single writer.",
            "With WAL, multiple readers can run concurrently alongside one writer.",
            "With WAL, multiple writers can run concurrently alongside one reader.",
        ),
        (
            "SQLite WAL mode allows concurrent readers. It allows a single writer.",
            "SQLite WAL mode allows concurrent readers with a single writer.",
            "SQLite WAL mode allows concurrent writers with a single reader.",
        ),
        (
            "Alpha encrypts traffic while Beta compresses traffic.",
            "Beta compresses traffic and Alpha encrypts traffic.",
            "Alpha compresses traffic and Beta encrypts traffic.",
        ),
    ],
)
def test_cli_replay_claim_support_binds_entities_and_properties(
    tmp_path: Path, evidence: str, supported: str, unsupported: str
) -> None:
    ds = load_dataset(DEFAULT_DATASET_PATH)
    case = ds.cases[0]
    url = "https://bench.example.test/results"
    trace = SimulatedModeAdapter("full_convergence").run_case(case, "full_convergence", 0)
    trace["retrieved_evidence"] = [{"url": url, "text": evidence}]
    trace["report"] = {
        "winner_id": case.expected_winner_ids[0],
        "playbook_steps": [supported, unsupported],
        "cited_urls": [url],
    }
    (tmp_path / f"{case.case_id}_trial_0.json").write_text(
        json.dumps(trace), encoding="utf-8"
    )

    assert main([
        "run", "--adapter", "replay", "--trace-dir", str(tmp_path),
        "--dataset", str(DEFAULT_DATASET_PATH), "--limit", "1",
        "--configs", "full_convergence", "--trials", "1", "--out-dir", str(tmp_path),
    ]) == EXIT_PASS
    suite = load_suite_result(tmp_path / "full_convergence.json")
    grade = suite.cases[0].trials[0].deterministic
    assert grade.unsupported_claims == [unsupported]
    assert grade.claim_support_score == 0.5


@pytest.mark.parametrize(
    ("field_path", "invalid_value", "expected_type"),
    [
        (("cases", 0), None, "an object"),
        (("cases", 0, "trials"), {}, "a list"),
        (("cases", 0, "trials", 0), None, "an object"),
        (("cases", 0, "trials", 0, "deterministic"), None, "an object"),
        (("cases", 0, "trials", 0, "efficiency"), [], "an object"),
        (("cases", 0, "trials", 0, "judge"), None, "an object"),
        (("cases", 0, "trials", 0, "trace"), [], "an object"),
        (("cases", 0, "trials", 0, "passed"), "false", "a boolean"),
        (("cases", 0, "trials", 0, "deterministic", "unsupported_claims"), "claim", "a list"),
        (("cases", 0, "avg_quality"), float("nan"), "a finite number"),
        (("cases", 0, "avg_quality"), 10**400, "a finite number"),
        (("pair_results",), [], "an object"),
        (("pair_results", "pair"), None, "an object"),
        (("pair_results", "pair", "case_ids"), 3, "a list"),
    ],
)
def test_gate_subprocess_rejects_malformed_nested_suite_fields(
    tmp_path: Path, field_path: tuple[str | int, ...], invalid_value: object, expected_type: str
) -> None:
    _, _, full = _build_simulated_suites(trials=1)
    baseline = tmp_path / "baseline.json"
    baseline.write_text(full.to_json(), encoding="utf-8")
    candidate = tmp_path / "candidate.json"
    payload = full.to_dict()
    payload["pair_results"]["pair"] = {"case_ids": [full.cases[0].case_id], "passed": True}
    parent = payload
    for key in field_path[:-1]:
        parent = parent[key]
    parent[field_path[-1]] = invalid_value
    if field_path == ("cases", 0):
        payload["cases"] = [None]
        payload["case_count"] = 1
    candidate.write_text(json.dumps(payload), encoding="utf-8")

    script = Path(sys.executable).with_name("conv-eval")
    command = [str(script)] if script.is_file() else [sys.executable, "-m", "convergence_eval.cli"]
    proc = subprocess.run(
        [*command, "gate", "--baseline", str(baseline), "--candidate", str(candidate)],
        env={**os.environ, "PYTHONPATH": str(WORKSPACE_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    display_path = "".join(
        f"[{key}]" if isinstance(key, int) else f".{key}" for key in field_path
    ).lstrip(".")
    assert proc.returncode == EXIT_INVALID_INPUT, proc.stderr
    assert "Traceback" not in proc.stderr
    assert str(candidate) in proc.stderr
    assert f"{display_path} must be {expected_type}" in proc.stderr


_GATE_CASES = [{"case_id": "c", "category": "core"}]


@pytest.mark.parametrize(
    ("candidate_fields", "expected_exit", "expected_error"),
    [
        ({"cases": _GATE_CASES, "case_count": 2}, EXIT_INVALID_INPUT, "case_count must match"),
        ({"cases": _GATE_CASES, "case_count": 0}, EXIT_INVALID_INPUT, "case_count must match"),
        ({"cases": [], "case_count": 1}, EXIT_INVALID_INPUT, "case_count must match"),
        ({"case_count": "oversized integer"}, EXIT_INVALID_INPUT, "Invalid JSON"),
        ({"case_count": 1}, EXIT_PASS, ""),
        ({"cases": _GATE_CASES}, EXIT_PASS, ""),
    ],
    ids=["count-too-high", "count-zero", "empty-list", "integer-digit-limit",
         "legacy-summary", "inferred-count"],
)
def test_gate_subprocess_validates_suite_case_count(
    tmp_path: Path, candidate_fields: dict[str, object], expected_exit: int, expected_error: str
) -> None:
    suite = {
        "config_name": "config",
        "dataset_version": "v1",
        "trials_per_case": 1,
        "avg_citation_faithfulness": 1.0,
    }
    baseline = tmp_path / "baseline.json"
    baseline_fields = {"cases": _GATE_CASES} if candidate_fields.get("cases") else {"case_count": 1}
    baseline.write_text(json.dumps(suite | baseline_fields), encoding="utf-8")
    candidate = tmp_path / "candidate.json"
    candidate.write_text(
        json.dumps(suite | candidate_fields).replace('"oversized integer"', "1" * 5000),
        encoding="utf-8",
    )

    script = Path(sys.executable).with_name("conv-eval")
    command = [str(script)] if script.is_file() else [sys.executable, "-m", "convergence_eval.cli"]
    proc = subprocess.run(
        [*command, "gate", "--baseline", str(baseline), "--candidate", str(candidate)],
        env={
            **os.environ,
            "PYTHONPATH": str(WORKSPACE_ROOT / "src"),
            "PYTHONINTMAXSTRDIGITS": "4300",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == expected_exit, proc.stderr
    assert "Traceback" not in proc.stderr
    if expected_error:
        assert str(candidate) in proc.stderr
        assert expected_error in proc.stderr


@pytest.mark.parametrize(
    "arguments",
    [
        ["gate", "--baseline", "{path}", "--candidate", "{path}"],
        ["compare", "--baseline", "{path}", "--candidate", "{path}"],
        ["calibrate", "--human", "{path}", "--judge", "{path}"],
        ["run", "--dataset", "{path}", "--out-dir", "{directory}"],
    ],
)
def test_cli_subprocess_rejects_deeply_nested_json(
    tmp_path: Path, arguments: list[str]
) -> None:
    nested = tmp_path / "nested.json"
    nested.write_text("[" * 20_000 + "]" * 20_000, encoding="utf-8")
    script = Path(sys.executable).with_name("conv-eval")
    command = [str(script)] if script.is_file() else [sys.executable, "-m", "convergence_eval.cli"]
    proc = subprocess.run(
        [*command, *(arg.format(path=nested, directory=tmp_path) for arg in arguments)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == EXIT_INVALID_INPUT, proc.stderr
    assert "Traceback" not in proc.stderr
    assert "nesting" in proc.stderr
    assert str(nested) in proc.stderr
