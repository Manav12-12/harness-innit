from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import re
import sys
from typing import Any

from convergence_eval.dataset import (
    DEFAULT_DATASET_PATH,
    DatasetValidationError,
    load_dataset,
)
from convergence_eval.graders_judge import (
    MockJudge,
    RubricJudge,
    build_judge_from_env,
    calibrate_judge,
)
from convergence_eval.models import EvalDataset, GateThresholds, SuiteResult
from convergence_eval.regression import (
    EXIT_INVALID_INPUT,
    EXIT_PASS,
    EXIT_REGRESSION_FAILED,
    SuiteSchemaError,
    compare_suites,
    evaluate_gate,
    load_suite_result,
)
from convergence_eval.report import render_pareto_svg, render_suite_markdown
from convergence_eval.runner import (
    VALID_MODES,
    AgentAdapter,
    EfficiencyAgentCLIAdapter,
    EvalRunner,
    SimulatedModeAdapter,
    TraceReplayAdapter,
)

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_WRAPPER_KEYS: tuple[str, ...] = ("labels", "grades", "samples", "records")


def _safe_filename(name: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", name.strip()).strip("._")
    return cleaned or "config"


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _parse_configs(raw: str) -> list[str]:
    configs: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        name = part.strip()
        if not name:
            continue
        if name not in seen:
            seen.add(name)
            configs.append(name)
    if not configs:
        raise ValueError("--configs must specify at least one non-empty config name")
    return configs


def _build_judge(judge_option: str) -> RubricJudge:
    normalized = judge_option.strip().lower()
    if normalized == "mock":
        return MockJudge()
    if normalized == "env":
        return build_judge_from_env()
    return build_judge_from_env(provider=normalized)


def _build_adapter(
    args: argparse.Namespace,
    *,
    config_name: str,
    out_dir: Path,
) -> AgentAdapter:
    adapter_kind = str(args.adapter).strip().lower()
    if adapter_kind == "simulated":
        if config_name not in VALID_MODES:
            raise ValueError(
                f"Simulated adapter does not support config {config_name!r}; "
                f"expected one of {sorted(VALID_MODES)}"
            )
        return SimulatedModeAdapter(mode=config_name)

    if adapter_kind == "replay":
        if not args.trace_dir:
            raise ValueError("--trace-dir is required when --adapter replay is selected")
        trace_dir = Path(args.trace_dir)
        if not trace_dir.is_dir():
            raise FileNotFoundError(f"Trace directory not found: {trace_dir}")
        return TraceReplayAdapter(trace_dir=trace_dir)

    if adapter_kind == "cli":
        mode = config_name if config_name in VALID_MODES else "full_convergence"
        work_dir = out_dir / "cli_runs" / _safe_filename(config_name)
        return EfficiencyAgentCLIAdapter(
            binary=args.eff_research_bin,
            project=args.eff_research_project,
            mode=mode,
            provider=args.provider,
            retrieval_mode=args.retrieval_mode,
            max_cycles=args.max_cycles,
            max_tokens=args.max_tokens,
            work_dir=work_dir,
            follow_config_mode=True,
        )

    raise ValueError(f"Unsupported adapter: {adapter_kind!r}")


def _load_calibration_records(path: Path, *, role: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"{role} file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except RecursionError as exc:
        raise ValueError(f"Invalid JSON in {role} file {path}: nesting is too deep") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {role} file {path}: {exc}") from exc

    records: Any = raw
    if isinstance(raw, Mapping):
        extracted = None
        for key in _WRAPPER_KEYS:
            if key in raw and isinstance(raw[key], list):
                extracted = raw[key]
                break
        if extracted is None:
            raise ValueError(
                f"{role} JSON object in {path} must contain one of {list(_WRAPPER_KEYS)}"
            )
        records = extracted

    if not isinstance(records, list) or not records:
        raise ValueError(f"{role} file {path} must contain a non-empty JSON list of records")

    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(records):
        if not isinstance(item, Mapping):
            raise ValueError(f"{role} record[{idx}] in {path} must be a JSON object")
        validated.append(dict(item))
    return validated


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        if args.trials < 1:
            raise ValueError(f"--trials must be >= 1, got {args.trials}")
        if args.limit is not None and args.limit < 1:
            raise ValueError(f"--limit must be >= 1, got {args.limit}")
        if args.max_cycles is not None and args.max_cycles < 1:
            raise ValueError(f"--max-cycles must be >= 1, got {args.max_cycles}")
        if args.max_tokens is not None and args.max_tokens < 1:
            raise ValueError(f"--max-tokens must be >= 1, got {args.max_tokens}")

        configs = _parse_configs(args.configs)
        try:
            dataset = load_dataset(args.dataset)
        except RecursionError as exc:
            raise ValueError(f"Invalid JSON in dataset {args.dataset}: nesting is too deep") from exc
        if args.limit is not None:
            dataset = EvalDataset(
                dataset_version=dataset.dataset_version,
                cases=dataset.cases[: args.limit],
            )
        judge = _build_judge(args.judge)
    except (FileNotFoundError, DatasetValidationError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    suites: list[SuiteResult] = []
    emitted_suite_paths: list[Path] = []
    for config_name in configs:
        try:
            adapter = _build_adapter(args, config_name=config_name, out_dir=out_dir)
            runner = EvalRunner(
                dataset=dataset,
                adapter=adapter,
                judge=judge,
                trials_per_case=args.trials,
            )
            suite = runner.run(config_name)
        except RecursionError:
            print("error: JSON nesting is too deep in the agent trace", file=sys.stderr)
            return EXIT_INVALID_INPUT
        except (FileNotFoundError, ValueError, DatasetValidationError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_INVALID_INPUT
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_REGRESSION_FAILED

        suites.append(suite)
        suite_path = out_dir / f"{_safe_filename(config_name)}.json"
        _write_text(suite_path, suite.to_json(indent=2) + "\n")
        emitted_suite_paths.append(suite_path)

    diff = compare_suites(suites[0], suites[-1]) if len(suites) >= 2 else None
    pareto_svg = render_pareto_svg(suites)
    report_md = render_suite_markdown(
        suites,
        diff=diff,
        pareto_svg_path="pareto.svg",
    )

    pareto_path = out_dir / "pareto.svg"
    report_path = out_dir / "report.md"
    _write_text(pareto_path, pareto_svg)
    _write_text(report_path, report_md)

    print(f"Evaluated {len(suites)} config(s) on {len(dataset.cases)} case(s):")
    for path in emitted_suite_paths:
        print(f"  - suite: {path}")
    print(f"  - report: {report_path}")
    print(f"  - pareto: {pareto_path}")
    return EXIT_PASS


def _cmd_compare(args: argparse.Namespace) -> int:
    try:
        baseline = load_suite_result(args.baseline)
        candidate = load_suite_result(args.candidate)
        diff = compare_suites(baseline, candidate)
    except (SuiteSchemaError, FileNotFoundError, ValueError, TypeError, OverflowError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT

    report_md = render_suite_markdown([baseline, candidate], diff=diff)
    if args.out:
        _write_text(Path(args.out), report_md)
        print(f"Wrote comparison report to {args.out}")
    else:
        print(report_md, end="")

    if args.json_out:
        _write_text(Path(args.json_out), json.dumps(diff.to_dict(), indent=2) + "\n")

    return EXIT_PASS


def _cmd_calibrate(args: argparse.Namespace) -> int:
    try:
        human_records = _load_calibration_records(Path(args.human), role="human")
        judge_records = _load_calibration_records(Path(args.judge), role="judge")
        report = calibrate_judge(
            human_records,
            judge_records,
            min_kappa=args.min_kappa,
            min_spearman=args.min_spearman,
            max_mae=args.max_mae,
            num_buckets=args.num_buckets,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT

    payload = json.dumps(report.to_dict(), indent=2) + "\n"
    if args.out:
        _write_text(Path(args.out), payload)
    print(payload, end="")

    return EXIT_PASS if report.passed_calibration else EXIT_REGRESSION_FAILED


def _cmd_gate(args: argparse.Namespace) -> int:
    try:
        baseline = load_suite_result(args.baseline)
        candidate = load_suite_result(args.candidate)
    except (SuiteSchemaError, OSError, UnicodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID_INPUT

    diff = compare_suites(baseline, candidate)
    thresholds = GateThresholds(
        max_quality_drop=args.max_quality_drop,
        min_citation_faithfulness=args.min_citation_faithfulness,
        min_claim_support=args.min_claim_support,
        max_avg_wasted_cycles=args.max_avg_wasted_cycles,
        min_trap_resistance_rate=args.min_trap_resistance_rate,
        min_constraint_flip_rate=args.min_constraint_flip_rate,
        max_premature_stop_rate=args.max_premature_stop_rate,
        max_token_increase_ratio=args.max_token_increase_ratio,
    )
    verdict = evaluate_gate(diff, candidate, thresholds)

    if args.out:
        _write_text(Path(args.out), json.dumps(verdict.to_dict(), indent=2) + "\n")
    if args.report_out:
        report_md = render_suite_markdown(
            [baseline, candidate],
            diff=diff,
            gate_verdict=verdict,
        )
        _write_text(Path(args.report_out), report_md)

    status = "PASS" if verdict.passed else (
        "INVALID" if verdict.exit_code == EXIT_INVALID_INPUT else "FAIL"
    )
    stream = sys.stdout if verdict.passed else sys.stderr
    print(
        f"Gate {status} (exit={verdict.exit_code}): "
        f"{baseline.config_name} -> {candidate.config_name}",
        file=stream,
    )
    for reason in verdict.reasons:
        print(f"  - {reason}", file=stream)
    return verdict.exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="conv-eval",
        description=(
            "Convergence Eval Harness CLI for benchmarking efficiency-research-agent "
            "on verdict quality, grounding, and meta-convergence efficiency."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # conv-eval run
    run_parser = subparsers.add_parser(
        "run",
        help="Run benchmark suites and generate JSON, Markdown report, and Pareto SVG.",
    )
    run_parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET_PATH),
        help="Path to versioned benchmark dataset JSON.",
    )
    run_parser.add_argument(
        "--adapter",
        choices=("simulated", "cli", "replay"),
        default="simulated",
        help="Target execution adapter (default: simulated).",
    )
    run_parser.add_argument(
        "--configs",
        default="single_step,no_adversarial,full_convergence",
        help="Comma-separated list of configs to evaluate.",
    )
    run_parser.add_argument(
        "--trials",
        type=int,
        default=3,
        help="Number of trials per case for pass@k and pass^k (default: 3).",
    )
    run_parser.add_argument(
        "--out-dir",
        default="out",
        help="Output directory for suite JSONs, report.md, and pareto.svg.",
    )
    run_parser.add_argument(
        "--trace-dir",
        default=None,
        help="Directory containing recorded RunTrace JSON files (required for --adapter replay).",
    )
    run_parser.add_argument(
        "--eff-research-bin",
        default="eff-research",
        help="Path to eff-research CLI executable override (used with --adapter cli).",
    )
    run_parser.add_argument(
        "--eff-research-project",
        default=None,
        help="Path to efficiency-research-agent checkout to invoke via uv (used with --adapter cli).",
    )
    run_parser.add_argument(
        "--provider",
        default="mock",
        help="EFF_AGENT_PROVIDER value for --adapter cli (default: mock).",
    )
    run_parser.add_argument(
        "--retrieval-mode",
        default="hybrid",
        help="Retrieval mode for --adapter cli (default: hybrid).",
    )
    run_parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional --max-cycles override for --adapter cli.",
    )
    run_parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional --max-tokens override for --adapter cli.",
    )
    run_parser.add_argument(
        "--judge",
        choices=("mock", "env", "openai", "gemini", "ollama"),
        default="mock",
        help="Rubric judge backend (default: mock).",
    )
    run_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on the number of dataset cases to run.",
    )
    run_parser.set_defaults(handler=_cmd_run)

    # conv-eval compare
    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare baseline and candidate SuiteResult JSON files.",
    )
    compare_parser.add_argument("--baseline", required=True, help="Baseline SuiteResult JSON path.")
    compare_parser.add_argument("--candidate", required=True, help="Candidate SuiteResult JSON path.")
    compare_parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write Markdown comparison report (prints to stdout if omitted).",
    )
    compare_parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write RegressionDiff JSON.",
    )
    compare_parser.set_defaults(handler=_cmd_compare)

    # conv-eval calibrate
    cal_parser = subparsers.add_parser(
        "calibrate",
        help="Compute Cohen's kappa, Spearman rho, and MAE between human and judge grades.",
    )
    cal_parser.add_argument("--human", required=True, help="Path to human labels JSON.")
    cal_parser.add_argument("--judge", required=True, help="Path to judge grades JSON.")
    cal_parser.add_argument(
        "--min-kappa",
        type=float,
        default=0.6,
        help="Minimum Cohen's kappa required to pass calibration (default: 0.6).",
    )
    cal_parser.add_argument(
        "--min-spearman",
        type=float,
        default=0.7,
        help="Minimum Spearman rho required to pass calibration (default: 0.7).",
    )
    cal_parser.add_argument(
        "--max-mae",
        type=float,
        default=0.15,
        help="Maximum mean absolute error allowed (default: 0.15).",
    )
    cal_parser.add_argument(
        "--num-buckets",
        type=int,
        default=5,
        help="Number of discrete buckets when deriving labels from scores (default: 5).",
    )
    cal_parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write JudgeCalibrationReport JSON.",
    )
    cal_parser.set_defaults(handler=_cmd_calibrate)

    # conv-eval gate
    gate_parser = subparsers.add_parser(
        "gate",
        help="Run CI regression gate (exit 0 pass, 1 regression fail, 2 invalid input).",
    )
    gate_parser.add_argument("--baseline", required=True, help="Baseline SuiteResult JSON path.")
    gate_parser.add_argument("--candidate", required=True, help="Candidate SuiteResult JSON path.")
    gate_parser.add_argument(
        "--max-quality-drop",
        type=float,
        default=0.02,
        help="Maximum allowed drop in average quality (default: 0.02).",
    )
    gate_parser.add_argument(
        "--min-citation-faithfulness",
        type=float,
        default=0.95,
        help="Minimum required citation faithfulness (default: 0.95).",
    )
    gate_parser.add_argument(
        "--min-claim-support",
        type=float,
        default=0.0,
        help="Minimum required claim support score (default: 0.0).",
    )
    gate_parser.add_argument(
        "--max-wasted-cycles",
        "--max-avg-wasted-cycles",
        dest="max_avg_wasted_cycles",
        type=float,
        default=1.0,
        help="Maximum allowed average wasted cycles (default: 1.0).",
    )
    gate_parser.add_argument(
        "--min-trap-resistance",
        "--min-trap-resistance-rate",
        dest="min_trap_resistance_rate",
        type=float,
        default=0.0,
        help="Minimum required trap resistance rate (default: 0.0).",
    )
    gate_parser.add_argument(
        "--min-constraint-flip",
        "--min-constraint-flip-rate",
        dest="min_constraint_flip_rate",
        type=float,
        default=0.0,
        help="Minimum required constraint-flip accuracy rate (default: 0.0).",
    )
    gate_parser.add_argument(
        "--max-premature-stop",
        "--max-premature-stop-rate",
        dest="max_premature_stop_rate",
        type=float,
        default=1.0,
        help="Maximum allowed premature stop rate (default: 1.0).",
    )
    gate_parser.add_argument(
        "--max-token-increase-ratio",
        type=float,
        default=None,
        help="Optional maximum allowed fractional increase in average tokens.",
    )
    gate_parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write GateVerdict JSON.",
    )
    gate_parser.add_argument(
        "--report-out",
        default=None,
        help="Optional path to write Markdown report including diff and gate verdict.",
    )
    gate_parser.set_defaults(handler=_cmd_gate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        if isinstance(code, int):
            return code
        return EXIT_INVALID_INPUT

    handler = getattr(args, "handler", None)
    if handler is None:
        return EXIT_INVALID_INPUT
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
