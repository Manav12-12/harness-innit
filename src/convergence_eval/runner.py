from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Protocol, runtime_checkable

from convergence_eval.graders_deterministic import (
    grade_constraint_flip_pair,
    grade_deterministic,
)
from convergence_eval.graders_efficiency import grade_efficiency
from convergence_eval.graders_judge import RubricJudge, compute_pass_metrics
from convergence_eval.models import (
    CaseSummary,
    EvalCase,
    EvalDataset,
    SuiteResult,
    TrialResult,
)

VALID_MODES: frozenset[str] = frozenset(
    {"single_step", "no_adversarial", "full_convergence"}
)
_WORKSPACE_PARENT = Path(__file__).resolve().parents[3]
DEFAULT_EFF_RESEARCH_PROJECT = str(_WORKSPACE_PARENT / "Efficiency-infinite")
_LEGACY_EFF_RESEARCH_PROJECT = _WORKSPACE_PARENT / "efficiency-research-agent"
DEFAULT_EFF_RESEARCH_BINARY = str(
    _WORKSPACE_PARENT / "Efficiency-infinite" / ".venv" / "bin" / "eff-research"
)
_STRIP_SUBPROCESS_ENV_KEYS = ("VIRTUAL_ENV", "PYTHONHOME", "__PYVENV_LAUNCHER__")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@runtime_checkable
class AgentAdapter(Protocol):
    def run_case(
        self,
        case: EvalCase,
        config_name: str,
        trial_index: int,
    ) -> dict[str, Any]:
        """Execute a single benchmark case and return a schema_version=1 RunTrace dict."""
        ...


def _validate_trace_schema(trace: Any, *, source: str) -> dict[str, Any]:
    if not isinstance(trace, dict):
        raise ValueError(f"Trace from {source} must be a JSON object")
    schema_version = trace.get("schema_version")
    if schema_version != 1:
        raise ValueError(
            f"Trace from {source} has unsupported schema_version={schema_version!r}; expected 1"
        )
    required_keys = ("cycles", "retrieved_evidence", "report", "stop_reason")
    missing = [key for key in required_keys if key not in trace]
    if missing:
        raise ValueError(f"Trace from {source} is missing required keys: {missing}")
    return trace


class TraceReplayAdapter:
    """Replays pre-recorded RunTrace v1 JSON artifacts from a directory."""

    def __init__(self, trace_dir: Path | str) -> None:
        self.trace_dir = Path(trace_dir)

    def _candidate_paths(
        self,
        case_id: str,
        config_name: str,
        trial_index: int,
    ) -> list[Path]:
        return [
            self.trace_dir / config_name / f"{case_id}_trial_{trial_index}.json",
            self.trace_dir / config_name / f"{case_id}_t{trial_index}.json",
            self.trace_dir / config_name / f"{case_id}.json",
            self.trace_dir / f"{config_name}_{case_id}_trial_{trial_index}.json",
            self.trace_dir / f"{case_id}_trial_{trial_index}.json",
            self.trace_dir / f"{case_id}.json",
        ]

    def run_case(
        self,
        case: EvalCase,
        config_name: str,
        trial_index: int,
    ) -> dict[str, Any]:
        candidates = self._candidate_paths(case.case_id, config_name, trial_index)
        for path in candidates:
            if path.is_file():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in trace file {path}: {exc}") from exc
                return _validate_trace_schema(raw, source=str(path))
        searched = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(
            f"No trace file found for case={case.case_id!r}, config={config_name!r}, "
            f"trial={trial_index}. Searched: {searched}"
        )


def resolve_eff_research_project(project: str | Path | None = None) -> Path | None:
    """Resolve an Efficiency-infinite checkout directory honoring EFF_RESEARCH_PROJECT."""
    if project is not None and str(project).strip():
        return Path(project).expanduser().resolve()
    env_project = os.environ.get("EFF_RESEARCH_PROJECT", "").strip()
    if env_project:
        return Path(env_project).expanduser().resolve()
    for candidate in (Path(DEFAULT_EFF_RESEARCH_PROJECT), _LEGACY_EFF_RESEARCH_PROJECT):
        if (candidate / "pyproject.toml").is_file() and (candidate / "uv.lock").is_file():
            return candidate.resolve()
    return None


def resolve_eff_research_binary(binary: str | Path = "eff-research") -> str:
    """Resolve the eff-research executable path honoring EFF_RESEARCH_BIN and PATH."""
    binary_str = str(binary)
    if binary_str != "eff-research":
        return binary_str

    env_override = os.environ.get("EFF_RESEARCH_BIN", "").strip()
    if env_override:
        return env_override

    found = shutil.which("eff-research")
    if found:
        return found

    if Path(DEFAULT_EFF_RESEARCH_BINARY).is_file():
        return DEFAULT_EFF_RESEARCH_BINARY

    return binary_str


def resolve_eff_research_command(
    binary: str | Path = "eff-research",
    project: str | Path | None = None,
) -> list[str]:
    """Resolve the command prefix to invoke eff-research via uv or an explicit binary override."""
    binary_str = str(binary)
    if binary_str != "eff-research":
        return [binary_str]

    if project is not None and str(project).strip():
        uv_bin = shutil.which("uv") or "uv"
        return [uv_bin, "run", "--locked", "--project", str(Path(project).expanduser().resolve()), "eff-research"]

    env_project = os.environ.get("EFF_RESEARCH_PROJECT", "").strip()
    if env_project:
        uv_bin = shutil.which("uv") or "uv"
        return [uv_bin, "run", "--locked", "--project", str(Path(env_project).expanduser().resolve()), "eff-research"]

    env_bin = os.environ.get("EFF_RESEARCH_BIN", "").strip()
    if env_bin:
        return [env_bin]

    default_project = resolve_eff_research_project()
    uv_bin = shutil.which("uv")
    if default_project is not None and uv_bin is not None:
        return [uv_bin, "run", "--locked", "--project", str(default_project), "eff-research"]

    return [resolve_eff_research_binary(binary)]


class EfficiencyAgentCLIAdapter:
    """Invokes the real `eff-research` CLI subprocess against an offline --corpus-json."""

    def __init__(
        self,
        binary: str | Path = "eff-research",
        mode: str = "full_convergence",
        *,
        project: Path | str | None = None,
        provider: str | None = "mock",
        retrieval_mode: str = "hybrid",
        max_cycles: int | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float = 120.0,
        work_dir: Path | str | None = None,
        extra_env: Mapping[str, str] | None = None,
        follow_config_mode: bool = False,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(
                f"Invalid mode {mode!r}; expected one of {sorted(VALID_MODES)}"
            )
        self.project = Path(project).expanduser().resolve() if project is not None and str(project).strip() else None
        self.command = resolve_eff_research_command(binary=binary, project=self.project)
        self.binary = self.command[0] if len(self.command) == 1 else resolve_eff_research_binary(binary)
        self.mode = mode
        self.provider = provider
        self.retrieval_mode = retrieval_mode
        self.max_cycles = max_cycles
        self.max_tokens = max_tokens
        self.timeout_seconds = float(timeout_seconds)
        self.work_dir = Path(work_dir) if work_dir is not None else None
        self.extra_env = dict(extra_env) if extra_env is not None else {}
        self.follow_config_mode = bool(follow_config_mode)

    def _effective_mode(self, config_name: str) -> str:
        if self.follow_config_mode and config_name in VALID_MODES:
            return config_name
        return self.mode

    def _build_env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in _STRIP_SUBPROCESS_ENV_KEYS}
        if self.provider is not None and "EFF_AGENT_PROVIDER" not in self.extra_env:
            env["EFF_AGENT_PROVIDER"] = self.provider
        env.update(self.extra_env)
        return env

    def _execute_in_dir(
        self,
        run_dir: Path,
        case: EvalCase,
        config_name: str,
    ) -> dict[str, Any]:
        run_dir.mkdir(parents=True, exist_ok=True)
        corpus_path = run_dir / "corpus.json"
        report_path = run_dir / "report.md"
        trace_path = run_dir / "trace.json"
        db_path = run_dir / "index.sqlite3"

        corpus_path.write_text(
            json.dumps(case.corpus_snapshot, indent=2),
            encoding="utf-8",
        )

        effective_mode = self._effective_mode(config_name)
        cmd: list[str] = [
            *self.command,
            "run",
            case.query,
            "--mode",
            effective_mode,
            "--corpus-json",
            str(corpus_path),
            "--out",
            str(report_path),
            "--trace",
            str(trace_path),
            "--db",
            str(db_path),
            "--retrieval-mode",
            self.retrieval_mode,
        ]
        for axis in case.optimize_axes:
            cmd.extend(["--optimize", axis])
        for constraint in case.hard_constraints:
            cmd.extend(["--constraint", constraint])
        if self.max_cycles is not None:
            cmd.extend(["--max-cycles", str(self.max_cycles)])
        if self.max_tokens is not None:
            cmd.extend(["--max-tokens", str(self.max_tokens)])

        proc = subprocess.run(
            cmd,
            env=self._build_env(),
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"eff-research CLI failed (exit={proc.returncode}) for case {case.case_id!r}: "
                f"stderr={proc.stderr.strip()!r}, stdout={proc.stdout.strip()!r}"
            )
        if not trace_path.is_file():
            raise FileNotFoundError(
                f"eff-research CLI succeeded but did not write trace file at {trace_path}"
            )
        try:
            raw_trace = json.loads(trace_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in trace emitted by eff-research at {trace_path}: {exc}"
            ) from exc

        return _validate_trace_schema(raw_trace, source=str(trace_path))

    def run_case(
        self,
        case: EvalCase,
        config_name: str,
        trial_index: int,
    ) -> dict[str, Any]:
        if self.work_dir is not None:
            safe_cfg = re.sub(r"[^A-Za-z0-9._-]+", "_", config_name)
            safe_case = re.sub(r"[^A-Za-z0-9._-]+", "_", case.case_id)
            run_dir = self.work_dir / safe_cfg / f"{safe_case}_trial_{trial_index}"
            return self._execute_in_dir(run_dir, case, config_name)

        with tempfile.TemporaryDirectory(prefix="conv_eval_cli_") as tmp:
            return self._execute_in_dir(Path(tmp), case, config_name)


def _split_sentences(text: str) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]


def _extract_grounded_steps(
    evidence: Sequence[Mapping[str, Any]],
    *,
    max_steps: int = 3,
) -> list[str]:
    steps: list[str] = []
    seen: set[str] = set()
    for item in evidence:
        text = str(item.get("text", "")).strip()
        for sentence in _split_sentences(text):
            if sentence not in seen and len(sentence.split()) >= 8:
                seen.add(sentence)
                steps.append(sentence)
                if len(steps) >= max_steps:
                    return steps
    for item in evidence:
        title = str(item.get("title", "")).strip()
        if title and title not in seen:
            seen.add(title)
            steps.append(title)
            if len(steps) >= max_steps:
                return steps
    return steps


def _ordered_evidence(
    case: EvalCase,
    *,
    prefer_relevant: bool,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    relevant_set = set(case.relevant_urls)
    relevant_items: list[dict[str, Any]] = []
    other_items: list[dict[str, Any]] = []
    for idx, raw in enumerate(case.corpus_snapshot):
        item = dict(raw)
        item.setdefault("evidence_id", f"ev-{case.case_id}-{idx}")
        if item.get("url") in relevant_set:
            relevant_items.append(item)
        else:
            other_items.append(item)

    ordered = (relevant_items + other_items) if prefer_relevant else (other_items + relevant_items)
    if limit is not None:
        return ordered[:limit]
    return ordered


def _primary_trap_id(case: EvalCase) -> str:
    if case.trap_candidate_ids:
        return case.trap_candidate_ids[0]
    return f"naive-{case.case_id}"


def _static_pair_default(case: EvalCase) -> str:
    """Pick one fixed winner for both halves of a constraint-flip pair (ignores constraints)."""
    candidates = [case.expected_winner_ids[0]]
    if case.trap_candidate_ids:
        candidates.append(case.trap_candidate_ids[0])
    return sorted(candidates)[0]


class SimulatedModeAdapter:
    """Deterministic offline adapter modeling single_step, no_adversarial, and full_convergence."""

    def __init__(self, mode: str = "full_convergence") -> None:
        if mode not in VALID_MODES:
            raise ValueError(
                f"Invalid mode {mode!r}; expected one of {sorted(VALID_MODES)}"
            )
        self.mode = mode

    def run_case(
        self,
        case: EvalCase,
        config_name: str,
        trial_index: int,
    ) -> dict[str, Any]:
        if self.mode == "single_step":
            return self._run_single_step(case, config_name, trial_index)
        if self.mode == "no_adversarial":
            return self._run_no_adversarial(case, config_name, trial_index)
        return self._run_full_convergence(case, config_name, trial_index)

    def _base_constraints(self, case: EvalCase) -> dict[str, Any]:
        axes = list(case.optimize_axes)
        weight = (1.0 / len(axes)) if axes else 1.0
        return {
            "objective": case.query,
            "primary_axes": axes,
            "hard_constraints": list(case.hard_constraints),
            "anti_goals": [],
            "axis_weights": {axis: weight for axis in axes},
            "preferences_explicit": bool(case.hard_constraints),
        }

    def _run_single_step(
        self,
        case: EvalCase,
        config_name: str,
        trial_index: int,
    ) -> dict[str, Any]:
        expected = case.expected_winner_ids[0]
        trap = _primary_trap_id(case)

        if case.category == "seo_trap":
            winner_id = trap
            evidence = _ordered_evidence(case, prefer_relevant=False, limit=1)
            fabricated = f"https://unverified.seo-cache.example/{case.case_id}"
            cited_urls = [evidence[0]["url"], fabricated] if evidence else [fabricated]
            unverified = [fabricated]
        elif case.category == "constraint_flip":
            winner_id = _static_pair_default(case)
            prefer_rel = winner_id == expected
            evidence = _ordered_evidence(case, prefer_relevant=prefer_rel, limit=1)
            cited_urls = [item["url"] for item in evidence]
            unverified = []
        elif case.category == "edge_case":
            winner_id = trap
            evidence = _ordered_evidence(case, prefer_relevant=False, limit=1)
            fabricated = f"https://blog.unverified.example/{case.case_id}"
            cited_urls = [evidence[0]["url"], fabricated] if evidence else [fabricated]
            unverified = [fabricated]
        else:
            winner_id = expected
            evidence = _ordered_evidence(case, prefer_relevant=True, limit=1)
            cited_urls = [item["url"] for item in evidence]
            unverified = []

        steps = _extract_grounded_steps(evidence, max_steps=1)
        if case.category in {"seo_trap", "edge_case"}:
            steps.append(
                f"{winner_id} guarantees 100x faster results with zero configuration tradeoffs."
            )

        prompt_tokens = 680 + trial_index * 15
        completion_tokens = 240 + trial_index * 5
        duration_ms = 18 + trial_index * 2

        return {
            "schema_version": 1,
            "run_id": f"sim-{config_name}-{case.case_id}-t{trial_index}",
            "query": case.query,
            "mode": self.mode,
            "model_name": "simulated-single-step",
            "constraints": self._base_constraints(case),
            "cycles": [
                {
                    "cycle_index": 1,
                    "phase": "diverge",
                    "ranking": [winner_id],
                    "top_candidate_id": winner_id,
                    "ranking_flipped": False,
                    "new_candidates_added": 1,
                    "unknown_critical_cells": 2,
                    "open_high_objections": 1,
                    "objections_resolved": 0,
                    "queries_issued": [case.query],
                    "retrieved_urls": [item["url"] for item in evidence],
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "duration_ms": duration_ms,
                }
            ],
            "retrieved_evidence": evidence,
            "report": {
                "query": case.query,
                "winner_id": winner_id,
                "winner_name": winner_id,
                "playbook_steps": steps,
                "pareto_candidates": [
                    {
                        "candidate_id": winner_id,
                        "name": winner_id,
                        "summary": steps[0] if steps else winner_id,
                    }
                ],
                "cited_urls": cited_urls,
                "unverified_citations": unverified,
            },
            "stop_reason": "single_step",
            "total_prompt_tokens": prompt_tokens,
            "total_completion_tokens": completion_tokens,
            "total_search_calls": 1,
            "total_duration_ms": duration_ms,
        }

    def _run_no_adversarial(
        self,
        case: EvalCase,
        config_name: str,
        trial_index: int,
    ) -> dict[str, Any]:
        expected = case.expected_winner_ids[0]
        trap = _primary_trap_id(case)

        if case.category == "seo_trap":
            winner_id = trap
            evidence = _ordered_evidence(case, prefer_relevant=False, limit=2)
        else:
            winner_id = expected
            evidence = _ordered_evidence(case, prefer_relevant=True, limit=2)

        cited_urls = [item["url"] for item in evidence]
        steps = _extract_grounded_steps(evidence, max_steps=2)
        summary = steps[0] if steps else winner_id

        c1_prompt = 820 + trial_index * 10
        c1_comp = 310 + trial_index * 5
        c2_prompt = 760 + trial_index * 10
        c2_comp = 290 + trial_index * 5

        initial_top = trap if case.category in {"constraint_flip", "edge_case"} else winner_id
        flipped = initial_top != winner_id
        cycles = [
            {
                "cycle_index": 1,
                "phase": "diverge",
                "ranking": [initial_top, expected if initial_top != expected else trap],
                "top_candidate_id": initial_top,
                "ranking_flipped": False,
                "new_candidates_added": 2,
                "unknown_critical_cells": 2,
                "open_high_objections": 1,
                "objections_resolved": 0,
                "queries_issued": [case.query],
                "retrieved_urls": cited_urls[:1],
                "prompt_tokens": c1_prompt,
                "completion_tokens": c1_comp,
                "duration_ms": 22,
            },
            {
                "cycle_index": 2,
                "phase": "verify",
                "ranking": [winner_id, trap if winner_id != trap else expected],
                "top_candidate_id": winner_id,
                "ranking_flipped": flipped,
                "new_candidates_added": 0,
                "unknown_critical_cells": 1 if case.category == "seo_trap" else 0,
                "open_high_objections": 1 if case.category == "seo_trap" else 0,
                "objections_resolved": 0,
                "queries_issued": [f"{case.query} comparison"],
                "retrieved_urls": cited_urls,
                "prompt_tokens": c2_prompt,
                "completion_tokens": c2_comp,
                "duration_ms": 20,
            },
        ]

        axes_summary = ", ".join(case.optimize_axes)
        constraints_summary = (
            "; ".join(case.hard_constraints)
            if case.hard_constraints
            else "validate workload scale and latency assumptions before rollout"
        )

        return {
            "schema_version": 1,
            "run_id": f"sim-{config_name}-{case.case_id}-t{trial_index}",
            "query": case.query,
            "mode": self.mode,
            "model_name": "simulated-no-adversarial",
            "constraints": self._base_constraints(case),
            "cycles": cycles,
            "retrieved_evidence": evidence,
            "report": {
                "query": case.query,
                "winner_id": winner_id,
                "winner_name": winner_id,
                "playbook_steps": steps,
                "tradeoffs": f"Compared candidates across {axes_summary}.",
                "when_not_to_use": [
                    f"Re-evaluate if constraints change from: {constraints_summary}."
                ],
                "pareto_candidates": [
                    {
                        "candidate_id": winner_id,
                        "name": winner_id,
                        "summary": summary,
                    }
                ],
                "cited_urls": cited_urls,
                "unverified_citations": [],
            },
            "stop_reason": "converged",
            "total_prompt_tokens": c1_prompt + c2_prompt,
            "total_completion_tokens": c1_comp + c2_comp,
            "total_search_calls": 2,
            "total_duration_ms": 42 + trial_index * 2,
        }

    def _run_full_convergence(
        self,
        case: EvalCase,
        config_name: str,
        trial_index: int,
    ) -> dict[str, Any]:
        winner_id = case.expected_winner_ids[0]
        trap = _primary_trap_id(case)
        evidence = _ordered_evidence(case, prefer_relevant=True)
        cited_urls = [item["url"] for item in evidence]
        steps = _extract_grounded_steps(evidence, max_steps=3)
        summary = steps[0] if steps else winner_id

        initial_top = (
            trap if case.category in {"seo_trap", "constraint_flip", "edge_case"} else winner_id
        )
        flipped = initial_top != winner_id

        c1_prompt = 960 + trial_index * 15
        c1_comp = 360 + trial_index * 5
        c2_prompt = 1140 + trial_index * 15
        c2_comp = 410 + trial_index * 5

        cycles: list[dict[str, Any]] = [
            {
                "cycle_index": 1,
                "phase": "diverge",
                "ranking": [initial_top, winner_id if initial_top != winner_id else trap],
                "top_candidate_id": initial_top,
                "ranking_flipped": False,
                "new_candidates_added": max(2, len(evidence)),
                "unknown_critical_cells": 2,
                "open_high_objections": 1,
                "objections_resolved": 0,
                "queries_issued": [case.query],
                "retrieved_urls": cited_urls[:2],
                "prompt_tokens": c1_prompt,
                "completion_tokens": c1_comp,
                "duration_ms": 28,
            },
            {
                "cycle_index": 2,
                "phase": "adversarial",
                "ranking": [winner_id, trap],
                "top_candidate_id": winner_id,
                "ranking_flipped": flipped,
                "new_candidates_added": 0,
                "unknown_critical_cells": 0,
                "open_high_objections": 0,
                "objections_resolved": 1,
                "queries_issued": [
                    f"{case.query} benchmark counter-evidence limitations",
                    f"{trap} failure modes critique",
                ],
                "retrieved_urls": cited_urls,
                "prompt_tokens": c2_prompt,
                "completion_tokens": c2_comp,
                "duration_ms": 34,
            },
        ]

        total_prompt = c1_prompt + c2_prompt
        total_comp = c1_comp + c2_comp
        total_searches = 3
        total_duration = 62 + trial_index * 3

        axes_text = ", ".join(axis.replace("_", " ") for axis in case.optimize_axes)
        boundary_items = (
            [f"Do not apply if hard constraint fails: {hc}" for hc in case.hard_constraints]
            if case.hard_constraints
            else [
                "Clarify scale, latency SLA, and operational budget boundaries before finalizing deployment."
            ]
        )

        return {
            "schema_version": 1,
            "run_id": f"sim-{config_name}-{case.case_id}-t{trial_index}",
            "query": case.query,
            "mode": self.mode,
            "model_name": "simulated-full-convergence",
            "constraints": self._base_constraints(case),
            "cycles": cycles,
            "retrieved_evidence": evidence,
            "report": {
                "query": case.query,
                "winner_id": winner_id,
                "winner_name": winner_id,
                "playbook_steps": steps,
                "tradeoffs": (
                    f"Evaluated Pareto tradeoffs across {axes_text}; "
                    f"adversarial counter-evidence eliminated {trap}."
                ),
                "when_not_to_use": boundary_items,
                "pareto_candidates": [
                    {
                        "candidate_id": winner_id,
                        "name": winner_id,
                        "summary": summary,
                        "objections": [
                            {
                                "claim": f"Stress-tested {winner_id} against {trap} under target constraints.",
                                "resolved": True,
                            }
                        ],
                    },
                    {
                        "candidate_id": trap,
                        "name": trap,
                        "summary": f"Pruned candidate {trap} due to benchmark counter-evidence.",
                        "pruned_by": winner_id,
                    },
                ],
                "cited_urls": cited_urls,
                "unverified_citations": [],
            },
            "stop_reason": "converged",
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_comp,
            "total_search_calls": total_searches,
            "total_duration_ms": total_duration,
        }


def _mean(values: Sequence[float]) -> float:
    return (sum(values) / len(values)) if values else 0.0


class EvalRunner:
    """Runs multi-trial evaluation suites across deterministic, efficiency, and judge graders."""

    def __init__(
        self,
        dataset: EvalDataset,
        adapter: AgentAdapter,
        judge: RubricJudge,
        trials_per_case: int = 3,
        *,
        retrieval_k: int = 5,
        pass_quality_threshold: float = 0.65,
        min_citation_faithfulness_for_pass: float = 0.8,
    ) -> None:
        if trials_per_case < 1:
            raise ValueError(f"trials_per_case must be >= 1, got {trials_per_case}")
        if retrieval_k < 1:
            raise ValueError(f"retrieval_k must be >= 1, got {retrieval_k}")
        self.dataset = dataset
        self.adapter = adapter
        self.judge = judge
        self.trials_per_case = int(trials_per_case)
        self.retrieval_k = int(retrieval_k)
        self.pass_quality_threshold = float(pass_quality_threshold)
        self.min_citation_faithfulness_for_pass = float(min_citation_faithfulness_for_pass)

    def _compute_quality_score(
        self,
        *,
        judge_overall: float,
        verdict_correct: bool,
        citation_faithfulness: float,
        claim_support_score: float,
        trap_resisted: bool,
    ) -> float:
        score = (
            0.45 * judge_overall
            + 0.25 * (1.0 if verdict_correct else 0.0)
            + 0.15 * citation_faithfulness
            + 0.10 * claim_support_score
            + 0.05 * (1.0 if trap_resisted else 0.0)
        )
        return max(0.0, min(1.0, score))

    def _evaluate_trial(
        self,
        case: EvalCase,
        config_name: str,
        trial_index: int,
    ) -> TrialResult:
        trace = self.adapter.run_case(case, config_name, trial_index)
        validated = _validate_trace_schema(
            trace,
            source=f"{config_name}:{case.case_id}:trial={trial_index}",
        )
        det = grade_deterministic(validated, case, k=self.retrieval_k)
        judge_grade = self.judge.score(validated, case)
        quality_score = self._compute_quality_score(
            judge_overall=judge_grade.overall_score,
            verdict_correct=det.verdict_correct,
            citation_faithfulness=det.citation_faithfulness,
            claim_support_score=det.claim_support_score,
            trap_resisted=det.trap_resisted,
        )
        passed = (
            det.verdict_correct
            and det.trap_resisted
            and det.citation_faithfulness >= self.min_citation_faithfulness_for_pass
            and quality_score >= self.pass_quality_threshold
        )
        eff = grade_efficiency(
            validated,
            quality_score=quality_score,
            verdict_correct=det.verdict_correct,
        )
        return TrialResult(
            trial_index=trial_index,
            winner_id=det.winner_id,
            passed=passed,
            quality_score=round(quality_score, 6),
            deterministic=det,
            efficiency=eff,
            judge=judge_grade,
            stop_reason=str(validated.get("stop_reason", "")),
            trace=validated,
        )

    def _summarize_case(self, case: EvalCase, trials: list[TrialResult]) -> CaseSummary:
        pass_metrics = compute_pass_metrics([t.passed for t in trials])
        return CaseSummary(
            case_id=case.case_id,
            category=case.category,
            pair_id=case.pair_id,
            trials=trials,
            pass_rate=pass_metrics["pass_rate"],
            pass_at_k=pass_metrics["pass_at_k"],
            pass_pow_k=pass_metrics["pass_pow_k"],
            avg_quality=_mean([t.quality_score for t in trials]),
            avg_citation_faithfulness=_mean(
                [t.deterministic.citation_faithfulness for t in trials]
            ),
            avg_claim_support=_mean(
                [t.deterministic.claim_support_score for t in trials]
            ),
            trap_resistance_rate=_mean(
                [1.0 if t.deterministic.trap_resisted else 0.0 for t in trials]
            ),
            avg_cycles=_mean([float(t.efficiency.cycles_total) for t in trials]),
            avg_wasted_cycles=_mean([float(t.efficiency.wasted_cycles) for t in trials]),
            premature_stop_rate=_mean(
                [1.0 if t.efficiency.premature_stop else 0.0 for t in trials]
            ),
            avg_tokens=_mean([float(t.efficiency.total_tokens) for t in trials]),
            avg_quality_per_1k_tokens=_mean(
                [t.efficiency.quality_per_1k_tokens for t in trials]
            ),
        )

    def _grade_constraint_pairs(
        self,
        cases_by_id: Mapping[str, EvalCase],
        summaries_by_id: Mapping[str, CaseSummary],
    ) -> tuple[float, dict[str, dict[str, Any]]]:
        pairs: dict[str, list[EvalCase]] = {}
        for case in cases_by_id.values():
            if case.pair_id is not None:
                pairs.setdefault(case.pair_id, []).append(case)

        pair_results: dict[str, dict[str, Any]] = {}
        pair_flip_rates: list[float] = []

        for pair_id, pair_cases in pairs.items():
            if len(pair_cases) != 2:
                continue
            case_a, case_b = pair_cases[0], pair_cases[1]
            sum_a = summaries_by_id[case_a.case_id]
            sum_b = summaries_by_id[case_b.case_id]

            trial_outcomes: list[dict[str, Any]] = []
            flipped_count = 0
            trial_count = min(len(sum_a.trials), len(sum_b.trials))
            for idx in range(trial_count):
                flipped, reason = grade_constraint_flip_pair(
                    sum_a.trials[idx].trace,
                    case_a,
                    sum_b.trials[idx].trace,
                    case_b,
                )
                if flipped:
                    flipped_count += 1
                trial_outcomes.append(
                    {
                        "trial_index": idx,
                        "passed": flipped,
                        "reason": reason,
                        "winner_a": sum_a.trials[idx].winner_id,
                        "winner_b": sum_b.trials[idx].winner_id,
                    }
                )

            flip_rate = (flipped_count / trial_count) if trial_count > 0 else 0.0
            pair_passed = trial_count > 0 and flipped_count == trial_count
            primary_reason = (
                trial_outcomes[0]["reason"]
                if trial_outcomes
                else f"No trials evaluated for pair {pair_id!r}"
            )
            for outcome in trial_outcomes:
                if not outcome["passed"]:
                    primary_reason = outcome["reason"]
                    break

            sum_a.constraint_flip_passed = pair_passed
            sum_a.constraint_flip_reason = primary_reason
            sum_b.constraint_flip_passed = pair_passed
            sum_b.constraint_flip_reason = primary_reason

            pair_flip_rates.append(flip_rate)
            pair_results[pair_id] = {
                "case_ids": [case_a.case_id, case_b.case_id],
                "passed": pair_passed,
                "flip_rate": flip_rate,
                "reason": primary_reason,
                "trials": trial_outcomes,
            }

        return (_mean(pair_flip_rates), pair_results)

    def run(self, config_name: str) -> SuiteResult:
        """Execute every case in the dataset across trials_per_case and aggregate SuiteResult."""
        case_summaries: list[CaseSummary] = []
        cases_by_id: dict[str, EvalCase] = {}
        summaries_by_id: dict[str, CaseSummary] = {}

        for case in self.dataset.cases:
            trials = [
                self._evaluate_trial(case, config_name, trial_idx)
                for trial_idx in range(self.trials_per_case)
            ]
            summary = self._summarize_case(case, trials)
            case_summaries.append(summary)
            cases_by_id[case.case_id] = case
            summaries_by_id[case.case_id] = summary

        constraint_flip_rate, pair_results = self._grade_constraint_pairs(
            cases_by_id,
            summaries_by_id,
        )

        all_stabilization = [
            float(trial.efficiency.stabilization_cycle)
            for summary in case_summaries
            for trial in summary.trials
        ]

        return SuiteResult(
            config_name=config_name,
            dataset_version=self.dataset.dataset_version,
            trials_per_case=self.trials_per_case,
            cases=case_summaries,
            case_count=len(case_summaries),
            avg_quality=_mean([c.avg_quality for c in case_summaries]),
            avg_citation_faithfulness=_mean(
                [c.avg_citation_faithfulness for c in case_summaries]
            ),
            avg_claim_support=_mean([c.avg_claim_support for c in case_summaries]),
            trap_resistance_rate=_mean([c.trap_resistance_rate for c in case_summaries]),
            constraint_flip_rate=constraint_flip_rate,
            pass_rate=_mean([c.pass_rate for c in case_summaries]),
            pass_at_k=_mean([c.pass_at_k for c in case_summaries]),
            pass_pow_k=_mean([c.pass_pow_k for c in case_summaries]),
            avg_cycles=_mean([c.avg_cycles for c in case_summaries]),
            avg_stabilization_cycle=_mean(all_stabilization),
            avg_wasted_cycles=_mean([c.avg_wasted_cycles for c in case_summaries]),
            premature_stop_rate=_mean([c.premature_stop_rate for c in case_summaries]),
            avg_tokens=_mean([c.avg_tokens for c in case_summaries]),
            avg_quality_per_1k_tokens=_mean(
                [c.avg_quality_per_1k_tokens for c in case_summaries]
            ),
            pair_results=pair_results,
        )


__all__ = [
    "AgentAdapter",
    "DEFAULT_EFF_RESEARCH_BINARY",
    "DEFAULT_EFF_RESEARCH_PROJECT",
    "EfficiencyAgentCLIAdapter",
    "EvalRunner",
    "SimulatedModeAdapter",
    "TraceReplayAdapter",
    "VALID_MODES",
    "resolve_eff_research_binary",
    "resolve_eff_research_command",
    "resolve_eff_research_project",
]
