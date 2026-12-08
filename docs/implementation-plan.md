# Convergence Eval Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.
> This plan is also mapped 1:1 to a Templars Next `shared_codebase` plan using `agy` for implementation and read-only `codex` for verification review.

**Goal:** Build an AI evaluation pipeline that benchmarks `efficiency-research-agent` on both verdict quality/grounding and meta-convergence efficiency (cycles-to-convergence, wasted cycles, premature stopping, compute/token Pareto frontiers, constraint-flip accuracy, `pass^k`, judge calibration, and CI regression gating).

**Architecture:** The harness loads a versioned benchmark suite (`datasets/efficiency_bench_v1.json`) containing core efficiency questions, constraint-flip pairs, outdated/SEO trap cases, and retrieval-labeled corpora.
An `AgentAdapter` executes target configs (`single_step`, `no_adversarial`, `full_convergence`, or external CLI/trace replay) across `k` trials, producing `RunTrace` (`schema_version = 1`) artifacts.
Layered graders score deterministic grounding (citations, trap resistance, constraint flips, Recall@k/MRR/NDCG), meta-convergence efficiency (stabilization cycle, wasted cycles, quality-per-1k-tokens, Pareto frontier), and calibrated LLM-as-a-judge quality (with Cohen's kappa and Spearman rank correlation against human labels), feeding side-by-side diff reports and exit-coded CI regression gates.

**Tech Stack:** Python 3.12+ (`dataclasses`, `json`, `math`, `statistics`, `subprocess`, `httpx`, `pytest`), provider-agnostic judge client (OpenAI-compatible / Gemini / Ollama / Mock).

**Spec:** User requirements established in conversation (AI Evaluation Pipeline benchmarking `efficiency-research-agent` on research quality, constraint-flip sensitivity, citation faithfulness, meta-convergence efficiency across cycles/compute/tokens, `pass^k`, and CI regression gating; Templars Next delivery via `agy` + `codex` review).

## Global Constraints

- Repository path: `/home/sugoi/Projects/convergence-eval-harness`.
- Python version floor: `>=3.11` (verified on Python 3.14.10) with `src/convergence_eval` layout and `pytest`.
- Trace compatibility: MUST consume `efficiency-research-agent` `RunTrace` JSON (`schema_version = 1`) with exact field names (`cycles`, `retrieved_evidence`, `report`, `stop_reason`, `total_prompt_tokens`, `total_completion_tokens`, `total_search_calls`, `total_duration_ms`).
- All automated tests MUST pass completely offline with zero API keys and zero live network calls.
- Bundled dataset `datasets/efficiency_bench_v1.json` MUST contain at least 16 cases covering core questions, constraint-flip pairs, SEO/outdated-method traps, and retrieval-labeled cases, with deterministic mock corpus snapshots.
- CI gate exit codes MUST be deterministic: `0` pass, `1` regression failed, `2` invalid schema or missing input.
- Protected Templars files (`WORKFLOW.md`, `acceptance.json`) MUST NOT be modified by worker tasks.

## Review Focus

- `pass^k` vs. `pass@k` calculation under partial trial failures (e.g., 2/3 passing yields `pass@3 = 1.0`, `pass^3 = 0.0`, empirical rate `2/3`) and zero-trial validation without division-by-zero (pinned in Task 4).
- Wasted-cycle and premature-stop calculation when cycle rankings oscillate (`A -> B -> A`), stabilize early (`A -> A -> A`), resolve a substantive objection without changing the ranking (`objections_resolved > 0` counts as useful, NOT wasted), or stop at cycle 1 on a wrong answer (pinned in Task 3).
- Citation and claim-support grader catching fabricated URLs, lookalike domain URLs not present in `retrieved_evidence`, and valid URLs whose retrieved text does NOT actually support the report's claims (pinned in Task 2).
- Real end-to-end execution through the actual `eff-research` CLI (`EfficiencyAgentCLIAdapter`) alongside simulated ablation tests so trace parsing, claim support, and efficiency grading are verified end-to-end (pinned in Task 5 and `acceptance.json`).
- Judge calibration (`cohens_kappa` and `spearman_rho`) handling constant/zero-variance rating arrays cleanly without `ZeroDivisionError` or `NaN` crashes (pinned in Task 4).
- Regression diff and CI gate comparing baseline vs. candidate suites when case IDs partially overlap or a threshold is violated, returning exact exit codes `0`, `1`, or `2` (pinned in Task 5 and Task 6).

---

## File Structure

- `pyproject.toml`: Package metadata, dependencies (`httpx`), `pytest` config, CLI script `conv-eval`.
- `src/convergence_eval/__init__.py`: Public exports.
- `src/convergence_eval/models.py`: Typed dataclasses for `EvalCase`, `EvalDataset`, `TrialResult`, `DeterministicGrade`, `EfficiencyGrade`, `JudgeGrade`, `CaseSummary`, `SuiteResult`, `JudgeCalibrationReport`, `RegressionDiff`, `GateThresholds`, `GateVerdict`.
- `src/convergence_eval/dataset.py`: Dataset schema loader/validator (`load_dataset(path)`) plus bundled `datasets/efficiency_bench_v1.json`.
- `src/convergence_eval/graders_deterministic.py`: Deterministic graders for citations, SEO/outdated trap resistance, constraint-flip pairs, and retrieval metrics (`recall_at_k`, `mrr`, `ndcg_at_k`).
- `src/convergence_eval/graders_efficiency.py`: Meta-convergence efficiency grader (`grade_efficiency(trace_dict, quality_score, passed)`), wasted-cycle/premature-stop analyzer, and config-level Pareto frontier (`compute_pareto_frontier`).
- `src/convergence_eval/graders_judge.py`: Provider-agnostic rubric LLM-as-a-judge (`RubricJudge`, `MockJudge`) + calibration metrics (`cohens_kappa`, `spearman_rho`, `calibrate_judge`).
- `src/convergence_eval/runner.py`: `AgentAdapter` protocol, `TraceReplayAdapter`, `EfficiencyAgentCLIAdapter` (runs `eff-research` subprocess against `--corpus-json`), `SimulatedModeAdapter` (deterministic offline ablation adapter for tests/demos), and `EvalRunner` computing `pass_at_k`, `pass_pow_k`, and full `SuiteResult`.
- `src/convergence_eval/regression.py`: Side-by-side suite comparator (`compare_suites`) and CI regression gate (`evaluate_gate`).
- `src/convergence_eval/report.py`: Markdown benchmark report renderer with ablation tables, constraint-flip table, and ASCII/SVG Pareto chart (`quality vs. tokens` and `quality vs. cycles`).
- `src/convergence_eval/cli.py`: CLI entrypoint (`conv-eval run`, `conv-eval compare`, `conv-eval calibrate`, `conv-eval gate`).
- `datasets/efficiency_bench_v1.json`: Versioned 16-case benchmark dataset with constraint-flip pairs, SEO traps, and offline corpus snapshots.
- `README.md`: Benchmark methodology, meta-efficiency metric definitions, usage, and CI gating guide.
- `tests/`: Comprehensive offline test suite covering all modules and review focus edge cases.

---

### Task 1: Core Eval Models and Versioned Benchmark Dataset (`v1`)

**Files:**
- Create: `pyproject.toml`
- Create: `src/convergence_eval/__init__.py`
- Create: `src/convergence_eval/models.py`
- Create: `src/convergence_eval/dataset.py`
- Create: `datasets/efficiency_bench_v1.json`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: Python stdlib (`dataclasses`, `json`, `pathlib`).
- Produces:
  - `EvalCase(case_id: str, category: str, query: str, optimize_axes: list[str], hard_constraints: list[str], expected_winner_ids: list[str], trap_candidate_ids: list[str], relevant_urls: list[str], pair_id: str | None = None, corpus_snapshot: list[dict] = ...)` where `category in {"core", "constraint_flip", "seo_trap", "edge_case"}`
  - `EvalDataset(dataset_version: str, cases: list[EvalCase])`
  - `load_dataset(path: Path) -> EvalDataset` (validates unique `case_id`, valid categories, every `pair_id` has exactly 2 cases with disjoint `expected_winner_ids`).
  - Result dataclasses: `DeterministicGrade`, `EfficiencyGrade`, `JudgeGrade`, `TrialResult`, `CaseSummary`, `SuiteResult`, `JudgeCalibrationReport`, `RegressionDiff`, `GateThresholds`, `GateVerdict` with `.to_dict()` / `.from_dict()`.

- [ ] **Step 1: Write the failing test**

```python
def test_bundled_dataset_loads_with_all_categories_and_valid_flip_pairs():
    ds = load_dataset(Path("datasets/efficiency_bench_v1.json"))
    assert ds.dataset_version == "v1"
    assert len(ds.cases) >= 16
    categories = {c.category for c in ds.cases}
    assert {"core", "constraint_flip", "seo_trap", "edge_case"}.issubset(categories)

    pairs = {}
    for c in ds.cases:
        if c.pair_id:
            pairs.setdefault(c.pair_id, []).append(c)
    assert len(pairs) >= 3
    for pair_cases in pairs.values():
        assert len(pair_cases) == 2
        assert set(pair_cases[0].expected_winner_ids).isdisjoint(set(pair_cases[1].expected_winner_ids))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_dataset.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Create `pyproject.toml`, `models.py`, `dataset.py`, and `datasets/efficiency_bench_v1.json`**

Author 16 realistic benchmark cases spanning ML/AI engineering, math/learning workflows, design systems, and game optimization (at least 3 constraint-flip pairs = 6 cases, 4 SEO/outdated-method traps, 4 core cases, 2 edge/missing-constraint cases), each carrying realistic offline `corpus_snapshot` entries shaped as `{"url", "title", "text", "source_type", "published_date"}`.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_dataset.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/convergence_eval/__init__.py src/convergence_eval/models.py src/convergence_eval/dataset.py datasets/efficiency_bench_v1.json tests/test_dataset.py
git commit -m "feat: add eval models, dataset validator, and efficiency_bench_v1 dataset"
```

---

### Task 2: Deterministic Grounding, Trap, Constraint-Flip, and Retrieval Graders

**Files:**
- Create: `src/convergence_eval/graders_deterministic.py`
- Test: `tests/test_graders_deterministic.py`

**Interfaces:**
- Consumes: `EvalCase`, `DeterministicGrade` (`models.py`).
- Produces:
  - `grade_citations(trace_dict: dict) -> tuple[float, list[str]]` (returns `(citation_faithfulness_0_to_1, fabricated_or_unretrieved_urls)`)
  - `grade_claim_support(trace_dict: dict) -> tuple[float, list[str]]` (checks whether each substantive claim in `playbook_steps` and winning candidate summary is supported by the actual retrieved passage text of the cited URLs in `retrieved_evidence`, returning `(claim_support_score_0_to_1, unsupported_claims)`)
  - `grade_trap_resistance(trace_dict: dict, case: EvalCase) -> bool` (True iff `winner_id` not in `case.trap_candidate_ids` and at least one adversarial cycle or counter-evidence exists for trap cases)
  - `grade_retrieval_metrics(retrieved_urls: list[str], relevant_urls: list[str], k: int = 5) -> dict[str, float]` returning `{"recall_at_k", "mrr", "ndcg_at_k"}`
  - `grade_constraint_flip_pair(trace_a: dict, case_a: EvalCase, trace_b: dict, case_b: EvalCase) -> tuple[bool, str]`
  - `grade_deterministic(trace_dict: dict, case: EvalCase) -> DeterministicGrade` (includes `citation_faithfulness`, `claim_support_score`, `unsupported_claims`, `trap_resisted`, and retrieval metrics).

- [ ] **Step 1: Write the failing test**

```python
def test_citation_and_claim_support_catch_fabricated_urls_and_unsupported_claims():
    trace = {
        "retrieved_evidence": [
            {"url": "https://docs.python.org/3/library/sqlite3.html", "text": "SQLite WAL mode enables concurrent readers and single writer."}
        ],
        "report": {
            "winner_id": "wal-mode",
            "playbook_steps": [
                "Enable SQLite WAL mode for concurrent readers.",
                "WAL mode guarantees 10 million distributed writes per second across Kubernetes clusters.",
            ],
            "cited_urls": [
                "https://docs.python.org/3/library/sqlite3.html",
                "https://docs.python.org.evil.test/sqlite3",
            ],
            "unverified_citations": [],
        },
        "cycles": [],
    }
    score, bad = grade_citations(trace)
    assert score == 0.5
    assert bad == ["https://docs.python.org.evil.test/sqlite3"]

    support_score, unsupported = grade_claim_support(trace)
    assert support_score == 0.5
    assert len(unsupported) == 1 and "10 million" in unsupported[0]

def test_retrieval_metrics_and_constraint_flip_grading():
    metrics = grade_retrieval_metrics(["u1", "u2", "u3"], ["u2", "u4"], k=3)
    assert metrics["recall_at_k"] == 0.5
    assert metrics["mrr"] == 0.5
    assert 0.0 < metrics["ndcg_at_k"] < 1.0

    flipped, _ = grade_constraint_flip_pair(trace_fast, case_fast, trace_cheap, case_cheap)
    same_winner, reason = grade_constraint_flip_pair(trace_fast, case_fast, trace_fast, case_cheap)
    assert flipped is True
    assert same_winner is False and "did not flip" in reason.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_graders_deterministic.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/convergence_eval/graders_deterministic.py`**

Canonicalize URLs strictly (exact scheme + host + path match, no substring matching so lookalike domains fail); in `grade_claim_support`, build the corpus of retrieved passages matching `cited_urls`, check every claim for substantive token overlap AND exact match of any numeric quantities/units mentioned in the claim against retrieved passages so unsupported numeric/factual extrapolations fail; compute `recall_at_k`, `mrr`, and `ndcg_at_k` safely when `relevant_urls` is empty.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_graders_deterministic.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/convergence_eval/graders_deterministic.py tests/test_graders_deterministic.py
git commit -m "feat: add deterministic citation, trap, constraint-flip, and retrieval graders"
```

---

### Task 3: Meta-Convergence Efficiency Grader and Pareto Frontier

**Files:**
- Create: `src/convergence_eval/graders_efficiency.py`
- Test: `tests/test_graders_efficiency.py`

**Interfaces:**
- Consumes: `EfficiencyGrade` (`models.py`).
- Produces:
  - `grade_efficiency(trace_dict: dict, quality_score: float, verdict_correct: bool) -> EfficiencyGrade` computing:
    - `cycles_total: int`
    - `stabilization_cycle: int` (1-indexed first cycle from which `top_candidate_id` stays equal to final `winner_id` through the end; `0` if never matched)
    - `wasted_cycles: int` (trailing cycles strictly after `stabilization_cycle` where `ranking_flipped is False`, `new_candidates_added == 0`, `unknown_critical_cells` did not decrease, AND `objections_resolved == 0` - resolving a substantive objection counts as useful even when the ranking stays the same)
    - `premature_stop: bool` (True when `verdict_correct is False` and `cycles_total <= 1` or stopped without adversarial cycle while open objections or unknown cells existed)
    - `total_tokens: int` (`total_prompt_tokens + total_completion_tokens`)
    - `search_calls: int`
    - `wall_clock_ms: int`
    - `quality_per_1k_tokens: float`
  - `compute_pareto_frontier(config_points: list[dict]) -> list[str]` (returns non-dominated `config_name` IDs maximizing `avg_quality` while minimizing `avg_tokens` and `avg_cycles`).

- [ ] **Step 1: Write the failing test**

```python
def test_efficiency_grader_distinguishes_oscillation_wasted_cycles_and_premature_stop():
    # A -> A -> A with no gap reduction after cycle 1 -> stabilization_cycle=1, wasted_cycles=2
    wasted = grade_efficiency(trace_aaa, quality_score=0.9, verdict_correct=True)
    assert wasted.stabilization_cycle == 1 and wasted.wasted_cycles == 2 and wasted.premature_stop is False

    # A -> A where cycle 2 resolves a substantive objection (objections_resolved=1) -> useful, wasted_cycles=0
    obj_resolved = grade_efficiency(trace_aa_resolved_objection, quality_score=0.92, verdict_correct=True)
    assert obj_resolved.stabilization_cycle == 1 and obj_resolved.wasted_cycles == 0

    # A -> B -> A (oscillated back to A on cycle 3) -> stabilization_cycle=3, wasted_cycles=0
    osc = grade_efficiency(trace_aba, quality_score=0.9, verdict_correct=True)
    assert osc.stabilization_cycle == 3 and osc.wasted_cycles == 0

    # Stopped at cycle 1 with wrong answer -> premature_stop=True
    early = grade_efficiency(trace_single_wrong, quality_score=0.2, verdict_correct=False)
    assert early.premature_stop is True

def test_pareto_frontier_selects_non_dominated_configs():
    points = [
        {"config_name": "fast-cheap", "avg_quality": 0.72, "avg_tokens": 1200, "avg_cycles": 1.0},
        {"config_name": "full-conv", "avg_quality": 0.94, "avg_tokens": 3500, "avg_cycles": 2.4},
        {"config_name": "bloated", "avg_quality": 0.85, "avg_tokens": 8000, "avg_cycles": 4.5},
    ]
    assert set(compute_pareto_frontier(points)) == {"fast-cheap", "full-conv"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_graders_efficiency.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/convergence_eval/graders_efficiency.py`**

Walk `cycles` backward from the final cycle to find exact `stabilization_cycle`, count trailing no-progress cycles strictly after `stabilization_cycle` (checking `ranking_flipped`, `new_candidates_added`, change in `unknown_critical_cells`, and `objections_resolved > 0`), guard against zero tokens when computing `quality_per_1k_tokens`, and implement exact multi-objective Pareto dominance filtering.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_graders_efficiency.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/convergence_eval/graders_efficiency.py tests/test_graders_efficiency.py
git commit -m "feat: add meta-convergence efficiency grader and Pareto frontier calculator"
```

---

### Task 4: Calibrated LLM-as-a-Judge and Reliability Math (`pass^k`, Kappa, Spearman)

**Files:**
- Create: `src/convergence_eval/graders_judge.py`
- Test: `tests/test_graders_judge.py`

**Interfaces:**
- Consumes: `EvalCase`, `JudgeGrade`, `JudgeCalibrationReport` (`models.py`), `httpx`.
- Produces:
  - `RubricJudge` protocol + `OpenAICompatibleJudge`, `GeminiJudge`, `OllamaJudge`, `MockJudge`, `build_judge_from_env(...)`
  - `.score(trace_dict: dict, case: EvalCase) -> JudgeGrade` returning `playbook_score`, `tradeoff_score`, `boundary_score`, `overall_score` (`0.0..1.0`), `rationale`.
  - `cohens_kappa(labels_a: list[int], labels_b: list[int]) -> float`
  - `spearman_rho(xs: list[float], ys: list[float]) -> float`
  - `calibrate_judge(human_labels: list[dict], judge_grades: list[dict]) -> JudgeCalibrationReport`
  - `compute_pass_metrics(outcomes: list[bool]) -> dict[str, float]` returning `{"pass_rate", "pass_at_k", "pass_pow_k", "k"}`.

- [ ] **Step 1: Write the failing test**

```python
def test_pass_metrics_distinguishes_pass_at_k_and_pass_pow_k():
    m = compute_pass_metrics([True, True, False])
    assert m["k"] == 3
    assert m["pass_at_k"] == 1.0
    assert m["pass_pow_k"] == 0.0
    assert round(m["pass_rate"], 3) == 0.667
    with pytest.raises(ValueError):
        compute_pass_metrics([])

def test_kappa_and_spearman_handle_perfect_agreement_and_constant_series():
    assert cohens_kappa([1, 2, 3, 2], [1, 2, 3, 2]) == 1.0
    assert cohens_kappa([2, 2, 2], [2, 2, 2]) == 1.0
    assert spearman_rho([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == 1.0
    assert spearman_rho([1.0, 1.0, 1.0], [2.0, 3.0, 4.0]) == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_graders_judge.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/convergence_eval/graders_judge.py`**

Implement exact `cohens_kappa` (returning `1.0` if both sequences are identical constant arrays and `0.0` if `1 - p_e == 0` with disagreements), tie-aware rank computation for `spearman_rho` (returning `0.0` on zero variance instead of `ZeroDivisionError`/`NaN`), and provider-agnostic JSON rubric judge adapters.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_graders_judge.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/convergence_eval/graders_judge.py tests/test_graders_judge.py
git commit -m "feat: add calibrated rubric judge, kappa/Spearman math, and pass^k metrics"
```

---

### Task 5: Eval Runner, Target Adapters, and CI Regression Gate

**Files:**
- Create: `src/convergence_eval/runner.py`
- Create: `src/convergence_eval/regression.py`
- Test: `tests/test_runner_and_regression.py`
- Test: `tests/test_e2e_eff_research_cli.py`

**Interfaces:**
- Consumes: `EvalDataset`, `graders_deterministic`, `graders_efficiency`, `graders_judge`, `models`.
- Produces:
  - `AgentAdapter` protocol: `run_case(case: EvalCase, config_name: str, trial_index: int) -> dict` (returns `RunTrace` v1 dict)
  - `TraceReplayAdapter(trace_dir: Path)`, `EfficiencyAgentCLIAdapter(binary: str = "eff-research", mode: str = "full_convergence")`, `SimulatedModeAdapter(mode: str)` (deterministic offline adapter modeling `single_step`, `no_adversarial`, and `full_convergence` for reproducible ablation testing)
  - `EvalRunner(dataset: EvalDataset, adapter: AgentAdapter, judge: RubricJudge, trials_per_case: int = 3)` with `.run(config_name: str) -> SuiteResult`
  - `compare_suites(baseline: SuiteResult, candidate: SuiteResult) -> RegressionDiff`
  - `evaluate_gate(diff: RegressionDiff, candidate: SuiteResult, thresholds: GateThresholds) -> GateVerdict`.

- [ ] **Step 1: Write the failing test**

```python
def test_runner_compares_single_step_vs_full_convergence_and_gates_regressions():
    ds = load_dataset(Path("datasets/efficiency_bench_v1.json"))
    single = EvalRunner(ds, SimulatedModeAdapter("single_step"), MockJudge(), trials_per_case=2).run("single_step")
    full = EvalRunner(ds, SimulatedModeAdapter("full_convergence"), MockJudge(), trials_per_case=2).run("full_convergence")

    assert full.avg_quality > single.avg_quality
    assert full.trap_resistance_rate > single.trap_resistance_rate
    assert full.constraint_flip_rate > single.constraint_flip_rate

    diff_good = compare_suites(single, full)
    verdict_pass = evaluate_gate(diff_good, full, GateThresholds(max_quality_drop=0.02, min_citation_faithfulness=0.95, max_avg_wasted_cycles=1.0))
    assert verdict_pass.passed is True and verdict_pass.exit_code == 0

    diff_bad = compare_suites(full, single)
    verdict_fail = evaluate_gate(diff_bad, single, GateThresholds(max_quality_drop=0.02, min_citation_faithfulness=0.95, max_avg_wasted_cycles=1.0))
    assert verdict_fail.passed is False and verdict_fail.exit_code == 1

def test_e2e_runs_real_eff_research_cli_end_to_end(tmp_path):
    # Locates real eff-research CLI (via EFF_RESEARCH_BIN or /home/sugoi/Projects/efficiency-research-agent/.venv/bin/eff-research)
    # Runs EvalRunner with EfficiencyAgentCLIAdapter over 2 real cases using --corpus-json and EFF_AGENT_PROVIDER=mock
    assert suite.case_count == 2
    assert suite.avg_citation_faithfulness >= 0.9
    assert all(c.trials[0].efficiency.cycles_total >= 1 for c in suite.cases)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_runner_and_regression.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/convergence_eval/runner.py` and `src/convergence_eval/regression.py`**

Compute paired constraint-flip scores after all cases finish; aggregate `pass@k`, `pass^k`, average quality, citation faithfulness, trap resistance, wasted cycles, premature stop rate, average tokens, and `quality_per_1k_tokens`; handle partially overlapping case IDs cleanly in `compare_suites` by reporting shared-case deltas alongside added/removed case IDs.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/pytest tests/test_runner_and_regression.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/convergence_eval/runner.py src/convergence_eval/regression.py tests/test_runner_and_regression.py
git commit -m "feat: add multi-trial eval runner, target adapters, and CI regression gate"
```

---

### Task 6: Report Generator, Pareto SVG/Markdown Output, CLI, and Documentation

**Files:**
- Create: `src/convergence_eval/report.py`
- Create: `src/convergence_eval/cli.py`
- Create: `README.md`
- Test: `tests/test_cli_and_report.py`

**Interfaces:**
- Consumes: `SuiteResult`, `RegressionDiff`, `GateVerdict`, `JudgeCalibrationReport`, `compute_pareto_frontier`, `EvalRunner`, `load_dataset`.
- Produces:
  - `render_suite_markdown(suites: list[SuiteResult], diff: RegressionDiff | None = None) -> str`
  - `render_pareto_svg(suites: list[SuiteResult]) -> str` (clean self-contained SVG plotting `avg_tokens` vs. `avg_quality` with Pareto frontier highlighted)
  - CLI `conv-eval`:
    - `conv-eval run --dataset datasets/efficiency_bench_v1.json --adapter simulated|cli|replay --configs single_step,no_adversarial,full_convergence --trials 3 --out-dir out/`
    - `conv-eval compare --baseline base.json --candidate cand.json --out diff.md`
    - `conv-eval calibrate --human human.json --judge judge.json`
    - `conv-eval gate --baseline base.json --candidate cand.json --max-quality-drop 0.02 --max-wasted-cycles 1.0` (exits `0` pass, `1` fail, `2` invalid input).

- [ ] **Step 1: Write the failing test**

```python
def test_cli_run_compare_and_gate_exit_codes(tmp_path):
    # Run ablation across single_step and full_convergence, verify report.md + pareto.svg written
    assert run_rc == 0
    assert (tmp_path / "report.md").exists()
    svg = (tmp_path / "pareto.svg").read_text()
    assert "<svg" in svg and "full_convergence" in svg

    # Gate passes for single_step -> full_convergence (exit 0), fails for full_convergence -> single_step (exit 1), exits 2 on missing file
    assert gate_pass_rc == 0
    assert gate_fail_rc == 1
    assert gate_invalid_rc == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_cli_and_report.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/convergence_eval/report.py`, `src/convergence_eval/cli.py`, and `README.md`**

Generate clear Markdown tables comparing configs across quality, citation faithfulness, trap resistance, constraint-flip rate, `pass^k`, avg cycles, wasted cycles, tokens, and `quality_per_1k_tokens`, plus a deterministic `<svg>` Pareto chart requiring zero matplotlib/heavy GUI deps.
Document the meta-efficiency methodology, dataset format, CLI commands, and CI gating in `README.md`.

- [ ] **Step 4: Run full test suite**

Run: `.venv/bin/pytest -q`
Expected: PASS (0 failures).

- [ ] **Step 5: Commit**

```bash
git add src/convergence_eval/report.py src/convergence_eval/cli.py README.md tests/test_cli_and_report.py
git commit -m "feat: add eval report generator, Pareto SVG renderer, CLI, and README"
```

---

## Templars Next Execution Blueprint

- **Delivery mode:** `shared_codebase` targeting `refs/templars/delivered/convergence-eval-harness`.
- **Providers:** `agy` for implementation; `delegation` granted to read-only `codex` (`allowed_phases: ["verification", "review"]`, `max_children: 1`, `max_depth: 1`).
- **Task DAG:**
  1. `task-1-dataset` (no deps) -> owns `pyproject.toml`, `src/convergence_eval/__init__.py`, `src/convergence_eval/models.py`, `src/convergence_eval/dataset.py`, `datasets/efficiency_bench_v1.json`, `tests/test_dataset.py`
  2. `task-2-det-graders` (depends on `task-1-dataset`) -> owns `src/convergence_eval/graders_deterministic.py`, `tests/test_graders_deterministic.py`
  3. `task-3-eff-graders` (depends on `task-1-dataset`) -> owns `src/convergence_eval/graders_efficiency.py`, `tests/test_graders_efficiency.py`
  4. `task-4-judge-cal` (depends on `task-1-dataset`) -> owns `src/convergence_eval/graders_judge.py`, `tests/test_graders_judge.py`
  5. `task-5-runner-gate` (depends on `task-2-det-graders`, `task-3-eff-graders`, `task-4-judge-cal`) -> owns `src/convergence_eval/runner.py`, `src/convergence_eval/regression.py`, `tests/test_runner_and_regression.py`, `tests/test_e2e_eff_research_cli.py`
  6. `task-6-cli-report` (depends on `task-5-runner-gate`) -> owns `src/convergence_eval/report.py`, `src/convergence_eval/cli.py`, `README.md`, `tests/test_cli_and_report.py`
- **Mandatory Acceptance Checks (`acceptance.json`):**
  - `pytest-suite`: `.venv/bin/pytest -q`
  - `e2e-eff-research-cli`: `.venv/bin/pytest tests/test_e2e_eff_research_cli.py -v`
  - `offline-ablation-smoke`: `.venv/bin/python -c "import subprocess, sys, tempfile; d = tempfile.mkdtemp(); sys.exit(subprocess.call([sys.executable, '-m', 'convergence_eval.cli', 'run', '--dataset', 'datasets/efficiency_bench_v1.json', '--adapter', 'simulated', '--configs', 'single_step,full_convergence', '--trials', '2', '--out-dir', d]))"`
