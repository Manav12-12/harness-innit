# Convergence Eval Harness

`convergence-eval-harness` is an offline-capable AI evaluation pipeline for benchmarking `efficiency-research-agent` on verdict quality, citation grounding, claim support, constraint-flip sensitivity, and meta-convergence efficiency.
It runs reproducible multi-trial ablations (`single_step`, `no_adversarial`, `full_convergence`, trace replay, or the real `eff-research` CLI), emits Markdown and Pareto SVG reports, calibrates LLM-as-a-judge rubrics against human labels, and enforces exit-coded CI regression gates.

## Architecture

1. **Versioned Benchmark Dataset (`datasets/efficiency_bench_v1.json`)**
   - Contains 16 curated cases across four categories: `core`, `constraint_flip`, `seo_trap`, and `edge_case`.
   - Includes at least 3 paired `constraint_flip` tasks with disjoint expected winners and deterministic offline `corpus_snapshot` records.
   - Validated strictly by `load_dataset()` for unique case IDs, valid categories, corpus schema, and pair invariants.

2. **Target Execution Adapters (`src/convergence_eval/runner.py`)**
   - `EfficiencyAgentCLIAdapter`: Invokes the real `eff-research` CLI against `--corpus-json` and parses emitted `RunTrace` (`schema_version = 1`) artifacts.
   - `SimulatedModeAdapter`: Deterministic offline ablation adapter modeling `single_step`, `no_adversarial`, and `full_convergence`.
   - `TraceReplayAdapter`: Replays recorded `RunTrace` v1 JSON files from disk.

3. **Layered Graders**
   - **Deterministic Grounding (`graders_deterministic.py`)**: Strict URL canonicalization for citation faithfulness, passage-level claim support checking (including numeric quantity verification), SEO/outdated-method trap resistance, paired constraint-flip grading, and retrieval metrics (`recall_at_k`, `mrr`, `ndcg_at_k`).
   - **Meta-Convergence Efficiency (`graders_efficiency.py`)**: Tracks `cycles_total`, `stabilization_cycle`, `wasted_cycles`, `premature_stop`, token usage, search calls, wall-clock duration, `quality_per_1k_tokens`, and multi-objective Pareto frontiers.
   - **Calibrated Rubric Judge (`graders_judge.py`)**: Provider-agnostic LLM-as-a-judge (`OpenAICompatibleJudge`, `GeminiJudge`, `OllamaJudge`, and offline `MockJudge`) with `cohens_kappa`, tie-aware `spearman_rho`, mean absolute error, and multi-trial reliability (`pass_rate`, `pass@k`, `pass^k`).

4. **Regression Diffs, Reports, and CI Gate (`regression.py`, `report.py`, `cli.py`)**
   - Computes shared-case and per-case deltas even when baseline and candidate case IDs partially overlap.
   - Generates self-contained Markdown reports and zero-dependency SVG Pareto charts plotting `avg_tokens` vs. `avg_quality`.
   - Enforces deterministic CI gate exit codes (`0`, `1`, `2`).

## Meta-Convergence Efficiency Metrics

| Metric | Definition |
| --- | --- |
| `stabilization_cycle` | 1-indexed first cycle from which `top_candidate_id` matches the final `winner_id` through the end of the run (`0` if never matched). |
| `wasted_cycles` | Trailing cycles strictly after `stabilization_cycle` where `ranking_flipped` is `False`, `new_candidates_added == 0`, `unknown_critical_cells` did not decrease, and `objections_resolved == 0` (crediting substantive objection resolution as useful compute). |
| `premature_stop` | `True` when the final verdict is incorrect and the agent stopped at `cycles_total <= 1` or stopped without an adversarial cycle while open objections or unknown critical cells remained. |
| `quality_per_1k_tokens` | `(quality_score * 1000) / total_tokens`, guarded against division by zero. |
| `pass@k` vs. `pass^k` | Across `k` trials of a case, `pass@k` is `1.0` if at least one trial passed, while `pass^k` is `1.0` only if all `k` trials passed. |
| Pareto Frontier | Non-dominated configurations maximizing `avg_quality` while minimizing `avg_tokens` and `avg_cycles`. |

## Installation

Create a virtual environment (Python 3.11+) and install the package with dev dependencies:

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## CLI Usage (`conv-eval`)

### 1. Run an Ablation Suite

Run the bundled 16-case benchmark completely offline with the simulated adapter and emit `report.md`, `pareto.svg`, and per-config `SuiteResult` JSON files:

```bash
conv-eval run \
  --dataset datasets/efficiency_bench_v1.json \
  --adapter simulated \
  --configs single_step,no_adversarial,full_convergence \
  --trials 3 \
  --out-dir out/
```

Run against the real `eff-research` CLI offline using `--corpus-json` and `EFF_AGENT_PROVIDER=mock`:

```bash
conv-eval run \
  --dataset datasets/efficiency_bench_v1.json \
  --adapter cli \
  --eff-research-bin /home/sugoi/Projects/efficiency-research-agent/.venv/bin/eff-research \
  --provider mock \
  --configs single_step,full_convergence \
  --trials 1 \
  --out-dir out_cli/
```

Replay pre-recorded `RunTrace` v1 JSON files from disk:

```bash
conv-eval run \
  --dataset datasets/efficiency_bench_v1.json \
  --adapter replay \
  --trace-dir path/to/traces \
  --configs full_convergence \
  --trials 1 \
  --out-dir out_replay/
```

### 2. Compare Baseline vs. Candidate Suites

Generate a side-by-side Markdown diff report and optional JSON diff artifact:

```bash
conv-eval compare \
  --baseline out/single_step.json \
  --candidate out/full_convergence.json \
  --out out/diff.md \
  --json-out out/diff.json
```

### 3. Calibrate an LLM Judge Against Human Labels

Compute Cohen's kappa, Spearman rank correlation, and mean absolute error:

```bash
conv-eval calibrate \
  --human path/to/human_labels.json \
  --judge path/to/judge_grades.json \
  --min-kappa 0.6 \
  --min-spearman 0.7 \
  --max-mae 0.15 \
  --out out/calibration.json
```

### 4. Enforce a CI Regression Gate

Compare baseline and candidate suite artifacts against explicit quality, grounding, and meta-efficiency thresholds:

```bash
conv-eval gate \
  --baseline out/single_step.json \
  --candidate out/full_convergence.json \
  --max-quality-drop 0.02 \
  --min-citation-faithfulness 0.95 \
  --min-claim-support 0.80 \
  --max-wasted-cycles 1.0 \
  --out out/gate_verdict.json \
  --report-out out/gate_report.md
```

### Deterministic CI Exit Codes

- `0`: Gate or calibration passed.
- `1`: Regression or calibration threshold failed.
- `2`: Missing file, malformed JSON, invalid schema, disjoint case IDs, or invalid CLI threshold/argument.

## Running Tests

The entire test suite runs offline with zero external network calls and zero API keys required.
The end-to-end CLI test invokes the real `eff-research` binary (defaulting to `/home/sugoi/Projects/efficiency-research-agent/.venv/bin/eff-research`, overridable via `EFF_RESEARCH_BIN`).

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```
