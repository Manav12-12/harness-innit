# harness-innit

`harness-innit` is an offline-capable AI evaluation and regression-gating harness built to benchmark [`Efficiency-infinite`](https://github.com/Manav12-12/Efficiency-infinite) (and any agent emitting `RunTrace` schema v1 artifacts) across verdict accuracy, citation faithfulness, passage-level claim support, SEO-trap resistance, paired constraint-flip sensitivity, and meta-convergence compute efficiency.
It runs reproducible multi-trial ablations (`single_step`, `no_adversarial`, `full_convergence`, trace replay, or the real `eff-research` CLI), plots quality-vs-token Pareto frontiers in zero-dependency SVG, calibrates LLM-as-a-judge rubrics against human labels, and enforces deterministic CI exit codes (`0`, `1`, `2`).

## How the Evaluation Pipeline Works

```mermaid
flowchart LR
    A[Versioned Dataset: 16 Cases] --> B[Adapter: simulated / real CLI / trace replay]
    B --> C[RunTrace v1 Artifacts]
    C --> D[Deterministic Grader: Citations, Claim Support, Traps, Constraint Flips]
    C --> E[Meta-Efficiency Grader: Stabilization Cycle, Wasted Cycles, Tokens, Pareto]
    C --> F[Calibrated Rubric Judge: pass@k, pass^k, Kappa, Spearman, MAE]
    D & E & F --> G[SuiteResult JSON + Markdown Report + Pareto SVG]
    G --> H[conv-eval gate: Exit 0 Pass / 1 Regression / 2 Invalid Input]
```

## Key Capabilities

- **Versioned benchmark dataset (`datasets/efficiency_bench_v1.json`)**: 16 curated engineering cases across `core`, `constraint_flip` (paired cases with disjoint expected winners), `seo_trap`, and `edge_case`, each carrying an offline `corpus_snapshot` so the entire suite runs deterministically with zero live internet calls.
- **Three pluggable execution adapters (`src/convergence_eval/runner.py`)**:
  - `simulated`: Offline ablation baseline modeling `single_step`, `no_adversarial`, and `full_convergence`.
  - `cli`: Invokes the real `Efficiency-infinite` (`eff-research`) CLI via `uv` against `--corpus-json` and grades real emitted `trace.json` v1 artifacts.
  - `replay`: Re-grades saved `RunTrace` v1 JSON files from disk without re-running the agent.
- **Strict deterministic grounding (`graders_deterministic.py`)**: Canonicalizes URLs for citation faithfulness, checks passage-level claim support (catching reversed relationships, unrelated sentence stitched claims, quantity/sign mismatches, and entity errors while accepting valid paraphrases), grades paired constraint flips, and computes retrieval metrics (`recall@k`, `MRR`, `NDCG@k`).
- **Meta-convergence efficiency (`graders_efficiency.py`)**: Measures `stabilization_cycle`, `wasted_cycles` (crediting cycles where `objections_resolved > 0` as useful compute rather than waste), `premature_stop`, `quality_per_1k_tokens`, and non-dominated Pareto frontiers across `(avg_quality, avg_tokens, avg_cycles)`.
- **Calibrated LLM-as-a-judge (`graders_judge.py`)**: Provider-agnostic judges (`openai`, `gemini`, `ollama`, `mock`) with Cohen's kappa, tie-aware Spearman rank correlation, MAE, and multi-trial reliability (`pass_rate`, `pass@k`, `pass^k`).
- **Regression diffs, Pareto SVGs & CI gate (`regression.py`, `report.py`, `cli.py`)**: Handles partial case overlap between baseline and candidate runs, renders self-contained Markdown reports and `pareto.svg` charts, and enforces deterministic exit codes (`0` pass, `1` regression/calibration failure, `2` invalid input).

## Quick Start (1 Minute)

### 1. Install with `uv`

Requirements: Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone git@github.com:Manav12-12/harness-innit.git
cd harness-innit
uv sync --locked
```

Optional standalone global CLI install (puts both `harness-innit` and `conv-eval` on your `PATH`):

```bash
uv tool install --editable .
```

### 2. Run an Instant Offline Ablation Benchmark

Compare `single_step`, `no_adversarial`, and `full_convergence` across all 16 cases (3 trials each) and generate `report.md`, `pareto.svg`, and suite JSONs in seconds:

```bash
uv run --locked harness-innit run \
  --adapter simulated \
  --configs single_step,no_adversarial,full_convergence \
  --trials 3 \
  --out-dir out/
```

### 3. Benchmark the Real `Efficiency-infinite` CLI

Clone [`Efficiency-infinite`](https://github.com/Manav12-12/Efficiency-infinite) next to `harness-innit` (or pass `--eff-research-project PATH` / `EFF_RESEARCH_PROJECT`):

```bash
uv run --locked harness-innit run \
  --adapter cli \
  --eff-research-project ../Efficiency-infinite \
  --provider mock \
  --configs single_step,full_convergence \
  --trials 1 \
  --out-dir out_cli/
```

### 4. Compare Suites, Calibrate Judges, and Run the CI Gate

```bash
# Side-by-side baseline vs candidate diff report
uv run --locked harness-innit compare \
  --baseline out/single_step.json \
  --candidate out/full_convergence.json \
  --out out/diff.md \
  --json-out out/diff.json

# CI regression gate (returns 0 on pass, 1 on regression, 2 on invalid input)
uv run --locked harness-innit gate \
  --baseline out/single_step.json \
  --candidate out/full_convergence.json \
  --max-quality-drop 0.02 \
  --min-citation-faithfulness 0.95 \
  --min-claim-support 0.80 \
  --max-wasted-cycles 1.0 \
  --out out/gate_verdict.json \
  --report-out out/gate_report.md

# Judge calibration against human labels
uv run --locked harness-innit calibrate \
  --human human_labels.json \
  --judge judge_grades.json \
  --min-kappa 0.6 \
  --min-spearman 0.7 \
  --max-mae 0.15 \
  --out out/calibration.json
```

## Meta-Convergence Metric Definitions

| Metric | Meaning |
| --- | --- |
| `stabilization_cycle` | First 1-indexed cycle from which `top_candidate_id` matches the final `winner_id` through the end of the run (`0` if never matched). |
| `wasted_cycles` | Trailing cycles strictly after `stabilization_cycle` where `ranking_flipped` is `False`, `new_candidates_added == 0`, `unknown_critical_cells` did not decrease, and `objections_resolved == 0`. |
| `premature_stop` | `True` when the final verdict is wrong and the agent stopped at `<= 1` cycle or stopped without an adversarial round while objections or unknown critical cells remained. |
| `quality_per_1k_tokens` | `(quality_score * 1000) / total_tokens`, guarded against division by zero. |
| `pass@k` vs. `pass^k` | Across `k` trials of a case, `pass@k` is `1.0` if at least one trial passed, while `pass^k` is `1.0` only if every single trial passed. |

## Deterministic Exit Codes

- `0`: Run, comparison, calibration, or CI gate passed.
- `1`: Regression threshold or judge calibration threshold failed.
- `2`: Missing file, malformed JSON, schema error, disjoint case IDs, or invalid CLI flag/threshold.

## Project Structure

```text
├── datasets/efficiency_bench_v1.json # 16 versioned offline benchmark cases
├── src/convergence_eval/
│   ├── cli.py                        # `harness-innit` / `conv-eval` CLI (`run`, `compare`, `calibrate`, `gate`)
│   ├── dataset.py                    # Strict dataset loader and paired constraint-flip invariant validator
│   ├── runner.py                     # SimulatedModeAdapter, EfficiencyAgentCLIAdapter, TraceReplayAdapter, EvalRunner
│   ├── graders_deterministic.py      # Citation faithfulness, passage-level claim support, trap & flip graders, IR metrics
│   ├── graders_efficiency.py         # Stabilization, wasted-cycle, token efficiency, and Pareto frontier math
│   ├── graders_judge.py              # Provider-agnostic rubric judges + Cohen's kappa, Spearman rho, MAE, pass@k/pass^k
│   ├── regression.py                 # Suite diffing (partial overlap safe) & exit-coded CI regression gate
│   ├── report.py                     # Self-contained Markdown reports & zero-dependency Pareto SVG generator
│   └── models.py                     # Typed dataclasses & JSON serialization
└── tests/                            # 200+ offline unit, grader, regression, report & real CLI E2E tests
```

## Running Tests

The entire test suite runs offline with zero API keys and automatically exercises the real sibling `Efficiency-infinite` CLI via `uv` (overridable with `EFF_RESEARCH_PROJECT` or `EFF_RESEARCH_BIN`):

```bash
uv run --locked pytest -q
```
