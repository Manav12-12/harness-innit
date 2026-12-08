# Convergence Eval Harness Engineering Guidelines

Read `docs/implementation-plan.md` carefully before implementing your assigned task.
Work strictly within your task's `owned_paths` and never modify protected files (`WORKFLOW.md`, `acceptance.json`, `plan.json`, `AGENTS.md`, `docs/implementation-plan.md`).
Run tests with `/home/sugoi/Projects/convergence-eval-harness/.venv/bin/python -m pytest -q` (with `PYTHONPATH=src` if not installed editable).
All tests MUST pass completely offline with zero external network calls and zero API keys required.
Ensure `tests/test_e2e_eff_research_cli.py` invokes the real `eff-research` CLI from `/home/sugoi/Projects/efficiency-research-agent/.venv/bin/eff-research` (overridable via `EFF_RESEARCH_BIN`) using `--corpus-json` and `EFF_AGENT_PROVIDER=mock`.
Keep code clean, typed, simple, and free of em dashes (use plain `-` instead).
