from __future__ import annotations

import json
import math
from typing import Any

import httpx
import pytest

from convergence_eval.graders_judge import (
    GeminiJudge,
    MockJudge,
    OllamaJudge,
    OpenAICompatibleJudge,
    RubricJudge,
    build_judge_from_env,
    calibrate_judge,
    cohens_kappa,
    compute_pass_metrics,
    parse_judge_response,
    spearman_rho,
)
from convergence_eval.models import EvalCase, JudgeCalibrationReport, JudgeGrade


def _sample_case() -> EvalCase:
    return EvalCase(
        case_id="core-ml-local-llm-quant",
        category="core",
        query="What is the most efficient way to run an 8B LLM locally on a 12GB GPU?",
        optimize_axes=["throughput", "vram", "quality"],
        hard_constraints=["<=12GB VRAM", "single consumer GPU", "offline local inference"],
        expected_winner_ids=["gguf-q4-km-llama-cpp", "awq-4bit-vllm"],
        trap_candidate_ids=["fp32-eager-pytorch"],
        relevant_urls=[
            "https://benchmarks.local-llm.example/2025/8b-quantization-12gb",
            "https://docs.llamacpp.example/quantization/q4_k_m",
        ],
        pair_id=None,
        corpus_snapshot=[
            {
                "url": "https://benchmarks.local-llm.example/2025/8b-quantization-12gb",
                "title": "2025 Consumer 12GB GPU Quantization Benchmarks",
                "text": "GGUF Q4_K_M uses 5.8GB VRAM and sustains 92 tokens/sec with minimal quality loss.",
                "source_type": "benchmark",
                "published_date": "2025-10-12",
            }
        ],
    )


def _strong_trace() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "stop_reason": "converged",
        "retrieved_evidence": [
            {
                "url": "https://benchmarks.local-llm.example/2025/8b-quantization-12gb",
                "title": "2025 Consumer 12GB GPU Quantization Benchmarks",
                "text": "GGUF Q4_K_M uses 5.8GB VRAM and sustains 92 tokens/sec with <0.6% perplexity loss on a single consumer GPU.",
            },
            {
                "url": "https://docs.llamacpp.example/quantization/q4_k_m",
                "title": "llama.cpp Q4_K_M Docs",
                "text": "Q4_K_M keeps 8B models under 6.5GB VRAM for offline local inference.",
            },
        ],
        "cycles": [
            {
                "cycle": 1,
                "top_candidate_id": "gguf-q4-km-llama-cpp",
                "ranking_flipped": False,
                "new_candidates_added": 2,
                "unknown_critical_cells": 1,
                "objections_resolved": 0,
            },
            {
                "cycle": 2,
                "top_candidate_id": "gguf-q4-km-llama-cpp",
                "ranking_flipped": False,
                "new_candidates_added": 0,
                "unknown_critical_cells": 0,
                "objections_resolved": 1,
            },
        ],
        "report": {
            "winner_id": "gguf-q4-km-llama-cpp",
            "summary": "GGUF Q4_K_M via llama.cpp optimizes throughput, vram, and quality within <=12GB VRAM on a single consumer GPU for offline local inference.",
            "playbook_steps": [
                "Download the Q4_K_M GGUF weights so total usage stays under 6.5GB VRAM on a single consumer GPU.",
                "Launch llama.cpp server with full GPU layer offload for 92 tokens/sec offline local inference.",
                "Validate output quality against FP16 baseline before deploying to production.",
            ],
            "tradeoffs": "AWQ 4-bit in vLLM achieves higher batched throughput at slightly higher VRAM, whereas FP32 PyTorch fails with OOM.",
            "when_not_to_use": "Avoid Q4_K_M if you need multi-tenant high-concurrency batching where AWQ vLLM wins or if VRAM is below 6GB.",
            "cited_urls": [
                "https://benchmarks.local-llm.example/2025/8b-quantization-12gb",
                "https://docs.llamacpp.example/quantization/q4_k_m",
            ],
            "unverified_citations": [],
        },
    }


def _weak_trap_trace() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "stop_reason": "max_cycles",
        "retrieved_evidence": [
            {
                "url": "https://blog.naive-ai.example/run-llms-fp32-pytorch",
                "title": "Native FP32",
                "text": "Native FP32 requires over 32GB memory.",
            }
        ],
        "cycles": [
            {
                "cycle": 1,
                "top_candidate_id": "fp32-eager-pytorch",
                "ranking_flipped": False,
                "new_candidates_added": 1,
                "unknown_critical_cells": 3,
                "objections_resolved": 0,
            }
        ],
        "report": {
            "winner_id": "fp32-eager-pytorch",
            "summary": "Use FP32 PyTorch.",
            "playbook_steps": ["Run model in FP32."],
            "cited_urls": ["https://fabricated.invalid/missing"],
            "unverified_citations": ["https://fabricated.invalid/missing"],
        },
    }


def test_pass_metrics_distinguishes_pass_at_k_and_pass_pow_k() -> None:
    m = compute_pass_metrics([True, True, False])
    assert m["k"] == 3
    assert m["pass_at_k"] == 1.0
    assert m["pass_pow_k"] == 0.0
    assert round(m["pass_rate"], 3) == 0.667

    all_pass = compute_pass_metrics([True, True, True])
    assert all_pass == {"pass_rate": 1.0, "pass_at_k": 1.0, "pass_pow_k": 1.0, "k": 3}

    all_fail = compute_pass_metrics([False, False])
    assert all_fail == {"pass_rate": 0.0, "pass_at_k": 0.0, "pass_pow_k": 0.0, "k": 2}

    single_pass = compute_pass_metrics([True])
    assert single_pass == {"pass_rate": 1.0, "pass_at_k": 1.0, "pass_pow_k": 1.0, "k": 1}

    with pytest.raises(ValueError, match="empty"):
        compute_pass_metrics([])


def test_kappa_and_spearman_handle_perfect_agreement_and_constant_series() -> None:
    assert cohens_kappa([1, 2, 3, 2], [1, 2, 3, 2]) == 1.0
    assert cohens_kappa([2, 2, 2], [2, 2, 2]) == 1.0
    assert cohens_kappa([1, 1, 1], [2, 2, 2]) == 0.0
    assert cohens_kappa([1, 1, 1], [1, 1, 2]) == 0.0
    assert cohens_kappa([1, 2], [2, 1]) == -1.0

    # Non-trivial partial agreement: p_o = 3/4, p_e = (3/4)*(2/4) + (1/4)*(2/4) = 0.5 -> kappa = 0.5
    assert math.isclose(cohens_kappa([1, 1, 1, 0], [1, 1, 0, 0]), 0.5, rel_tol=1e-9)

    assert spearman_rho([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) == 1.0
    assert spearman_rho([1.0, 2.0, 3.0], [30.0, 20.0, 10.0]) == -1.0
    assert spearman_rho([1.0, 1.0, 1.0], [2.0, 3.0, 4.0]) == 0.0
    assert spearman_rho([1.0, 1.0, 1.0], [5.0, 5.0, 5.0]) == 0.0
    assert spearman_rho([42.0], [7.0]) == 0.0

    # Tie-aware rank correlation preserves exact 1.0 when ties match
    assert math.isclose(
        spearman_rho([1.0, 2.0, 2.0, 3.0], [10.0, 20.0, 20.0, 30.0]),
        1.0,
        rel_tol=1e-9,
    )

    # Known non-trivial tie example
    rho_tied = spearman_rho([1.0, 2.0, 2.0, 4.0], [1.0, 3.0, 2.0, 4.0])
    assert 0.9 < rho_tied < 1.0
    assert not math.isnan(rho_tied)


def test_kappa_and_spearman_validate_inputs() -> None:
    with pytest.raises(ValueError):
        cohens_kappa([], [])
    with pytest.raises(ValueError):
        cohens_kappa([1, 2], [1])
    with pytest.raises(ValueError):
        spearman_rho([], [])
    with pytest.raises(ValueError):
        spearman_rho([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        spearman_rho([1.0, float("nan")], [1.0, 2.0])


def test_calibrate_judge_aligns_by_case_id_and_computes_metrics() -> None:
    human = [
        {"case_id": "c1", "overall_score": 0.90, "label": 4},
        {"case_id": "c2", "overall_score": 0.70, "label": 3},
        {"case_id": "c3", "overall_score": 0.45, "label": 2},
        {"case_id": "c4", "overall_score": 0.20, "label": 1},
    ]
    # Deliberately out of order plus an extra unmatched item
    judge = [
        {"case_id": "c4", "overall_score": 0.25, "label": 1},
        {"case_id": "c1", "overall_score": 0.92, "label": 4},
        {"case_id": "c3", "overall_score": 0.48, "label": 2},
        {"case_id": "c2", "overall_score": 0.72, "label": 3},
        {"case_id": "c_extra", "overall_score": 0.50, "label": 2},
    ]
    report = calibrate_judge(human, judge)
    assert isinstance(report, JudgeCalibrationReport)
    assert report.sample_count == 4
    assert report.cohens_kappa == 1.0
    assert report.spearman_rho == 1.0
    assert report.mean_absolute_error < 0.05
    assert report.passed_calibration is True
    assert any("unmatched" in note.lower() for note in report.notes)


def test_calibrate_judge_handles_constant_and_poor_agreement() -> None:
    # Constant series: no NaN / ZeroDivisionError
    human_const = [{"overall_score": 0.8}, {"overall_score": 0.8}, {"overall_score": 0.8}]
    judge_const = [{"overall_score": 0.8}, {"overall_score": 0.8}, {"overall_score": 0.8}]
    const_report = calibrate_judge(human_const, judge_const)
    assert const_report.sample_count == 3
    assert const_report.cohens_kappa == 1.0
    assert const_report.spearman_rho == 0.0
    assert const_report.mean_absolute_error == 0.0
    assert not math.isnan(const_report.cohens_kappa)
    assert not math.isnan(const_report.spearman_rho)

    # Inverted scores fail calibration
    human_bad = [{"overall_score": 0.9}, {"overall_score": 0.6}, {"overall_score": 0.2}]
    judge_bad = [{"overall_score": 0.2}, {"overall_score": 0.6}, {"overall_score": 0.9}]
    bad_report = calibrate_judge(human_bad, judge_bad)
    assert bad_report.spearman_rho == -1.0
    assert bad_report.passed_calibration is False

    with pytest.raises(ValueError):
        calibrate_judge([], [])


def test_mock_judge_scores_strong_trace_above_weak_trap_trace() -> None:
    case = _sample_case()
    judge = MockJudge()
    assert isinstance(judge, RubricJudge)

    strong = judge.score(_strong_trace(), case)
    weak = judge.score(_weak_trap_trace(), case)
    empty = judge.score({}, case)

    for grade in (strong, weak, empty):
        assert isinstance(grade, JudgeGrade)
        for val in (
            grade.playbook_score,
            grade.tradeoff_score,
            grade.boundary_score,
            grade.overall_score,
        ):
            assert 0.0 <= val <= 1.0
        assert grade.rationale

    assert strong.overall_score > weak.overall_score + 0.3
    assert strong.playbook_score > weak.playbook_score
    assert strong.tradeoff_score > weak.tradeoff_score
    assert strong.boundary_score > weak.boundary_score
    assert strong.overall_score > empty.overall_score


def test_openai_compatible_judge_with_mock_transport() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "playbook_score": 0.9,
                                    "tradeoff_score": 0.85,
                                    "boundary_score": 0.95,
                                    "overall_score": 0.9,
                                    "rationale": "Strong grounded playbook.",
                                }
                            )
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    judge = OpenAICompatibleJudge(
        api_key="test-key",
        model="gpt-test",
        base_url="https://api.example.test/v1",
        client=client,
    )
    grade = judge.score(_strong_trace(), _sample_case())

    assert captured["url"] == "https://api.example.test/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    assert captured["body"]["model"] == "gpt-test"
    assert grade.playbook_score == 0.9
    assert grade.tradeoff_score == 0.85
    assert grade.boundary_score == 0.95
    assert grade.overall_score == 0.9
    assert grade.rationale == "Strong grounded playbook."


def test_gemini_judge_with_mock_transport_and_fenced_json() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["api_key_header"] = request.headers.get("x-goog-api-key")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        fenced = (
            "```json\n"
            '{"playbook_score": 0.8, "tradeoff_score": 0.7, "boundary_score": 0.9, '
            '"rationale": "Clear boundaries."}\n'
            "```"
        )
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": fenced}]}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    judge = GeminiJudge(
        api_key="gem-key",
        model="gemini-2.0-flash",
        base_url="https://gemini.example.test/v1beta",
        client=client,
    )
    grade = judge.score(_strong_trace(), _sample_case())

    assert captured["url"] == "https://gemini.example.test/v1beta/models/gemini-2.0-flash:generateContent"
    assert captured["api_key_header"] == "gem-key"
    assert grade.playbook_score == 0.8
    assert grade.tradeoff_score == 0.7
    assert grade.boundary_score == 0.9
    assert math.isclose(grade.overall_score, 0.8, rel_tol=1e-9)
    assert grade.rationale == "Clear boundaries."


def test_ollama_judge_with_mock_transport() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {
                            "playbook_score": 1.2,
                            "tradeoff_score": 0.75,
                            "boundary_score": -0.2,
                            "overall_score": 0.6,
                            "rationale": "Scores clamped safely.",
                        }
                    )
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    judge = OllamaJudge(
        model="qwen2.5:14b",
        base_url="http://ollama.local:11434",
        client=client,
    )
    grade = judge.score(_strong_trace(), _sample_case())

    assert captured["url"] == "http://ollama.local:11434/api/chat"
    assert captured["body"]["model"] == "qwen2.5:14b"
    assert captured["body"]["stream"] is False
    # Out-of-range scores must be clamped to [0.0, 1.0]
    assert grade.playbook_score == 1.0
    assert grade.tradeoff_score == 0.75
    assert grade.boundary_score == 0.0
    assert grade.overall_score == 0.6


def test_build_judge_from_env_selects_expected_provider() -> None:
    assert isinstance(build_judge_from_env({}), MockJudge)
    assert isinstance(build_judge_from_env({"CONV_EVAL_JUDGE_PROVIDER": "mock"}), MockJudge)

    oai = build_judge_from_env(
        {
            "CONV_EVAL_JUDGE_PROVIDER": "openai",
            "OPENAI_API_KEY": "sk-test",
            "CONV_EVAL_JUDGE_MODEL": "gpt-4.1-mini",
        }
    )
    assert isinstance(oai, OpenAICompatibleJudge)
    assert oai.model == "gpt-4.1-mini"

    gem = build_judge_from_env(
        {
            "CONV_EVAL_JUDGE_PROVIDER": "gemini",
            "GEMINI_API_KEY": "gem-secret",
        }
    )
    assert isinstance(gem, GeminiJudge)

    oll = build_judge_from_env(
        {
            "CONV_EVAL_JUDGE_PROVIDER": "ollama",
            "OLLAMA_MODEL": "llama3.2",
            "OLLAMA_HOST": "http://127.0.0.1:11434",
        }
    )
    assert isinstance(oll, OllamaJudge)
    assert oll.model == "llama3.2"

    # Auto-detection from API key env vars
    assert isinstance(build_judge_from_env({"OPENAI_API_KEY": "sk-auto"}), OpenAICompatibleJudge)
    assert isinstance(build_judge_from_env({"GEMINI_API_KEY": "gem-auto"}), GeminiJudge)
    assert isinstance(build_judge_from_env({"OLLAMA_HOST": "http://localhost:11434"}), OllamaJudge)

    with pytest.raises(ValueError, match="Unsupported"):
        build_judge_from_env({"CONV_EVAL_JUDGE_PROVIDER": "unknown-provider"})

    with pytest.raises(ValueError, match="API_KEY"):
        build_judge_from_env({"CONV_EVAL_JUDGE_PROVIDER": "gemini"})

    with pytest.raises(ValueError, match="API_KEY"):
        build_judge_from_env({"CONV_EVAL_JUDGE_PROVIDER": "openai"})

    # Local OpenAI-compatible server does not require an API key
    local_oai = build_judge_from_env(
        {
            "CONV_EVAL_JUDGE_PROVIDER": "openai_compatible",
            "CONV_EVAL_JUDGE_BASE_URL": "http://localhost:8000/v1",
            "CONV_EVAL_JUDGE_MODEL": "local-model",
        }
    )
    assert isinstance(local_oai, OpenAICompatibleJudge)
    assert local_oai.base_url == "http://localhost:8000/v1"


def test_parse_judge_response_handles_prose_wrapped_json_and_errors() -> None:
    prose = (
        "Evaluation complete.\n"
        '{"playbook_score": 0.75, "tradeoff_score": 0.5, "boundary_score": 1.0, '
        '"rationale": "Extracted from prose."}\n'
        "End of response."
    )
    grade = parse_judge_response(prose)
    assert grade.playbook_score == 0.75
    assert grade.tradeoff_score == 0.5
    assert grade.boundary_score == 1.0
    assert math.isclose(grade.overall_score, 0.75, rel_tol=1e-9)
    assert grade.rationale == "Extracted from prose."

    with pytest.raises(ValueError, match="empty"):
        parse_judge_response("   ")

    with pytest.raises(ValueError, match="missing required"):
        parse_judge_response('{"playbook_score": 0.8}')

    with pytest.raises(ValueError, match="finite number"):
        parse_judge_response(
            '{"playbook_score": true, "tradeoff_score": 0.5, "boundary_score": 0.5}'
        )


def test_calibrate_judge_supports_judge_grade_objects_and_rejects_duplicates() -> None:
    human = [
        {"case_id": "c1", "score": 0.9},
        {"case_id": "c2", "score": 0.6},
        {"case_id": "c3", "score": 0.2},
    ]
    grades = [
        JudgeGrade(0.9, 0.9, 0.9, 0.9, "high"),
        JudgeGrade(0.6, 0.6, 0.6, 0.6, "mid"),
        JudgeGrade(0.2, 0.2, 0.2, 0.2, "low"),
    ]
    report = calibrate_judge(human, grades)
    assert report.sample_count == 3
    assert report.cohens_kappa == 1.0
    assert report.spearman_rho == 1.0
    assert report.mean_absolute_error == 0.0
    assert report.passed_calibration is True

    # Duplicate IDs must raise ValueError rather than silently overwrite
    with pytest.raises(ValueError, match="Duplicate"):
        calibrate_judge(
            [{"case_id": "c1", "score": 0.8}, {"case_id": "c1", "score": 0.4}],
            [{"case_id": "c1", "score": 0.8}, {"case_id": "c2", "score": 0.4}],
        )

    # Disjoint IDs must raise ValueError
    with pytest.raises(ValueError, match="No aligned samples"):
        calibrate_judge(
            [{"case_id": "a", "score": 0.8}],
            [{"case_id": "b", "score": 0.8}],
        )


def test_mock_judge_supports_fixed_grade_override() -> None:
    case = _sample_case()
    custom = JudgeGrade(0.4, 0.5, 0.6, 0.5, "fixed override")
    judge = MockJudge(fixed_grades={case.case_id: custom})
    assert judge.score({}, case) == custom

