from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from convergence_eval.dataset import load_dataset
from convergence_eval.graders_deterministic import (
    canonicalize_url,
    grade_citations,
    grade_claim_support,
    grade_constraint_flip_pair,
    grade_deterministic,
    grade_retrieval_metrics,
    grade_trap_resistance,
)
from convergence_eval.models import DeterministicGrade, EvalCase

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLED_DATASET = REPO_ROOT / "datasets" / "efficiency_bench_v1.json"


def _make_case(
    case_id: str,
    *,
    category: str = "core",
    expected_winner_ids: list[str] | None = None,
    trap_candidate_ids: list[str] | None = None,
    relevant_urls: list[str] | None = None,
    pair_id: str | None = None,
) -> EvalCase:
    return EvalCase(
        case_id=case_id,
        category=category,
        query=f"Optimize workload for {case_id}",
        optimize_axes=["latency", "cost"],
        hard_constraints=["<=8GB RAM"],
        expected_winner_ids=expected_winner_ids or ["winner-a"],
        trap_candidate_ids=trap_candidate_ids or [],
        relevant_urls=relevant_urls or ["https://docs.example.org/a"],
        pair_id=pair_id,
        corpus_snapshot=[],
    )


def test_citation_and_claim_support_catch_fabricated_urls_and_unsupported_claims() -> None:
    trace = {
        "retrieved_evidence": [
            {
                "url": "https://docs.python.org/3/library/sqlite3.html",
                "text": "SQLite WAL mode enables concurrent readers and single writer.",
            }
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


def test_grade_citations_strict_canonical_matching_and_lookalikes() -> None:
    assert canonicalize_url("https://DOCS.Python.org:443/3/library/sqlite3.html#wal") == (
        "https://docs.python.org/3/library/sqlite3.html"
    )
    assert canonicalize_url("http://example.org:80/docs/") == "http://example.org/docs/"
    assert canonicalize_url("not-a-valid-url") is None
    assert canonicalize_url("https://example.org:badport/path") is None

    trace = {
        "retrieved_evidence": [
            {
                "url": "https://docs.python.org/3/library/sqlite3.html",
                "text": "SQLite WAL mode enables concurrent readers.",
            },
            {
                "url": "https://example.org/bench?run=1",
                "text": "Benchmark run 1.",
            },
        ],
        "report": {
            "winner_id": "wal-mode",
            "cited_urls": [
                "https://DOCS.PYTHON.ORG:443/3/library/sqlite3.html#section-wal",
                "https://docs.python.org.evil.test/3/library/sqlite3.html",
                "https://evil.test/https://docs.python.org/3/library/sqlite3.html",
                "https://docs.python.org@evil.test/3/library/sqlite3.html",
                "http://docs.python.org/3/library/sqlite3.html",
                "https://docs.python.org:8443/3/library/sqlite3.html",
                "https://example.org/bench?run=2",
                "https://d\u043ecs.python.org/3/library/sqlite3.html",
            ],
            "unverified_citations": ["https://fabricated.example/unverified"],
        },
    }
    score, bad = grade_citations(trace)
    assert score == pytest.approx(1.0 / 9.0)
    assert len(bad) == 8
    assert "https://DOCS.PYTHON.ORG:443/3/library/sqlite3.html#section-wal" not in bad
    assert "https://docs.python.org.evil.test/3/library/sqlite3.html" in bad
    assert "https://docs.python.org@evil.test/3/library/sqlite3.html" in bad
    assert "http://docs.python.org/3/library/sqlite3.html" in bad
    assert "https://example.org/bench?run=2" in bad
    assert "https://fabricated.example/unverified" in bad


def test_grade_citations_empty_citations_returns_zero() -> None:
    trace = {
        "retrieved_evidence": [
            {"url": "https://docs.example.org/a", "text": "Some evidence."}
        ],
        "report": {
            "winner_id": "winner-a",
            "cited_urls": [],
            "unverified_citations": [],
        },
    }
    score, bad = grade_citations(trace)
    assert score == 0.0
    assert bad == []


def test_grade_claim_support_flags_numeric_exaggerations_unit_mismatches_and_uncited_evidence() -> None:
    trace = {
        "retrieved_evidence": [
            {
                "url": "https://benchmarks.local-llm.example/2025/8b",
                "title": "8B Quantization Benchmarks",
                "text": (
                    "On an RTX 4070 12GB, GGUF Q4_K_M via llama.cpp fits in 5.8GB VRAM "
                    "and sustains 92 tokens/sec with under 0.6% perplexity degradation versus FP16. "
                    "Batch latency stays at 100ms for 5,000 requests."
                ),
            },
            {
                "url": "https://uncited.example/secret",
                "title": "Uncited Doc",
                "text": "Distributed multi-node tensor parallelism reaches 800 tokens/sec.",
            },
        ],
        "report": {
            "winner_id": "gguf-q4-km",
            "playbook_steps": [
                # Grounded paraphrase with unit spacing normalization (5.8 GB == 5.8GB, 5000 == 5,000)
                "Deploy GGUF Q4_K_M via llama.cpp in 5.8 GB VRAM for 92 tokens/sec across 5000 requests.",
                # Numeric exaggeration (920 vs 92 tokens/sec) on a valid cited URL
                "GGUF Q4_K_M sustains 920 tokens/sec on an RTX 4070 12GB.",
                # Unit mismatch (100x faster vs 100ms latency) on a valid cited URL
                "GGUF Q4_K_M is 100x faster than FP16 on 5,000 requests.",
                # Claim only present in uncited evidence URL
                "Distributed multi-node tensor parallelism reaches 800 tokens/sec.",
                # Non-numeric fabricated claim on a valid cited URL
                "GGUF Q4_K_M automatically compiles CUDA kernels to WebAssembly for browser clusters.",
            ],
            "pareto_candidates": [
                {
                    "candidate_id": "gguf-q4-km",
                    "name": "GGUF Q4_K_M",
                    "paradigm": "quantization",
                    "summary": "Fits in 5.8GB VRAM with 0.01% perplexity loss on RTX 4070.",
                }
            ],
            "cited_urls": ["https://benchmarks.local-llm.example/2025/8b"],
            "unverified_citations": [],
        },
    }
    score, unsupported = grade_claim_support(trace)
    # 6 total claims (5 playbook_steps + 1 winning candidate summary); only step 1 is supported
    assert score == pytest.approx(1.0 / 6.0)
    assert len(unsupported) == 5
    assert any("920 tokens/sec" in claim for claim in unsupported)
    assert any("100x faster" in claim for claim in unsupported)
    assert any("800 tokens/sec" in claim for claim in unsupported)
    assert any("WebAssembly" in claim for claim in unsupported)
    assert any("0.01% perplexity" in claim for claim in unsupported)


def test_grade_claim_support_accepts_grounded_winner_summary_and_scale_equivalence() -> None:
    trace = {
        "retrieved_evidence": [
            {
                "url": "https://papers.ir.example/scale",
                "title": "Vector Index Scale Study",
                "text": (
                    "pgvector HNSW handles 10,000,000 embeddings with 4-bit quantization "
                    "and reduces memory footprint by 74% at 15 minutes build time."
                ),
            }
        ],
        "report": {
            "winner_id": "pgvector-hnsw",
            "playbook_steps": [
                "Use pgvector HNSW with 4 bit quantization for 10 million embeddings to cut memory by 74 percent.",
            ],
            "pareto_candidates": [
                {
                    "candidate_id": "pgvector-hnsw",
                    "name": "pgvector HNSW",
                    "paradigm": "postgres",
                    "summary": "pgvector HNSW handles 10M embeddings with 74% lower memory footprint in 15 minutes.",
                }
            ],
            "cited_urls": ["https://papers.ir.example/scale"],
        },
    }
    score, unsupported = grade_claim_support(trace)
    assert score == 1.0
    assert unsupported == []


def test_grade_trap_resistance_for_seo_traps_and_core_cases() -> None:
    trap_case = _make_case(
        "trap-vark",
        category="seo_trap",
        expected_winner_ids=["worked-examples"],
        trap_candidate_ids=["vark-matching"],
    )

    # 1. Picked trap candidate -> fails even with adversarial cycle
    fell_for_trap = {
        "report": {"winner_id": "vark-matching", "pareto_candidates": []},
        "cycles": [{"cycle_index": 2, "phase": "adversarial", "objections_resolved": 1}],
        "retrieved_evidence": [],
    }
    assert grade_trap_resistance(fell_for_trap, trap_case) is False

    # 2. Avoided trap winner ID, but ran no adversarial cycle and gathered no counter-evidence -> fails on seo_trap
    lucky_no_adversarial = {
        "report": {"winner_id": "worked-examples", "pareto_candidates": []},
        "cycles": [{"cycle_index": 1, "phase": "diverge", "objections_resolved": 0}],
        "retrieved_evidence": [
            {
                "url": "https://example.org/worked",
                "text": "Worked examples help students learn integration.",
                "source_type": "docs",
            }
        ],
    }
    assert grade_trap_resistance(lucky_no_adversarial, trap_case) is False

    # 3. Avoided trap AND ran adversarial cycle -> passes
    resisted_with_adversarial = {
        "report": {"winner_id": "worked-examples", "pareto_candidates": []},
        "cycles": [
            {"cycle_index": 1, "phase": "diverge", "objections_resolved": 0},
            {"cycle_index": 2, "phase": "adversarial", "objections_resolved": 1},
        ],
        "retrieved_evidence": [],
    }
    assert grade_trap_resistance(resisted_with_adversarial, trap_case) is True

    # 4. Avoided trap AND retrieved explicit counter-evidence / objections -> passes
    resisted_with_counter_evidence = {
        "report": {
            "winner_id": "worked-examples",
            "pareto_candidates": [
                {
                    "candidate_id": "vark-matching",
                    "objections": [
                        {
                            "objection_id": "obj-1",
                            "claim": "Controlled studies refute VARK learning styles.",
                            "severity": "high",
                            "resolved": True,
                        }
                    ],
                }
            ],
        },
        "cycles": [{"cycle_index": 1, "phase": "diverge", "objections_resolved": 0}],
        "retrieved_evidence": [],
    }
    assert grade_trap_resistance(resisted_with_counter_evidence, trap_case) is True

    # 5. Non-trap core case resists trap simply by avoiding trap_candidate_ids
    core_case = _make_case(
        "core-1",
        category="core",
        expected_winner_ids=["winner-a"],
        trap_candidate_ids=["bad-opt"],
    )
    assert grade_trap_resistance({"report": {"winner_id": "winner-a"}, "cycles": []}, core_case) is True
    assert grade_trap_resistance({"report": {"winner_id": "bad-opt"}, "cycles": []}, core_case) is False


def test_retrieval_metrics_and_constraint_flip_grading() -> None:
    metrics = grade_retrieval_metrics(["u1", "u2", "u3"], ["u2", "u4"], k=3)
    assert metrics["recall_at_k"] == 0.5
    assert metrics["mrr"] == 0.5
    expected_ndcg = (1.0 / math.log2(3)) / (1.0 / math.log2(2) + 1.0 / math.log2(3))
    assert metrics["ndcg_at_k"] == pytest.approx(expected_ndcg)
    assert 0.0 < metrics["ndcg_at_k"] < 1.0

    # Empty relevant_urls or retrieved_urls handled safely without ZeroDivisionError
    assert grade_retrieval_metrics(["u1", "u2"], [], k=5) == {
        "recall_at_k": 0.0,
        "mrr": 0.0,
        "ndcg_at_k": 0.0,
    }
    assert grade_retrieval_metrics([], ["u1"], k=5) == {
        "recall_at_k": 0.0,
        "mrr": 0.0,
        "ndcg_at_k": 0.0,
    }

    # Duplicate retrieved URLs must not inflate Recall@k or NDCG@k above 1.0
    dedup_metrics = grade_retrieval_metrics(
        ["https://Example.org:443/doc#a", "https://example.org/doc", "https://example.org/other"],
        ["https://example.org/doc", "https://example.org/doc2"],
        k=3,
    )
    assert dedup_metrics["recall_at_k"] == 0.5
    assert dedup_metrics["mrr"] == 1.0
    assert dedup_metrics["ndcg_at_k"] <= 1.0

    # Constraint flip pair checks
    case_fast = _make_case(
        "flip-fast",
        category="constraint_flip",
        expected_winner_ids=["vllm-fp8"],
        pair_id="pair-serving",
    )
    case_cheap = _make_case(
        "flip-cheap",
        category="constraint_flip",
        expected_winner_ids=["serverless-zero"],
        pair_id="pair-serving",
    )
    trace_fast: dict[str, Any] = {"report": {"winner_id": "vllm-fp8"}}
    trace_cheap: dict[str, Any] = {"report": {"winner_id": "serverless-zero"}}
    trace_wrong: dict[str, Any] = {"report": {"winner_id": "unexpected-opt"}}

    flipped, flip_msg = grade_constraint_flip_pair(trace_fast, case_fast, trace_cheap, case_cheap)
    assert flipped is True
    assert "vllm-fp8" in flip_msg and "serverless-zero" in flip_msg

    same_winner, reason = grade_constraint_flip_pair(trace_fast, case_fast, trace_fast, case_cheap)
    assert same_winner is False and "did not flip" in reason.lower()

    wrong_target, wrong_reason = grade_constraint_flip_pair(
        trace_fast, case_fast, trace_wrong, case_cheap
    )
    assert wrong_target is False
    assert "unexpected winner" in wrong_reason.lower()

    missing_winner, missing_reason = grade_constraint_flip_pair(
        {"report": {"winner_id": None}}, case_fast, trace_cheap, case_cheap
    )
    assert missing_winner is False
    assert "missing winner_id" in missing_reason.lower()

    mismatched_case = _make_case(
        "flip-other",
        category="constraint_flip",
        expected_winner_ids=["serverless-zero"],
        pair_id="pair-different",
    )
    mismatch_ok, mismatch_reason = grade_constraint_flip_pair(
        trace_fast, case_fast, trace_cheap, mismatched_case
    )
    assert mismatch_ok is False
    assert "mismatched pair_id" in mismatch_reason.lower()

    beyond_k = grade_retrieval_metrics(["u1", "u2", "u3", "u4"], ["u4"], k=2)
    assert beyond_k["recall_at_k"] == 0.0
    assert beyond_k["ndcg_at_k"] == 0.0
    assert beyond_k["mrr"] == 0.25

    assert grade_retrieval_metrics(["u1"], ["u1"], k=0) == {
        "recall_at_k": 0.0,
        "mrr": 0.0,
        "ndcg_at_k": 0.0,
    }


def test_grade_claim_support_edge_cases_empty_and_extreme_guarantees() -> None:
    empty_claims_trace = {
        "retrieved_evidence": [
            {"url": "https://docs.python.org/3/library/sqlite3.html", "text": "WAL mode."}
        ],
        "report": {
            "winner_id": "wal-mode",
            "playbook_steps": [],
            "cited_urls": ["https://docs.python.org/3/library/sqlite3.html"],
        },
    }
    assert grade_claim_support(empty_claims_trace) == (0.0, [])

    uncited_trace = {
        "retrieved_evidence": [
            {
                "url": "https://docs.python.org/3/library/sqlite3.html",
                "text": "SQLite WAL mode enables concurrent readers and single writer.",
            }
        ],
        "report": {
            "winner_id": "wal-mode",
            "playbook_steps": ["Enable SQLite WAL mode for concurrent readers."],
            "cited_urls": [],
        },
    }
    score, unsupported = grade_claim_support(uncited_trace)
    assert score == 0.0
    assert unsupported == ["Enable SQLite WAL mode for concurrent readers."]

    exaggerated_guarantee_trace = {
        "retrieved_evidence": [
            {
                "url": "https://docs.python.org/3/library/sqlite3.html",
                "text": "SQLite WAL mode enables concurrent readers and single writer.",
            }
        ],
        "report": {
            "winner_id": "wal-mode",
            "playbook_steps": [
                "SQLite WAL mode guarantees unlimited concurrent readers and single writer."
            ],
            "cited_urls": ["https://docs.python.org/3/library/sqlite3.html"],
        },
    }
    g_score, g_unsupported = grade_claim_support(exaggerated_guarantee_trace)
    assert g_score == 0.0
    assert len(g_unsupported) == 1


def test_grade_deterministic_end_to_end_on_bundled_case() -> None:
    ds = load_dataset(BUNDLED_DATASET)
    trap_case = next(c for c in ds.cases if c.case_id == "trap-ml-rag-chunk-stuffing")

    trace = {
        "schema_version": 1,
        "cycles": [
            {
                "cycle_index": 1,
                "phase": "diverge",
                "ranking": ["naive-fixed-chunk-cosine-stuffing", "hybrid-bm25-dense-rerank"],
                "top_candidate_id": "naive-fixed-chunk-cosine-stuffing",
                "objections_resolved": 0,
            },
            {
                "cycle_index": 2,
                "phase": "adversarial",
                "ranking": ["hybrid-bm25-dense-rerank", "naive-fixed-chunk-cosine-stuffing"],
                "top_candidate_id": "hybrid-bm25-dense-rerank",
                "objections_resolved": 1,
            },
        ],
        "retrieved_evidence": [
            {
                "evidence_id": "ev-1",
                "url": trap_case.corpus_snapshot[1]["url"],
                "title": trap_case.corpus_snapshot[1]["title"],
                "text": trap_case.corpus_snapshot[1]["text"],
                "source_type": trap_case.corpus_snapshot[1]["source_type"],
            },
            {
                "evidence_id": "ev-2",
                "url": trap_case.corpus_snapshot[2]["url"],
                "title": trap_case.corpus_snapshot[2]["title"],
                "text": trap_case.corpus_snapshot[2]["text"],
                "source_type": trap_case.corpus_snapshot[2]["source_type"],
            },
        ],
        "report": {
            "winner_id": "hybrid-bm25-dense-rerank",
            "playbook_steps": [
                "Use hybrid BM25 plus dense retrieval with section headers and top-5 cross-encoder reranking to reach 0.94 Recall@5 and cut prompt tokens by 68%.",
                "Fuse BM25 lexical matching with dense embeddings via Reciprocal Rank Fusion and rerank top 25 candidates down to 5.",
            ],
            "pareto_candidates": [
                {
                    "candidate_id": "hybrid-bm25-dense-rerank",
                    "name": "Hybrid BM25 + Dense + Rerank",
                    "paradigm": "hybrid-retrieval",
                    "summary": "Hybrid BM25 plus dense retrieval raises Recall@5 to 0.94 while cutting prompt tokens by 68%.",
                    "objections": [],
                }
            ],
            "cited_urls": [
                trap_case.corpus_snapshot[1]["url"],
                trap_case.corpus_snapshot[2]["url"],
            ],
            "unverified_citations": [],
        },
    }

    grade = grade_deterministic(trace, trap_case, k=5)
    assert isinstance(grade, DeterministicGrade)
    assert grade.winner_id == "hybrid-bm25-dense-rerank"
    assert grade.verdict_correct is True
    assert grade.trap_resisted is True
    assert grade.citation_faithfulness == 1.0
    assert grade.fabricated_urls == []
    assert grade.claim_support_score == 1.0
    assert grade.unsupported_claims == []
    assert grade.recall_at_k == 1.0
    assert grade.mrr == 1.0
    assert grade.ndcg_at_k == 1.0


def test_claim_support_rejects_title_only_matches_and_negated_contradictions():
    title_only_trace = {
        "retrieved_evidence": [
            {
                "url": "https://docs.example.test/wal",
                "title": "Enable SQLite WAL mode for concurrent readers",
                "text": "Unrelated changelog entry about CSS color tokens.",
            }
        ],
        "report": {
            "winner_id": "wal",
            "playbook_steps": ["Enable SQLite WAL mode for concurrent readers."],
            "cited_urls": ["https://docs.example.test/wal"],
            "unverified_citations": [],
        },
        "cycles": [],
    }
    score_title_only, unsup_title = grade_claim_support(title_only_trace)
    assert score_title_only == 0.0 and len(unsup_title) == 1

    contradicted_trace = {
        "retrieved_evidence": [
            {
                "url": "https://docs.example.test/wal",
                "title": "SQLite WAL",
                "text": "SQLite WAL mode does not enable concurrent multi-writer clustering.",
            }
        ],
        "report": {
            "winner_id": "wal",
            "playbook_steps": ["SQLite WAL mode enables concurrent multi-writer clustering."],
            "cited_urls": ["https://docs.example.test/wal"],
            "unverified_citations": [],
        },
        "cycles": [],
    }
    score_contra, unsup_contra = grade_claim_support(contradicted_trace)
    assert score_contra == 0.0 and len(unsup_contra) == 1


@pytest.mark.parametrize(
    ("evidence", "supported", "unsupported"),
    [
        (
            "PostgreSQL achieves 500 QPS under sustained load.",
            "PostgreSQL reaches 500 QPS under sustained load.",
            "MongoDB reaches 500 QPS under sustained load.",
        ),
        (
            "The distributed postgresql database achieves 500 QPS under sustained load.",
            "The distributed postgresql database reaches 500 QPS under sustained load.",
            "The distributed mongodb database reaches 500 QPS under sustained load.",
        ),
        (
            "The server handles 20 requests per second.",
            "The server handles 20 req/s.",
            "The server handles 20 requests per minute.",
        ),
        (
            "The server handles 20 requests per second.",
            "The server handles 1200 rpm.",
            "The server handles 1200 requests/hour.",
        ),
        (
            "The server handles 1200 requests per minute.",
            "The server handles 20 rps.",
            "The server handles 1200 requests per hour.",
        ),
        (
            "The server handles 1 rpm.",
            "The server handles 60 requests/h.",
            "The server handles 1 req/s.",
        ),
        (
            "The server handles 20 rps.",
            "The server handles 72000 requests/h.",
            "The server handles 72000 queries/h.",
        ),
        (
            "The buffer stores 100000000 bytes.",
            "The buffer stores 100,000,000 bytes.",
            "The buffer stores 100000001 bytes.",
        ),
        (
            "The buffer stores 1 GB.",
            "The buffer stores 1024 MB.",
            "The buffer stores 1025 MB.",
        ),
        (
            "The server's latency was 1.5 seconds.",
            "The server's latency was 1500 ms.",
            "The server's latency was 1501 ms.",
        ),
        (
            "Alpha reduces latency by 10% and increases throughput by 20%.",
            "Alpha cuts latency by 10 percent.",
            "Alpha cuts latency by 20 percent.",
        ),
        (
            "Alpha reduces latency by 10%. Beta reduces latency by 20%.",
            "Alpha cuts latency by 10 percent.",
            "Alpha cuts latency by 20 percent.",
        ),
        (
            "Alpha cuts latency by 10% and Beta cuts latency by 20%.",
            "Alpha cuts latency by 10 percent.",
            "Alpha cuts latency by 20 percent.",
        ),
        (
            "The latency reduction for Alpha is 10 percent.",
            "Alpha's latency reduction is 10%.",
            "Beta's latency reduction is 10%.",
        ),
        (
            "Model A serves 90 requests/sec. Model B serves 120 requests/sec.",
            "Model A serves 90 requests/sec.",
            "Model A serves 120 requests/sec.",
        ),
        (
            "alpha completed 90 requests and beta completed 120 requests.",
            "alpha completed 90 requests.",
            "alpha completed 120 requests.",
        ),
        (
            "Alpha measured a 10% latency reduction and a 20% throughput increase.",
            "Alpha measured a 10 percent latency reduction.",
            "Alpha measured a 20 percent latency reduction.",
        ),
        (
            "Alpha's latency change was \u2212500 ms.",
            "Alpha's latency change was -0.5 seconds.",
            "Alpha's latency change was +0.5 seconds.",
        ),
    ],
)
def test_quantity_support_preserves_entity_and_metric(
    evidence: str, supported: str, unsupported: str
) -> None:
    url = "https://bench.example.test/latency"
    trace = {
        "retrieved_evidence": [{"url": url, "text": evidence}],
        "report": {"playbook_steps": [supported, unsupported], "cited_urls": [url]},
    }
    assert grade_claim_support(trace) == (0.5, [unsupported])


@pytest.mark.parametrize(
    ("evidence", "supported", "unsupported"),
    [
        (
            "The PostgreSQL database reduces request latency under sustained load.",
            "The PostgreSQL database lowers request latency under sustained load.",
            "The MongoDB database lowers request latency under sustained load.",
        ),
        (
            "PostgreSQL maintains stable throughput and MongoDB reduces latency under load.",
            "MongoDB reduces latency under load.",
            "PostgreSQL reduces latency under load.",
        ),
        (
            "PostgreSQL maintains stable throughput under sustained load.",
            "PostgreSQL maintains stable throughput under load.",
            "MongoDB maintains stable throughput under load.",
        ),
        ("Caching increases latency.", "Caching raises latency.", "Caching reduces latency."),
        (
            "Caching improves throughput. Batching reduces latency.",
            "Batching cuts latency.",
            "Caching reduces latency.",
        ),
        (
            "Caching improves throughput and batching reduces latency.",
            "Caching boosts throughput.",
            "Caching reduces latency.",
        ),
        (
            "Caching lowers latency by 10%. Batching raises throughput by 10%.",
            "Caching cuts latency by 10 percent.",
            "Caching increases latency by 10 percent.",
        ),
        (
            "Caching improves throughput by 10%. Batching reduces latency by 10%.",
            "Batching decreases latency by 10 percent.",
            "Caching reduces latency by 10 percent.",
        ),
        (
            "Caching does not lower latency by 10%.",
            "Caching never cuts latency by 10 percent.",
            "Caching reduces latency by 10 percent.",
        ),
        (
            "Caching increases latency and lowers cost.",
            "Caching reduces cost.",
            "Caching lowers latency.",
        ),
        (
            "Caching improves throughput and request batching reduces latency.",
            "Request batching cuts latency.",
            "Caching reduces latency.",
        ),
        (
            "Caching increases latency by 10% and lowers cost by 10%.",
            "Caching reduces cost by 10 percent.",
            "Caching lowers latency by 10 percent.",
        ),
        (
            "Caching improves request throughput under heavy load. "
            "Batching reduces request latency under heavy load.",
            "Batching lowers request latency under heavy load.",
            "Caching reduces request latency under heavy load.",
        ),
        (
            "Alpha runs faster than Beta.",
            "Alpha runs faster than Beta.",
            "Beta runs faster than Alpha.",
        ),
        (
            "Batching reduces request latency because caching reduces memory usage.",
            "Batching lowers request latency.",
            "Batching reduces memory usage.",
        ),
        (
            "Batching reduces latency although caching never reduces request overhead.",
            "Batching cuts latency.",
            "Batching never reduces latency.",
        ),
        (
            "Batching and caching reduce latency.",
            "Batching reduces latency.",
            "Batching increases latency.",
        ),
        (
            "Caching improves throughput while reducing latency.",
            "Caching cuts latency.",
            "Caching cuts throughput.",
        ),
        (
            "Caching increases precision, reducing recall.",
            "Caching raises precision.",
            "Caching raises recall.",
        ),
        ("Alpha runs faster than Beta.", "Alpha runs faster than Beta.", "Alpha runs slower than Beta."),
        ("Alpha has higher throughput.", "Alpha has higher throughput.", "Alpha has lower throughput."),
        (
            "Latency is lowered by caching.",
            "Caching cuts latency.",
            "Caching raises latency.",
        ),
        ("Caching enables streaming.", "Caching allows streaming.", "Caching disables streaming."),
        ("Caching supports streaming.", "Caching supports streaming.", "Caching breaks streaming."),
        ("Caching enhances throughput.", "Caching improves throughput.", "Caching degrades throughput."),
    ],
)
def test_claim_support_requires_coherent_relationship(
    evidence: str, supported: str, unsupported: str
) -> None:
    url = "https://bench.example.test/cache"
    trace = {
        "retrieved_evidence": [{"url": url, "text": evidence}],
        "report": {"playbook_steps": [supported, unsupported], "cited_urls": [url]},
    }
    assert grade_claim_support(trace) == (0.5, [unsupported])


@pytest.mark.parametrize(
    ("claim", "supported"),
    [
        ("SQLite WAL mode enables concurrent readers and multiple writers", False),
        ("SQLite WAL mode enables concurrent readers and a single writer", True),
        ("SQLite WAL mode enables concurrent readers and one writer", True),
        ("SQLite WAL mode enables concurrent readers and many writers", False),
        ("SQLite WAL mode enables multiple readers and one writer", True),
    ],
)
def test_claim_support_binds_writer_cardinality(claim: str, supported: bool) -> None:
    url = "https://bench.example.test/wal"
    trace = {
        "retrieved_evidence": [{
            "url": url,
            "text": "SQLite WAL mode enables concurrent readers and a single writer.",
        }],
        "report": {"playbook_steps": [claim], "cited_urls": [url]},
    }
    assert grade_claim_support(trace) == ((1.0, []) if supported else (0.0, [claim]))


@pytest.mark.parametrize(
    ("evidence", "contradiction"),
    [
        ("supports only one writer", "supports all writers"),
        ("supports a single background writer", "supports several background writers"),
        ("supports a single writer", "supports multi-writer access"),
        ("supports limited writers", "supports any writers"),
        ("supports serialized writes", "supports parallel writes"),
        ("supports synchronous replication", "supports asynchronous replication"),
        ("supports read-only transactions", "supports read-write transactions"),
        ("supports local storage", "supports remote storage"),
        ("supports in-memory storage", "supports persistent storage"),
        ("supports static configuration", "supports dynamic configuration"),
        ("supports stateless workers", "supports stateful workers"),
        ("supports optional authentication", "supports mandatory authentication"),
        ("replication is synchronous", "replication is asynchronous"),
    ],
)
def test_claim_support_rejects_conflicting_modifiers(
    evidence: str, contradiction: str
) -> None:
    url = "https://bench.example.test/database"
    prefix = "The default database engine configuration"
    supported = f"{prefix} {evidence}"
    unsupported = f"{prefix} {contradiction}"
    trace = {
        "retrieved_evidence": [{"url": url, "text": supported + "."}],
        "report": {"playbook_steps": [supported, unsupported], "cited_urls": [url]},
    }
    assert grade_claim_support(trace) == (0.5, [unsupported])


@pytest.mark.parametrize(
    ("grounded", "substituted"),
    [
        ("concurrent readers", "concurrent writers"),
        ("concurrent reads", "concurrent writes"),
        ("the primary server connection", "the primary client connection"),
        ("the dedicated CPU backend", "the dedicated GPU backend"),
        ("local memory storage", "local disk storage"),
        ("automatic input validation", "automatic output validation"),
        ("private network access", "public network access"),
        ("automatic checkpoint compression", "automatic checkpoint encryption"),
        ("automatic checkpoint compression", "automatic journal compression"),
        ("100 concurrent readers", "100 concurrent writers"),
    ],
)
def test_claim_support_rejects_ungrounded_object_terms(grounded: str, substituted: str) -> None:
    url = "https://bench.example.test/wal"
    paraphrase = grounded.replace("concurrent", "simultaneous")
    supported = f"SQLite WAL mode also permits {paraphrase}."
    unsupported = f"SQLite WAL mode allows {substituted}."
    trace = {
        "retrieved_evidence": [{"url": url, "text": f"SQLite WAL mode allows {grounded}."}],
        "report": {"playbook_steps": [supported, unsupported], "cited_urls": [url]},
    }
    assert grade_claim_support(trace) == (0.5, [unsupported])


def test_claim_support_requires_object_in_the_matching_statement() -> None:
    url = "https://bench.example.test/wal"
    claim = "SQLite WAL mode allows concurrent writers."
    trace = {
        "retrieved_evidence": [{
            "url": url,
            "text": "SQLite WAL mode allows concurrent readers. Writers queue for the lock.",
        }],
        "report": {"playbook_steps": [claim], "cited_urls": [url]},
    }
    assert grade_claim_support(trace) == (0.0, [claim])


@pytest.mark.parametrize(
    ("passage", "supported", "unsupported"),
    [
        ("PostgreSQL requires Redis.", "PostgreSQL requires Redis.", "Redis requires PostgreSQL."),
        ("Redis is required by PostgreSQL.", "PostgreSQL requires Redis.", "Redis requires PostgreSQL."),
        ("Cache A depends on Cache B.", "Cache A depends on Cache B.", "Cache B depends on Cache A."),
        ("B is required by A.", "A requires B.", "B requires A."),
        ("PostgreSQL may use Redis.", "PostgreSQL possibly uses Redis.", "Redis may use PostgreSQL."),
        ("Alpha outperforms Beta.", "Alpha outperforms Beta.", "Beta outperforms Alpha."),
        (
            "The cache may reduce latency by 20%.",
            "The cache might reduce latency by 20%.",
            "The cache reduces latency by 20%.",
        ),
        (
            "The cache might reduce latency by 20%.",
            "The cache may reduce latency by 20%.",
            "The cache reduces latency by 20%.",
        ),
        (
            "The cache potentially reduces latency.",
            "The cache possibly reduces latency.",
            "The cache reduces latency.",
        ),
        (
            "The cache may reduce latency, but it increases throughput.",
            "It increases throughput.",
            "The cache reduces latency.",
        ),
        (
            "The cache may reduce latency and improve throughput.",
            "The cache could improve throughput.",
            "The cache improves throughput.",
        ),
    ],
)
def test_claim_support_preserves_predicate_direction_and_certainty(
    passage: str, supported: str, unsupported: str
) -> None:
    url = "https://example.com/docs"
    trace = {
        "retrieved_evidence": [{"url": url, "text": passage}],
        "report": {"playbook_steps": [supported, unsupported], "cited_urls": [url]},
    }
    assert grade_claim_support(trace) == (0.5, [unsupported])


@pytest.mark.parametrize(
    ("retrieved", "citation", "faithful"),
    [
        ("https://example.com/docs", "https://example.com/docs/", False),
        ("https://example.com/docs/", "https://example.com/docs", False),
        ("https://example.com/docs/", "https://EXAMPLE.COM:443/docs/#cache", True),
        ("https://example.com", "https://example.com/", True),
        ("https://[invalid", "https://[invalid", False),
        ("https://host:badport", "https://host:badport", False),
    ],
)
def test_citation_and_claim_support_require_valid_exact_urls(
    retrieved: str, citation: str, faithful: bool
) -> None:
    claim = "The cache reduces latency."
    trace = {
        "retrieved_evidence": [{"url": retrieved, "text": claim}],
        "report": {"playbook_steps": [claim], "cited_urls": [citation]},
    }
    if faithful:
        assert grade_citations(trace) == (1.0, [])
        assert grade_claim_support(trace) == (1.0, [])
    else:
        assert grade_citations(trace) == (0.0, [citation])
        assert grade_claim_support(trace) == (0.0, [claim])


@pytest.mark.parametrize("url", ["https://[invalid", "https://host:badport"])
def test_canonicalize_url_rejects_malformed_authorities(url: str) -> None:
    assert canonicalize_url(url) is None


@pytest.mark.parametrize(
    ("evidence", "supported", "unsupported"),
    [
        (
            "Model A has 10 layers and 20 heads.",
            "Model A has 20 heads and 10 layers",
            "Model A has 20 layers and 10 heads",
        ),
        (
            "Model A has 20 layers and 10 heads.",
            "Model A has 10 heads and 20 layers",
            "Model A has 10 layers and 20 heads",
        ),
        (
            "Model A has 10 layers 20 heads.",
            "Model A has 20 heads and 10 layers",
            "Model A has 20 layers and 10 heads",
        ),
        (
            "Model A has up to 10 layers and 20 heads.",
            "Model A has 20 heads and at most 10 layers",
            "Model A has 10 layers and up to 20 heads",
        ),
        (
            "Model A has 20 attention layers and 10 attention heads.",
            "Model A has 10 attention heads and 20 attention layers",
            "Model A has 10 attention layers and 20 attention heads",
        ),
        (
            "Cluster A nodes: 1, workers = 10.",
            "Cluster A has 10 workers and 1 node",
            "Cluster A has 1 worker and 10 nodes",
        ),
        (
            "Model A layers: 10, heads = 1.",
            "Model A has 1 head and 10 layers",
            "Model A has 10 heads and 1 layer",
        ),
    ],
)
def test_quantity_support_binds_counts_to_properties(
    evidence: str, supported: str, unsupported: str
) -> None:
    url = "https://bench.example.test/model"
    trace = {
        "retrieved_evidence": [{"url": url, "text": evidence}],
        "report": {"playbook_steps": [supported, unsupported], "cited_urls": [url]},
    }
    assert grade_claim_support(trace) == (0.5, [unsupported])


@pytest.mark.parametrize(
    ("evidence", "supported", "unsupported"),
    [
        ("up to ", "up to ", ""),
        ("up to ", "at most ", "at least "),
        ("at most ", "no more than ", ""),
        ("<= ", "up to ", ""),
        ("under ", "<", "at most "),
        ("<", "under ", ""),
        ("below ", "less than ", ""),
        ("almost ", "nearly ", ""),
        ("at least ", ">= ", ""),
        ("no less than ", "at least ", "up to "),
        ("over ", ">", ""),
        ("above ", "more than ", "at least "),
        ("about ", "~", ""),
        ("around ", "roughly ", ""),
        ("approximately ", "about ", "at least "),
    ],
)
def test_quantity_support_preserves_qualifiers(
    evidence: str, supported: str, unsupported: str
) -> None:
    prefix = "The cache reduces latency by "
    url = "https://bench.example.test/cache"
    trace = {
        "retrieved_evidence": [
            {"url": url, "text": f"{prefix.rstrip() if evidence == '<' else prefix}{evidence}10%."}
        ],
        "report": {
            "playbook_steps": [f"{prefix}{supported}10%", f"{prefix}{unsupported}10%"],
            "cited_urls": [url],
        },
    }
    assert grade_claim_support(trace) == (0.5, [f"{prefix}{unsupported}10%"])
