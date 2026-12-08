from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import json
import math
import os
import re
from typing import Any, Protocol, runtime_checkable

import httpx

from convergence_eval.models import EvalCase, JudgeCalibrationReport, JudgeGrade

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "per",
        "that",
        "the",
        "their",
        "this",
        "to",
        "under",
        "use",
        "using",
        "via",
        "with",
    }
)

_SCORE_KEYS: tuple[str, ...] = (
    "overall_score",
    "score",
    "human_score",
    "judge_score",
    "rating",
)
_LABEL_KEYS: tuple[str, ...] = (
    "label",
    "bucket",
    "grade",
    "rating_bucket",
    "passed",
    "pass",
)
_ID_KEYS: tuple[str, ...] = ("case_id", "sample_id", "id")

_TRADEOFF_KEYS: tuple[str, ...] = (
    "tradeoffs",
    "tradeoff_analysis",
    "tradeoff_matrix",
    "comparison",
    "comparison_matrix",
    "alternatives",
    "candidates",
    "runner_up",
    "runner_up_id",
    "counter_evidence",
    "objections",
)
_BOUNDARY_KEYS: tuple[str, ...] = (
    "when_not_to_use",
    "boundaries",
    "boundary_conditions",
    "caveats",
    "limitations",
    "failure_modes",
    "assumptions",
    "conditions",
    "open_questions",
    "risks",
)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _require_finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return num


def _tokenize(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) > 1 and tok not in _STOPWORDS}


def _collect_strings(value: Any) -> list[str]:
    parts: list[str] = []
    if isinstance(value, str):
        if value.strip():
            parts.append(value)
    elif isinstance(value, Mapping):
        for item in value.values():
            parts.extend(_collect_strings(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            parts.extend(_collect_strings(item))
    return parts


def _normalize_url(url: str) -> str:
    return url.strip().rstrip("/")


def _has_nonempty_value(mapping: Mapping[str, Any], keys: Sequence[str]) -> bool:
    for key in keys:
        if key not in mapping:
            continue
        val = mapping[key]
        if isinstance(val, str) and val.strip():
            return True
        if isinstance(val, (list, tuple, dict)) and len(val) > 0:
            return True
    return False


def build_rubric_prompt(trace_dict: Mapping[str, Any], case: EvalCase) -> tuple[str, str]:
    """Construct deterministic (system_prompt, user_prompt) for rubric LLM judging."""
    system_prompt = (
        "You are an impartial technical evaluation judge for efficiency research reports. "
        "Score the candidate report against the user's query, optimization axes, hard constraints, "
        "and retrieved evidence. Return ONLY a single JSON object with keys: "
        '"playbook_score" (float 0.0 to 1.0: actionable, concrete, grounded steps), '
        '"tradeoff_score" (float 0.0 to 1.0: rigorous multi-axis tradeoff comparison and handling of counter-evidence), '
        '"boundary_score" (float 0.0 to 1.0: strict adherence to hard constraints and explicit failure/scope boundaries), '
        '"overall_score" (float 0.0 to 1.0: overall rubric quality), '
        'and "rationale" (concise string justification).'
    )

    report = trace_dict.get("report")
    evidence_raw = trace_dict.get("retrieved_evidence") or []
    evidence_preview: list[dict[str, Any]] = []
    if isinstance(evidence_raw, Sequence) and not isinstance(evidence_raw, (str, bytes)):
        for item in evidence_raw[:12]:
            if isinstance(item, Mapping):
                evidence_preview.append(
                    {
                        "url": str(item.get("url", "")),
                        "title": str(item.get("title", "")),
                        "text": str(item.get("text", ""))[:600],
                    }
                )

    cycles_raw = trace_dict.get("cycles") or []
    cycles_summary: list[dict[str, Any]] = []
    if isinstance(cycles_raw, Sequence) and not isinstance(cycles_raw, (str, bytes)):
        for cycle in cycles_raw:
            if isinstance(cycle, Mapping):
                cycles_summary.append(
                    {
                        "top_candidate_id": cycle.get("top_candidate_id"),
                        "ranking_flipped": cycle.get("ranking_flipped"),
                        "objections_resolved": cycle.get("objections_resolved", 0),
                        "unknown_critical_cells": cycle.get("unknown_critical_cells", 0),
                    }
                )

    payload = {
        "case": {
            "case_id": case.case_id,
            "category": case.category,
            "query": case.query,
            "optimize_axes": list(case.optimize_axes),
            "hard_constraints": list(case.hard_constraints),
        },
        "trace_summary": {
            "stop_reason": trace_dict.get("stop_reason", ""),
            "cycles": cycles_summary,
            "report": report if isinstance(report, Mapping) else {},
            "retrieved_evidence": evidence_preview,
        },
    }
    user_prompt = (
        "Evaluate the following research trace and return the rubric JSON object:\n"
        + json.dumps(payload, indent=2, sort_keys=True)
    )
    return system_prompt, user_prompt


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if not text:
        raise ValueError("Judge response text is empty")

    # 1. Try direct JSON parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Try fenced markdown code blocks
    for match in _FENCE_RE.finditer(text):
        candidate = match.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # 3. Try scanning for the first valid JSON object in text
    decoder = json.JSONDecoder()
    idx = text.find("{")
    while idx != -1:
        try:
            parsed, _ = decoder.raw_decode(text, idx)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
        idx = text.find("{", idx + 1)

    raise ValueError(f"Could not parse JSON object from judge response: {text[:200]!r}")


def parse_judge_response(raw_text: str) -> JudgeGrade:
    """Parse an LLM judge JSON payload into a validated, clamped JudgeGrade."""
    data = _extract_json_object(raw_text)

    required = ("playbook_score", "tradeoff_score", "boundary_score")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Judge response missing required score fields: {missing}")

    playbook = _clamp01(_require_finite_number(data["playbook_score"], "playbook_score"))
    tradeoff = _clamp01(_require_finite_number(data["tradeoff_score"], "tradeoff_score"))
    boundary = _clamp01(_require_finite_number(data["boundary_score"], "boundary_score"))

    if "overall_score" in data and data["overall_score"] is not None:
        overall = _clamp01(_require_finite_number(data["overall_score"], "overall_score"))
    else:
        overall = (playbook + tradeoff + boundary) / 3.0

    rationale = str(data.get("rationale", "")).strip()
    return JudgeGrade(
        playbook_score=playbook,
        tradeoff_score=tradeoff,
        boundary_score=boundary,
        overall_score=overall,
        rationale=rationale,
    )


@runtime_checkable
class RubricJudge(Protocol):
    def score(self, trace_dict: Mapping[str, Any], case: EvalCase) -> JudgeGrade:
        """Score a RunTrace dictionary against an EvalCase using the 3-part rubric."""
        ...


class _BaseHTTPJudge:
    def __init__(self, timeout: float = 30.0, client: httpx.Client | None = None) -> None:
        self.timeout = float(timeout)
        self._client = client

    def _post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        req_headers = {"Content-Type": "application/json"}
        if headers:
            req_headers.update(headers)

        if self._client is not None:
            response = self._client.post(url, json=dict(payload), headers=req_headers)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=dict(payload), headers=req_headers)

        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object from judge endpoint, got {type(data).__name__}")
        return data


class OpenAICompatibleJudge(_BaseHTTPJudge):
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(timeout=timeout, client=client)
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    def score(self, trace_dict: Mapping[str, Any], case: EvalCase) -> JudgeGrade:
        system_prompt, user_prompt = build_rubric_prompt(trace_dict, case)
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = self._post_json(f"{self.base_url}/chat/completions", payload, headers=headers)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("OpenAI-compatible response contained no choices")
        message = choices[0].get("message") if isinstance(choices[0], Mapping) else None
        if not isinstance(message, Mapping):
            raise ValueError("OpenAI-compatible response missing message object")

        content = message.get("content", "")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, Mapping)
            )
        return parse_judge_response(str(content))


class GeminiJudge(_BaseHTTPJudge):
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.0-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(timeout=timeout, client=client)
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    def score(self, trace_dict: Mapping[str, Any], case: EvalCase) -> JudgeGrade:
        system_prompt, user_prompt = build_rubric_prompt(trace_dict, case)
        headers = {"x-goog-api-key": self.api_key} if self.api_key else {}
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        url = f"{self.base_url}/models/{self.model}:generateContent"
        data = self._post_json(url, payload, headers=headers)
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("Gemini response contained no candidates")
        content = candidates[0].get("content") if isinstance(candidates[0], Mapping) else None
        parts = content.get("parts") if isinstance(content, Mapping) else None
        if not isinstance(parts, list) or not parts:
            raise ValueError("Gemini response missing content parts")
        raw_text = "".join(
            str(part.get("text", "")) for part in parts if isinstance(part, Mapping)
        )
        return parse_judge_response(raw_text)


class OllamaJudge(_BaseHTTPJudge):
    def __init__(
        self,
        model: str = "llama3.1",
        base_url: str = "http://localhost:11434",
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(timeout=timeout, client=client)
        self.model = model
        self.base_url = base_url.rstrip("/")

    def score(self, trace_dict: Mapping[str, Any], case: EvalCase) -> JudgeGrade:
        system_prompt, user_prompt = build_rubric_prompt(trace_dict, case)
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = self._post_json(f"{self.base_url}/api/chat", payload)
        message = data.get("message")
        if isinstance(message, Mapping) and "content" in message:
            raw_text = str(message["content"])
        elif "response" in data:
            raw_text = str(data["response"])
        else:
            raise ValueError("Ollama response missing message.content")
        return parse_judge_response(raw_text)


class MockJudge:
    """Deterministic offline rubric judge grounded in trace structure and case constraints."""

    def __init__(self, fixed_grades: Mapping[str, JudgeGrade] | None = None) -> None:
        self._fixed_grades = dict(fixed_grades) if fixed_grades is not None else {}

    def score(self, trace_dict: Mapping[str, Any], case: EvalCase) -> JudgeGrade:
        if case.case_id in self._fixed_grades:
            return self._fixed_grades[case.case_id]

        report_raw = trace_dict.get("report")
        report: Mapping[str, Any] = report_raw if isinstance(report_raw, Mapping) else {}
        cycles_raw = trace_dict.get("cycles")
        cycles: list[Mapping[str, Any]] = (
            [c for c in cycles_raw if isinstance(c, Mapping)]
            if isinstance(cycles_raw, Sequence) and not isinstance(cycles_raw, (str, bytes))
            else []
        )
        evidence_raw = trace_dict.get("retrieved_evidence")
        evidence: list[Mapping[str, Any]] = (
            [e for e in evidence_raw if isinstance(e, Mapping)]
            if isinstance(evidence_raw, Sequence) and not isinstance(evidence_raw, (str, bytes))
            else []
        )

        winner_id = report.get("winner_id")
        winner_str = str(winner_id).strip() if winner_id is not None else ""
        is_expected_winner = bool(winner_str) and winner_str in set(case.expected_winner_ids)
        is_trap_winner = bool(winner_str) and winner_str in set(case.trap_candidate_ids)

        retrieved_urls = {
            _normalize_url(str(item.get("url", "")))
            for item in evidence
            if str(item.get("url", "")).strip()
        }
        cited_raw = report.get("cited_urls") or []
        cited_urls = [
            _normalize_url(str(u))
            for u in cited_raw
            if isinstance(u, str) and u.strip()
        ]
        unverified_raw = report.get("unverified_citations") or []
        unverified_count = (
            len(unverified_raw)
            if isinstance(unverified_raw, Sequence) and not isinstance(unverified_raw, (str, bytes))
            else 0
        )

        if cited_urls:
            valid_citations = sum(1 for url in cited_urls if url in retrieved_urls)
            citation_ratio = valid_citations / len(cited_urls)
        else:
            citation_ratio = 0.0

        steps_raw = report.get("playbook_steps") or []
        playbook_steps = [
            str(s).strip()
            for s in steps_raw
            if isinstance(s, str) and str(s).strip()
        ] if isinstance(steps_raw, Sequence) and not isinstance(steps_raw, (str, bytes)) else []

        report_text = " ".join(_collect_strings(report))
        report_tokens = _tokenize(report_text)
        evidence_tokens = _tokenize(" ".join(str(item.get("text", "")) for item in evidence))
        steps_tokens = _tokenize(" ".join(playbook_steps))

        # 1. Playbook score: concrete steps + grounding + relevance to evidence
        if not playbook_steps:
            playbook_score = 0.12
        else:
            step_count_score = min(1.0, len(playbook_steps) / 3.0)
            avg_step_words = sum(len(s.split()) for s in playbook_steps) / len(playbook_steps)
            detail_score = min(1.0, avg_step_words / 8.0)
            if steps_tokens and evidence_tokens:
                overlap_ratio = len(steps_tokens & evidence_tokens) / max(1, min(len(steps_tokens), 8))
                overlap_score = min(1.0, overlap_ratio)
            else:
                overlap_score = 0.0
            playbook_score = (
                0.35 * step_count_score
                + 0.20 * detail_score
                + 0.25 * citation_ratio
                + 0.20 * overlap_score
            )
            if unverified_count > 0:
                playbook_score -= min(0.25, 0.12 * unverified_count)
            if is_trap_winner:
                playbook_score -= 0.30
            elif is_expected_winner:
                playbook_score += 0.08
        playbook_score = _clamp01(playbook_score)

        # 2. Tradeoff score: axis coverage + multi-cycle/adversarial rigor + comparative detail
        axes = [axis.replace("_", " ") for axis in case.optimize_axes]
        if axes:
            axis_hits = sum(
                1 for axis in axes if _tokenize(axis) and (_tokenize(axis) & report_tokens)
            )
            axis_coverage = axis_hits / len(axes)
        else:
            axis_coverage = 0.5

        has_tradeoff_fields = _has_nonempty_value(report, _TRADEOFF_KEYS)
        resolved_objections = sum(
            int(c.get("objections_resolved", 0) or 0) for c in cycles
        )
        multi_cycle_bonus = 1.0 if len(cycles) >= 2 else (0.35 if len(cycles) == 1 else 0.0)
        evidence_diversity = min(1.0, len(evidence) / 2.0)

        tradeoff_score = (
            0.30 * axis_coverage
            + 0.25 * (1.0 if has_tradeoff_fields else 0.25)
            + 0.20 * multi_cycle_bonus
            + 0.15 * evidence_diversity
            + 0.10 * (1.0 if resolved_objections > 0 else 0.0)
        )
        if is_expected_winner:
            tradeoff_score += 0.12
        elif is_trap_winner:
            tradeoff_score -= 0.35
        elif not winner_str:
            tradeoff_score -= 0.20
        tradeoff_score = _clamp01(tradeoff_score)

        # 3. Boundary score: verdict alignment + hard constraint coverage + explicit boundaries
        if case.hard_constraints:
            constraint_hits = sum(
                1
                for constraint in case.hard_constraints
                if _tokenize(constraint) and (_tokenize(constraint) & report_tokens)
            )
            constraint_coverage = constraint_hits / len(case.hard_constraints)
        else:
            constraint_coverage = 0.5

        has_boundary_fields = _has_nonempty_value(report, _BOUNDARY_KEYS)
        if is_expected_winner:
            verdict_component = 1.0
        elif is_trap_winner:
            verdict_component = 0.05
        elif winner_str:
            verdict_component = 0.45
        else:
            verdict_component = 0.0

        boundary_score = (
            0.45 * verdict_component
            + 0.25 * constraint_coverage
            + 0.20 * (1.0 if has_boundary_fields else 0.20)
            + 0.10 * citation_ratio
        )
        if unverified_count > 0:
            boundary_score -= min(0.25, 0.10 * unverified_count)
        boundary_score = _clamp01(boundary_score)

        overall_score = _clamp01((playbook_score + tradeoff_score + boundary_score) / 3.0)
        rationale = (
            f"winner={winner_str or 'none'} "
            f"(expected={is_expected_winner}, trap={is_trap_winner}); "
            f"steps={len(playbook_steps)}, valid_citation_ratio={citation_ratio:.2f}, "
            f"cycles={len(cycles)}, resolved_objections={resolved_objections}"
        )
        return JudgeGrade(
            playbook_score=round(playbook_score, 6),
            tradeoff_score=round(tradeoff_score, 6),
            boundary_score=round(boundary_score, 6),
            overall_score=round(overall_score, 6),
            rationale=rationale,
        )


def build_judge_from_env(
    env: Mapping[str, str] | None = None,
    *,
    provider: str | None = None,
    timeout: float | None = None,
) -> RubricJudge:
    """Instantiate a RubricJudge from environment variables (defaults safely to MockJudge)."""
    source = os.environ if env is None else env
    raw_provider = (
        provider
        or source.get("CONV_EVAL_JUDGE_PROVIDER")
        or source.get("JUDGE_PROVIDER")
        or ""
    ).strip().lower()

    if not raw_provider:
        if source.get("CONV_EVAL_OPENAI_API_KEY") or source.get("OPENAI_API_KEY"):
            raw_provider = "openai"
        elif source.get("GEMINI_API_KEY") or source.get("GOOGLE_API_KEY"):
            raw_provider = "gemini"
        elif source.get("OLLAMA_HOST") or source.get("OLLAMA_MODEL"):
            raw_provider = "ollama"
        else:
            raw_provider = "mock"

    if raw_provider == "mock":
        return MockJudge()

    if raw_provider in {"openai", "openai_compatible", "openai-compatible"}:
        api_key = (
            source.get("CONV_EVAL_JUDGE_API_KEY")
            or source.get("CONV_EVAL_OPENAI_API_KEY")
            or source.get("OPENAI_API_KEY")
            or ""
        ).strip()
        base_url = (
            source.get("CONV_EVAL_JUDGE_BASE_URL")
            or source.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).strip()
        model = (
            source.get("CONV_EVAL_JUDGE_MODEL")
            or source.get("OPENAI_MODEL")
            or "gpt-4o-mini"
        ).strip()
        if not api_key and base_url.rstrip("/") == "https://api.openai.com/v1":
            raise ValueError(
                "OPENAI_API_KEY or CONV_EVAL_JUDGE_API_KEY is required for OpenAICompatibleJudge"
            )
        return OpenAICompatibleJudge(
            api_key=api_key,
            model=model,
            base_url=base_url,
            timeout=30.0 if timeout is None else timeout,
        )

    if raw_provider in {"gemini", "google"}:
        api_key = (
            source.get("CONV_EVAL_JUDGE_API_KEY")
            or source.get("GEMINI_API_KEY")
            or source.get("GOOGLE_API_KEY")
            or ""
        ).strip()
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY or GOOGLE_API_KEY is required for GeminiJudge"
            )
        model = (
            source.get("CONV_EVAL_JUDGE_MODEL")
            or source.get("GEMINI_MODEL")
            or "gemini-2.0-flash"
        ).strip()
        base_url = (
            source.get("CONV_EVAL_JUDGE_BASE_URL")
            or source.get("GEMINI_BASE_URL")
            or "https://generativelanguage.googleapis.com/v1beta"
        ).strip()
        return GeminiJudge(
            api_key=api_key,
            model=model,
            base_url=base_url,
            timeout=30.0 if timeout is None else timeout,
        )

    if raw_provider == "ollama":
        model = (
            source.get("CONV_EVAL_JUDGE_MODEL")
            or source.get("OLLAMA_MODEL")
            or "llama3.1"
        ).strip()
        base_url = (
            source.get("CONV_EVAL_JUDGE_BASE_URL")
            or source.get("OLLAMA_HOST")
            or "http://localhost:11434"
        ).strip()
        return OllamaJudge(
            model=model,
            base_url=base_url,
            timeout=60.0 if timeout is None else timeout,
        )

    raise ValueError(f"Unsupported judge provider: {raw_provider!r}")


def cohens_kappa(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Compute Cohen's kappa safely, handling constant/zero-variance rating sequences."""
    if len(labels_a) != len(labels_b):
        raise ValueError(
            f"labels_a and labels_b must have equal length ({len(labels_a)} != {len(labels_b)})"
        )
    n = len(labels_a)
    if n == 0:
        raise ValueError("labels_a and labels_b must not be empty")

    list_a = [int(x) for x in labels_a]
    list_b = [int(x) for x in labels_b]

    observed = sum(1 for a, b in zip(list_a, list_b) if a == b) / n
    counts_a = Counter(list_a)
    counts_b = Counter(list_b)
    categories = set(counts_a) | set(counts_b)
    expected = sum((counts_a[cat] / n) * (counts_b[cat] / n) for cat in categories)

    denom = 1.0 - expected
    if math.isclose(denom, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(observed, 1.0, abs_tol=1e-12) else 0.0

    kappa = (observed - expected) / denom
    return max(-1.0, min(1.0, kappa))


def _average_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda idx: values[idx])
    ranks = [0.0] * n
    start = 0
    while start < n:
        end = start
        val = values[order[start]]
        while end + 1 < n and values[order[end + 1]] == val:
            end += 1
        avg_rank = (start + end) / 2.0 + 1.0
        for pos in range(start, end + 1):
            ranks[order[pos]] = avg_rank
        start = end + 1
    return ranks


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute tie-aware Spearman rank correlation, returning 0.0 on zero variance."""
    if len(xs) != len(ys):
        raise ValueError(f"xs and ys must have equal length ({len(xs)} != {len(ys)})")
    n = len(xs)
    if n == 0:
        raise ValueError("xs and ys must not be empty")

    clean_x = [_require_finite_number(x, "xs element") for x in xs]
    clean_y = [_require_finite_number(y, "ys element") for y in ys]

    if n == 1:
        return 0.0

    ranks_x = _average_ranks(clean_x)
    ranks_y = _average_ranks(clean_y)

    mean_x = sum(ranks_x) / n
    mean_y = sum(ranks_y) / n

    dx = [rx - mean_x for rx in ranks_x]
    dy = [ry - mean_y for ry in ranks_y]

    var_x = sum(a * a for a in dx)
    var_y = sum(b * b for b in dy)
    if var_x <= 0.0 or var_y <= 0.0:
        return 0.0

    denom = math.sqrt(var_x * var_y)
    if math.isclose(denom, 0.0, abs_tol=1e-15):
        return 0.0

    cov = sum(a * b for a, b in zip(dx, dy))
    rho = cov / denom
    return max(-1.0, min(1.0, rho))


def _record_key(record: Mapping[str, Any]) -> str | None:
    for key in _ID_KEYS:
        if key in record and record[key] is not None:
            base = str(record[key])
            if "trial_index" in record and record["trial_index"] is not None:
                return f"{base}::trial={record['trial_index']}"
            return base
    return None


def _extract_continuous_score(record: Mapping[str, Any] | JudgeGrade) -> float | None:
    if isinstance(record, JudgeGrade):
        return float(record.overall_score)
    for key in _SCORE_KEYS:
        if key in record and record[key] is not None:
            return _require_finite_number(record[key], key)
    return None


def _extract_discrete_label(record: Mapping[str, Any] | JudgeGrade) -> int | None:
    if isinstance(record, JudgeGrade):
        return None
    for key in _LABEL_KEYS:
        if key in record and record[key] is not None:
            val = record[key]
            if isinstance(val, bool):
                return int(val)
            if isinstance(val, int):
                return val
    return None


def _score_to_bucket(score: float, num_buckets: int = 5) -> int:
    if num_buckets < 2:
        raise ValueError("num_buckets must be >= 2")
    clamped = _clamp01(score)
    return int(round(clamped * (num_buckets - 1)))


def calibrate_judge(
    human_labels: Sequence[Mapping[str, Any]],
    judge_grades: Sequence[Mapping[str, Any] | JudgeGrade],
    *,
    min_kappa: float = 0.6,
    min_spearman: float = 0.7,
    max_mae: float = 0.15,
    num_buckets: int = 5,
) -> JudgeCalibrationReport:
    """Compare human annotations against judge grades and compute agreement metrics."""
    if not human_labels or not judge_grades:
        raise ValueError("human_labels and judge_grades must not be empty")

    notes: list[str] = []
    human_keys = [_record_key(item) for item in human_labels]
    judge_keys = [
        None if isinstance(item, JudgeGrade) else _record_key(item) for item in judge_grades
    ]

    pairs: list[tuple[Mapping[str, Any], Mapping[str, Any] | JudgeGrade]] = []
    if all(k is not None for k in human_keys) and all(k is not None for k in judge_keys):
        if len(set(human_keys)) != len(human_keys):
            raise ValueError("Duplicate sample IDs found in human_labels")
        if len(set(judge_keys)) != len(judge_keys):
            raise ValueError("Duplicate sample IDs found in judge_grades")
        judge_by_key = {k: item for k, item in zip(judge_keys, judge_grades) if k is not None}
        matched_keys: set[str] = set()
        unmatched_human: list[str] = []
        for key, h_item in zip(human_keys, human_labels):
            assert key is not None
            if key in judge_by_key:
                pairs.append((h_item, judge_by_key[key]))
                matched_keys.add(key)
            else:
                unmatched_human.append(key)
        unmatched_judge = [k for k in judge_by_key if k not in matched_keys]
        if unmatched_human:
            notes.append(f"Unmatched human labels skipped: {len(unmatched_human)}")
        if unmatched_judge:
            notes.append(f"Unmatched judge grades skipped: {len(unmatched_judge)}")
    else:
        if len(human_labels) != len(judge_grades):
            raise ValueError(
                "Positional calibration requires equal lengths when records lack ID keys "
                f"({len(human_labels)} != {len(judge_grades)})"
            )
        pairs = list(zip(human_labels, judge_grades))

    if not pairs:
        raise ValueError("No aligned samples found between human_labels and judge_grades")

    human_scores: list[float] = []
    judge_scores: list[float] = []
    human_discrete: list[int] = []
    judge_discrete: list[int] = []

    for h_rec, j_rec in pairs:
        h_score = _extract_continuous_score(h_rec)
        j_score = _extract_continuous_score(j_rec)
        h_label = _extract_discrete_label(h_rec)
        j_label = _extract_discrete_label(j_rec)

        if h_score is None and h_label is None:
            raise ValueError("Human label record must include a score or discrete label")
        if j_score is None and j_label is None:
            raise ValueError("Judge grade record must include a score or discrete label")

        resolved_h_score = float(h_label) if h_score is None else h_score
        resolved_j_score = float(j_label) if j_score is None else j_score
        human_scores.append(resolved_h_score)
        judge_scores.append(resolved_j_score)

        if h_label is not None and j_label is not None:
            human_discrete.append(h_label)
            judge_discrete.append(j_label)
        else:
            human_discrete.append(_score_to_bucket(resolved_h_score, num_buckets=num_buckets))
            judge_discrete.append(_score_to_bucket(resolved_j_score, num_buckets=num_buckets))

    kappa = cohens_kappa(human_discrete, judge_discrete)
    rho = spearman_rho(human_scores, judge_scores)
    mae = sum(abs(h - j) for h, j in zip(human_scores, judge_scores)) / len(pairs)

    if len(set(human_scores)) <= 1 or len(set(judge_scores)) <= 1:
        notes.append("Zero variance detected in rating series; Spearman rho reported as 0.0")

    passed = (kappa >= min_kappa) and (rho >= min_spearman) and (mae <= max_mae)
    notes.append(
        f"kappa={kappa:.3f} (min {min_kappa:.3f}), "
        f"spearman_rho={rho:.3f} (min {min_spearman:.3f}), "
        f"mae={mae:.3f} (max {max_mae:.3f})"
    )

    return JudgeCalibrationReport(
        sample_count=len(pairs),
        cohens_kappa=kappa,
        spearman_rho=rho,
        mean_absolute_error=mae,
        passed_calibration=passed,
        notes=notes,
    )


def compute_pass_metrics(outcomes: Sequence[bool]) -> dict[str, float]:
    """Compute pass_rate, pass@k (pass_at_k), pass^k (pass_pow_k), and k for trial outcomes."""
    if not outcomes:
        raise ValueError("outcomes must not be empty")

    bools = [bool(outcome) for outcome in outcomes]
    k = len(bools)
    passes = sum(1 for outcome in bools if outcome)
    return {
        "pass_rate": passes / k,
        "pass_at_k": 1.0 if passes > 0 else 0.0,
        "pass_pow_k": 1.0 if passes == k else 0.0,
        "k": k,
    }


__all__ = [
    "GeminiJudge",
    "MockJudge",
    "OllamaJudge",
    "OpenAICompatibleJudge",
    "RubricJudge",
    "build_judge_from_env",
    "build_rubric_prompt",
    "calibrate_judge",
    "cohens_kappa",
    "compute_pass_metrics",
    "parse_judge_response",
    "spearman_rho",
]
