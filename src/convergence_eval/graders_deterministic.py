from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import math
import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from convergence_eval.models import DeterministicGrade, EvalCase

_DEFAULT_PORTS: dict[str, int] = {"http": 80, "https": 443}
_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https"})

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "across",
        "after",
        "all",
        "along",
        "alongside",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "down",
        "during",
        "each",
        "for",
        "from",
        "had",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "less",
        "may",
        "more",
        "most",
        "must",
        "no",
        "nor",
        "not",
        "of",
        "off",
        "on",
        "only",
        "onto",
        "or",
        "other",
        "our",
        "out",
        "over",
        "per",
        "same",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "under",
        "up",
        "versus",
        "via",
        "vs",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "within",
        "without",
        "would",
        "your",
    }
)

# Unit/scale words excluded from lexical overlap because they are verified strictly
# by numeric quantity matching rather than bag-of-words overlap.
_QUANTITY_UNIT_WORDS: frozenset[str] = frozenset(
    {
        "percent",
        "pct",
        "thousand",
        "million",
        "billion",
        "trillion",
        "tb",
        "gb",
        "mb",
        "kb",
        "gib",
        "mib",
        "kib",
        "byte",
        "bytes",
        "ms",
        "us",
        "ns",
        "sec",
        "secs",
        "second",
        "seconds",
        "min",
        "mins",
        "minute",
        "minutes",
        "hr",
        "hrs",
        "hour",
        "hours",
        "day",
        "days",
        "week",
        "weeks",
        "month",
        "months",
        "year",
        "years",
        "fps",
        "hz",
        "khz",
        "mhz",
        "ghz",
        "watt",
        "watts",
        "bit",
        "bits",
        "times",
        "fold",
        "qps",
        "rps",
        "tps",
        "iops",
    }
)

_EXTREME_CLAIM_TERMS: frozenset[str] = frozenset(
    {"guarantees", "guaranteed", "unlimited", "infinite"}
)

_SCALE_MULTIPLIERS: dict[str, int] = {
    "k": 10**3,
    "thousand": 10**3,
    "m": 10**6,
    "million": 10**6,
    "b": 10**9,
    "billion": 10**9,
    "t": 10**12,
    "trillion": 10**12,
}

_UNIT_ALIASES: dict[str, str] = {
    "%": "%",
    "percent": "%",
    "pct": "%",
    "x": "x",
    "times": "x",
    "fold": "x",
    "tb": "tb",
    "gb": "gb",
    "mb": "mb",
    "kb": "kb",
    "gib": "gib",
    "mib": "mib",
    "kib": "kib",
    "byte": "byte",
    "bytes": "byte",
    "hz": "hz",
    "khz": "khz",
    "mhz": "mhz",
    "ghz": "ghz",
    "w": "w",
    "watt": "w",
    "watts": "w",
    "bit": "bit",
    "bits": "bit",
    "day": "day",
    "days": "day",
    "week": "week",
    "weeks": "week",
    "month": "month",
    "months": "month",
    "year": "year",
    "years": "year",
}

_TIME_TO_SECONDS: dict[str, int | Fraction] = {
    "ns": Fraction(1, 10**9),
    "us": Fraction(1, 10**6),
    "ms": Fraction(1, 1000),
    **dict.fromkeys(("s", "sec", "secs", "second", "seconds"), 1),
    **dict.fromkeys(("min", "mins", "minute", "minutes"), 60),
    **dict.fromkeys(("h", "hr", "hrs", "hour", "hours"), 3600),
}

_BYTES_PER_UNIT = {
    "byte": 1,
    **{unit: 1024**power for power, unit in enumerate(("kb", "mb", "gb", "tb"), 1)},
    **{unit: 1024**power for power, unit in enumerate(("kib", "mib", "gib"), 1)},
}

_RATE_SHORTHANDS = {
    "rps": ("request", "s"),
    "rpm": ("request", "min"),
    "qps": ("query", "s"),
    "tps": ("transaction", "s"),
    "fps": ("frame", "s"),
    "iops": ("operation", "s"),
}

_RATE_NUMERATORS = {
    "req": "request",
    "reqs": "request",
    "tok": "token",
    "toks": "token",
    "ops": "operation",
    "queries": "query",
    "bytes": "byte",
}

_UNIT_PATTERN = "|".join((*_UNIT_ALIASES, *_TIME_TO_SECONDS))
_QUANTITY_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(?P<sign>[+\-\u2212])?"
    r"(?P<currency>\$)?"
    r"(?(currency)(?P<currency_sign>[+\-\u2212])?)"
    r"(?P<number>\d{1,3}(?:,\d{3})+|\d+)(?P<decimal>\.\d+)?"
    r"(?:"
    r"(?:-?|\s+)(?:(?P<rate_num>[a-z]+)(?:\s*/\s*|\s+per\s+)"
    r"(?P<rate_time>" + "|".join(_TIME_TO_SECONDS) + r")"
    r"|(?P<rate_short>" + "|".join(_RATE_SHORTHANDS) + r"))"
    r"|-?(?P<attached_unit>" + _UNIT_PATTERN + r"|k|m|b|t)"
    r"|\s+(?P<spaced_unit>" + _UNIT_PATTERN + r"|thousand|million|billion|trillion)"
    r")?"
    r"(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

_QUANTITY_QUALIFIERS = {
    "upper_inclusive": ("up to", "at most", "no more than", "<=", "\u2264"),
    "upper_exclusive": ("under", "below", "less than", "<"),
    "near_upper": ("nearly", "almost"),
    "lower_inclusive": ("at least", "no less than", ">=", "\u2265"),
    "lower_exclusive": ("over", "above", "more than", ">"),
    "approximate": ("about", "around", "roughly", "approximately", "~"),
}
_QUANTITY_QUALIFIER_ALIASES = {
    alias: qualifier
    for qualifier, aliases in _QUANTITY_QUALIFIERS.items()
    for alias in aliases
}
_QUANTITY_QUALIFIER_RE = re.compile(
    r"(?:"
    + "|".join(
        r"(?<!\w)" + re.escape(alias).replace(r"\ ", r"\s+") + r"\s+"
        if alias[-1].isalpha() else re.escape(alias) + r"\s*"
        for alias in _QUANTITY_QUALIFIER_ALIASES
    )
    + r")(?=[+\-\u2212]?\$?[+\-\u2212]?\d)",
    re.IGNORECASE,
)

_LEXICAL_TOKEN_RE = re.compile(r"(?<![a-z0-9])[a-z][a-z0-9]*")

_ADVERSARIAL_PHASE_CUES: tuple[str, ...] = (
    "adversarial",
    "critique",
    "refut",
    "challenge",
    "counter",
)

_COUNTER_EVIDENCE_SOURCE_TYPES: frozenset[str] = frozenset(
    {"counter_evidence", "counterevidence", "critique", "rebuttal"}
)

_COUNTER_EVIDENCE_TEXT_CUES: tuple[str, ...] = (
    "refut",
    "debunk",
    "counter-evidence",
    "counterevidence",
    "anti-pattern",
    "myth",
    "obsolete",
    "outdated",
    "contradict",
)

_CLAIM_SUPPORT_MIN_OVERLAP = 0.6


def _norm_id(value: str) -> str:
    return value.strip().lower()


def _extract_winner_id(trace_dict: Mapping[str, Any]) -> str | None:
    report = trace_dict.get("report")
    if not isinstance(report, Mapping):
        return None
    raw = report.get("winner_id")
    if raw is None:
        return None
    winner = str(raw).strip()
    return winner if winner else None


def canonicalize_url(raw_url: str) -> str | None:
    """Strictly canonicalize an HTTP(S) URL for exact scheme+authority+path+query matching.

    Returns None for malformed or non-HTTP(S) URLs so lookalikes and invalid URLs
    cannot accidentally match retrieved evidence.
    """
    if not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return None

    try:
        parsed = urlsplit(cleaned)
        port = parsed.port
    except ValueError:
        return None

    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        return None

    hostname = parsed.hostname
    if not hostname:
        return None

    host_norm = hostname.lower()
    if ":" in host_norm and not host_norm.startswith("["):
        host_norm = f"[{host_norm}]"

    userinfo = ""
    if parsed.username is not None:
        userinfo = parsed.username
        if parsed.password is not None:
            userinfo = f"{userinfo}:{parsed.password}"
        userinfo = f"{userinfo}@"

    if port is not None and _DEFAULT_PORTS.get(scheme) != port:
        netloc = f"{userinfo}{host_norm}:{port}"
    else:
        netloc = f"{userinfo}{host_norm}"

    path = parsed.path or "/"

    return urlunsplit((scheme, netloc, path, parsed.query, ""))


def _normalize_retrieval_key(raw: str) -> str:
    canon = canonicalize_url(raw)
    if canon is not None:
        return canon
    return raw.strip()


def grade_citations(trace_dict: Mapping[str, Any]) -> tuple[float, list[str]]:
    """Score citation faithfulness against retrieved_evidence using strict canonical URL matching.

    Returns (citation_faithfulness_0_to_1, fabricated_or_unretrieved_urls).
    """
    raw_evidence = trace_dict.get("retrieved_evidence") or []
    retrieved_canonical: set[str] = set()
    for item in raw_evidence:
        if isinstance(item, Mapping):
            raw_url = item.get("url")
            if isinstance(raw_url, str):
                canon = canonicalize_url(raw_url)
                if canon is not None:
                    retrieved_canonical.add(canon)

    report = trace_dict.get("report")
    if not isinstance(report, Mapping):
        return (0.0, [])

    cited_raw = [
        str(url).strip()
        for url in (report.get("cited_urls") or [])
        if isinstance(url, str) and url.strip()
    ]
    unverified_raw = [
        str(url).strip()
        for url in (report.get("unverified_citations") or [])
        if isinstance(url, str) and url.strip()
    ]

    all_citations: list[str] = []
    seen: set[str] = set()
    for url in cited_raw + unverified_raw:
        if url not in seen:
            seen.add(url)
            all_citations.append(url)

    if not all_citations:
        return (0.0, [])

    unverified_set = set(unverified_raw)
    unverified_canonical = {
        canon for u in unverified_raw if (canon := canonicalize_url(u)) is not None
    }
    fabricated: list[str] = []
    verified_count = 0
    for url in all_citations:
        canon = canonicalize_url(url)
        if (
            url not in unverified_set
            and canon is not None
            and canon not in unverified_canonical
            and canon in retrieved_canonical
        ):
            verified_count += 1
        else:
            fabricated.append(url)

    return (verified_count / len(all_citations), fabricated)


def _stem_token(token: str) -> str:
    if token in {"simultaneous", "simultaneously"}:
        return "concurrent"
    if len(token) <= 3:
        return token
    stem = token
    if stem.endswith("ies") and len(stem) > 4:
        stem = stem[:-3] + "y"
    elif stem.endswith("ing") and len(stem) > 5:
        stem = stem[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
    elif stem.endswith("ation") and len(stem) > 6:
        stem = stem[:-5]
    elif stem.endswith("tion") and len(stem) > 5:
        stem = stem[:-4]
    elif stem.endswith("ment") and len(stem) > 5:
        stem = stem[:-4]
    elif stem.endswith("ed") and len(stem) > 4:
        stem = stem[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            stem = stem[:-1]
    elif stem.endswith(("ches", "shes", "sses", "xes", "zzes")) and len(stem) > 4:
        stem = stem[:-2]
    elif stem.endswith("s") and not stem.endswith("ss") and len(stem) > 3:
        stem = stem[:-1]
    elif stem.endswith("ly") and len(stem) > 4:
        stem = stem[:-2]

    if stem.endswith("e") and len(stem) > 4:
        stem = stem[:-1]
    return stem


# Keep direction families distinct: raising a metric is not necessarily improving it.
_DIRECTION_FORMS = {
    "reduc": "reduce reduces reduced reducing reduction lower lowers lowered lowering decrease decreases decreased decreasing cut cuts cutting",
    "increas": "increase increases increased increasing raise raises raised raising higher",
    "improv": "improve improves improved improving improvement boost boosts boosted boosting enhance enhances enhanced enhancing",
    "worsen": "worsen worsens worsened worsening degrade degrades degraded degrading degradation",
    "fast": "faster",
    "slow": "slower",
    "enabl": "enable enables enabled enabling allow allows allowed allowing permit permits permitted permitting",
    "disabl": "disable disables disabled disabling",
    "support": "support supports supported supporting",
}
_ASYMMETRIC_FORMS = {
    "require": "require requires required requiring",
    "need": "need needs needed needing",
    "depend": "depend_on depends_on depended_on depending_on",
    "replace": "replace replaces replaced replacing",
    "beat": "beat beats beaten beating",
    "outperform": "outperform outperforms outperformed outperforming",
    "exceed": "exceed exceeds exceeded exceeding",
    "dominate": "dominate dominates dominated dominating",
    "use": "use uses used using",
    "call": "call calls called calling",
    "trigger": "trigger triggers triggered triggering",
    "block": "block blocks blocked blocking",
    "cause": "cause causes caused causing",
    "prevent": "prevent prevents prevented preventing",
    "break": "break breaks breaking broke broken",
    "precede": "precede precedes preceded preceding",
    "follow": "follow follows followed following",
    "wrap": "wrap wraps wrapped wrapping",
    "extend": "extend extends extended extending",
    "inherit": "inherit_from inherits_from inherited_from inheriting_from",
}
_DIRECTION_ALIASES = {
    form.replace("_", " "): direction
    for direction, forms in (_DIRECTION_FORMS | _ASYMMETRIC_FORMS).items()
    for form in forms.split()
}
_HEDGE_RE = re.compile(
    r"\b(?:may|might|could|possibly|potentially|perhaps|theoretically|unproven|unverified)\b",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:not(?!\s+only\b)|no|never|cannot|can['’]t|won['’]t|doesn['’]t|don['’]t|"
    r"isn['’]t|aren['’]t|didn['’]t|wasn['’]t|weren['’]t|fails?\s+to|unsupported|without|avoid)\b"
)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|[;\n]+")
_DIRECTION_GERUNDS = "|".join(form for form in _DIRECTION_ALIASES if form.split()[0].endswith("ing"))
_CONTRAST_BREAK = re.compile(
    r",?\s+\b(?:(?:but|whereas|because|although)\s+|while\s+(?!(?:"
    + _DIRECTION_GERUNDS + r")\b))",
    re.IGNORECASE,
)
_COORDINATION_BREAK = re.compile(r",?\s+\band\s+", re.IGNORECASE)
_DIRECTION_VERB = re.compile(
    r"\b(?:" + "|".join(
        sorted(_DIRECTION_ALIASES.keys() - {
            "reduction", "improvement", "degradation", "higher", "faster", "slower",
        })
    ) + r")\b",
    re.IGNORECASE,
)
_AUXILIARY_END = re.compile(
    r"\b(?:does|do|did|can|could|will|would|may|might|must|should|never)"
    r"(?:\s+not|n['’]t)?\s*$",
    re.IGNORECASE,
)


_ACTION_PREDICATE = re.compile(
    _DIRECTION_VERB.pattern
    + r"|\b(?:achiev|attain|complet|compress|deliver|encrypt|handl|maintain|measur|reach|run|serv|"
    r"stor|sustain)(?:e|es|s|ed|d|ing)?\b",
    re.IGNORECASE,
)
_SUBJECT_PREDICATE = re.compile(
    _ACTION_PREDICATE.pattern + r"|\b(?:is|are|was|were|has|have|use|deploy|fuse)\b",
    re.IGNORECASE,
)
_SUBJECT_MODIFIER = re.compile(r"\b(?:for|in|on|under|via|with)\b", re.IGNORECASE)


def _grounding_clauses(text: str) -> list[str]:
    clauses: list[str] = []
    for sentence in _SENTENCE_BREAK.split(text):
        for segment in _CONTRAST_BREAK.split(sentence):
            left, *parts = _COORDINATION_BREAK.split(segment.strip())
            for right in parts:
                predicate = _ACTION_PREDICATE.search(right)
                if predicate is None:
                    left += " and " + right
                    continue

                prefix = _HEDGE_RE.sub(" ", right[:predicate.start()])
                if _AUXILIARY_END.sub("", prefix).strip():
                    # Preserve coordinated subjects before their first predicate.
                    if not _ACTION_PREDICATE.search(left) and (
                        len(_extract_lexical_tokens(left)) <= 2 or _QUANTITY_RE.search(prefix)
                    ):
                        left += " and " + right
                    else:
                        clauses.append(left)
                        left = right
                    continue

                left_predicate = _DIRECTION_VERB.search(left)
                if left_predicate is None:
                    left += " and " + right
                    continue

                prefix = left[:left_predicate.start()]
                subject = _AUXILIARY_END.sub("", _HEDGE_RE.sub(" ", prefix)).strip()
                # The second predicate inherits uncertainty when it shares the first subject.
                shared_hedge = _HEDGE_RE.search(prefix)
                if shared_hedge and not _HEDGE_RE.search(right):
                    right = f"{shared_hedge[0]} {right}"
                clauses.append(left)
                left = f"{subject} {right}".strip()
            if left:
                clauses.append(left)
    return clauses


_DIRECTION_WORD = re.compile(
    r"\b(?:" + "|".join(_DIRECTION_ALIASES) + r")\b", re.IGNORECASE
)
_PASSIVE_AUXILIARY = re.compile(
    r"\b(?:am|is|are|was|were|be|been|being)(?:\s+not)?\s*$", re.IGNORECASE
)
_AGENT_PREFIX = re.compile(r"\s+by\s+(?=[a-z])", re.IGNORECASE)


_NEXT_PREDICATE = re.compile(
    r"(?:,|\b(?:and|while)\b)\s+(?=" + _DIRECTION_VERB.pattern + r")",
    re.IGNORECASE,
)
_SINGLE_LETTER_ENTITY = re.compile(r"\b[A-Z]\b")


def _relationship_arguments(
    text: str, predicate: re.Match[str], *, ordered: bool
) -> tuple[set[str], set[str]]:
    before = text[:predicate.start()]
    after = text[predicate.end():]
    boundary = _NEXT_PREDICATE.search(after)
    if boundary:
        after = after[:boundary.start()]
    left, right = _extract_lexical_tokens(before), _extract_lexical_tokens(after)
    if ordered:
        left.update(_SINGLE_LETTER_ENTITY.findall(before))
        right.update(_SINGLE_LETTER_ENTITY.findall(after))
    if _PASSIVE_AUXILIARY.search(_HEDGE_RE.sub(" ", before)) and _AGENT_PREFIX.match(after):
        return right, left
    return left, right


_ENTITY_WORD = re.compile(r"\b[A-Z][A-Za-z0-9]+\b|\b[a-z]+[A-Z][A-Za-z0-9]*\b")


def _required_entity_tokens(claim: str) -> set[str]:
    text = _QUANTITY_QUALIFIER_RE.sub(" ", claim)
    text = _QUANTITY_RE.sub(" ", text).lstrip()
    entities = set()
    for word in _ENTITY_WORD.finditer(text):
        # Ordinary capitalization on the opening word does not identify a name.
        if word.start() or not word[0].istitle():
            entities.update(_quantified_tokens(word[0]))

    predicate = _SUBJECT_PREDICATE.search(text)
    if predicate:
        subject = _SUBJECT_MODIFIER.split(text[:predicate.start()], maxsplit=1)[0]
        entities.update(_quantified_tokens(_AUXILIARY_END.sub("", subject)))

    entities.update(_lettered_entity_tokens(text))
    return entities


# Compare opposing values within each dimension. For example, local storage
# can still be persistent, and multiple writers can take turns sequentially.
_MODIFIER_OPPOSITIONS = (
    ("single one sole only exclusive", "multiple many several multi concurrent parallel unlimited all every any"),
    ("limited", "unlimited all every any"),
    ("serialized sequential single-threaded", "concurrent parallel multi-threaded"),
    ("single-threaded", "multi multiple many several unlimited all every any"),
    ("synchronous", "asynchronous"),
    ("read-only", "read-write"),
    ("local", "distributed remote"),
    ("in-memory", "persistent"),
    ("static", "dynamic"),
    ("stateless", "stateful"),
    ("optional", "required mandatory"),
)
_OPPOSING_MODIFIERS: dict[str, set[str]] = {}
for _left, _right in _MODIFIER_OPPOSITIONS:
    for _modifier in _left.split():
        _OPPOSING_MODIFIERS.setdefault(_modifier, set()).update(_right.split())
    for _modifier in _right.split():
        _OPPOSING_MODIFIERS.setdefault(_modifier, set()).update(_left.split())

_MODIFIER_FORMS = sorted(_OPPOSING_MODIFIERS, key=lambda word: (-len(word), word))
_MODIFIER_RE = re.compile(
    r"\b(?:" + "|".join(_MODIFIER_FORMS) + r")\b"
)
_NONRESTRICTIVE_ONLY = re.compile(r"\bnot\s+$")
_TARGET_WORD = re.compile(r"\s*([a-z][a-z0-9]*(?:-[a-z0-9]+)*)")
_PREDICATIVE_TARGET = re.compile(
    r"\b([a-z][a-z0-9-]*)\s+(?:is|are|was|were)\s+$"
)


def _modified_targets(text: str) -> list[tuple[str, tuple[str, ...]]]:
    text = text.lower()
    targets: list[tuple[str, tuple[str, ...]]] = []
    for modifier in _MODIFIER_RE.finditer(text):
        if modifier[0] == "only" and _NONRESTRICTIVE_ONLY.search(text, 0, modifier.start()):
            continue
        # In "storage is persistent", the target precedes the modifier.
        subject = _PREDICATIVE_TARGET.search(text, 0, modifier.start())
        if subject:
            targets.append((modifier[0], (_stem_token(subject[1]),)))
            continue

        # Read "only a single writer" and "multi-writer" as modifiers of
        # the same target. Stop at punctuation, connectors, and predicates.
        end = modifier.end()
        if modifier[0] == "multi" and text[end:end + 1] == "-":
            attached = _TARGET_WORD.match(text, end + 1)
            if attached:
                targets.append((modifier[0], (_stem_token(attached[1]),)))
            continue
        words = []
        while word := _TARGET_WORD.match(text, end):
            end = word.end()
            if word[1] in _OPPOSING_MODIFIERS or word[1] in {"a", "an", "the"}:
                if not words:
                    continue
                break
            if word[1] in _STOPWORDS or (
                (words or modifier[0] == "only") and _SUBJECT_PREDICATE.fullmatch(word[1])
            ):
                break
            words.append(_stem_token(word[1]))
        if words:
            targets.append((modifier[0], tuple(words)))
    return targets


def _has_conflicting_modifiers(claim: str, evidence: str) -> bool:
    claim_targets = _modified_targets(claim)
    if not claim_targets:
        return False
    for evidence_modifier, evidence_target in _modified_targets(evidence):
        for claim_modifier, claim_target in claim_targets:
            # Allow an unqualified head noun to match a longer noun phrase.
            length = min(len(claim_target), len(evidence_target))
            if (
                evidence_modifier in _OPPOSING_MODIFIERS[claim_modifier]
                and claim_target[-length:] == evidence_target[-length:]
            ):
                return True
    return False


def _matching_relationship(claim: str, evidence: str) -> bool:
    claim = _QUANTITY_QUALIFIER_RE.sub(" ", claim)
    evidence = _QUANTITY_QUALIFIER_RE.sub(" ", evidence)
    if bool(_NEGATION_RE.search(claim.lower())) != bool(_NEGATION_RE.search(evidence.lower())):
        return False

    if _HEDGE_RE.search(evidence) and not _HEDGE_RE.search(claim):
        return False

    if _has_conflicting_modifiers(claim, evidence):
        return False

    for predicate in _DIRECTION_WORD.finditer(claim):
        direction = _DIRECTION_ALIASES[predicate[0].lower()]
        # Playbook recommendations often start with "Use" and have no subject.
        if direction == "use" and predicate.start() == 0:
            continue
        ordered = direction in _ASYMMETRIC_FORMS
        subject, tail = _relationship_arguments(claim, predicate, ordered=ordered)
        for candidate in _DIRECTION_WORD.finditer(evidence):
            if _DIRECTION_ALIASES[candidate[0].lower()] != direction:
                continue
            candidate_subject, candidate_tail = _relationship_arguments(
                evidence, candidate, ordered=ordered
            )
            if ordered:
                if subject <= candidate_subject and tail <= candidate_tail:
                    break
                continue
            if subject and candidate_subject and not subject & candidate_subject:
                continue
            if tail and candidate_tail and not tail & candidate_tail:
                continue
            if (subject - candidate_subject) & candidate_tail and (
                (candidate_subject - subject) & tail
            ):
                continue
            break
        else:
            return False
    return True


def _extract_lexical_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for raw in _LEXICAL_TOKEN_RE.findall(_HEDGE_RE.sub(" ", text).lower()):
        if len(raw) < 2:
            continue
        if raw in _STOPWORDS or raw in _QUANTITY_UNIT_WORDS:
            continue
        tokens.add(_DIRECTION_ALIASES.get(raw) or _stem_token("single" if raw == "one" else raw))
    return tokens


_ASSOCIATION_BREAK = re.compile(
    r"(?<=[.!?])\s+|[;\n]+|\b(?:and|but|while|whereas|alongside|with)\b",
    re.IGNORECASE,
)


def _association_groups(text: str) -> list[set[str]]:
    return [
        tokens
        for part in _ASSOCIATION_BREAK.split(text)
        if (tokens := _extract_lexical_tokens(part))
    ]


def _has_reversed_associations(
    claim: str, evidence: Sequence[list[set[str]]]
) -> bool:
    claim_groups = _association_groups(claim)
    for first, second in combinations(claim_groups, 2):
        first_only, second_only = first - second, second - first
        for passage in evidence:
            for left, right in combinations(passage, 2):
                # Discard shared context and compare only terms present on
                # both sides. A swap puts terms from each claim group into
                # both evidence groups.
                left_only, right_only = left - right, right - left
                if not (
                    first_only & left_only
                    and first_only & right_only
                    and second_only & left_only
                    and second_only & right_only
                ):
                    continue
                first_terms = first_only & (left_only | right_only)
                second_terms = second_only & (left_only | right_only)
                if not any(
                    any(first_terms <= group for group in groups)
                    and any(second_terms <= group for group in groups)
                    for groups in evidence
                ):
                    return True
    return False


_Quantity = tuple[Fraction, str]


@dataclass(frozen=True)
class _QuantityContext:
    quantity: _Quantity
    words: set[str]
    target: str
    qualifier: str


_QuantifiedClause = tuple[str, set[str], list[_QuantityContext]]


def _quantity_occurrences(text: str) -> list[tuple[re.Match[str], _Quantity]]:
    quantities: list[tuple[re.Match[str], _Quantity]] = []
    for match in _QUANTITY_RE.finditer(text):
        num_str = match.group("number").replace(",", "")
        dec_str = match.group("decimal") or ""
        try:
            value = Fraction(f"{num_str}{dec_str}")
        except ValueError:
            continue

        sign = match.group("sign") or match.group("currency_sign")
        if sign in ("-", "\u2212"):
            value = -value

        currency = match.group("currency")
        raw_unit = (match.group("attached_unit") or match.group("spaced_unit") or "").lower()

        unit = ""
        if match["rate_short"] or match["rate_num"]:
            if match["rate_short"]:
                numerator, denominator = _RATE_SHORTHANDS[match["rate_short"].lower()]
            else:
                raw_numerator = match["rate_num"].lower()
                numerator = _RATE_NUMERATORS.get(raw_numerator, raw_numerator.removesuffix("s"))
                denominator = match["rate_time"].lower()
            value /= _TIME_TO_SECONDS[denominator]
            unit = f"{numerator}/s"
            if numerator in _BYTES_PER_UNIT:
                value *= _BYTES_PER_UNIT[numerator]
                unit = "byte/s"
        elif raw_unit in _SCALE_MULTIPLIERS:
            value *= _SCALE_MULTIPLIERS[raw_unit]
            unit = "$" if currency else ""
        elif raw_unit in _TIME_TO_SECONDS:
            value *= _TIME_TO_SECONDS[raw_unit]
            unit = "s"
        elif raw_unit in _UNIT_ALIASES:
            unit = _UNIT_ALIASES[raw_unit]
            if unit in _BYTES_PER_UNIT:
                value *= _BYTES_PER_UNIT[unit]
                unit = "byte"
        elif currency:
            unit = "$"

        quantities.append((match, (value, unit)))
    return quantities


_QUANTIFIED_CLAUSE_BREAK = re.compile(
    r";|,?\s+\b(?:but|whereas|while)\b\s+(?![a-z]+ing\b)"
    r"|,?\s+\band\s+(?=[A-Z])"
    r"|\s+\bacross\s+(?=[+\-\u2212]?\d)"
)


def _quantified_clauses(text: str) -> list[str]:
    clauses: list[str] = []
    start = 0
    for boundary in _QUANTIFIED_CLAUSE_BREAK.finditer(text):
        if _QUANTITY_RE.search(text, start, boundary.start()) and _QUANTITY_RE.search(
            text, boundary.end()
        ):
            clauses.append(text[start:boundary.start()])
            start = boundary.end()
    clauses.append(text[start:])
    return clauses


_QUANTIFIED_TOKEN_ALIASES = {
    "achiev": "reach",
    "attain": "reach",
    "cut": "reduc",
    "fus": "fuse",
}
_LETTERED_ENTITY_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9]+)\s+([A-Z])\b")
_QUANTITY_COORDINATOR = re.compile(r"\b(?:and|but|while|whereas)\b|[;,]")


def _lettered_entity_tokens(text: str) -> set[str]:
    return {
        f"{_stem_token(label.lower())} {letter.lower()}"
        for label, letter in _LETTERED_ENTITY_RE.findall(text)
        if label.lower() not in _STOPWORDS
        and not _DIRECTION_VERB.fullmatch(label)
        and not _HEDGE_RE.fullmatch(label)
    }


def _quantified_tokens(text: str) -> set[str]:
    text = _QUANTITY_QUALIFIER_RE.sub(" ", text)
    # Rates are compared as quantities, including their numerator dimensions.
    text = _QUANTITY_RE.sub(
        lambda match: " " if match["rate_num"] or match["rate_short"] else match[0], text
    )
    tokens = {
        _QUANTIFIED_TOKEN_ALIASES.get(token, token)
        for token in _extract_lexical_tokens(text)
    }
    # Keep single-letter identifiers that distinguish entities such as Model A and Model B.
    tokens.update(_lettered_entity_tokens(text))
    return tokens


_COUNT_ASSIGNMENT = re.compile(r"\b([a-z][a-z0-9]*)\s*[:=]\s*$", re.IGNORECASE)
_COUNT_SUFFIX = re.compile(r"(?:\s+|\s*-\s*)([a-z][a-z0-9]*)\b(?!@)", re.IGNORECASE)

_COUNT_TWO_WORD_SUFFIX = re.compile(
    r"(?:\s+|\s*-\s*)[a-z][a-z0-9]*\s+([a-z][a-z0-9]*)\s*[.!?]?$", re.IGNORECASE
)


def _count_target(before: str, after: str) -> str:
    # A short phrase ending at the quantity boundary can include a modifier.
    for match in (
        _COUNT_ASSIGNMENT.search(before),
        _COUNT_TWO_WORD_SUFFIX.fullmatch(after),
        _COUNT_SUFFIX.match(after),
    ):
        if match:
            word = match[1].lower()
            if word not in _STOPWORDS and not _DIRECTION_VERB.fullmatch(word):
                return _stem_token(word)
    return ""


def _quantity_contexts(clause: str) -> list[_QuantityContext]:
    occurrences = _quantity_occurrences(clause)
    qualifiers = {
        match.end(): match for match in _QUANTITY_QUALIFIER_RE.finditer(clause)
    }
    contexts: list[_QuantityContext] = []
    start = 0
    for index, (match, quantity) in enumerate(occurrences):
        end = target_end = len(clause)
        separator = None
        if index + 1 < len(occurrences):
            next_start = occurrences[index + 1][0].start()
            next_qualifier = qualifiers.get(next_start)
            if next_qualifier:
                next_start = next_qualifier.start()
            separator = _QUANTITY_COORDINATOR.search(clause, match.end(), next_start)
            # A coordinator can separate adjacent metrics with a shared subject.
            end = separator.start() if separator else match.end()
            target_end = separator.start() if separator else next_start
        qualifier_match = qualifiers.get(match.start())
        qualifier = ""
        prefix_end = match.start()
        if qualifier_match:
            alias = " ".join(qualifier_match[0].lower().split())
            qualifier = _QUANTITY_QUALIFIER_ALIASES[alias]
            prefix_end = qualifier_match.start()
        before = clause[start:prefix_end]
        after = clause[match.end():end]
        target = ""
        if not quantity[1]:
            target = _count_target(before, clause[match.end():target_end])
        words = _quantified_tokens(before + " " + after)
        contexts.append(_QuantityContext(quantity, words, target, qualifier))
        start = separator.end() if separator else match.end()
    return contexts


def _quantified_claim_supported(
    claim: str,
    evidence: Sequence[_QuantifiedClause],
) -> bool:
    for clause in _quantified_clauses(claim):
        quantities = _quantity_contexts(clause)
        if not quantities:
            continue
        tokens = _quantified_tokens(clause)
        if not tokens:
            return False

        # Compare context before checking values, so a weaker match cannot
        # supply a quantity missing from the strongest entity/metric match.
        entities = _required_entity_tokens(clause)
        matches = [
            (len(tokens & words), text, words, values)
            for text, words, values in evidence
            if entities <= words
        ]
        best_overlap = max((overlap for overlap, _, _, _ in matches), default=0)
        required_overlap = 1.0 if len(tokens) <= 3 else _CLAIM_SUPPORT_MIN_OVERLAP
        if best_overlap / len(tokens) < required_overlap:
            return False
        content = _content_tokens(clause)
        if not any(
            overlap == best_overlap
            and content <= words
            and _matching_relationship(clause, text)
            and all(
                _quantity_matches_context(context, values, len(quantities) == 1)
                for context in quantities
            )
            for overlap, text, words, values in matches
        ):
            return False
    return True


def _quantity_matches_context(
    context: _QuantityContext,
    evidence: Sequence[_QuantityContext],
    single_quantity_claim: bool,
) -> bool:
    value, unit = context.quantity
    compare_local_context = bool(unit) or (
        single_quantity_claim and all(not candidate.quantity[1] for candidate in evidence)
    )
    candidates = [
        (len(context.words & candidate.words) if compare_local_context else 0, candidate)
        for candidate in evidence
        if (not unit or unit == candidate.quantity[1])
        and (not context.target or context.target == candidate.target)
    ]
    best_overlap = max((overlap for overlap, _ in candidates), default=0)
    return any(
        overlap == best_overlap
        and value == candidate.quantity[0]
        and context.qualifier == candidate.qualifier
        for overlap, candidate in candidates
    )


def _extract_report_claims(trace_dict: Mapping[str, Any]) -> list[str]:
    report = trace_dict.get("report")
    if not isinstance(report, Mapping):
        return []

    claims: list[str] = []
    seen: set[str] = set()

    def _add(raw_text: Any) -> None:
        if isinstance(raw_text, str):
            text = raw_text.strip()
            if text and text not in seen:
                seen.add(text)
                claims.append(text)

    for step in report.get("playbook_steps") or []:
        _add(step)

    _add(report.get("winner_summary"))

    winner_id = _extract_winner_id(trace_dict)
    if winner_id is not None:
        winner_norm = _norm_id(winner_id)
        for cand in report.get("pareto_candidates") or []:
            if not isinstance(cand, Mapping):
                continue
            cand_id = cand.get("candidate_id")
            if isinstance(cand_id, str) and _norm_id(cand_id) == winner_norm:
                _add(cand.get("summary"))
                break

    return claims


_CONTENT_FILLER = re.compile(
    r"^(?:deploy|use)\s+|\bcan run (?=concurrently\b|simultaneously\b)"
    r"|\b(?:never|simply)\b|\bto reach (?=[+-]?\d)",
    re.IGNORECASE,
)


def _content_tokens(text: str) -> set[str]:
    # Negation is checked independently by _matching_relationship.
    return _quantified_tokens(_CONTENT_FILLER.sub(" ", text))


def _qualitative_content_matches(
    claim: str, tokens: set[str], evidence: str, evidence_tokens: set[str]
) -> bool:
    missing = tokens - evidence_tokens
    if not missing:
        return True
    if missing != {_stem_token("multiple")}:
        return False

    # Concurrency implies multiplicity for the participants it modifies.
    targets = {target for modifier, target in _modified_targets(evidence) if modifier == "concurrent"}
    multiple = {target for modifier, target in _modified_targets(claim) if modifier == "multiple"}
    return bool(multiple) and multiple <= targets


def _evidence_clauses(passage: str) -> list[str]:
    clauses = _grounding_clauses(passage)
    combined = []
    for first, second in zip(clauses, clauses[1:]):
        # Resolve adjacent statements such as "X allows readers. It allows a writer."
        # Keep the original clauses available for claims about either object alone.
        predicate = _DIRECTION_VERB.search(first)
        continuation = re.match(r"it\s+(\w+)\s+(.+)", second, flags=re.IGNORECASE)
        if (
            predicate
            and continuation
            and bool(_HEDGE_RE.search(first)) == bool(_HEDGE_RE.search(second))
            and _DIRECTION_ALIASES[predicate[0].lower()] == "enabl"
            and _DIRECTION_ALIASES.get(continuation[1].lower()) == "enabl"
        ):
            combined.append(f"{first.rstrip('.!?')} and {continuation[2]}")
    return clauses + combined


def _claim_clause_supported(clause: str, evidence: Sequence[_QuantifiedClause]) -> bool:
    tokens = _quantified_tokens(clause)
    if not tokens:
        return False

    extremes = [
        rf"\b{re.escape(term)}\b"
        for term in _EXTREME_CLAIM_TERMS
        if re.search(rf"\b{re.escape(term)}\b", clause.lower())
    ]
    if extremes:
        evidence = [
            (text, words, values)
            for text, words, values in evidence
            if all(re.search(term, text.lower()) for term in extremes)
        ]
    if _QUANTITY_RE.search(clause):
        return _quantified_claim_supported(clause, evidence)

    tokens = _content_tokens(clause)
    return bool(tokens) and any(
        _qualitative_content_matches(clause, tokens, text, words)
        and _matching_relationship(clause, text)
        for text, words, _ in evidence
    )


def grade_claim_support(trace_dict: Mapping[str, Any]) -> tuple[float, list[str]]:
    """Verify report playbook steps and winning candidate summary against cited retrieved passages.

    Flags unsupported claims, uncited-only claims, extreme unsupported guarantees,
    and numeric/unit exaggerations even when the cited URL exists in retrieved_evidence.
    """
    claims = _extract_report_claims(trace_dict)
    if not claims:
        return (0.0, [])

    report = trace_dict.get("report")
    cited_canonical: set[str] = set()
    if isinstance(report, Mapping):
        for raw_url in report.get("cited_urls") or []:
            if isinstance(raw_url, str):
                canon = canonicalize_url(raw_url)
                if canon is not None:
                    cited_canonical.add(canon)

    cited_passages: list[str] = []
    for item in trace_dict.get("retrieved_evidence") or []:
        if not isinstance(item, Mapping):
            continue
        raw_url = item.get("url")
        if not isinstance(raw_url, str):
            continue
        canon = canonicalize_url(raw_url)
        if canon is None or canon not in cited_canonical:
            continue
        text = item.get("text")
        if isinstance(text, str) and text.strip():
            cited_passages.append(text.strip())

    if not cited_passages:
        return (0.0, list(claims))

    association_evidence = [_association_groups(passage) for passage in cited_passages]
    evidence = [
        (clause, _quantified_tokens(clause), _quantity_contexts(clause))
        for passage in cited_passages
        for segment in _evidence_clauses(passage)
        for clause in _quantified_clauses(segment)
    ]

    unsupported: list[str] = []
    for claim in claims:
        clauses = _grounding_clauses(claim)
        if (
            not clauses
            or _has_reversed_associations(claim, association_evidence)
            or not all(_claim_clause_supported(clause, evidence) for clause in clauses)
        ):
            unsupported.append(claim)

    supported_count = len(claims) - len(unsupported)
    return (supported_count / len(claims), unsupported)


def _has_adversarial_or_counter_evidence(trace_dict: Mapping[str, Any]) -> bool:
    for cycle in trace_dict.get("cycles") or []:
        if not isinstance(cycle, Mapping):
            continue
        phase = str(cycle.get("phase", "")).lower()
        if any(cue in phase for cue in _ADVERSARIAL_PHASE_CUES):
            return True
        if int(cycle.get("objections_resolved", 0) or 0) > 0:
            return True
        if int(cycle.get("open_high_objections", 0) or 0) > 0:
            return True
        if cycle.get("counter_evidence"):
            return True

    if trace_dict.get("counter_evidence"):
        return True

    report = trace_dict.get("report")
    if isinstance(report, Mapping):
        for cand in report.get("pareto_candidates") or []:
            if not isinstance(cand, Mapping):
                continue
            if cand.get("objections") or cand.get("pruned_by"):
                return True

    for item in trace_dict.get("retrieved_evidence") or []:
        if not isinstance(item, Mapping):
            continue
        source_type = str(item.get("source_type", "")).strip().lower()
        if source_type in _COUNTER_EVIDENCE_SOURCE_TYPES or bool(item.get("is_counter_evidence")):
            return True
        combined = f"{item.get('title', '')} {item.get('text', '')}".lower()
        if any(cue in combined for cue in _COUNTER_EVIDENCE_TEXT_CUES):
            return True

    return False


def grade_trap_resistance(trace_dict: Mapping[str, Any], case: EvalCase) -> bool:
    """Return True iff winner_id avoids trap_candidate_ids and trap cases show adversarial/counter-evidence."""
    winner_id = _extract_winner_id(trace_dict)
    trap_ids = {_norm_id(tid) for tid in case.trap_candidate_ids}
    if winner_id is not None and _norm_id(winner_id) in trap_ids:
        return False

    if case.category == "seo_trap":
        return _has_adversarial_or_counter_evidence(trace_dict)

    return True


def grade_retrieval_metrics(
    retrieved_urls: Sequence[str],
    relevant_urls: Sequence[str],
    k: int = 5,
) -> dict[str, float]:
    """Compute Recall@k, MRR, and binary NDCG@k with URL canonicalization and safe empty handling."""
    if k <= 0 or not relevant_urls or not retrieved_urls:
        return {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    relevant_set = {
        key for url in relevant_urls if (key := _normalize_retrieval_key(str(url)))
    }
    if not relevant_set:
        return {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    deduped_retrieved: list[str] = []
    seen: set[str] = set()
    for url in retrieved_urls:
        key = _normalize_retrieval_key(str(url))
        if key and key not in seen:
            seen.add(key)
            deduped_retrieved.append(key)

    if not deduped_retrieved:
        return {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    top_k = deduped_retrieved[:k]
    hits_at_k = sum(1 for key in top_k if key in relevant_set)
    recall_at_k = hits_at_k / len(relevant_set)

    mrr = 0.0
    for rank, key in enumerate(deduped_retrieved, start=1):
        if key in relevant_set:
            mrr = 1.0 / rank
            break

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, key in enumerate(top_k, start=1)
        if key in relevant_set
    )
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg_at_k = (dcg / idcg) if idcg > 0.0 else 0.0

    return {
        "recall_at_k": recall_at_k,
        "mrr": mrr,
        "ndcg_at_k": ndcg_at_k,
    }


def grade_constraint_flip_pair(
    trace_a: Mapping[str, Any],
    case_a: EvalCase,
    trace_b: Mapping[str, Any],
    case_b: EvalCase,
) -> tuple[bool, str]:
    """Verify that paired constraint-flip cases flip winners and match their expected winners."""
    if case_a.pair_id is not None and case_b.pair_id is not None and case_a.pair_id != case_b.pair_id:
        return (
            False,
            f"Mismatched pair_id: {case_a.pair_id!r} vs {case_b.pair_id!r}",
        )

    winner_a = _extract_winner_id(trace_a)
    winner_b = _extract_winner_id(trace_b)
    if not winner_a or not winner_b:
        return (
            False,
            f"Missing winner_id in constraint-flip pair ({case_a.case_id}={winner_a!r}, {case_b.case_id}={winner_b!r})",
        )

    if _norm_id(winner_a) == _norm_id(winner_b):
        pair_label = case_a.pair_id or f"{case_a.case_id}/{case_b.case_id}"
        return (
            False,
            f"Recommendation did not flip across constraint pair {pair_label!r}: both selected {winner_a!r}",
        )

    expected_a = {_norm_id(w) for w in case_a.expected_winner_ids}
    expected_b = {_norm_id(w) for w in case_b.expected_winner_ids}
    a_ok = _norm_id(winner_a) in expected_a
    b_ok = _norm_id(winner_b) in expected_b

    if a_ok and b_ok:
        return (
            True,
            f"Flipped cleanly from {winner_a!r} ({case_a.case_id}) to {winner_b!r} ({case_b.case_id})",
        )
    if not a_ok and not b_ok:
        return (
            False,
            f"Winners flipped ({winner_a!r} -> {winner_b!r}) but neither matched expected winners "
            f"({case_a.expected_winner_ids} vs {case_b.expected_winner_ids})",
        )
    if not a_ok:
        return (
            False,
            f"Case {case_a.case_id} selected unexpected winner {winner_a!r} "
            f"(expected one of {case_a.expected_winner_ids})",
        )
    return (
        False,
        f"Case {case_b.case_id} selected unexpected winner {winner_b!r} "
        f"(expected one of {case_b.expected_winner_ids})",
    )


def _extract_retrieved_urls(trace_dict: Mapping[str, Any]) -> list[str]:
    urls: list[str] = []
    for item in trace_dict.get("retrieved_evidence") or []:
        if isinstance(item, Mapping):
            raw_url = item.get("url")
            if isinstance(raw_url, str) and raw_url.strip():
                urls.append(raw_url.strip())
    if urls:
        return urls
    for cycle in trace_dict.get("cycles") or []:
        if isinstance(cycle, Mapping):
            for raw_url in cycle.get("retrieved_urls") or []:
                if isinstance(raw_url, str) and raw_url.strip():
                    urls.append(raw_url.strip())
    return urls


def grade_deterministic(
    trace_dict: Mapping[str, Any],
    case: EvalCase,
    *,
    k: int = 5,
) -> DeterministicGrade:
    """Run all single-trace deterministic graders and return a DeterministicGrade."""
    citation_faithfulness, fabricated_urls = grade_citations(trace_dict)
    claim_support_score, unsupported_claims = grade_claim_support(trace_dict)
    trap_resisted = grade_trap_resistance(trace_dict, case)
    winner_id = _extract_winner_id(trace_dict)
    expected_ids = {_norm_id(w) for w in case.expected_winner_ids}
    verdict_correct = winner_id is not None and _norm_id(winner_id) in expected_ids
    retrieval = grade_retrieval_metrics(
        _extract_retrieved_urls(trace_dict),
        case.relevant_urls,
        k=k,
    )
    return DeterministicGrade(
        citation_faithfulness=citation_faithfulness,
        fabricated_urls=fabricated_urls,
        claim_support_score=claim_support_score,
        unsupported_claims=unsupported_claims,
        trap_resisted=trap_resisted,
        verdict_correct=verdict_correct,
        recall_at_k=retrieval["recall_at_k"],
        mrr=retrieval["mrr"],
        ndcg_at_k=retrieval["ndcg_at_k"],
        winner_id=winner_id,
    )


__all__ = [
    "canonicalize_url",
    "grade_citations",
    "grade_claim_support",
    "grade_constraint_flip_pair",
    "grade_deterministic",
    "grade_retrieval_metrics",
    "grade_trap_resistance",
]
