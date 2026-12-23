"""Rule-based question classifier (Phase 3).

This file decides how "complex" a question looks using simple rules.
It does NOT call any AI model. It only looks at the text.

The reason it returns is safe to log: it only mentions rule names and
keywords from our own lists, never text copied from the question.
Phase 7a adds generic intent patterns tuned on eval/dev.json only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Category = Literal["simple", "medium", "complex"]

# --- Tunable rules (keep these in one place) ---
# If a question has more words than this, we treat it as complex.
COMPLEX_WORD_THRESHOLD = 120
# If a question has more words than this (and is not complex), it is medium.
MEDIUM_WORD_THRESHOLD = 30

# Whole-word keywords (case-insensitive). Keep them lowercase here.
COMPLEX_KEYWORDS: tuple[str, ...] = (
    "architecture",
    "debug",
    "design",
    "trade-off",
    "optimize",
    "analyze",
    "analyse",
)
MEDIUM_KEYWORDS: tuple[str, ...] = (
    "explain",
    "compare",
    "difference",
    "example",
    "why",
    "how",
)

# Simple overrides. Checked after complex signals, before medium signals,
# so "How many ..." is not pulled medium by the generic "how", and explicit
# "in N simple points" requests are not pulled medium by "explain"/"how".
SIMPLE_OVERRIDE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("factual_count", r"\bhow many\b"),
    ("factual_amount", r"\bhow much\b"),
    ("brief_simple_points", r"\bin\s+\d+\s+simple\s+points?\b"),
)

# Medium intent patterns: verification checks and conceptual-purpose questions.
MEDIUM_INTENT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("verify_check", r"\bwhat should (?:i|we) check\b"),
    ("verify_before_trust", r"\bbefore trusting\b"),
    ("purpose", r"\bwhat is\b.*\bused for\b"),
    ("purpose", r"\bwhat are\b.*\bused for\b"),
    ("purpose", r"\bpurpose of\b"),
)

# Complex intent patterns: decisions, triage and trade-off questions. These
# are generic intent shapes, not dataset case IDs or answer wording.
COMPLEX_INTENT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("decision_should_we", r"\bshould we\b"),
    ("decision_what_would_you", r"\bwhat would you\b"),
    ("decision_what_matters", r"\bwhat matters\b"),
    ("decision_what_should_we_do", r"\bwhat should we do\b"),
    ("decision_how_would_you_decide", r"\bhow would you decide\b"),
    ("decision_worth_it", r"\bworth it\b"),
    ("decision_tradeoffs", r"\btrade-offs?\b"),
)


@dataclass(frozen=True)
class Classification:
    """Result of classifying a question."""

    category: Category
    reason: str


def _word_count(text: str) -> int:
    return len(text.split())


def _find_matching_keywords(text: str, keywords: tuple[str, ...]) -> list[str]:
    """Return keywords that appear as whole words (case-insensitive)."""
    lowered = text.lower()
    matches: list[str] = []
    for keyword in keywords:
        # Word boundaries prevent partial matches like "how" inside "show".
        pattern = rf"\b{re.escape(keyword.lower())}\b"
        if re.search(pattern, lowered):
            matches.append(keyword)
    return matches


def _find_matching_patterns(
    text: str, patterns: tuple[tuple[str, str], ...]
) -> list[str]:
    """Return de-duplicated rule names for regexes that match the text."""
    lowered = text.lower()
    matches: list[str] = []
    for name, pattern in patterns:
        if re.search(pattern, lowered) and name not in matches:
            matches.append(name)
    return matches


def classify(question: str) -> Classification:
    """Classify a question into simple, medium, or complex.

    Rules are checked in order; the first match wins.
    """
    word_count = _word_count(question)
    lowered = question.lower()

    # 1) Complex signals: code fence / traceback / complex keywords / decision
    #    intent / very long. The simple override comes only after hard signals.
    has_code_fence = "```" in question
    has_traceback = re.search(r"\btraceback\b", lowered) is not None
    complex_matches = _find_matching_keywords(question, COMPLEX_KEYWORDS)
    complex_intents = _find_matching_patterns(question, COMPLEX_INTENT_PATTERNS)

    if has_code_fence or has_traceback:
        signals: list[str] = []
        if has_code_fence:
            signals.append("code_fence")
        if has_traceback:
            signals.append("traceback")
        return Classification(
            category="complex",
            reason=f"complex: matched signals={signals}, word_count={word_count}",
        )

    if complex_matches:
        return Classification(
            category="complex",
            reason=(
                "complex: matched complex_keywords="
                f"{complex_matches}, word_count={word_count}"
            ),
        )

    if complex_intents:
        return Classification(
            category="complex",
            reason=(
                "complex: matched complex_intents="
                f"{complex_intents}, word_count={word_count}"
            ),
        )

    if word_count > COMPLEX_WORD_THRESHOLD:
        return Classification(
            category="complex",
            reason=(
                "complex: word_count="
                f"{word_count} > COMPLEX_WORD_THRESHOLD={COMPLEX_WORD_THRESHOLD}"
            ),
        )

    # 2) Simple factual overrides, e.g. "How many days ...?".
    simple_overrides = _find_matching_patterns(question, SIMPLE_OVERRIDE_PATTERNS)
    if simple_overrides:
        return Classification(
            category="simple",
            reason=(
                "simple: matched overrides="
                f"{simple_overrides}, word_count={word_count}"
            ),
        )

    # 3) Medium signals: medium keywords / medium intent / somewhat long.
    medium_matches = _find_matching_keywords(question, MEDIUM_KEYWORDS)
    if medium_matches:
        return Classification(
            category="medium",
            reason=(
                "medium: matched medium_keywords="
                f"{medium_matches}, word_count={word_count}"
            ),
        )

    medium_intents = _find_matching_patterns(question, MEDIUM_INTENT_PATTERNS)
    if medium_intents:
        return Classification(
            category="medium",
            reason=(
                "medium: matched medium_intents="
                f"{medium_intents}, word_count={word_count}"
            ),
        )

    if word_count > MEDIUM_WORD_THRESHOLD:
        return Classification(
            category="medium",
            reason=(
                "medium: word_count="
                f"{word_count} > MEDIUM_WORD_THRESHOLD={MEDIUM_WORD_THRESHOLD}"
            ),
        )

    # 4) Default.
    return Classification(
        category="simple",
        reason=f"simple: no complexity signals, word_count={word_count}",
    )
