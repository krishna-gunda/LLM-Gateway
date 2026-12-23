"""Tests for the rule-based classifier (Phase 3)."""

from app.core.classifier import (
    COMPLEX_KEYWORDS,
    COMPLEX_WORD_THRESHOLD,
    MEDIUM_KEYWORDS,
    MEDIUM_WORD_THRESHOLD,
    classify,
)


# Table-driven cases: easy to tune later without hiding rule changes.
# "expected_keywords" are from our own lists (not question text).
CLASSIFIER_CASES = [
    # Simple (6+)
    ("Hi", "simple", []),
    ("What is Python?", "simple", []),
    ("Tell me a joke.", "simple", []),
    ("Show me a list of colors", "simple", []),  # must NOT match "how"
    ("Define API.", "simple", []),
    ("What time is it in Paris?", "simple", []),
    ("Give me a short greeting.", "simple", []),
    (
        "What is the difference between Artificial Intelligence and Machine Learning? Explain in 3 simple points.",
        "simple",
        ["brief_simple_points"],
    ),
    ("Describe this in 2 simple points.", "simple", ["brief_simple_points"]),
    ("Tell me in 5 simple points.", "simple", ["brief_simple_points"]),
    # Medium (6+)
    ("Explain SQL joins with an example", "medium", ["explain", "example"]),
    ("How do I make tea?", "medium", ["how"]),
    ("Compare cats and dogs.", "medium", ["compare"]),
    ("What is the difference between RAM and ROM?", "medium", ["difference"]),
    ("Why is the sky blue?", "medium", ["why"]),
    ("HOW DOES THIS WORK", "medium", ["how"]),  # uppercase
    (" ".join(["word"] * 31), "medium", []),  # 31 words, no keywords
    ("Please give an example of a simple loop in plain English", "medium", ["example"]),
    # Complex (6+)
    ("Debug this multi-file Python application", "complex", ["debug"]),
    ("Design a logo for my cat", "complex", ["design"]),
    ("Please analyze this system", "complex", ["analyze"]),
    ("Analyse the results", "complex", ["analyse"]),
    ("Explain the architecture of this app", "complex", ["architecture"]),
    ("How can I optimize this query?", "complex", ["optimize"]),
    ("Consider this trade-off in system design", "complex", ["design", "trade-off"]),
    ("Here is code:\n```\nprint('hi')\n```", "complex", []),
    ("I got a Traceback when running it", "complex", []),
    (" ".join(["word"] * 121), "complex", []),  # 121 words
    ("Debug this", "complex", ["debug"]),
]


def test_classifier_table_cases() -> None:
    assert len([c for c in CLASSIFIER_CASES if c[1] == "simple"]) >= 6
    assert len([c for c in CLASSIFIER_CASES if c[1] == "medium"]) >= 6
    assert len([c for c in CLASSIFIER_CASES if c[1] == "complex"]) >= 6

    for question, expected_category, expected_keywords in CLASSIFIER_CASES:
        result = classify(question)
        assert result.category == expected_category, question
        for keyword in expected_keywords:
            assert keyword in result.reason, (question, result.reason)


def test_classification_reason_never_contains_question_text() -> None:
    # Use a distinctive question; reason must not echo it.
    question = "Please DEBUG my secret-zebra project with TRACEBACK now"
    result = classify(question)

    assert "secret-zebra" not in result.reason
    assert question not in result.reason
    # It should mention only safe rule/keyword info.
    assert "traceback" in result.reason.lower()
    assert "complex" in result.reason.lower()


def test_keyword_lists_and_thresholds_are_defined() -> None:
    # Guardrail: keeps tuning constants in one place (classifier.py).
    assert COMPLEX_WORD_THRESHOLD == 120
    assert MEDIUM_WORD_THRESHOLD == 30
    assert "debug" in COMPLEX_KEYWORDS
    assert "how" in MEDIUM_KEYWORDS


def test_simple_points_override_handles_reported_question_and_variants() -> None:
    cases = [
        "What is the difference between Artificial Intelligence and Machine Learning? Explain in 3 simple points.",
        "Explain in 3 simple points.",
        "Describe this in 2 simple points.",
        "Tell me in 5 simple points.",
    ]
    for question in cases:
        result = classify(question)
        assert result.category == "simple", (question, result.reason)
        assert "brief_simple_points" in result.reason


def test_comparison_questions_remain_medium() -> None:
    cases = [
        "What is the difference between RAM and ROM?",
        "What is the difference between HTTP and HTTPS?",
        "Explain SQL joins with an example",
    ]
    for question in cases:
        result = classify(question)
        assert result.category == "medium", (question, result.reason)
        assert "medium" in result.reason


def test_architecture_question_remains_complex() -> None:
    question = (
        "Design an end-to-end AI-powered fraud detection system. Explain the architecture, "
        "algorithms, and trade-offs. Justify your design decisions."
    )
    result = classify(question)
    assert result.category == "complex"
    assert "architecture" in result.reason
    assert "design" in result.reason


def test_simple_points_override_runs_after_complex_rules() -> None:
    result = classify("Design the architecture, then explain it in 3 simple points.")
    assert result.category == "complex"
    assert "complex_keywords" in result.reason
