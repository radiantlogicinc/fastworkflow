"""One rule removes DSPy field markers from every free-text model output (bd fix-i438.6)."""
from __future__ import annotations

from fastworkflow.planning.planning_phases import clean_answer
from fastworkflow.utils.field_markers import strip_field_markers


def test_a_marker_is_removed_wherever_it_is_written():
    assert strip_field_markers("Central has 1 overdue loan. [[ ## completed ## ]]").strip() == \
        "Central has 1 overdue loan."
    assert strip_field_markers("a\n  [[ ## next_steps ## ]]\nb") == "a\n\nb"
    assert strip_field_markers("[[## completed##]]") == ""


def test_text_with_no_marker_is_returned_as_written():
    for text in ("", "list [[x]] here", "a [[ b ]] c", "  spaced  "):
        assert strip_field_markers(text) == text
    assert strip_field_markers(None) == ""


def test_the_answer_cleaner_uses_the_same_rule():
    assert clean_answer("The answer. [[ ## completed ## ]]") == "The answer."


def test_the_conversation_summary_is_stored_without_a_marker(monkeypatch):
    """The trace of bd fix-i438.6: a weak model wrote the end marker inside the summary field."""
    import dspy

    from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext
    from fastworkflow.utils import dspy_utils

    class Summarizer:
        def __init__(self, signature):
            pass

        def __call__(self, **inputs):
            return dspy.Prediction(conversation_summary="Two overdue loans. [[ ## completed ## ]]")

    monkeypatch.setattr(dspy, "ChainOfThought", Summarizer)
    monkeypatch.setattr(dspy_utils, "get_lm", lambda *a, **k: None)
    ctx = WorkflowExecutionContext(run_as_agent=True)
    summary, _ = ctx._extract_conversation_summary(
        "how many loans are overdue", [{"command": "count_overdue", "response": "{\"total\": 2}"}],
        "Two overdue loans.")
    assert summary == "Two overdue loans."
