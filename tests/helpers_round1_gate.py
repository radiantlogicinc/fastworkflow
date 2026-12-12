"""Shared test helpers of the round-1 sub-task review gate: the library requests, the scripted remote answers, the
``gated`` context and the readers of a turn's review."""
from __future__ import annotations

import pytest
from fastworkflow.observability import tracing
from fastworkflow.review.review_engine import AWAITING, CONFIRMED
from tests import span_tree
from tests.conftest import script_matcher


@pytest.fixture(autouse=True)
def no_draft_extraction(monkeypatch):
    """The draft's argument extraction is a model call (fix-48np): off here, so these tests keep asserting that the
    review, the gate and the hand-off make no parameter-extraction model call (the guard fixture raises if one is
    made). Drafting with extraction on is covered by tests/test_drafted_subtask_inputs.py."""
    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "off")


EMMA = "who wrote Emma and how many copies do we have"    # heads: a composite command in the top-k (book_by_title)
JOKE = "tell Ann a joke about cats"                        # heads: unsure, no command fits
FIND = "find member Ann Lee"                               # heads: one confident label (find_member)
#: The head's answer for FIND, scripted where a test needs it (tests/scripted_head.py, bd fix-z4l5): one confident
#: label, find_member (a trained head gave 0.92). A test that rests on FIND being a fast path should not rest on a
#: locally trained head (two-word names score lower: "find member Ed Park" got 0.643, under the 0.65 bar).
FIND_ANSWER = {FIND: {"Library/find_member": 0.92}}


#: The remote decision model's answer for the two parts the local model is unsure of (it gives each a list of
#: candidates): EMMA is the composite command ``book_by_title``, and no command fits JOKE, so JOKE is an ad hoc part.
#: Scripted (``script_matcher``), with no model call: these tests used to get it from a live call, because litellm
#: loaded a developer's .env with a ``JEV_API_KEY`` into the process. Without an answer the turn asks which command
#: is meant (the ambiguity question) instead of opening the review.
REMOTE_ANSWERS = {EMMA: {"Library/book_by_title": 0.95, "none": 0.05}, JOKE: {"none": 0.95}}


@pytest.fixture
def remote_decides_emma_and_joke(monkeypatch):
    """The remote decision model answers EMMA and JOKE as ``REMOTE_ANSWERS`` says; any other text gets no answer, so
    the local model's decision stands for it."""
    return script_matcher(monkeypatch, REMOTE_ANSWERS)


@pytest.fixture
def gated(todo):
    """The approval tests' ``todo`` context with the review gate restored (``todo`` bypasses it for those tests), at the
    library's root context, where the sub-tasks are run."""
    vars(todo.ctx).pop("_subtask_gate", None)
    todo.wf.record = todo.library
    return todo


def _split_into(monkeypatch, subtasks):
    """The planner's split (the one model-backed seam before the gate): the sub-tasks it returns."""
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.split_into_subtasks", lambda user_query, **kwargs: list(subtasks))


def _marker(todo) -> str | None:
    """What the last recorded turn's tree says about its review (span contract 63: the review's outcome is on its
    ``fw.review`` span, no longer on the turn's): the review's ``outcome`` (open, accepted, declined, expired; accepted was reviewed before contract 74); with no
    review, ``fast_path`` when a part took the gate's fast path, else ``not_reviewed`` for a turn that went through the
    stages; None for a turn that recorded none."""
    turns = [span for span in todo.sink.spans if span.name == tracing.SPAN_TURN]
    if not turns:
        return None
    spans = [span for span in span_tree.spans(todo.sink) if span.trace_id == turns[-1].trace_id]
    reviews = [span for span in spans if span.name == tracing.SPAN_REVIEW]
    if reviews:
        return reviews[-1].attributes.get("outcome")
    if any(span.name == tracing.SPAN_RESOLVE_PART and span.attributes.get("fast_path") for span in spans):
        return "fast_path"
    return "not_reviewed" if any(span.name == tracing.SPAN_RESOLVE for span in spans) else None


def _open_review(todo):
    record = todo.store.active()
    assert record is not None and record.command == "review_subtasks" and record.kind == "sub_tasks"
    assert record.state == AWAITING
    return record


def _ran(out):
    """The turn's command outputs, without the user's own reply to a question (an ask_user entry)."""
    return [output for output in out.command_outputs if not getattr(output, "ask_user_entry", False)]


def _confirmed(todo):
    return [record for record in todo.store.records if record.state == CONFIRMED]
