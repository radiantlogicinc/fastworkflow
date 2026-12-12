"""Where a part's decision spans are written on the turn path (bd fix-ncau, fix-ndkh, fix-8hiv).

* fix-ncau: the reply to a part's which-command question is an ``fw.intent`` (``reads_reply`` True, ``decided_by``
  ``reply``) and the reply to its values question an ``fw.parameters`` (``reads_reply``, ``retry_round``), each
  written by the "/" path's one writer of that span (``intent_detection.traced_reply``,
  ``parameter_extraction.traced_extraction``) with the part's number, under that part's ``fw.resolve.part``.
* fix-ndkh: an ad hoc step of a reviewed turn reads no decision at its run (its closest commands are its item's), so a
  memo lost between the review and the run (the accept runs in another thread or process) asks the remote model
  nothing again and writes no second ``fw.intent``.
* fix-8hiv: a decision read at the run for a part (the not-run listing's command scores, no agent model) carries the
  part's number.

Library example; the turn's split, the matcher and the extractor are scripted by the repo's fixtures
(``tests/helpers_parameter_loop.py``, ``tests/test_plan_reply_policy.py``). No test calls a model."""
from __future__ import annotations

import pytest

from fastworkflow.core import turn_cache
from fastworkflow.core.turn import TurnStatus
from fastworkflow.observability import tracing
from tests import span_tree
from tests.conftest import script_matcher
from tests.helpers_parameter_loop import (  # noqa: F401
    _reply, HOST, MEMBER, NOTE, no_agent, _offline, _request, _single_note_part)
from tests.helpers_round1_gate import JOKE, REMOTE_ANSWERS, gated  # noqa: F401
from tests.test_approval_binding import (  # noqa: F401
    annotated_library, grant_root, todo, no_live_model, no_model_call_for_parameters)
from tests.test_plan_reply_policy import _open_review_two_step, planner  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

FIND_BOOK, AUTHOR, BOOK_PLAN = "Library/find_book", "Library/author_books", "Library/book_by_title"
RESOLVE_PART_PATH = [tracing.SPAN_TURN, tracing.SPAN_RESOLVE, tracing.SPAN_RESOLVE_PART]


def _reads(sink, name: str) -> list:
    return [span for span in span_tree.named(sink, name) if span.attributes.get("reads_reply") is True]


def _under_its_part(span, sink) -> None:
    """*span* sits under the ``fw.resolve.part`` of its own part, in the turn's resolve stage."""
    assert span_tree.path_of(span, sink) == [*RESOLVE_PART_PATH, span.name], span_tree.render(span_tree.tree(sink))
    parent = span_tree.by_id(sink)[span.parent_span_id]
    assert parent.attributes["part"] == span.attributes["part"]


def test_the_reply_to_a_which_command_question_is_an_intent_span_under_its_part(no_agent, monkeypatch):
    script_matcher(monkeypatch, lambda t: {FIND_BOOK: 0.45, AUTHOR: 0.3, BOOK_PLAN: 0.25, "none": 0.0})
    no_agent.parts = [JOKE]
    asked = no_agent.ctx.process_turn(JOKE, approval_surface=HOST)
    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    assert _reads(no_agent.sink, tracing.SPAN_INTENT) == []

    no_agent.ctx.process_turn(FIND_BOOK, approval_surface=HOST)

    (read,) = _reads(no_agent.sink, tracing.SPAN_INTENT)
    attributes = read.attributes
    assert attributes["part"] == 1 and attributes["decided_by"] == "reply" and attributes["utterance"] == FIND_BOOK
    assert attributes["choices_are"] == "ambiguity" and attributes["layer"] == "question_reply"
    assert attributes["command_name"] == FIND_BOOK and attributes["resolved"] is True
    assert attributes["ambiguous"] is False and attributes["candidate_count"] >= 2
    _under_its_part(read, no_agent.sink)


def test_a_cancel_of_the_which_command_question_is_read_in_the_same_span(no_agent, monkeypatch):
    script_matcher(monkeypatch, lambda t: {FIND_BOOK: 0.45, AUTHOR: 0.3, BOOK_PLAN: 0.25, "none": 0.0})
    no_agent.parts = [JOKE]
    no_agent.ctx.process_turn(JOKE, approval_surface=HOST)
    no_agent.ctx.process_turn("cancel", approval_surface=HOST)
    (read,) = _reads(no_agent.sink, tracing.SPAN_INTENT)
    assert read.attributes["part"] == 1 and read.attributes["command_name"] is None
    assert read.attributes["resolved"] is False
    _under_its_part(read, no_agent.sink)


def test_the_reply_to_a_values_question_is_a_parameters_span_under_its_part(no_agent):
    _single_note_part(no_agent)
    assert _reads(no_agent.sink, tracing.SPAN_PARAMETERS) == []

    still = no_agent.ctx.process_turn(f"member: {MEMBER}", approval_surface=HOST)    # text is still missing
    assert _request(still)["missing"] == ["text"]
    (first,) = _reads(no_agent.sink, tracing.SPAN_PARAMETERS)
    attributes = first.attributes
    assert attributes["part"] == 1 and attributes["command_name"] == "Library/note_member"
    assert attributes["retry_round"] is True and attributes["retry_round_ordinal"] == 1
    assert attributes["extraction_method"] == "stored_merge"
    assert attributes["parameters_valid"] is False and attributes["missing_fields"] == ["text"]
    assert attributes["invalid_fields"] == []
    _under_its_part(first, no_agent.sink)

    no_agent.ctx.process_turn(f"text: {NOTE}", approval_surface=HOST)
    first, second = _reads(no_agent.sink, tracing.SPAN_PARAMETERS)
    assert second.attributes["part"] == 1 and second.attributes["retry_round_ordinal"] == 2
    assert second.attributes["parameters_valid"] is True and "missing_fields" not in second.attributes
    _under_its_part(second, no_agent.sink)


def test_a_decision_read_at_the_run_for_a_part_carries_its_number(no_agent, monkeypatch):
    """No agent model, a part no command fits, answered "none": at its run the not-run entry orders the commands by the
    part's decision (``_part_command_scores``). With the turn's memo gone (the reply ran in another thread or process),
    that decision is made again at the run, and its span carries the part's number (bd fix-8hiv)."""
    script_matcher(monkeypatch, lambda t: {FIND_BOOK: 0.45, AUTHOR: 0.3, BOOK_PLAN: 0.25, "none": 0.0})
    no_agent.parts = [JOKE]
    no_agent.ctx.process_turn(JOKE, approval_surface=HOST)
    turn_cache.begin_turn()            # the memo of the call that decided is not this call's
    out = no_agent.ctx.process_turn("none", approval_surface=HOST)
    assert out.status is TurnStatus.COMPLETED, out.answer
    sink = no_agent.sink
    at_run = [span for span in span_tree.named(sink, tracing.SPAN_INTENT)
              if tracing.SPAN_RUN_PART in span_tree.path_of(span, sink)]
    assert at_run, span_tree.render(span_tree.tree(sink))
    assert [span.attributes.get("part") for span in at_run] == [1] * len(at_run)


def test_every_decision_span_of_a_turn_carries_its_part(no_agent, monkeypatch):
    script_matcher(monkeypatch, lambda t: {FIND_BOOK: 0.45, AUTHOR: 0.3, BOOK_PLAN: 0.25, "none": 0.0})
    no_agent.parts = [JOKE]
    no_agent.ctx.process_turn(JOKE, approval_surface=HOST)
    turn_cache.begin_turn()
    no_agent.ctx.process_turn("none", approval_surface=HOST)
    spans = [*span_tree.named(no_agent.sink, tracing.SPAN_INTENT),
             *span_tree.named(no_agent.sink, tracing.SPAN_PARAMETERS)]
    assert spans and [span for span in spans if span.attributes.get("part") is None] == []


@pytest.mark.usefixtures("recorded_review_router")
def test_an_ad_hoc_step_of_a_reviewed_turn_reads_no_decision_at_its_run(gated, monkeypatch, planner):
    """bd fix-ndkh: the accept of the review runs with the turn's memo gone; the ad hoc step (JOKE) takes its closest
    commands from its reviewed item, so the remote model is not asked about it again and no ``fw.intent`` is written
    under its ``fw.run.part``."""
    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "off")
    _open_review_two_step(gated, monkeypatch)       # EMMA bound to book_by_title, JOKE ad hoc
    planner(gated, *[{"reasoning": "r", "next_steps": "1. Answer the request directly."}] * 6)
    turn_cache.begin_turn()                          # the accept runs in another thread or process
    asked = script_matcher(monkeypatch, REMOTE_ANSWERS)
    gated.script.steps = [("finish", {})] * 2

    out = gated.ctx.process_turn("yes")

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert JOKE not in asked, asked
    sink = gated.sink
    at_run = [span for span in span_tree.named(sink, tracing.SPAN_INTENT)
              if tracing.SPAN_RUN_PART in span_tree.path_of(span, sink)]
    assert at_run == [], span_tree.render(span_tree.tree(sink))
    assert [span for span in span_tree.named(sink, tracing.SPAN_INTENT) if span.attributes.get("part") is None] == []

