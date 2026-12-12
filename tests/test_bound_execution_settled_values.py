"""A part bound to an execution command runs with the values settled before the run.

The values of a bound execution step that reaches the run were settled at the gate: drafted and checked there
(``review_proposals.rechecked``), shown in the review and accepted, or given by the user at a value question. The run
(``WorkflowExecutionContext._run_plain_means`` -> ``BoundCommandStep``, a code-written ``name=value`` step) dispatches
the command WITH those values: they are validated (the type and pattern checks and the ``Input``'s validators, with
their rewrites) and no model judges them again: no classifier verdict (``classifier_confirms``, ``classifier_decides``),
no "was this value given" check and no second fill, and a ``classifier_decides`` value is not reset to its default.
The "/" path and the agent's own tool calls keep the classifier checks.

Real components: the annotated library copy, the real agent and tools, the real gate (``gated``). The remote classifier
is the one scripted seam (``command_arguments._check_one`` under a set Jev LM): it answers the opposite of the settled
value, sure, so a call at run time would flip the value; the bound cases fail when it is called.
"""
from __future__ import annotations

import pytest

from fastworkflow.agent import workflow_agent
from fastworkflow.core.turn import TurnStatus
from fastworkflow.observability import tracing
from fastworkflow.parameters import command_arguments
from tests.scripted_head import scripted_head  # noqa: F401 - the local head's answer for FIND
from tests.test_approval_binding import (  # noqa: F401 - the real agent on the annotated library copy, and the guards
    _finish, annotated_library, no_live_model, no_model_call_for_parameters, todo)
from tests.helpers_round1_gate import FIND, FIND_ANSWER, _ran, _split_into, gated  # noqa: F401
from tests.test_turn_stop import counted, no_draft_extraction  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401
from tests.test_bound_execution_answer import _binding, _bound_after_the_gate, _spans

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

SEARCH_NOTES = "Library/search_notes"


@pytest.fixture
def classifier(monkeypatch):
    """The remote classifier, scripted: every check answers the opposite of what was settled, sure (0.99). ``calls``
    lists ``(command, param, request)`` for each check asked."""
    calls: list[tuple[str, str, str]] = []
    opposite = {"where": "books", "withdraw": False}

    def check_one(lm, command, p, request):
        calls.append((command.name, p.name, request))
        return opposite.get(p.name, "both"), 0.99

    monkeypatch.setattr(workflow_agent, "_jev_lm", lambda: object())
    monkeypatch.setattr(command_arguments, "_check_one", check_one)
    return calls


def _ran_with(out, name):
    (ran,) = [o for o in _ran(out) if o.command_name == name and o.command_response.success]
    return ran.command_parameters


def test_a_reviewed_classifier_confirmed_value_runs_as_reviewed_with_no_classifier_call(
        gated, counted, classifier, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=SEARCH_NOTES, inputs={"words": "reminders", "where": "members"})
    gated.script.steps = _finish()
    classifier.clear()                       # the gate's own draft may judge; the run must not
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED
    assert _ran_with(out, SEARCH_NOTES).where == "members"
    assert [call for call in classifier if call[0] == SEARCH_NOTES] == []
    # The part made no model call at all: no agent step, no answer extract, no plan.
    assert (counted.steps, counted.answers, counted.plans) == (0, 0, [])
    assert _binding(gated)["deviation"] is None and _binding(gated)["match"] is True
    # No second parameter stage is written under the command: its own span says how the values were read.
    (command,) = _spans(gated, tracing.SPAN_COMMAND)
    assert command.attributes["parameters_read_by"] == "typed" and command.attributes["parameters_valid"] is True
    # the values were injected after the gate, so any parameter stage of search_notes would be the run's
    assert [span for span in _spans(gated, tracing.SPAN_PARAMETERS)
            if span.attributes.get("command_name") == SEARCH_NOTES] == []


def test_a_reviewed_classifier_decided_bool_is_not_reset_to_its_default(
        gated, counted, classifier, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    library = gated.library
    book = next(iter(library.books.values()))
    _bound_after_the_gate(gated, monkeypatch, means="Book/report_damage", record=book,
                          inputs={"part": "spine", "details": "the spine is split", "withdraw": "true"})
    gated.script.steps = _finish()
    classifier.clear()
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED
    assert _ran_with(out, "Book/report_damage").withdraw is True
    assert [call for call in classifier if call[0] == "Book/report_damage"] == []
    assert (counted.steps, counted.answers, counted.plans) == (0, 0, [])


def test_a_validators_rewrite_still_applies_to_a_settled_value(gated, counted, classifier, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    # find_member's validator reads words for every member as no name to match: it rewrites the query to "".
    _bound_after_the_gate(gated, monkeypatch, inputs={"query": "everyone"})
    gated.script.steps = _finish()
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED
    assert _ran_with(out, "Library/find_member").query == ""
    assert counted.steps == 0


def test_the_agents_own_tool_call_still_runs_the_classifier_check(todo, classifier):
    todo.wf.record = todo.library
    todo.script.steps = [("execute_workflow_query", {"command": "search_notes words=reminders where=members"}),
                         *_finish()]
    out = todo.ctx.process_turn("search the member notes for reminders")

    assert out.status is TurnStatus.COMPLETED
    assert [p for name, p, _ in classifier if name == SEARCH_NOTES] == ["where"]
    # The sure verdict of the classifier stands on the agent's own call, as before.
    assert _ran_with(out, SEARCH_NOTES).where == "books"


def test_a_slash_command_still_runs_the_classifier_check(todo, classifier):
    todo.wf.record = todo.library
    out = todo.ctx.process_turn("/search_notes words=reminders where=members")

    assert [p for name, p, _ in classifier if name == SEARCH_NOTES] == ["where"]
    assert _ran_with(out, SEARCH_NOTES).where == "books"
