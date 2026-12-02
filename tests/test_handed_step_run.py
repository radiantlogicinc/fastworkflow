"""A reviewed step handed to the agent, at the run (bd fix-tlny.3, the engine half).

The review half (tests/test_review_hand_to_agent.py) reads ``agent N`` and clears the step. Here the accepted turn runs:
a handed-over step is planned by the text planner (in the review, where its starting plan is shown, bd fix-5puk; the run
uses that plan) and run by the agent with nothing of the command the user removed
(no re-match, no plan template, no typed planning call, no closest-commands hint); a step that was ad hoc from the start
is never bound by a fresh match at the run either; a write the agent calls inside a handed-over step is asked at call
time under the enforcing approval gate, and with the gate shadowing the review needs the explicit yes; no intent-
learning row is written for a handed-over step, while a command put back and accepted records as before; and a stop
acts on the handed-over step as on any free-form part. The no-agent reason is in tests/test_no_agent_review.py.

Real components on the annotated library copy (the ``gated`` context of the gate's tests): the real gate, review,
agent and tools. Only the model's step choices, the split, the remote decision model's answer and the planner's LM
are scripted, as in the neighbouring review tests. No test calls a model.
"""
from __future__ import annotations

import pytest

from fastworkflow.agent import workflow_agent
from fastworkflow.core import turn_cache
from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine.suspension import STOPPED_ANSWER, STOPPED_NOT_RUN
from fastworkflow.intent import intent_learning as learning
from fastworkflow.observability import tracing
from fastworkflow.review import review_engine, review_proposals
from fastworkflow.review.review_engine import REVISED, proposal_of
from fastworkflow.review.review_proposals import Means
from tests import span_tree
from tests.conftest import script_matcher
from tests.scripted_head import scripted_head  # noqa: F401 - the local head's answer for SURE_WRITE
from tests.test_approval_binding import (  # noqa: F401 - the real agent on a library copy, and the guards
    Script, grant_root, no_live_model, no_model_call_for_parameters, todo)
from tests.test_plan_reply_policy import _open_review_two_step, planner  # noqa: F401
from tests.test_round1_gate import EMMA, JOKE, REMOTE_ANSWERS, _marker, _open_review, _split_into, gated  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401
from tests.test_turn_stop import _stopping, counted  # noqa: F401 - the stop asked for while a model call is in flight
from tests.test_writes_are_reviewed import (  # noqa: F401 - add_note with no approval mark, on book b1
    NOTE, RUN_NOTE, SURE_ANSWER, SURE_WRITE, WRITE, _added, _approvals, annotated_library, book)

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow", "recorded_review_router")

BY_TITLE = "Library/book_by_title"
#: The real planner entry point, kept before the agent context's fixture stubs it (``_make_agent_ctx``).
_REAL_PLANNER = workflow_agent.build_query_with_next_steps
PLAN = "1. Answer the request directly."


@pytest.fixture(autouse=True)
def no_draft_extraction(monkeypatch):
    """The draft's argument extraction is a model call: off, as in the gate's tests."""
    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "off")


@pytest.fixture
def plans(monkeypatch):
    """The planner's real ``build_query_with_next_steps`` (the agent context's fixture stubs it), its calls recorded (the query and the matched command, the
    template and the planning scores it was given), and every typed planning call recorded."""
    calls: list[dict] = []
    typed: list[str] = []
    real = _REAL_PLANNER

    def recording(user_query, session, **kwargs):
        calls.append({"query": user_query, **kwargs})
        return real(user_query, session, **kwargs)

    def typed_call(planning_command, *args, **kwargs):
        typed.append(planning_command.name)
        raise AssertionError("a typed planning call was made")

    monkeypatch.setattr(workflow_agent, "build_query_with_next_steps", recording)
    monkeypatch.setattr(workflow_agent, "typed_planning_call", typed_call)
    return calls, typed


def _plan_spans(env, since: int):
    return [span for span in env.sink.spans[since:] if span.name == "fw.plan"]


def _agent_queries(env, monkeypatch) -> list[str]:
    """The text each agent run of the turn's steps is given (``_call_agent_with_retry``'s ``trace_input``), recorded."""
    seen: list[str] = []
    real = env.ctx._call_agent_with_retry

    def recording(call, *args, **kwargs):
        text = kwargs.get("trace_input")
        if isinstance(text, str) and text.startswith((EMMA, JOKE)):     # not the review frame's own run
            seen.append(text)
        return real(call, *args, **kwargs)

    monkeypatch.setattr(env.ctx, "_call_agent_with_retry", recording)
    return seen


def _initial(calls):
    """The runs' first plans: not a re-plan, and not the review's starting plan (``plan_trigger="review"``, bd fix-5puk),
    which is made before the run."""
    return [call for call in calls
            if not call.get("with_agent_inputs_and_trajectory") and call.get("plan_trigger") != "review"]


# ----------------------------------------------------------------------
# The run: nothing of the removed command reaches the planner or the agent
# ----------------------------------------------------------------------


def test_a_handed_step_whose_goal_matches_a_planning_command_makes_no_typed_call_and_sets_no_template(
        gated, monkeypatch, planner, plans):
    calls, typed = plans
    record = _open_review_two_step(gated, monkeypatch)      # EMMA bound to book_by_title, JOKE ad hoc
    planner(gated, *[{"reasoning": "r", "next_steps": PLAN}] * 6)
    gated.ctx.process_turn("agent 1")
    assert record.state == REVISED
    assert proposal_of(record).items[0].handed_from == f"planning:{BY_TITLE}"
    since = len(gated.sink.spans)
    gated.script.steps = [("finish", {})] * 2
    agent_queries = _agent_queries(gated, monkeypatch)

    out = gated.ctx.process_turn("yes")

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert gated.script.steps == []
    accepted = review_proposals.accepted_subtask_proposal(gated.wf)
    assert accepted.items[0].means == Means() and accepted.items[0].handed_from == f"planning:{BY_TITLE}"
    assert typed == []
    # The handed step's starting plan was made in the review (``agent 1``), with nothing of the removed command ...
    (planned,) = [call for call in calls if call.get("plan_trigger") == "review" and call["query"] == EMMA]
    assert planned.get("planning_command") is None and planned.get("plan_template") is None
    assert planned.get("planning_probabilities") is None
    # ... and the run uses it as shown (bd fix-5puk): no planner call for it at the run.
    assert [call["query"] for call in _initial(calls)] == [JOKE]
    span = _plan_spans(gated, since)[0]
    assert span.attributes["plan_source"] == "review" and span.attributes.get("command") is None
    assert span.attributes["plan"] == PLAN
    # The agent's request is the shown plan with no closest-commands hint.
    assert agent_queries[0] == workflow_agent.next_steps_query(EMMA, PLAN)
    assert "The closest commands are" not in agent_queries[0]
    # No planning command ran: the step went to the agent.
    assert not any(output.command_name == BY_TITLE for output in out.command_outputs)


def test_a_handed_step_is_counted_on_the_review_span_and_named_on_its_run_part(gated, monkeypatch, planner, plans):
    """bd fix-tlny.9: ``fw.review`` counts the steps of the accepted proposal the user handed to the agent
    (``handed_to_agent``), the turn was not kept whole (``as_written``), and the handed step's ``fw.run.part`` names the
    command it was drafted for (``handed_from``); the step ad hoc from the start carries none."""
    _open_review_two_step(gated, monkeypatch)      # EMMA bound to book_by_title, JOKE ad hoc
    planner(gated, *[{"reasoning": "r", "next_steps": PLAN}] * 6)
    gated.ctx.process_turn("agent 1")
    gated.script.steps = [("finish", {})] * 2

    out = gated.ctx.process_turn("yes")

    assert out.status is TurnStatus.COMPLETED, out.answer
    (review,) = span_tree.named(gated.sink, tracing.SPAN_REVIEW)
    assert review.attributes["outcome"] == "reviewed"
    assert review.attributes["handed_to_agent"] == 1 and review.attributes["as_written"] is False
    ran = {span.attributes["part"]: span.attributes for span in span_tree.named(gated.sink, tracing.SPAN_RUN_PART)}
    assert ran[1]["handed_from"] == f"planning:{BY_TITLE}" and ran[1]["means"] == "ad_hoc"
    assert ran[2]["handed_from"] is None


def test_a_step_ad_hoc_from_the_start_is_never_bound_by_a_fresh_match_at_the_run(gated, monkeypatch, planner, plans):
    """The latent hole the hand-over closes for every reviewed ad hoc step: after a session restore the remembered match
    is gone, and a fresh detection that now names a planning command must not bind a command nobody reviewed."""
    calls, typed = plans
    record = _open_review_two_step(gated, monkeypatch)
    assert proposal_of(record).items[1].means == Means()
    planner(gated, *[{"reasoning": "r", "next_steps": PLAN}] * 6)
    # The remembered match is gone and the remote model now names a planning command for JOKE.
    turn_cache.begin_turn()
    asked = script_matcher(monkeypatch, {**REMOTE_ANSWERS, JOKE: {BY_TITLE: 0.97, "none": 0.03}})
    gated.script.steps = [("finish", {})] * 2
    since = len(gated.sink.spans)

    out = gated.ctx.process_turn("yes")

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert JOKE in asked                                    # the run did detect JOKE afresh
    joke = [call for call in _initial(calls) if call["query"].startswith(JOKE)]
    assert joke and joke[0].get("planning_command") is None
    assert typed == []
    commands = [span.attributes["command"] for span in _plan_spans(gated, since)]
    assert BY_TITLE.split("/")[-1] not in commands and BY_TITLE not in commands


# ----------------------------------------------------------------------
# Badge and explicit yes, at run time
# ----------------------------------------------------------------------


def _handed_write_review(book, monkeypatch, scripted_head):
    """A one-part turn the local model alone bound to add_note (a write): reviewed with the explicit-yes rule; then the
    step is handed to the agent."""
    scripted_head(SURE_ANSWER)
    _split_into(monkeypatch, [SURE_WRITE])
    out = book.ctx.process_turn(SURE_WRITE)
    assert out.status is TurnStatus.AWAITING_USER, out.answer
    record = _open_review(book)
    assert [item.means.name for item in proposal_of(record).items] == [WRITE]
    handed = book.ctx.process_turn("agent 1")
    assert handed.status is TurnStatus.AWAITING_USER, handed.answer
    assert proposal_of(record).items[0].handed_from == f"plain:{WRITE}"
    return handed, record


def test_a_write_the_agent_calls_inside_a_handed_step_is_asked_at_call_time(book, monkeypatch, scripted_head):
    """Enforcing gate (the default): the handed step carries no badge, so the turn needs no explicit yes, and the
    agent's add_note inside it is asked through the approval card and runs only on a yes."""
    handed, record = _handed_write_review(book, monkeypatch, scripted_head)
    assert proposal_of(record).badges(book.wf.folderpath) == [""]
    assert not proposal_of(record).changes_data(book.wf.folderpath)
    assert review_engine.CHANGES_DATA_SENTENCE not in handed.answer
    assert review_engine.MAY_CHANGE_DATA_SENTENCE not in handed.answer
    book.script.steps = [RUN_NOTE[0]]
    asked = book.ctx.process_turn("yes")
    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    (approval,) = _approvals(book)
    assert approval.state == "awaiting" and _added(book) == []
    book.script.steps = [RUN_NOTE[1]]
    done = book.ctx.process_turn("yes")
    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _added(book) == [NOTE] and _marker(book) == "reviewed"


def test_with_the_gate_shadowing_a_handed_step_may_change_data_and_needs_the_explicit_yes(
        book, monkeypatch, scripted_head):
    monkeypatch.setenv(review_engine.ENV_SWITCH, "shadow")
    monkeypatch.setenv("LLM_AGENT", "scripted/agent")     # the badge is for a session with an agent model
    handed, record = _handed_write_review(book, monkeypatch, scripted_head)
    assert proposal_of(record).badges(book.wf.folderpath) == [review_proposals.MAY_CHANGE_DATA_BADGE]
    assert review_proposals.MAY_CHANGE_DATA_BADGE in handed.answer
    again = book.ctx.process_turn("sounds good")
    assert again.status is TurnStatus.AWAITING_USER and _added(book) == []
    assert review_engine.MAY_CHANGE_DATA_SENTENCE in again.answer
    book.script.steps = list(RUN_NOTE)
    done = book.ctx.process_turn("yes")
    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _added(book) == [NOTE] and _approvals(book) == []


# ----------------------------------------------------------------------
# Learning
# ----------------------------------------------------------------------


def test_no_learning_row_is_written_for_a_handed_step_and_one_is_for_a_command_put_back(gated, monkeypatch, planner):
    record = _open_review_two_step(gated, monkeypatch)
    planner(gated, *[{"reasoning": "r", "next_steps": PLAN}] * 6)
    gated.ctx.process_turn("agent 1")
    gated.script.steps = [("finish", {})] * 2
    assert gated.ctx.process_turn("yes").status is TurnStatus.COMPLETED
    assert learning.rows(gated.wf.folderpath) == []

    # The same turn again, the command put back before the accept: recorded as the review's confirmation.
    record = _open_review_two_step(gated, monkeypatch)
    gated.ctx.process_turn("agent 1")
    gated.ctx.process_turn(f"step 1: use {BY_TITLE}")
    first = proposal_of(record).items[0]
    assert first.means == Means(kind="planning", name=BY_TITLE) and first.handed_from == ""
    gated.script.steps = [("finish", {})] * 4
    gated.ctx.process_turn("change 1: title=Emma")
    gated.ctx.process_turn("yes")
    rows = learning.rows(gated.wf.folderpath)
    assert [(row["text"], row["command"], row["how"], row["confirmed"]) for row in rows] == [
        (EMMA, BY_TITLE, learning.HOW_REVIEW_ACCEPT, 1)]


# ----------------------------------------------------------------------
# A stop acts on a handed step as on any free-form part
# ----------------------------------------------------------------------


def test_a_stop_during_a_handed_steps_run_ends_it_and_the_later_step_is_not_run(gated, monkeypatch, counted):
    record = _open_review_two_step(gated, monkeypatch)
    gated.ctx.process_turn("agent 1")
    assert proposal_of(record).items[0].handed_from == f"planning:{BY_TITLE}"
    show = ("execute_workflow_query", {"command": "list_branches"})
    gated.script.steps = [_stopping(gated.ctx, show), ("finish", {}), ("finish", {})]
    # The review's starting plans (bd fix-5puk): JOKE when it opened, EMMA when it was handed over. This planner makes
    # none, so the run plans the handed step itself.
    assert counted.plans == [JOKE, EMMA]

    out = gated.ctx.process_turn("yes")

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert counted.plans == [JOKE, EMMA, EMMA]              # the later step was not planned
    assert gated.script.steps == [("finish", {}), ("finish", {})]
    assert out.answer.count(STOPPED_ANSWER) == 1 and out.answer.count(STOPPED_NOT_RUN) == 1
    assert not any(output.command_name == "Library/list_branches" for output in out.command_outputs)
