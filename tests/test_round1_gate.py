"""The round-1 sub-task review gate (fix-3rsq.plan-review.2.2, .2.3, .2.6, .2.8).

A turn's sub-tasks, after split and merge, either run now (the fast path: one sub-task with an exact command name or a
confident head match) or are reviewed first: the draft proposal, built from real candidates, opens review_subtasks. Real
library copy with its trained heads; the agent is the real agent with a scripted model (the ``todo`` fixture from the
approval tests). The planner's split is the one seam faked here, as the other agent tests fake it. No test calls a model.
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from fastworkflow._workflows.plan_metadata_extraction import resolution

import fastworkflow
from tests import span_tree
from fastworkflow.review import review_proposals
from fastworkflow.agent import workflow_agent
from fastworkflow.observability import tracing
from fastworkflow.review.approval_binding import Surface
from fastworkflow.review.review_engine import AWAITING, CONFIRMED, DECLINED, EXPIRED, PROPOSAL_TTL_SECONDS, proposal_of
from fastworkflow.review.review_proposals import SubTaskProposal
from fastworkflow.core.turn import TurnStatus
from tests.test_approval_binding import (  # noqa: F401 - the real agent on the annotated library copy, and the guards
    _finish, annotated_library, no_live_model, no_model_call_for_parameters, todo)
from tests.conftest import script_matcher
from tests.scripted_head import scripted_head  # noqa: F401 - the local head's answer for FIND
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401
from tests.helpers_round1_gate import (  # noqa: F401 - moved helpers and fixtures
    no_draft_extraction, EMMA, JOKE, FIND, FIND_ANSWER, remote_decides_emma_and_joke, gated, _split_into, _marker,
    _open_review, _ran, _confirmed)

# The steps are bound to the library's execution commands.
pytestmark = [pytest.mark.usefixtures("initialized_fastworkflow")]


LIBRARY = Path(fastworkflow.__file__).resolve().parent / "examples" / "library"


# ----------------------------------------------------------------------
# The fast path (2.2): no review
# ----------------------------------------------------------------------


def test_a_single_confident_sub_task_runs_directly_with_no_review(gated, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    intent = resolution.part_intent(gated.wf, FIND)
    assert resolution.is_fast_path(intent, gated.wf) and intent.decided_by == resolution.BY_CLASSIFIER
    gated.script.steps = _finish()
    out = gated.ctx.process_turn(FIND)
    assert out.status is TurnStatus.COMPLETED
    assert gated.store.records == []                       # no review was ever opened
    assert _marker(gated) == "fast_path"


def test_an_exact_command_name_runs_directly_with_no_review(gated, monkeypatch):
    _split_into(monkeypatch, ["count_books"])
    fast = resolution.part_intent(gated.wf, "count_books")
    assert resolution.is_fast_path(fast, gated.wf) and fast.decided_by == resolution.BY_EXACT_NAME
    assert fast.command == "Library/count_books" and fast.kind == resolution.KIND_EXECUTION
    gated.script.steps = _finish()
    out = gated.ctx.process_turn("count_books")
    assert out.status is TurnStatus.COMPLETED
    assert gated.store.records == []
    assert _marker(gated) == "fast_path"


def test_an_unsure_single_sub_task_is_not_on_the_fast_path(gated, monkeypatch):
    _split_into(monkeypatch, [JOKE])
    assert not resolution.is_fast_path(resolution.part_intent(gated.wf, JOKE), gated.wf)


# ----------------------------------------------------------------------
# The candidate builder (2.3) and the review (2.6)
# ----------------------------------------------------------------------


def test_a_multi_sub_task_request_opens_the_review_with_the_proposed_means(gated, monkeypatch, remote_decides_emma_and_joke):
    _split_into(monkeypatch, [EMMA, JOKE])
    out = gated.ctx.process_turn(f"{EMMA} and {JOKE}")
    assert out.status is TurnStatus.AWAITING_USER
    record = _open_review(gated)
    items = record.binding["items"]
    # The command the sub-task is decided to is its means; a sub-task no command fits is built from scratch, and
    # the framework's own commands (go_up, reset_context, ...) are never offered as means.
    assert items[0]["means"] == {"kind": "plain", "name": "Library/book_by_title"}
    assert "means:" not in record.rendering
    assert "1. who wrote Emma and how many copies do we have" in record.rendering
    assert "means: plain:Library/book_by_title" in proposal_of(record).model_rendering()
    assert _marker(gated) == "open"


def test_an_unsure_single_sub_task_opens_the_review(gated, monkeypatch, remote_decides_emma_and_joke):
    _split_into(monkeypatch, [JOKE])
    out = gated.ctx.process_turn(JOKE)
    assert out.status is TurnStatus.AWAITING_USER
    record = _open_review(gated)
    assert len(record.binding["items"]) == 1 and record.binding["items"][0]["goal"] == JOKE


def test_a_refused_argument_is_shown_on_its_line(gated, monkeypatch, remote_decides_emma_and_joke):
    from fastworkflow.review.review_proposals import Means, SubTask

    _split_into(monkeypatch, [EMMA, JOKE])
    gated.ctx.process_turn(f"{EMMA} and {JOKE}")
    record = _open_review(gated)
    # the review's one check of the step with no values (the draft is off): the required title no output fills is open
    refusal = review_proposals.rechecked(
        gated.wf, SubTask(goal=EMMA, means=Means(kind="plain", name="Library/book_by_title"))).check
    assert refusal, "the command refuses an empty argument set, so the check has something to show"
    assert proposal_of(record).items[0].check == refusal
    model_line = next(text for text in proposal_of(record).model_rendering().splitlines() if text.startswith("1. "))
    assert f"[check: {refusal}]" in model_line


def test_the_draft_round_trips_through_the_review_as_json(gated, monkeypatch, remote_decides_emma_and_joke):
    """The draft is passed to review_subtasks as JSON, read back as the same items, and stored as the record's binding."""
    _split_into(monkeypatch, [EMMA, JOKE])
    gated.ctx.process_turn(f"{EMMA} and {JOKE}")
    record = _open_review(gated)
    rebuilt = SubTaskProposal.model_validate({"items": record.binding["items"]})
    assert rebuilt.items[0].goal == EMMA and rebuilt.items[1].goal == JOKE
    assert SubTaskProposal.from_text(rebuilt.model_dump_json()) == rebuilt


# ----------------------------------------------------------------------
# Replies: decline and expiry run nothing; accept stores the plan (the 2.9 hook)
# ----------------------------------------------------------------------


def test_a_declined_review_runs_nothing(gated, monkeypatch, remote_decides_emma_and_joke):
    _split_into(monkeypatch, [EMMA, JOKE])
    gated.ctx.process_turn(f"{EMMA} and {JOKE}")
    record = _open_review(gated)
    out = gated.ctx.process_turn("no")
    assert record.state == DECLINED
    assert out.status is TurnStatus.COMPLETED
    assert "declined" in (out.answer or "").lower() and "nothing was run" in (out.answer or "")
    assert _ran(out) == []                                  # no sub-task ran
    assert _confirmed(gated) == []
    assert _marker(gated) == "declined"


def test_an_expired_review_runs_nothing(gated, monkeypatch, remote_decides_emma_and_joke):
    _split_into(monkeypatch, [EMMA, JOKE])
    gated.ctx.process_turn(f"{EMMA} and {JOKE}")
    record = _open_review(gated)
    record.created_at = time.time() - PROPOSAL_TTL_SECONDS - 1
    out = gated.ctx.process_turn("accept")
    assert record.state == EXPIRED
    assert "expired" in (out.answer or "") and "nothing was run" in (out.answer or "")
    assert _ran(out) == []
    assert _confirmed(gated) == []
    assert _marker(gated) == "expired"


def test_an_accepted_review_is_stored_for_the_hand_off_and_the_turn_runs_its_goals(gated, monkeypatch, remote_decides_emma_and_joke):
    _split_into(monkeypatch, [EMMA, JOKE])
    gated.ctx.process_turn(f"{EMMA} and {JOKE}")
    gated.ctx.process_turn("change 2: inputs=Ann Lee")
    # The review takes no finish of its own, so only the two sub-tasks need one.
    gated.script.steps = [("finish", {})] * 2
    out = gated.ctx.process_turn("accept")
    assert out.status is TurnStatus.COMPLETED
    assert gated.script.steps == []
    accepted = review_proposals.accepted_subtask_proposal(gated.wf)
    assert accepted is not None and accepted.items[1].inputs[0].value == "Ann Lee"
    assert gated.ctx._turn_subtask_plan == accepted        # the hand-off reads this (fix-3rsq.plan-review.2.9)
    assert _marker(gated) == "accepted"


# ----------------------------------------------------------------------
# No answerer (2.8): unattended and host turns run the draft, recorded as not reviewed
# ----------------------------------------------------------------------


def _assert_ran_unreviewed(gated, out):
    assert out.status is TurnStatus.COMPLETED
    assert [r for r in gated.store.records if r.command == "review_subtasks"] == []   # the review never opened
    assert gated.script.steps == []
    plan = gated.ctx._turn_subtask_plan
    assert isinstance(plan, SubTaskProposal) and [item.goal for item in plan.items] == [EMMA, JOKE]
    assert _marker(gated) == "not_reviewed"


def test_an_unattended_turn_runs_the_draft_unreviewed(gated, monkeypatch):
    _split_into(monkeypatch, [EMMA, JOKE])
    gated.script.steps = _finish() + _finish()
    out = gated.ctx.process_turn(f"{EMMA} and {JOKE}", unattended=True)
    _assert_ran_unreviewed(gated, out)


def test_a_host_surface_turn_runs_the_draft_unreviewed(gated, monkeypatch, remote_decides_emma_and_joke):
    _split_into(monkeypatch, [EMMA, JOKE])
    gated.script.steps = _finish() + _finish()
    surface = Surface(kind="host", verified=True, uid="user-1")
    out = gated.ctx.process_turn(f"{EMMA} and {JOKE}", approval_surface=surface)
    _assert_ran_unreviewed(gated, out)


# ----------------------------------------------------------------------
# Jev (2.3): optional; with no key it is never called
# ----------------------------------------------------------------------


def test_with_no_jev_key_jev_is_never_called_and_the_draft_is_still_built(gated, monkeypatch, no_planner_key):
    calls: list = []

    def refuse_jev(*args, **kwargs):
        calls.append(args)
        raise AssertionError("Jev was called without JEV_API_KEY")

    monkeypatch.setattr(workflow_agent, "TypeSafe", refuse_jev)
    assert workflow_agent._jev_lm() is None
    draft = review_proposals.draft_round1_proposal(gated.wf, [EMMA, JOKE])
    assert calls == []
    # The draft binds what the decision made with no remote model decides (the local model alone: a confident
    # execution command is bound with no second opinion, anything else is not bound).
    assert [item.goal for item in draft.items] == [EMMA, JOKE]
    from fastworkflow._workflows.plan_metadata_extraction import resolution

    intent = resolution.part_intent(gated.wf, EMMA)
    assert intent.decided_by != resolution.BY_MATCHER
    if intent.outcome == resolution.MATCH:
        assert (draft.items[0].means.kind, draft.items[0].means.name) == ("plain", intent.command)
    else:
        assert draft.items[0].means.kind == "from_scratch"


# ----------------------------------------------------------------------
# The split sees the new request only (fix-bydz)
# ----------------------------------------------------------------------


conversations: list[str] = []


def _recording_split(monkeypatch, gated):
    """The split seam, recording the text it is given (its conversation input in ``conversations``) and returning
    it whole (one job). The real
    ``_refine_user_query`` is put back (the ``todo`` fixture makes it return the message as is), so the turn's
    request carries the conversation summary as it does in production."""
    vars(gated.ctx).pop("_refine_user_query", None)
    conversations.clear()
    seen: list[str] = []

    def split(user_query, **kwargs):
        seen.append(user_query)
        conversations.append(kwargs.get("conversation", ""))
        return [user_query]

    monkeypatch.setattr("fastworkflow.agent.workflow_agent.split_into_subtasks", split)
    return seen


def test_the_split_gets_the_summary_as_its_own_input_not_in_the_request(gated, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    seen = _recording_split(monkeypatch, gated)
    gated.ctx.append_conversation_turn("startup -> The library is open.")
    gated.script.steps = _finish()
    out = gated.ctx.process_turn(FIND)
    assert out.status is TurnStatus.COMPLETED
    assert seen == [FIND]
    assert conversations == ["conversation summary: startup -> The library is open."]
    # The summary is still there for the run of an unsplit request: the turn's refined text carries it.
    refined = gated.ctx._turn_refined_message
    assert "The library is open." in refined and refined.endswith(f"new_user_query: {FIND}")


def test_a_first_turn_gives_the_split_no_conversation(gated, monkeypatch):
    seen = _recording_split(monkeypatch, gated)
    gated.script.steps = _finish()
    gated.ctx.process_turn(FIND)
    assert seen == [FIND] and conversations == [""]


def test_a_drafted_goal_never_holds_the_conversation_summary(gated, monkeypatch):
    seen = _recording_split(monkeypatch, gated)
    gated.ctx.append_conversation_turn("startup -> The library is open.")
    gated.script.steps = _finish()
    out = gated.ctx.process_turn(JOKE, unattended=True)
    assert out.status is TurnStatus.COMPLETED
    assert seen == [JOKE] and conversations == ["conversation summary: startup -> The library is open."]
    assert [item.goal for item in gated.ctx._turn_subtask_plan.items] == [JOKE]


# ----------------------------------------------------------------------
# fix-jj3k: the fast path is bound in agent mode too
# ----------------------------------------------------------------------


def test_a_fast_path_command_is_bound_to_its_part_in_agent_mode(gated, monkeypatch, scripted_head):
    """A single execution command the local model is confident of is drafted as a one-item plan and run bound, as in
    no-agent mode (``_run_plain_means``: the listing is narrowed to the command), not left to the agent. The review is
    still skipped."""
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    gated.script.steps = _finish()
    out = gated.ctx.process_turn(FIND)
    assert out.status is TurnStatus.COMPLETED
    assert gated.store.records == []
    assert _marker(gated) == "fast_path"
    (item,) = gated.ctx._turn_subtask_plan.items
    assert (item.means.kind, item.means.name) == ("plain", "Library/find_member")
