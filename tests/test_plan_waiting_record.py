"""The plan path's questions are the turn's ONE waiting record (bd fix-fpyb.8, step 5 of ``docs/pending_state_design.md``).

The which-command question and a bound command's values question at the gate are ``WorkflowExecutionContext._waiting``
records of kind ``intent`` and ``parameters`` (owner ``plan``; ``after`` is ``resolve_next``). ``PlanResolution`` holds
the resolution's progress only. Each test drives a real session to the question, checks the record, saves and restores the session, and then
answers it (by ``cancel`` and by ``/cancel`` where the reply is a cancel). Real contexts on the real test workflows.
"""
from __future__ import annotations

import dataclasses
import json

import pytest

from fastworkflow.parameters import parameter_clarification as loops
from fastworkflow._workflows.plan_metadata_extraction.resolution import PlanResolution
from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine.workflow_execution_context import NOT_RUN_ARTIFACT
from tests.conftest import script_matcher
from tests.helpers_parameter_loop import (  # noqa: F401 - fixtures and helpers
    HOST, MEMBER, NOTE, NOTE_PLAN, _as_a_new_process, _loop, _reply, no_agent)
from tests.helpers_round1_gate import JOKE, gated  # noqa: F401 - fixture
from tests.test_approval_binding import annotated_library, todo  # noqa: F401 - fixtures gated builds on
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

#: Two execution commands the remote model is unsure between, so the part gets the which-command question.
FIND_BOOK, AUTHOR = "Library/find_book", "Library/author_books"


def _last(out) -> dict:
    return out.command_outputs[-1].command_response.artifacts

#: What the resolution held while a question was out, before step 5: none of it is a field of it now.
_REMOVED = {"pending", "asking", "choice", "loop", "at_gate"}


def _holds_no_question(ctx) -> None:
    resolution = ctx._plan_resolution
    assert resolution is None or not _REMOVED & {each.name for each in dataclasses.fields(resolution)}
    assert not _REMOVED & set(PlanResolution().to_state())
    assert not _REMOVED & set(ctx.serialize_state(channel_id="plan-record").get("plan_resolution") or {})


def _restored(ctx, channel: str = "plan-record") -> dict:
    """Save the session, drop what is live and bring back only what was saved; returns the saved blob."""
    blob = json.loads(json.dumps(ctx.serialize_state(channel_id=channel)))
    _as_a_new_process(ctx, blob)
    return blob


# ---- which command -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cancel", ["cancel", "/cancel"])
def test_a_which_command_question_is_a_record_that_survives_a_restore_and_a_cancel_ends_it(no_agent, monkeypatch, cancel):
    script_matcher(monkeypatch, lambda t: {FIND_BOOK: 0.45, AUTHOR: 0.3, "none": 0.0})
    no_agent.parts = [JOKE]
    ctx = no_agent.ctx
    asked = ctx.process_turn(JOKE, approval_surface=HOST)
    assert asked.status is TurnStatus.AWAITING_USER and _last(asked)["question_kind"] == "command_choice"

    held = ctx._waiting
    assert (held.kind, held.owner, held.question_kind) == ("intent", "plan", "command_choice")
    assert held.payload["part"] == 0 and held.payload["record"]["origin"] == 0 and "after" not in held.payload
    assert held.question == asked.answer and ctx._resolution_pending and ctx.waiting is held
    _holds_no_question(ctx)

    blob = _restored(ctx)

    assert blob["waiting"]["kind"] == "intent" and blob["waiting"]["owner"] == "plan"
    assert ctx._waiting is not None and ctx._waiting.payload["record"] == held.payload["record"]
    assert ctx._resolution_pending and ctx._pending_prompt_kind(ctx._turn_outputs[-1])[0] == "command_choice"

    done = ctx.process_turn(cancel, approval_surface=HOST)

    assert done.status is TurnStatus.COMPLETED
    (stop,) = [entry for entry in _last(done)[NOT_RUN_ARTIFACT] if entry["command"] is None]
    assert stop["reason"].startswith("it was declined when asked which")
    assert ctx._waiting is None and ctx.waiting is None and not ctx._resolution_pending


# ---- a bound command's values, at the gate --------------------------------------------------------------------------------
# A turn that will be reviewed asks no value question (its review shows the open values, bd fix-tlny.5); the gate asks
# them on a turn that is not reviewed, here the fast path: one part that names note_member.

def _asked_at_the_gate(no_agent):
    no_agent.parts = ["note_member"]
    asked = no_agent.ctx.process_turn("note_member", approval_surface=HOST)
    assert asked.status is TurnStatus.AWAITING_USER and _last(asked)["question_kind"] == "parameter"
    return asked


@pytest.mark.parametrize("cancel", ["cancel", "/cancel"])
def test_a_values_question_at_the_gate_is_a_record_that_survives_a_restore_and_a_cancel_drops_the_part(no_agent, cancel):
    ctx = no_agent.ctx
    asked = _asked_at_the_gate(no_agent)

    held = ctx._waiting
    assert (held.kind, held.owner, held.question_kind) == ("parameters", "plan", "parameter")
    assert held.payload["after"] == loops.AFTER_RESOLVE_NEXT and held.payload["part"] == 0
    assert held.question == asked.answer and held.payload["loop"]["command"] == NOTE_PLAN
    assert ctx._plan_resolution.index == 0 and ctx._plan_resolution.reviewed is False
    _holds_no_question(ctx)

    blob = _restored(ctx)

    assert blob["waiting"]["payload"]["after"] == "resolve_next" and blob["plan_resolution"]["index"] == 0
    assert _loop(ctx) == loops.ParameterLoop.from_state(held.payload["loop"])
    assert ctx._resolution_pending and ctx._pending_prompt_kind(ctx._turn_outputs[-1])[0] == "parameter"

    done = ctx.process_turn(cancel, approval_surface=HOST)

    # The part is dropped: nothing is left to run, and no review opens.
    assert done.status is TurnStatus.COMPLETED and "review" not in _last(done)
    (stop,) = [entry for entry in _last(done)[NOT_RUN_ARTIFACT] if entry["command"] == NOTE_PLAN]
    assert stop["reason"].startswith("it was declined")
    assert ctx._waiting is None and ctx._plan_resolution is None


def test_the_reply_to_a_restored_values_question_completes_the_part_as_it_did_before(no_agent):
    ctx = no_agent.ctx
    _asked_at_the_gate(no_agent)
    _restored(ctx)

    done = _reply(no_agent, f"member: {MEMBER}\ntext: {NOTE}")

    assert done.status is TurnStatus.COMPLETED, done.answer
    assert ctx._waiting is None and ctx._plan_resolution is None and ctx._turn_subtask_review == "fast_path"


def test_a_values_question_asked_again_is_put_back_as_the_one_record(no_agent):
    ctx = no_agent.ctx
    _asked_at_the_gate(no_agent)

    again = _reply(no_agent, f"member: {MEMBER}")        # progress: asked again for the text alone

    assert again.status is TurnStatus.AWAITING_USER and _last(again)["question_kind"] == "parameter"
    held = ctx._waiting
    assert (held.kind, held.payload["after"], held.payload["loop"]["open"]) == ("parameters", "resolve_next", ["text"])
    assert held.question == again.answer and ctx._plan_resolution.index == 0
