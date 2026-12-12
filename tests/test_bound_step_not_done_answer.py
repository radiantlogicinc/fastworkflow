"""A bound part whose command did not succeed, and in which nothing succeeded after it, is answered by code (bd fix-eunu).

``WorkflowExecutionContext._run_plain_means`` runs a part bound to one execution command as code's own dispatch. When
that dispatch is refused or the command fails, the agent takes the part over. Two things were wrong when the agent then
finished with no command having succeeded (seen live: the agent finished with facts no command output held):

- the finish check counted code's refused dispatch as a run of the plan's step (its archived row carries the shown
  values and a response no failure marker names), so the step looked met and the check said nothing
  (``finish_check.unmet_steps``: a refused step is now met only by a successful run of its command);
- with nothing succeeded, the agent's text was the part's answer.

Now the finish check holds the agent once with the refused step, and when the part still ends with no successful
command output after code's dispatch, its answer is code's (``bound_command_step.not_done_answer``: what ran, that it did
not succeed, the command's own message), ``fw.run.part`` says ``answered_by`` code with ``outcome`` refused. Not for a
part in which a command succeeded after the refusal (the same command with other values, or another command), an ad hoc
part, a part waiting on the user, or a stopped turn.

Real components: a copy of the library example, its trained heads, the real gate, the real agent with its real tools;
only the model's step choices (``Script``) and the local head's answer for one request (``scripted_head``) are scripted.
"""
from __future__ import annotations

import pytest

from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine import bound_command_step
from fastworkflow.engine.suspension import STOPPED_ANSWER
from fastworkflow.observability import tracing
from fastworkflow.observation_offloading import state as offload_state
from fastworkflow.review.review_proposals import Means, SubTaskInput
from tests.scripted_head import scripted_head  # noqa: F401 - the local head's answer for the requests below
from tests.test_approval_binding import (  # noqa: F401 - the real agent on a library copy, and the guards
    _finish, no_live_model, no_model_call_for_parameters, todo)
from tests.helpers_round1_gate import (  # noqa: F401
    FIND, FIND_ANSWER, _ran, _split_into, gated, no_draft_extraction)
from tests.test_bound_step_failed_agent_ran import (  # noqa: F401 - the library copy and the bound-part helper
    OPEN_MEMBER, _bound_after_the_gate, annotated_library)
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401
from tests import span_tree
from tests.test_turn_stop import _stop_after_step

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow", "no_planner_key")

#: What the scripted agent's answer extraction writes (``Script``): an answer no command output stands behind.
AGENT_ANSWER = "the answer"
REFUSAL = "no member has the uid m999; find_member lists the uids"
CALL = bound_command_step.command_text(OPEN_MEMBER, {"member_uid": "m999"})
NOT_DONE = bound_command_step.not_done_answer(OPEN_MEMBER, CALL, REFUSAL, reached_command=True)


def _checks() -> list:
    return [event for event in offload_state.snapshot_events() if event.get("kind") == "finish_check"]


def _run_parts(env) -> list:
    turns = [span for span in env.sink.spans if span.name == tracing.SPAN_TURN]
    spans = [span for span in span_tree.spans(env.sink) if span.trace_id == turns[-1].trace_id]
    return [span.attributes for span in spans if span.name == tracing.SPAN_RUN_PART]


def _refused_part(gated, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=OPEN_MEMBER, inputs={"member_uid": "m999"})


def test_the_text_says_what_ran_and_the_commands_message():
    assert NOT_DONE == (
        "This was not done: open member (Library/open_member) did not succeed, and no other command succeeded for it.\n"
        f"It was run as: {CALL}\n"
        f"The command refused the call or failed. Its message: {REFUSAL}")


def test_finishing_at_once_after_the_refusal_is_held_once_and_then_answered_by_code(gated, monkeypatch, scripted_head):
    _refused_part(gated, monkeypatch, scripted_head)
    before = len(_checks())
    gated.script.steps = _finish() * 2
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert gated.script.steps == []                     # the finish check held the first finish: two were asked for
    (check,) = _checks()[before:]
    assert check["unmet_refused"] == [1] and check["note_bytes"] > 0
    assert out.answer == NOT_DONE and AGENT_ANSWER not in out.answer
    (part,) = _run_parts(gated)
    assert (part["answered_by"], part["outcome"]) == ("code", "refused")
    assert part["reason"] == f"{OPEN_MEMBER} refused the call or failed and no command succeeded after it"


def test_failed_calls_then_finishing_is_answered_by_code(gated, monkeypatch, scripted_head):
    _refused_part(gated, monkeypatch, scripted_head)
    gated.script.steps = [("execute_workflow_query", {"command": "open_member member_uid=m998"}), *_finish() * 2]
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert [o.command_response.success for o in _ran(out)] == [False, False]
    assert out.answer == NOT_DONE


def test_the_same_command_with_other_values_keeps_the_agents_answer(gated, monkeypatch, scripted_head):
    _refused_part(gated, monkeypatch, scripted_head)
    before = len(_checks())
    gated.script.steps = [("execute_workflow_query", {"command": "open_member member_uid=m1"}), *_finish()]
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert out.answer == AGENT_ANSWER
    (check,) = _checks()[before:]
    assert check["unmet_refused"] == []                 # its command ran successfully: the step is met
    (part,) = _run_parts(gated)
    assert part["answered_by"] == "agent"


def test_another_command_that_succeeded_keeps_the_agents_answer(gated, monkeypatch, scripted_head):
    _refused_part(gated, monkeypatch, scripted_head)
    gated.script.steps = [("execute_workflow_query", {"command": "find_member query='Ann Lee'"}), *_finish() * 2]
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert [o.command_response.success for o in _ran(out)][-1] is True
    assert out.answer == AGENT_ANSWER


def test_a_framework_command_that_succeeded_does_not_count(gated, monkeypatch, scripted_head):
    """Listing the commands is the framework's own: it gives no fact the answer could stand on."""
    _refused_part(gated, monkeypatch, scripted_head)
    gated.script.steps = [("what_can_i_do", {"command": ""}), *_finish() * 2]
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert out.answer == NOT_DONE


def test_an_ad_hoc_part_with_nothing_succeeded_is_unchanged(gated, monkeypatch, scripted_head):
    """No command is bound: the part is the agent's, so its answer stays the agent's even when nothing succeeded."""
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    gate = gated.ctx._subtask_gate

    def gate_then_ad_hoc(subtasks):
        asked = gate(subtasks)
        (item,) = gated.ctx._turn_subtask_plan.items
        item.means = Means(kind="from_scratch")
        item.inputs = []
        return asked

    monkeypatch.setattr(gated.ctx, "_subtask_gate", gate_then_ad_hoc)
    gated.script.steps = [("execute_workflow_query", {"command": "open_member member_uid=m999"}), *_finish() * 3]
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert [o.command_response.success for o in _ran(out)] == [False]
    assert out.answer == AGENT_ANSWER
    assert [p["answered_by"] for p in _run_parts(gated)] == ["agent"]


def test_a_part_waiting_on_the_user_is_unchanged(gated, monkeypatch, scripted_head):
    _refused_part(gated, monkeypatch, scripted_head)
    gated.script.steps = [("ask_user", {"clarification_request": "Which member do you mean?"})]
    asked = gated.ctx.process_turn(FIND)

    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    assert "Which member do you mean?" in asked.answer and NOT_DONE not in asked.answer


def test_a_stopped_turn_is_unchanged(gated, monkeypatch, scripted_head):
    _refused_part(gated, monkeypatch, scripted_head)
    _stop_after_step(gated.ctx, 1)                      # step 1 is code's refused dispatch
    gated.script.steps = _finish() * 2
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert out.answer.startswith(STOPPED_ANSWER) and NOT_DONE not in out.answer


SECOND = "find member Raj Patel"


def test_in_a_split_turn_only_that_parts_answer_is_code_written(gated, monkeypatch, scripted_head):
    """Two parts, both bound to open_member: the first with a uid no member has (refused, then the agent finishes), the
    second with m1 (code's dispatch runs it). Only the first part's answer is replaced, and the parts' offsets in the
    answer still point at each part's own text."""
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND, SECOND])
    run = gated.ctx._run_turn_subtasks

    def bound_then_run(subtasks, *args, **kwargs):
        # The gate settled the plan (unattended: no review); each item is bound to open_member with the uid the draft
        # would have given, and drafting is on from here, as in a real session.
        for item, uid in zip(gated.ctx._turn_subtask_plan.items, ("m999", "m1")):
            item.means = Means(kind="plain", name=OPEN_MEMBER)
            item.drafted_means = OPEN_MEMBER
            item.inputs = [SubTaskInput(name="member_uid", value=uid, drafted=True)]
        monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "on")
        return run(subtasks, *args, **kwargs)

    monkeypatch.setattr(gated.ctx, "_run_turn_subtasks", bound_then_run)
    gated.script.steps = _finish() * 2
    out = gated.ctx.process_turn(f"{FIND} and {SECOND}", unattended=True)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert [o.command_response.success for o in _ran(out)] == [False, True]
    parts = out.command_outputs[-1].command_response.artifacts["fw_sub_tasks"]
    first, second = (out.answer[part["start"]:part["end"]] for part in parts)
    assert first == NOT_DONE
    assert "m1" in second and NOT_DONE not in second and AGENT_ANSWER not in second
    assert [p["answered_by"] for p in _run_parts(gated)] == ["code", "code"]
