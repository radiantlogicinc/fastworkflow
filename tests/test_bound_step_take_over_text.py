"""The text the agent is given when it takes over a bound step whose code dispatch did not succeed (bd fix-0zlz).

``WorkflowExecutionContext._run_plain_means`` runs a part bound to an execution command as ONE code-run dispatch
(``engine.bound_command_step.BoundCommandStep``). When that dispatch is refused or the command fails, the agent takes
the part over. Its model steps then read ``bound_command_step.take_over_text`` in place of the run's own text, which
told it to "Execute these next steps: 1. <the call code just ran>": the call that ran, that it did not succeed with what
it answered, the values the user wrote or accepted as the inputs (``review_proposals.value_provenance``), the values the
framework chose for that call apart, and to work the sub-task out another way. The finish check is unchanged (its plan
is still the bound step, met by the agent's own successful run of the command, bd fix-ptmn).

Real components: a copy of the library example, its trained heads, the real gate and review, the real agent with its
real tools; only the model's step choices (``Script``) and the local head's answer for one request
(``scripted_head``) are scripted. No model is called.
"""
from __future__ import annotations

import pytest

from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine import bound_command_step
from fastworkflow.review import review_proposals
from fastworkflow.review.review_proposals import Means, SubTask, SubTaskInput
from tests.scripted_head import scripted_head  # noqa: F401 - the local head's answer for the requests below
from tests.test_approval_binding import (  # noqa: F401 - the real agent on a library copy, and the guards
    _finish, no_live_model, no_model_call_for_parameters, todo)
from tests.helpers_round1_gate import (  # noqa: F401
    FIND, FIND_ANSWER, _ran, _split_into, gated, no_draft_extraction)
from tests.test_bound_step_failed_agent_ran import (  # noqa: F401 - the library copy and the bound-part helper
    NOBODY, NOTE, NOTE_ANSWER, NOTE_MEMBER, NOTE_REQUEST, OPEN_MEMBER, _bound_after_the_gate,
    _reviewed_note_with_values, annotated_library)
from tests.test_approval_binding import Script
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow", "no_planner_key")

EXECUTE = "Execute these next steps"


@pytest.fixture
def queries(monkeypatch) -> list:
    """The ``user_query`` of every model step the scripted agent is asked for, in order."""
    seen: list = []
    call = Script.__call__

    def recording(self, module, trajectory, **inputs):
        if any(module is agent.react for agent in self.agents):
            seen.append(inputs.get("user_query"))
        return call(self, module, trajectory, **inputs)

    monkeypatch.setattr(Script, "__call__", recording)
    return seen


def _runs(out, name: str) -> list:
    return [output for output in _ran(out) if output.command_name == name]


def test_after_a_refused_dispatch_the_agent_is_not_told_to_run_the_refused_call(
        gated, monkeypatch, scripted_head, queries):
    """An unreviewed part (the gate's fast path) bound to open_member with a drafted uid the request never writes: the
    command refuses it. The agent's first step reads the call and the command's message, the uid apart as a value worked
    out from the request, and no instruction to run that call."""
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=OPEN_MEMBER, inputs={"member_uid": "m999"})
    gated.script.steps = [("execute_workflow_query", {"command": "open_member member_uid=m1"}), *_finish()]
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED, out.answer
    failed, opened = _runs(out, OPEN_MEMBER)
    assert failed.command_response.success is False and opened.command_response.success is True
    first = queries[0]
    assert EXECUTE not in first
    assert first.splitlines()[0] == FIND                       # no "(inputs: ...)": the user wrote no value of it
    assert "    open_member member_uid=m999" in first
    assert "The command ran and did not succeed" in first
    assert failed.command_response.response.strip() in first   # the command's own message
    assert "Values worked out from the request, not written in it: member_uid=m999" in first
    assert "One or more of the values above may be why it did not succeed; the command's message says what it " \
           "takes." in first
    assert first.splitlines()[-1] == (
        "Do not run the same call again. Run open_member again with the values the message is about changed and the "
        "others kept; use another command only if open_member cannot do this.")
    # Every later model step reads the same text.
    assert all(query == first for query in queries)
    # The finish check is unchanged: the agent's own successful run of the command meets the refused step.
    assert gated.ctx._initial_plan_text == "1. open_member member_uid=m999"


def test_values_the_request_writes_are_the_inputs_on_an_unreviewed_turn(gated, monkeypatch, scripted_head, queries):
    """Unattended (nobody reviews): note_member drafted with the member and the note the request writes. The command
    refuses the member; both values are listed as the request's inputs, and nothing as worked out or shared."""
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=NOTE_MEMBER, inputs={"member": NOBODY, "text": NOTE},
                          goal=NOTE_REQUEST)
    gated.script.steps = _finish() * 3
    out = gated.ctx.process_turn(FIND, unattended=True)

    assert out.status is TurnStatus.COMPLETED, out.answer
    first = queries[0]
    assert EXECUTE not in first
    assert first.splitlines()[0] == f"{NOTE_REQUEST} (inputs: member={NOBODY}, text={NOTE})"
    assert f"    {bound_command_step.command_text(NOTE_MEMBER, {'member': NOBODY, 'text': NOTE})}" in first
    assert "Values worked out" not in first and "is written once" not in first


def test_on_a_reviewed_turn_the_values_the_user_accepted_are_the_inputs(gated, monkeypatch, scripted_head, queries):
    """The review showed member Zora Quill and the note, and the user said yes; the command refuses the member. The
    accepted values are the inputs, nothing is listed as worked out, and the refused call is not to be run again."""
    scripted_head(NOTE_ANSWER)
    _reviewed_note_with_values(gated, monkeypatch)
    gated.script.steps = _finish() * 3
    out = gated.ctx.process_turn("yes")

    assert out.status is TurnStatus.COMPLETED, out.answer
    first = queries[0]
    assert EXECUTE not in first
    assert f"(inputs: member={NOBODY}, text={NOTE})" in first.splitlines()[0]
    assert f"    {bound_command_step.command_text(NOTE_MEMBER, {'member': NOBODY, 'text': NOTE})}" in first
    assert "Values worked out" not in first
    assert "Do not run the same call again." in first


def test_a_dispatch_that_succeeded_asks_the_agent_nothing(gated, monkeypatch, scripted_head, queries):
    """open_member with a uid a member has: code's dispatch runs it, its response is the answer, no model step."""
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=OPEN_MEMBER, inputs={"member_uid": "m1"})
    gated.script.steps = []
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert [o.command_response.success for o in _runs(out, OPEN_MEMBER)] == [True]
    assert queries == []


# ----------------------------------------------------------------------------------------------------------------------
# Who stands behind each value (``review_proposals.value_provenance``; pure, no model call)
# ----------------------------------------------------------------------------------------------------------------------


def _item(goal: str, **inputs) -> SubTask:
    return SubTask(goal=goal, means=Means(kind="plain", name="Lib/inspect"),
                   inputs=[SubTaskInput(name=name, value=value, drafted=drafted)
                           for name, (value, drafted) in inputs.items()])


def test_a_value_the_goal_writes_once_held_by_two_fields_is_said_as_such():
    """'login' is written once; the draft gave it to kind and a check gave it to connected: which one the user meant is
    not known, and that is what is said. The bool the request does not write as a value is worked out from it."""
    item = _item("Open the Ann-ADM login and tell me how risky it is",
                 name=("Ann-ADM", True), kind=("login", True), include_risk=("true", True), connected=("login", True))
    values = {"name": "Ann-ADM", "kind": "login", "include_risk": "true", "connected": "login"}
    provenance = review_proposals.value_provenance(item, values, reviewed=False)
    assert provenance.given == {"name": "Ann-ADM"}
    assert provenance.shared == [("login", 1, ["kind", "connected"])]
    assert provenance.inferred == {"include_risk": "true"}
    text = bound_command_step.take_over_text(
        item.goal, "", provenance, 'inspect name="Ann-ADM" kind=login include_risk=true connected=login',
        "it does not open a login connected to a login", reached_command=True)
    assert text.splitlines()[0] == "Open the Ann-ADM login and tell me how risky it is (inputs: name=Ann-ADM)"
    assert '"login" is written once in the request; the call used it for both kind and connected.' in text
    assert "Values worked out from the request, not written in it: include_risk=true" in text
    assert "not written by the user" not in text and "framework chose" not in text


def test_typed_values_are_the_users_and_a_reviewed_turn_accepts_what_it_showed():
    item = _item("look someone up", name=("Ann Lee", False), kind=("person", True))
    values = {"name": "Ann Lee", "kind": "person", "extra": "x"}
    provenance = review_proposals.value_provenance(item, values, reviewed=False)
    assert (provenance.given, provenance.shared, provenance.inferred) == (
        {"name": "Ann Lee"}, [], {"kind": "person", "extra": "x"})
    # Reviewed and accepted: what the review showed is the user's; a value drafted at run time (never shown) is not.
    provenance = review_proposals.value_provenance(item, values, reviewed=True,
                                                   shown={"name": "Ann Lee", "kind": "person"})
    assert (provenance.given, provenance.inferred) == ({"name": "Ann Lee", "kind": "person"}, {"extra": "x"})


# ----------------------------------------------------------------------------------------------------------------------
# The take-over text is the agent's alone: the checks of its tool calls never read it
# ----------------------------------------------------------------------------------------------------------------------


def test_the_checks_of_the_agents_own_call_never_read_the_take_over_text(gated, monkeypatch, scripted_head, queries):
    """After the take-over, the agent's own note_member call is checked against its own command text (the guards and
    the classifier check read ``InputForParamExtraction.command``), and the duplicate rule counts the turn's own message
    (``check.user_written``): never the take-over text, which writes the refused values. A value that only the take-over
    text writes (the refused member) is refused when the agent's call states it for a marked field it does not write."""
    from fastworkflow.parameters import check as one_guard
    from fastworkflow.parameters import command_arguments

    seen: list = []
    real = command_arguments.check_arguments

    def recording(command, raw, text, *args, **kwargs):
        seen.append((command.name, text, one_guard.bound_user_written()))
        return real(command, raw, text, *args, **kwargs)

    monkeypatch.setattr(command_arguments, "check_arguments", recording)
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=NOTE_MEMBER, inputs={"member": NOBODY, "text": NOTE},
                          goal=NOTE_REQUEST)
    agent_call = f"note_member member='Ann Lee' text='{NOTE}'"
    gated.script.steps = [("execute_workflow_query", {"command": agent_call}), *_finish() * 3]
    out = gated.ctx.process_turn(FIND, unattended=True)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert "This call was already run by code" in queries[0] and NOBODY in queries[0]
    texts = [text for name, text, _user in seen if name.endswith("note_member")]
    assert texts, seen
    for name, text, user in seen:
        assert "This call was already run by code" not in str(text)
        assert "This call was already run by code" not in str(user or "")
        assert user in (None, FIND)
    # The agent's own call was checked against its own text, which writes Ann Lee and not the refused member.
    assert any("Ann Lee" in str(text) and NOBODY not in str(text) for text in texts)
