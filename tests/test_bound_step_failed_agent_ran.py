"""A bound step's command failed with the shown values, and the agent then ran the command itself (bd fix-noiw).

``WorkflowExecutionContext._run_plain_means`` runs a reviewed part bound to an execution command as ONE code-run
dispatch (``engine.bound_command_step.BoundCommandStep``) and writes the part's binding record
(``review_proposals.binding_record``, the turn span's ``subtask_bindings``). What the record says ran comes only from
that dispatch: when it ran the shown values and the command failed with its own message, and the agent (which takes
the part over) then ran the same command with other values, the record says the shown values ran (``match`` true, no
deviation), carries the command's own failure once (``failed``) and the values the agent ran it with (``agent_ran``),
and never says "ran a value other than the one shown".

The write check (bd fix-noiw, owner triage; fixed by bd fix-71h4): the agent's re-run of a command that changes data,
with values the review never showed, on an attended turn under the default ``FW_APPROVAL_BINDING``. A ``@writes``
command with no approval mark is asked at call time through the approval card naming the agent's values
(``approval_binding.unconfirmed_write``: only the part's own command with the values the review showed runs unasked),
and nothing is written until the yes; a command with an approval mark is asked again for the agent's values, as before.
An unattended turn runs as drafted, as before.

Real components: a copy of the library example, its trained heads, the real gate and review, the real agent with its
real tools; only the model's step choices (``Script``) and the local head's answer for one request
(``scripted_head``) are scripted. No model is called.
"""
from __future__ import annotations

import os
import shutil

import pytest

from fastworkflow.core.turn import TurnStatus
from fastworkflow.review import approval_binding as ab
from fastworkflow.review.review_engine import AWAITING, proposal_of
from fastworkflow.review.review_proposals import Means, SubTaskInput
from tests.scripted_head import scripted_head  # noqa: F401 - the local head's answer for the requests below
from tests.test_approval_binding import (  # noqa: F401 - the real agent on a library copy, and the guards
    _COPY_IGNORE, LIBRARY, _annotate, _finish, no_live_model, no_model_call_for_parameters, todo)
from tests.helpers_round1_gate import (  # noqa: F401
    FIND, FIND_ANSWER, _marker, _ran, _split_into, gated, no_draft_extraction)
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow", "no_planner_key")

OPEN_MEMBER = "Library/open_member"
NOTE_MEMBER = "Library/note_member"
#: A member no library record holds and no name is close to: note_member's validators let it through and the command
#: itself refuses it ("no member is named ..."), so the command ran with the shown values and failed.
NOBODY = "Zora Quill"
NOTE = "card renewed"
NOTE_REQUEST = f"put a note on {NOBODY}'s record: {NOTE}"
#: The local head is confident of note_member, a command that changes data: so the part is reviewed and needs a yes.
NOTE_ANSWER = {NOTE_REQUEST: {NOTE_MEMBER: 0.9}}
AGENT_NOTE = [("execute_workflow_query", {"command": f"note_member member='Ann Lee' text='{NOTE}'"})]


@pytest.fixture
def annotated_library(tmp_path, request) -> str:
    """The library copy, with an approval mark on ``<command file>:<UserApproval member>`` given by indirect
    parametrization (none by default)."""
    folder = tmp_path / "library_noiw"
    shutil.copytree(LIBRARY, folder, ignore=_COPY_IGNORE, symlinks=True)
    os.symlink(LIBRARY / "___command_info" / "versions", folder / "___command_info" / "versions")
    if (mark := getattr(request, "param", None)) is not None:
        command_file, _, member = mark.rpartition(":")
        _annotate(folder, command_file, member)
    return folder


def _bound_after_the_gate(gated, monkeypatch, *, means: str, inputs: dict, goal: str | None = None):
    """The real gate runs (FIND is its fast path: a one-item plan); then the item is bound to *means* with *inputs* as
    the draft would have given them (and *goal*), and drafting is on from there, as in a real session."""
    gate = gated.ctx._subtask_gate

    def gate_then_draft(subtasks):
        asked = gate(subtasks)
        (item,) = gated.ctx._turn_subtask_plan.items
        item.means = Means(kind="plain", name=means)
        item.drafted_means = means
        item.inputs = [SubTaskInput(name=name, value=value, drafted=True) for name, value in inputs.items()]
        if goal is not None:
            item.goal = goal
        monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "on")
        return asked

    monkeypatch.setattr(gated.ctx, "_subtask_gate", gate_then_draft)


def _binding(env) -> dict:
    (binding,) = env.ctx._turn_subtask_bindings
    return binding


def _runs(out, name: str) -> list:
    return [output for output in _ran(out) if output.command_name == name]


def _member_notes(env, uid: str) -> list:
    return list(env.library.members[uid].notes)


def _approvals(env, command: str) -> list:
    return [record for record in env.store.records if record.command == command]


# ----------------------------------------------------------------------------------------------------------------------
# The binding record
# ----------------------------------------------------------------------------------------------------------------------


def test_the_shown_values_ran_and_failed_and_the_agent_ran_the_command_itself(gated, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    # open_member refuses a uid no member has (its own ``fastworkflow.Refused``): the command ran with m999 and failed.
    _bound_after_the_gate(gated, monkeypatch, means=OPEN_MEMBER, inputs={"member_uid": "m999"})
    gated.script.steps = [("execute_workflow_query", {"command": "open_member member_uid=m1"}), *_finish()]
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED
    failed, opened = _runs(out, OPEN_MEMBER)
    assert failed.command_response.success is False and "m999" in failed.command_response.response
    assert opened.command_response.success is True and opened.command_parameters.member_uid == "m1"
    binding = _binding(gated)
    # The shown value is the value that ran: no deviation. That it failed, and what the agent ran, are their own facts.
    assert binding["shown"] == {"member_uid": "m999"} and binding["ran"] == {"member_uid": "m999"}
    assert binding["match"] is True and binding["deviation"] is None
    assert binding["failed"] == failed.command_response.response.strip()
    assert binding["agent_ran"] == {"member_uid": "m1"}
    assert "ran a value other than the one shown" not in str(binding)


def test_a_failure_the_agent_did_not_fix_has_no_agent_ran(gated, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=OPEN_MEMBER, inputs={"member_uid": "m999"})
    # The finish check holds the first finish once (the refused step is unmet, bd fix-eunu); the second ends the run.
    gated.script.steps = _finish() * 2
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED
    binding = _binding(gated)
    assert binding["ran"] == {"member_uid": "m999"} and binding["match"] is True and binding["deviation"] is None
    assert "no member has the uid m999" in binding["failed"]
    assert "agent_ran" not in binding


def test_values_the_run_refused_before_the_command_ran_stay_the_deviation_and_the_agents_run_is_its_own(
        gated, monkeypatch, scripted_head):
    """note_member's validator refuses a misspelt member (``Ann Leee``, closest Ann Lee) before the command runs, so
    nothing ran with the shown value (the deviation, as before), and the agent's later run for Ann Lee is not taken for
    the shown one. That run is of values the gate never settled for the part, so it is asked first (bd fix-71h4)."""
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    misspelt = "Ann Leee"
    _bound_after_the_gate(gated, monkeypatch, means=NOTE_MEMBER, inputs={"member": misspelt, "text": NOTE},
                          goal=f"put a note on {misspelt}'s record: {NOTE}")
    # The finish check holds the agent to the plan's step (note_member with the shown values, which never ran), so it
    # sends the agent back once or twice before it lets it finish.
    gated.script.steps = [*AGENT_NOTE]
    asked = gated.ctx.process_turn(FIND)
    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    assert "Ann Lee" in asked.answer and NOTE_MEMBER in asked.answer
    gated.script.steps = [*_finish() * 3]
    out = gated.ctx.process_turn("yes")

    assert out.status is TurnStatus.COMPLETED, (out.answer, gated.ctx._workflow_tool_agent.trajectory)
    assert [o.command_parameters.member for o in _runs(out, NOTE_MEMBER) if o.command_response.success] == ["Ann Lee"]
    binding = _binding(gated)
    assert binding["ran"] is None and binding["match"] is False
    assert binding["deviation"] == "code did not run it (step 1 failed), the agent ran it instead"
    assert "failed" not in binding
    assert binding["agent_ran"] == {"member": "Ann Lee", "text": NOTE}
    assert "ran a value other than the one shown" not in str(binding)


# ----------------------------------------------------------------------------------------------------------------------
# The write check: the agent re-runs a command that changes data with values nobody was shown
# ----------------------------------------------------------------------------------------------------------------------


def _reviewed_note_with_values(gated, monkeypatch):
    """A reviewed, attended turn: the head is confident of note_member (a write), so the turn is reviewed; the user
    gives the values in the review and says yes. Returns the review record."""
    gated.base_ann = _member_notes(gated, "m1")
    _split_into(monkeypatch, [NOTE_REQUEST])
    out = gated.ctx.process_turn(NOTE_REQUEST)
    assert out.status is TurnStatus.AWAITING_USER, out.answer
    (record,) = [r for r in gated.store.records if r.command == "review_subtasks" and r.state == AWAITING]
    assert [item.means.name for item in proposal_of(record).items] == [NOTE_MEMBER]
    gated.ctx.process_turn(f"change 1: member='{NOBODY}'")
    gated.ctx.process_turn(f"change 1: text='{NOTE}'")
    (item,) = proposal_of(record).items
    assert {i.name: i.value for i in item.inputs} == {"member": NOBODY, "text": NOTE}
    # Drafting on for the run, as in a real session (the default): a bound part then runs its reviewed values by code.
    # It was off until here only because the draft's extraction is a model call this file does not make.
    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "on")
    return record


def test_attended_reviewed_write_the_agent_reruns_with_values_nobody_saw_is_asked_first(
        gated, monkeypatch, scripted_head):
    """bd fix-71h4 (this test pinned the gap before): the review showed member Zora Quill and the user said yes; the
    bound dispatch ran it and the command failed; the agent then calls note_member for Ann Lee, a value the review never
    showed. The call is asked through the approval card naming Ann Lee (``approval_binding.unconfirmed_write``), nothing
    is written until the yes, and the yes runs it."""
    scripted_head(NOTE_ANSWER)
    _reviewed_note_with_values(gated, monkeypatch)
    gated.script.steps = [*AGENT_NOTE]
    asked = gated.ctx.process_turn("yes")

    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    assert "Ann Lee" in asked.answer and NOTE_MEMBER in asked.answer
    assert _member_notes(gated, "m1") == gated.base_ann                  # nothing written before the yes
    (record,) = _approvals(gated, NOTE_MEMBER)
    assert record.state == AWAITING and record.binding["params"] == {"member": "Ann Lee", "text": NOTE}

    gated.script.steps = _finish()
    out = gated.ctx.process_turn("yes")
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert _marker(gated) == "accepted"
    assert _member_notes(gated, "m1") == [*gated.base_ann, NOTE]          # written once, after the yes
    assert [(r.state, r.outcome) for r in _approvals(gated, NOTE_MEMBER)] == [("executed", "success")]
    binding = _binding(gated)
    assert binding["shown"] == {"member": NOBODY, "text": NOTE} and binding["ran"] == binding["shown"]
    assert binding["match"] is True and NOBODY in binding["failed"]


def test_attended_reviewed_write_the_agent_reruns_with_values_nobody_saw_declined_writes_nothing(
        gated, monkeypatch, scripted_head):
    scripted_head(NOTE_ANSWER)
    _reviewed_note_with_values(gated, monkeypatch)
    gated.script.steps = [*AGENT_NOTE]
    asked = gated.ctx.process_turn("yes")
    assert asked.status is TurnStatus.AWAITING_USER, asked.answer

    gated.script.steps = _finish() * 3
    out = gated.ctx.process_turn("no")
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert _member_notes(gated, "m1") == gated.base_ann                  # declined: nothing written
    assert [r.state for r in _approvals(gated, NOTE_MEMBER)] == ["declined"]


def test_with_drafting_off_a_reviewed_write_with_the_agents_own_values_is_asked_first(
        gated, monkeypatch, scripted_head):
    """bd fix-71h4 (this test pinned the gap before), with ``FW_DRAFT_ARGUMENTS=off`` (an agent model set): a bound part
    is not run by code; the agent runs it from the step's text. Its call with values other than the ones the review
    showed (Ann Lee, not Zora Quill) is asked, and a no writes nothing. No binding record is written (nothing ran by
    code)."""
    scripted_head(NOTE_ANSWER)
    _reviewed_note_with_values(gated, monkeypatch)
    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "off")
    gated.script.steps = [*AGENT_NOTE]
    asked = gated.ctx.process_turn("yes")

    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    assert "Ann Lee" in asked.answer
    assert _member_notes(gated, "m1") == gated.base_ann
    gated.script.steps = _finish() * 3
    out = gated.ctx.process_turn("no")
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert _member_notes(gated, "m1") == gated.base_ann                  # declined: nothing written
    assert [r.state for r in _approvals(gated, NOTE_MEMBER)] == ["declined"]
    assert gated.ctx._turn_subtask_bindings == []


def test_unattended_write_the_agent_reruns_with_other_values_runs_unasked(gated, monkeypatch, scripted_head):
    """CURRENT behaviour, unattended: nobody can answer, so nothing is reviewed or asked; the agent's re-run with other
    values runs, as every write of an unattended turn does."""
    scripted_head(FIND_ANSWER)
    gated.base_ann = _member_notes(gated, "m1")
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=NOTE_MEMBER, inputs={"member": NOBODY, "text": NOTE},
                          goal=NOTE_REQUEST)
    gated.script.steps = [*AGENT_NOTE, *_finish()]
    out = gated.ctx.process_turn(FIND, unattended=True)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert [o.command_response.success for o in _runs(out, NOTE_MEMBER)] == [False, True]
    assert _member_notes(gated, "m1") == [*gated.base_ann, NOTE]
    assert _approvals(gated, NOTE_MEMBER) == []
    assert _binding(gated)["agent_ran"] == {"member": "Ann Lee", "text": NOTE}


@pytest.mark.parametrize("annotated_library", ["Library/note_member.py:REQUIRED_ALWAYS",
                                               "Library/note_member.py:REQUIRED_UNTIL_DELEGATED"], indirect=True)
def test_attended_approval_marked_command_the_agent_reruns_with_other_values_is_asked_again(
        annotated_library, gated, monkeypatch, scripted_head):
    """With an approval mark the gate asks the agent's re-run, naming its values: the first approval (the shown
    values) is not consent to the agent's."""
    scripted_head(FIND_ANSWER)
    gated.base_ann = _member_notes(gated, "m1")
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=NOTE_MEMBER, inputs={"member": NOBODY, "text": NOTE},
                          goal=NOTE_REQUEST)
    gated.script.steps = [*AGENT_NOTE]
    asked = gated.ctx.process_turn(FIND)
    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    (first,) = _approvals(gated, NOTE_MEMBER)
    assert first.binding["params"]["member"] == NOBODY                  # the shown values are asked first

    again = gated.ctx.process_turn("yes")                                # the shown values run, and fail
    assert again.status is TurnStatus.AWAITING_USER, again.answer
    assert _member_notes(gated, "m1") == gated.base_ann                  # the agent's values did not run unasked
    second = [r for r in _approvals(gated, NOTE_MEMBER) if r is not first]
    assert len(second) == 1 and second[0].state == AWAITING and second[0].binding["params"]["member"] == "Ann Lee"
    assert "Ann Lee" in again.answer

    gated.script.steps = _finish()
    done = gated.ctx.process_turn("yes")
    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _member_notes(gated, "m1") == [*gated.base_ann, NOTE]


@pytest.mark.parametrize("annotated_library", ["Library/note_member.py:REQUIRED_ALWAYS"], indirect=True)
def test_unattended_approval_marked_command_is_not_run_at_all(annotated_library, gated, monkeypatch, scripted_head):
    """Unattended, an approval-marked command is not asked and not run: neither the shown values nor the agent's."""
    scripted_head(FIND_ANSWER)
    gated.base_ann = _member_notes(gated, "m1")
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=NOTE_MEMBER, inputs={"member": NOBODY, "text": NOTE},
                          goal=NOTE_REQUEST)
    gated.script.steps = [*AGENT_NOTE, *_finish() * 2]   # the finish check holds once (bd fix-eunu)
    out = gated.ctx.process_turn(FIND, unattended=True)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert _member_notes(gated, "m1") == gated.base_ann
    assert not any(o.command_response.success for o in _runs(out, NOTE_MEMBER))


# ----------------------------------------------------------------------------------------------------------------------
# bd fix-fp7d: an unbound part's deviation reads the agent's own run, a run that waited for a yes included
# ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("annotated_library", ["Library/note_member.py:REQUIRED_ALWAYS"], indirect=True)
def test_an_unbound_part_whose_agent_run_waited_for_a_yes_says_the_agent_ran_it_after_the_yes(
        annotated_library, gated, monkeypatch, scripted_head):
    """The bound part has no values (both required ones unbound), so code does not run it and the agent does: its call
    of note_member (an approval-marked command) waits for the yes. Until then nothing ran and the record says so; the
    yes runs it, and the record then says the agent ran it, with its values (``_settle_binding_followups``)."""
    scripted_head(FIND_ANSWER)
    gated.base_ann = _member_notes(gated, "m1")
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=NOTE_MEMBER, inputs={}, goal=NOTE_REQUEST)
    gated.script.steps = [*AGENT_NOTE]
    asked = gated.ctx.process_turn(FIND)
    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    binding = _binding(gated)
    assert binding["deviation"] == "unbound member, text, and the agent did not run it either", binding
    assert "agent_ran" not in binding

    gated.script.steps = _finish()
    done = gated.ctx.process_turn("yes")
    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _member_notes(gated, "m1") == [*gated.base_ann, NOTE]
    binding = _binding(gated)
    assert binding["deviation"] == "unbound member, text, the agent ran it instead", binding
    assert binding["agent_ran"] == {"member": "Ann Lee", "text": NOTE}
