"""A write the agent makes is confirmed unless the user already confirmed it, and runs once per turn (bd fix-71h4).

The rule (``approval_binding.unconfirmed_write``, under the enforcing gate, on a turn somebody can answer): an agent's
call of a command that changes data (``@writes``) that is not code's own dispatch of a bound part is asked at call time
through the approval card, as an ad hoc part's write always was, unless it is the running part's own bound command
called with the values the review showed and the user accepted (``review_proposals.runs_as_shown``: validated values
compared, a validator's rewrite of a shown value is that value). And every agent's call of a write that already ran
successfully in the turn with the same validated values is answered "already ran", neither asked nor run
(``approval_binding.gate``; bd fix-75nj extended to every write), code's own dispatch of a bound part included as a run.

Real components: a copy of the library example, its trained heads, the real gate and review, the real agent with its
real tools; only the model's step choices (``Script``), the planner's split and the local head's answer for one request
are scripted. No model is called.
"""
from __future__ import annotations

import os
import shutil

import pytest

import fastworkflow
from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine.command_executor import CommandExecutor
from fastworkflow.review import approval_binding as ab
from fastworkflow.review import review_proposals
from fastworkflow.review.review_proposals import Means, SubTask, SubTaskInput, SubTaskProposal
from tests.scripted_head import scripted_head  # noqa: F401 - the local head's answer for the requests below
from tests.test_approval_binding import (  # noqa: F401 - the real agent on a library copy, and the guards
    _COPY_IGNORE, LIBRARY, _finish, no_live_model, no_model_call_for_parameters, todo)
from tests.helpers_round1_gate import (  # noqa: F401
    FIND, FIND_ANSWER, _ran, _split_into, gated, no_draft_extraction)
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow", "no_planner_key")

FIND_MEMBER = "Library/find_member"
NOTE_MEMBER = "Library/note_member"
MEMBER_REPORT = "Library/member_report"
NOTE = "card renewed"


def _call(command: str):
    return ("execute_workflow_query", {"command": command})


NOTE_ANN = _call(f"note_member member='Ann Lee' text='{NOTE}'")
#: The same validated values as NOTE_ANN, typed another way.
NOTE_ANN_TAGS = _call(f"note_member <member>Ann Lee</member> <text>{NOTE}</text>")
NOTE_ANN_OTHER = _call("note_member member='Ann Lee' text='moved address'")

#: The validator the copy's member_report gets: the notes on a record bring the loans with them (a rewrite of a value
#: the review showed false), as in tests/test_bound_step_checked_text.py.
_REWRITE = '''
        @model_validator(mode="after")
        def notes_bring_the_loans(self, info):
            if self.notes and not self.loans:
                self.loans = True
            return self

'''


@pytest.fixture
def annotated_library(tmp_path) -> str:
    """The library copy with no approval mark. Its member_report is marked ``@writes`` (a stand-in for a write whose
    validator rewrites a value) and has the ``_REWRITE`` validator."""
    folder = tmp_path / "library_writes_confirmed"
    shutil.copytree(LIBRARY, folder, ignore=_COPY_IGNORE, symlinks=True)
    os.symlink(LIBRARY / "___command_info" / "versions", folder / "___command_info" / "versions")
    path = folder / "_commands" / "Library" / "member_report.py"
    text = path.read_text()
    marker = "    class Output(BaseModel):\n"
    assert text.count(marker) == 1
    text = text.replace(marker, _REWRITE + marker, 1)
    generator = "class ResponseGenerator:\n"
    assert text.count(generator) == 1
    path.write_text(text.replace(generator, "@fastworkflow.writes\n" + generator, 1))
    return folder


def _notes(env, uid: str = "m1") -> list:
    return list(env.library.members[uid].notes)


def _approvals(env, command: str = NOTE_MEMBER) -> list:
    return [record for record in env.store.records if record.command == command]


def _observations(env) -> list:
    trajectory = env.ctx._workflow_tool_agent.trajectory
    return [trajectory[key] for key in sorted((k for k in trajectory if k.startswith("observation_")),
                                              key=lambda k: int(k.rsplit("_", 1)[1]))]


def _bound_fast_path(gated, monkeypatch, *, means: str, inputs: dict, drafting: str = "off"):
    """FIND takes the gate's fast path (a one-item plan nobody reviews); the item is then bound to *means* with *inputs*
    as the draft gives them. With drafting off (the default here) code does not run the part: the agent does."""
    gate = gated.ctx._subtask_gate

    def gate_then_bind(subtasks):
        asked = gate(subtasks)
        (item,) = gated.ctx._turn_subtask_plan.items
        item.means = Means(kind="plain", name=means)
        item.drafted_means = means
        item.inputs = [SubTaskInput(name=name, value=value, drafted=True) for name, value in inputs.items()]
        monkeypatch.setenv("FW_DRAFT_ARGUMENTS", drafting)
        return asked

    monkeypatch.setattr(gated.ctx, "_subtask_gate", gate_then_bind)


def _reviewed_plan(env, monkeypatch, items: list[SubTask], *, drafting: str = "off"):
    """The turn runs *items* as a plan the review showed and the user accepted (the gate's own review is the subject of
    other tests)."""
    def accepted(subtasks):
        env.ctx._turn_subtask_plan = SubTaskProposal(items=list(items))
        env.ctx._turn_subtask_review = "reviewed"
        monkeypatch.setenv("FW_DRAFT_ARGUMENTS", drafting)
        return None

    _split_into(monkeypatch, [item.goal for item in items])
    monkeypatch.setattr(env.ctx, "_subtask_gate", accepted)


def _note_step(member: str = "Ann Lee", text: str = NOTE, *, drafted: bool = True) -> SubTask:
    return SubTask(goal=f"put a note on {member}'s record: {text}", means=Means(kind="plain", name=NOTE_MEMBER),
                   drafted_means=NOTE_MEMBER,
                   inputs=[SubTaskInput(name="member", value=member, drafted=drafted),
                           SubTaskInput(name="text", value=text, drafted=drafted)])


@pytest.fixture
def at_root(gated):
    gated.wf.record = gated.library
    return gated


# ======================================================================================================================
# Gap 3: a write of another command than the part's own is asked
# ======================================================================================================================

def test_a_write_the_agent_makes_inside_a_part_bound_to_a_read_is_asked(at_root, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_fast_path(at_root, monkeypatch, means=FIND_MEMBER, inputs={"query": "Ann Lee"})
    base = _notes(at_root)
    at_root.script.steps = [_call("find_member query='Ann Lee'"), NOTE_ANN]
    asked = at_root.ctx.process_turn(FIND)

    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    assert NOTE_MEMBER in asked.answer and "Ann Lee" in asked.answer
    assert _notes(at_root) == base                                   # nothing written before the yes
    at_root.script.steps = _finish()
    done = at_root.ctx.process_turn("yes")
    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _notes(at_root) == [*base, NOTE]


def test_a_write_of_another_command_is_asked_in_a_reviewed_part_too(at_root, monkeypatch):
    find = SubTask(goal="find member Ann Lee", means=Means(kind="plain", name=FIND_MEMBER), drafted_means=FIND_MEMBER,
                   inputs=[SubTaskInput(name="query", value="Ann Lee", drafted=True)])
    _reviewed_plan(at_root, monkeypatch, [find])
    base = _notes(at_root)
    at_root.script.steps = [NOTE_ANN]
    asked = at_root.ctx.process_turn(find.goal)
    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    at_root.script.steps = _finish() * 3
    done = at_root.ctx.process_turn("no")
    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _notes(at_root) == base                                   # declined: nothing written


# ======================================================================================================================
# The happy path gains no question: the part's own command with the values the review showed
# ======================================================================================================================

def test_the_bound_command_with_the_reviewed_values_is_not_asked(at_root, monkeypatch):
    """Drafting off: the agent runs the reviewed step; its call of note_member with the values the review showed (typed
    its own way: tags, not quotes) runs with no question."""
    step = _note_step()
    _reviewed_plan(at_root, monkeypatch, [step])
    base = _notes(at_root)
    at_root.script.steps = [NOTE_ANN_TAGS, *_finish()]
    out = at_root.ctx.process_turn(step.goal)
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert _notes(at_root) == [*base, NOTE]
    assert _approvals(at_root) == []


def test_code_runs_the_reviewed_values_with_no_question(at_root, monkeypatch):
    step = _note_step()
    _reviewed_plan(at_root, monkeypatch, [step], drafting="on")
    base = _notes(at_root)
    at_root.script.steps = _finish()                                  # never asked for: code runs the step
    out = at_root.ctx.process_turn(step.goal)
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert _notes(at_root) == [*base, NOTE]
    assert _approvals(at_root) == []


def test_the_bound_command_with_other_values_is_asked(at_root, monkeypatch):
    step = _note_step()
    _reviewed_plan(at_root, monkeypatch, [step])
    at_root.script.steps = [NOTE_ANN_OTHER]
    asked = at_root.ctx.process_turn(step.goal)
    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    assert "moved address" in asked.answer


def test_a_value_the_commands_validator_rewrites_counts_as_the_shown_value(at_root, monkeypatch, scripted_head):
    """member_report (``@writes`` in this copy) turns ``loans`` on when ``notes`` is: the review showed loans false; the
    agent's call with loans true is that rewrite, so it is not asked. A call that changes notes is asked."""
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    shown = {"member": "Ann Lee", "loans": "false", "notes": "true"}
    _bound_fast_path(at_root, monkeypatch, means=MEMBER_REPORT, inputs=shown)
    at_root.script.steps = [_call("member_report member='Ann Lee' loans=true notes=true"), *_finish()]
    out = at_root.ctx.process_turn(FIND)
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert [o.command_response.success for o in _ran(out) if o.command_name == MEMBER_REPORT] == [True]
    assert _approvals(at_root, MEMBER_REPORT) == []

    item = SubTask(goal=FIND, means=Means(kind="plain", name=MEMBER_REPORT), drafted_means=MEMBER_REPORT,
                   inputs=[SubTaskInput(name=name, value=value, drafted=True) for name, value in shown.items()])
    assert review_proposals.runs_as_shown(at_root.wf, item, shown, {"member": "Ann Lee", "loans": True, "notes": True})
    assert review_proposals.runs_as_shown(at_root.wf, item, shown, {"member": "ann lee", "loans": True, "notes": True})
    assert not review_proposals.runs_as_shown(at_root.wf, item, shown,
                                              {"member": "Ann Lee", "loans": True, "notes": False})
    assert not review_proposals.runs_as_shown(at_root.wf, item, shown,
                                              {"member": "Raj Patel", "loans": True, "notes": True})


def test_a_part_nobody_reviewed_runs_its_own_command_with_the_values_the_gate_settled(
        at_root, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_fast_path(at_root, monkeypatch, means=NOTE_MEMBER, inputs={"member": "Ann Lee", "text": NOTE})
    base = _notes(at_root)
    at_root.script.steps = [NOTE_ANN, *_finish()]
    out = at_root.ctx.process_turn(FIND)
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert _notes(at_root) == [*base, NOTE] and _approvals(at_root) == []


def test_unattended_a_write_of_another_command_runs_as_drafted(at_root, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_fast_path(at_root, monkeypatch, means=FIND_MEMBER, inputs={"query": "Ann Lee"})
    base = _notes(at_root)
    at_root.script.steps = [NOTE_ANN, *_finish()]
    out = at_root.ctx.process_turn(FIND, unattended=True)
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert _notes(at_root) == [*base, NOTE] and _approvals(at_root) == []


@pytest.mark.parametrize("mode", ["shadow", "off"])
def test_with_the_gate_not_enforcing_nothing_is_asked(at_root, monkeypatch, scripted_head, mode):
    monkeypatch.setenv("FW_APPROVAL_BINDING", mode)
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_fast_path(at_root, monkeypatch, means=FIND_MEMBER, inputs={"query": "Ann Lee"})
    base = _notes(at_root)
    at_root.script.steps = [NOTE_ANN, NOTE_ANN, *_finish()]
    out = at_root.ctx.process_turn(FIND)
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert _notes(at_root) == [*base, NOTE, NOTE]                    # as before the change: no question, no hold


# ======================================================================================================================
# Gap 2: a write runs once per turn for the agent
# ======================================================================================================================

def test_the_agents_repeat_of_a_write_is_not_run_twice(todo):
    todo.wf.record = todo.library
    base = _notes(todo)
    todo.script.steps = [NOTE_ANN, NOTE_ANN_TAGS, NOTE_ANN, *_finish()]
    out = todo.ctx.process_turn(f"put a note on Ann Lee's record: {NOTE}")
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert _notes(todo) == [*base, NOTE]                             # written once
    repeats = [o for o in _observations(todo) if "already ran in this turn" in o]
    assert repeats and all(f'Added the note "{NOTE}"' in o for o in repeats)
    held = [o for o in todo.ctx._turn_outputs if o.command_response.artifacts.get("already_ran")]
    assert held and all(o.command_name == NOTE_MEMBER for o in held)
    # The held repeats are no command run: the action log holds the one run.
    assert [a.get("command_name") for a in todo.ctx.action_log if "command_name" in a] == [NOTE_MEMBER]


def test_the_same_write_with_other_values_runs(todo):
    todo.wf.record = todo.library
    base = _notes(todo)
    todo.script.steps = [NOTE_ANN, NOTE_ANN_OTHER, *_finish()]
    out = todo.ctx.process_turn("put two notes on Ann Lee's record")
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert _notes(todo) == [*base, NOTE, "moved address"]


def test_the_same_write_in_the_next_turn_runs(todo):
    todo.wf.record = todo.library
    base = _notes(todo)
    for _ in range(2):
        todo.script.steps = [NOTE_ANN, *_finish()]
        out = todo.ctx.process_turn(f"put a note on Ann Lee's record: {NOTE}")
        assert out.status is TurnStatus.COMPLETED, out.answer
    assert _notes(todo) == [*base, NOTE, NOTE]


def test_a_persons_own_call_is_never_held(todo):
    todo.wf.record = todo.library
    base = _notes(todo)
    todo.script.steps = [NOTE_ANN, *_finish()]
    todo.ctx.process_turn(f"put a note on Ann Lee's record: {NOTE}")
    out = CommandExecutor.perform_action(todo.wf, fastworkflow.Action(
        command_name=NOTE_MEMBER, command=f"note_member member='Ann Lee' text='{NOTE}'",
        parameters={"member": "Ann Lee", "text": NOTE}))
    assert out.command_response.success is True
    assert not out.command_response.artifacts.get("already_ran")
    assert _notes(todo) == [*base, NOTE, NOTE]


def test_a_failed_write_does_not_hold_the_same_call(todo):
    todo.wf.record = todo.library
    nobody = _call(f"note_member member='Zora Quill' text='{NOTE}'")
    todo.script.steps = [nobody, nobody, *_finish()]
    out = todo.ctx.process_turn(f"put a note on Zora Quill's record: {NOTE}")
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert not [o for o in todo.ctx._turn_outputs if o.command_response.artifacts.get("already_ran")]


def test_code_runs_the_bound_write_and_the_agents_identical_call_later_is_answered_already_ran(at_root, monkeypatch):
    """Part 1 is bound to note_member and code runs it with the reviewed values; part 2 is ad hoc, and the agent calls
    note_member there with the same values: it already ran in this turn, so it is neither asked (as an ad hoc part's
    write would be) nor run."""
    step = _note_step()
    tell = SubTask(goal="tell me what you did", means=Means(kind="from_scratch"))
    _reviewed_plan(at_root, monkeypatch, [step, tell], drafting="on")
    base = _notes(at_root)
    at_root.script.steps = [NOTE_ANN_TAGS, *_finish()]
    out = at_root.ctx.process_turn(f"{step.goal}, then {tell.goal}")
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert _notes(at_root) == [*base, NOTE]                          # written once, by code
    assert _approvals(at_root) == []                                 # and nothing asked
    assert any("already ran in this turn" in o for o in _observations(at_root))


def test_the_already_ran_message_says_nothing_of_an_approval():
    assert "approval" not in ab.MSG_ALREADY_RAN
    assert "already ran in this turn" in ab.MSG_ALREADY_RAN
