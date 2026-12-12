"""A bound part's run checks its values against the text the gate checked them against.

A part bound to an execution command runs as ONE code-written step (``BoundCommandStep``: the typed line
``<command> k=v ...``). The command's ``Input`` validators read ``info.context["command_text"]``; a validator that keeps
a value only when the request writes a word (the written-in-the-request pattern) must see, at the run, the text the
gate's check saw (``review_proposals.checked_text``: the step's goal and the values the user typed), never the typed
line code wrote. Otherwise a value the gate accepted and the review showed is refused or changed at the run with no
model involved, and the turn's ``subtask_bindings`` records "ran a value other than the one shown".

Real components: the annotated library copy with one validator added to its composite ``Library/member_report`` (show
the notes only when the request asks for the member's record), the real agent and tools, the real gate (``gated``).
The added generator line records the command text the command got, which a composite forwards to its callees.
"""
from __future__ import annotations

import pytest

from fastworkflow.core.turn import TurnStatus
from fastworkflow.review import review_proposals
from fastworkflow.review.review_proposals import SubTask, SubTaskInput, Means
from tests.scripted_head import scripted_head  # noqa: F401 - the local head's answer for FIND
from tests.test_approval_binding import (  # noqa: F401 - the real agent on the annotated library copy, and the guards
    _finish, annotated_library, no_live_model, no_model_call_for_parameters, todo)
from tests.helpers_round1_gate import FIND, FIND_ANSWER, _ran, _split_into, gated  # noqa: F401
from tests.test_turn_stop import counted, no_draft_extraction  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401
from tests.test_bound_execution_answer import _binding, _bound_after_the_gate

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

MEMBER_REPORT = "Library/member_report"
#: The step's goal: it asks for the member's record, so the validator keeps notes.
ASKED = "Show Raj Patel's loans and the notes on his record"
#: A goal that does not: notes is refused.
NOT_ASKED = "Show Raj Patel's loans and notes"
VALUES = {"member": "Raj Patel", "loans": "true", "notes": "true"}
SEEN = "test_seen_command_text"

_VALIDATOR = '''
        @model_validator(mode="after")
        def notes_only_when_asked(self, info):
            text = str((info.context or {}).get("command_text") or "")
            if self.notes and "record" not in text.casefold():
                raise fastworkflow.Refused("notes only when the request asks for the member's record", field="notes")
            return self

'''


@pytest.fixture
def record_rule(annotated_library):
    """The copy's member_report keeps ``notes`` only when its command text writes "record" (the typed line code
    writes, ``member_report member='Raj Patel' loans=true notes=true``, never does), and records the command text
    its generator got in the workflow context (``SEEN``)."""
    path = annotated_library / "_commands" / "Library" / "member_report.py"
    text = path.read_text()
    marker = "    class Output(BaseModel):\n"
    assert text.count(marker) == 1
    text = text.replace(marker, _VALIDATOR + marker, 1)
    call = "        library: Library = workflow.record\n"
    assert text.count(call) == 1
    text = text.replace(call, call + f"        workflow.context[{SEEN!r}] = command\n", 1)
    path.write_text(text)
    return annotated_library


def _bind_member_report(gated, monkeypatch, goal: str):
    """FIND takes the gate's fast path; the one item is then bound to member_report with *goal* and the drafted
    values ``VALUES``, as a reviewed and accepted step would be."""
    _bound_after_the_gate(gated, monkeypatch, means=MEMBER_REPORT, inputs=dict(VALUES))
    gate = gated.ctx._subtask_gate

    def with_goal(subtasks):
        asked = gate(subtasks)
        (item,) = gated.ctx._turn_subtask_plan.items
        item.goal = goal
        return asked

    monkeypatch.setattr(gated.ctx, "_subtask_gate", with_goal)


def _ran_with(out, name):
    (ran,) = [o for o in _ran(out) if o.command_name == name and o.command_response.success]
    return ran.command_parameters


def test_a_value_the_gate_accepted_runs_unchanged(record_rule, gated, counted, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bind_member_report(gated, monkeypatch, ASKED)
    gated.script.steps = _finish()
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED
    # The validator read the step's checked text, where "record" is written, not the typed line code dispatched.
    ran = _ran_with(out, MEMBER_REPORT)
    assert ran.notes is True and ran.loans is True
    binding = _binding(gated)
    assert binding["match"] is True and binding["deviation"] is None
    assert "ran a value other than the one shown" not in str(binding)
    # Code ran it: no agent step after a refusal.
    assert counted.steps == 0


def test_the_command_gets_the_parts_checked_text_as_its_command_text(
        record_rule, gated, counted, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bind_member_report(gated, monkeypatch, ASKED)
    gated.script.steps = _finish()
    gated.ctx.process_turn(FIND)

    # What a composite forwards to its callees (call_response_generator's command_text) is the part's checked text,
    # never the typed line and never the whole turn's message.
    (item,) = gated.ctx._turn_subtask_plan.items
    assert gated.wf.context[SEEN] == review_proposals.checked_text(item) == ASKED
    # The step's text is not left behind for the next dispatch.
    assert "by_code_text" not in gated.wf.context and "by_code" not in gated.wf.context


def test_the_gate_refuses_a_value_the_request_does_not_support(record_rule, gated):
    # The gate's check reads the same text the run reads: notes is refused on a goal that does not ask for the
    # member's record (the review shows it refused and blocks its accept), and accepted on one that does.
    item = SubTask(goal=NOT_ASKED, means=Means(kind="plain", name=MEMBER_REPORT), drafted_means=MEMBER_REPORT,
                   inputs=[SubTaskInput(name=name, value=value, drafted=True) for name, value in VALUES.items()])
    assert review_proposals.rechecked(gated.wf, item).check_refused == ["notes"]
    allowed = review_proposals.rechecked(gated.wf, item.model_copy(update={"goal": ASKED}))
    assert allowed.check_refused == [] and not allowed.check


def test_the_agents_own_call_is_checked_against_its_own_command_text(record_rule, todo):
    # Unchanged: the agent's own tool call is no code-run step; its validators read its own command text.
    todo.wf.record = todo.library
    todo.script.steps = [("execute_workflow_query",
                          {"command": "member_report member='Raj Patel' notes=true"}),
                         *_finish()]
    out = todo.ctx.process_turn("show Raj Patel's record")

    assert not [o for o in _ran(out) if o.command_name == MEMBER_REPORT and o.command_response.success]
    assert "by_code_text" not in todo.wf.context


# ----------------------------------------------------------------------
# A value the command's own validators rewrite at the run is a rewrite, not a deviation (bd fix-btvd)
# ----------------------------------------------------------------------

_REWRITE = '''
        @model_validator(mode="after")
        def notes_bring_the_loans(self, info):
            if self.notes and not self.loans:
                self.loans = True
            return self

'''
#: The review shows loans false; the command's validator turns it on because notes is on.
REWRITTEN_VALUES = {"member": "Raj Patel", "loans": "false", "notes": "true"}


@pytest.fixture
def rewrite_rule(record_rule):
    """``record_rule``'s copy, whose member_report also has a validator that tidies an accepted value: the notes on a
    record bring the loans with them (``loans`` is set when ``notes`` is)."""
    path = record_rule / "_commands" / "Library" / "member_report.py"
    text = path.read_text()
    marker = "    class Output(BaseModel):\n"
    path.write_text(text.replace(marker, _REWRITE + marker, 1))
    return record_rule


def test_a_value_the_commands_validator_rewrote_is_a_rewrite_not_a_deviation(
        rewrite_rule, gated, counted, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=MEMBER_REPORT, inputs=dict(REWRITTEN_VALUES))
    gate = gated.ctx._subtask_gate

    def with_goal(subtasks):
        asked = gate(subtasks)
        (item,) = gated.ctx._turn_subtask_plan.items
        item.goal = ASKED
        return asked

    monkeypatch.setattr(gated.ctx, "_subtask_gate", with_goal)
    gated.script.steps = _finish()
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED
    ran = _ran_with(out, MEMBER_REPORT)
    assert ran.loans is True and ran.notes is True        # what runs is unchanged: the validator's rewrite
    binding = _binding(gated)
    assert binding["match"] is True and binding["deviation"] is None
    assert binding["shown"]["loans"] == "false" and binding["ran"]["loans"] == "true"
    assert binding["rewritten"] == {"loans": {"shown": "false", "ran": "true"}}
    assert counted.steps == 0


def test_a_change_the_validators_did_not_make_is_still_the_deviation(rewrite_rule, gated):
    # The same item and the same real validators: loans is their rewrite, but a member other than the one shown (a
    # change no validator made) stays "ran a value other than the one shown", beside the rewrite.
    item = SubTask(goal=ASKED, means=Means(kind="plain", name=MEMBER_REPORT), drafted_means=MEMBER_REPORT,
                   inputs=[SubTaskInput(name=name, value=value, drafted=True)
                           for name, value in REWRITTEN_VALUES.items()])
    rewrites = review_proposals.validator_rewrites(gated.wf, item, REWRITTEN_VALUES)
    assert rewrites == {"loans": True}
    reviewed = review_proposals.ReviewedValues(shown=dict(REWRITTEN_VALUES))
    changed = review_proposals.binding_record(
        1, item, reviewed, {"member": "Ann Lee", "loans": True, "notes": True}, rewrites=rewrites)
    assert changed["match"] is False
    assert changed["deviation"] == "ran a value other than the one shown: member"
    assert changed["rewritten"] == {"loans": {"shown": "false", "ran": "true"}}
    # A value that differs where the validators wrote nothing is the deviation, as before the rewrite was told apart.
    unexplained = review_proposals.binding_record(
        1, item, reviewed, {"member": "Raj Patel", "loans": True, "notes": True}, rewrites={})
    assert unexplained["match"] is False
    assert unexplained["deviation"] == "ran a value other than the one shown: loans"
    assert "rewritten" not in unexplained
    # The validators refusing the values explains nothing: notes is refused on a goal that does not ask for the record.
    assert review_proposals.validator_rewrites(
        gated.wf, item.model_copy(update={"goal": NOT_ASKED}), REWRITTEN_VALUES) == {}
