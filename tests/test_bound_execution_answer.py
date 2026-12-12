"""A part bound to an execution command answers with the command's own response.

``WorkflowExecutionContext._run_plain_means`` runs a reviewed part bound to an execution command with its reviewed
values through ONE dispatch for both modes (``engine.bound_command_step.BoundCommandStep`` on the turn frame's agent
loop: the agent's own command tool, so the CME parameter path, the approval gate, the look-up-only refusal and the
repeat guard). When the command ran, its own response is the part's answer, in agent mode too: no agent step and no
model call. The agent takes over only when a required input is unbound, or the command fails or refuses.

Real components: the annotated library copy, the real agent and its real tools, the real gate (``gated``). Only the
model's step choices are scripted, and the model-backed seams are counted (``counted``), so "no model call" is read
from the counters and from the recorded spans. The navigation cases pin going to the command's context first.
"""
from __future__ import annotations

import pytest

from fastworkflow.core import no_agent_mode
from fastworkflow.core.context_navigation import ALREADY_IN_CONTEXT
from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine import bound_command_step
from fastworkflow.engine.bound_command_step import BoundCommandStep
from fastworkflow.engine.suspension import STOPPED_ANSWER
from fastworkflow.observability import tracing
from fastworkflow.review.review_proposals import Means, SubTaskInput
from tests.scripted_head import scripted_head  # noqa: F401 - the local head's answer for FIND
from tests.test_approval_binding import (  # noqa: F401 - the real agent on the annotated library copy, and the guards
    _finish, annotated_library, no_live_model, no_model_call_for_parameters, todo)
from tests.helpers_round1_gate import FIND, FIND_ANSWER, _marker, _ran, _split_into, gated  # noqa: F401
from tests.test_turn_stop import counted, no_draft_extraction, _stop_after_step  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

FIND_MEMBER = "Library/find_member"


def _bound_after_the_gate(gated, monkeypatch, *, means: str = FIND_MEMBER, inputs: dict | None = None,
                          record=None):
    """The real gate runs (FIND is the fast path: a one-item plan bound to find_member); then the item gets *means* and
    the values the draft would have given it, and drafting is on from there, as in a real session. *record*: where the
    workflow stands when the part runs."""
    gate = gated.ctx._subtask_gate
    values = {"query": "Ann Lee"} if inputs is None else inputs

    def gate_then_draft(subtasks):
        asked = gate(subtasks)
        (item,) = gated.ctx._turn_subtask_plan.items
        item.means = Means(kind="plain", name=means)
        item.drafted_means = means
        item.inputs = [SubTaskInput(name=name, value=value, drafted=True) for name, value in values.items()]
        monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "on")
        if record is not None:
            gated.wf.record = record
        return asked

    monkeypatch.setattr(gated.ctx, "_subtask_gate", gate_then_draft)


def _spans(gated, name):
    return [span for span in gated.sink.spans if span.name == name]


def _binding(gated) -> dict:
    (binding,) = gated.ctx._turn_subtask_bindings
    return binding


# ----------------------------------------------------------------------
# The command ran: its own response is the answer, with no model call
# ----------------------------------------------------------------------


def test_a_bound_execution_part_answers_with_its_own_response_and_makes_no_model_call(
        gated, counted, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch)
    gated.script.steps = _finish()                          # a model step, which must never be asked for
    out = gated.ctx.process_turn(FIND)

    assert _marker(gated) == "fast_path"
    assert out.status is TurnStatus.COMPLETED
    (found,) = _ran(out)
    assert found.command_name == FIND_MEMBER and found.command_response.success is True
    # The part's answer is the command's own response, naming the command that ran (no model wrote it).
    assert out.answer == no_agent_mode.ran_note(found.command_response.response, FIND_MEMBER)
    # No model call for the part: no agent step, no answer extract, no plan; the one step was code's.
    assert (counted.steps, counted.answers, counted.plans) == (0, 0, [])
    assert gated.script.steps == _finish()
    assert [step.attributes.get("run_by") for step in _spans(gated, tracing.SPAN_STEP)] == ["code"]
    assert [span for span in _spans(gated, "fw.llm.call") if span.attributes.get("role") == "LLM_AGENT"] == []
    assert _binding(gated)["deviation"] is None and _binding(gated)["match"] is True
    # Code wrote the answer, and the spans say so: the part and the turn's answer (no model wrote either).
    assert {span.attributes.get("answered_by") for span in _spans(gated, tracing.SPAN_RUN_PART)} == {"code"}
    assert {span.attributes.get("written_by") for span in _spans(gated, tracing.SPAN_ANSWER)} == {"code"}


def test_the_command_text_is_the_reviewed_values_quoted_as_a_step_writes_them():
    assert bound_command_step.command_text("Library/find_member", {"query": "Ann Lee"}) == 'find_member query="Ann Lee"'
    assert bound_command_step.command_text("Book/report_damage", {"part": "cover", "withdraw": False,
                                                                  "details": None}) == \
        "report_damage part=cover withdraw=false"
    assert bound_command_step.command_text("Library/library_hours", {}) == "library_hours"
    assert bound_command_step.unwritable({"query": "<query>"}) == "the value of query is a placeholder"
    assert bound_command_step.unwritable({"query": "it's \"x\""}) is not None
    assert bound_command_step.unwritable({"query": "Ann Lee"}) is None


# ----------------------------------------------------------------------
# The agent takes over: an unbound required input, a refusal, a failure, no path
# ----------------------------------------------------------------------


def test_an_unbound_required_input_goes_to_the_agent(gated, counted, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means="Library/open_member", inputs={})
    gated.script.steps = _finish()
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED
    assert counted.steps == 1                               # the agent's own step (its finish)
    assert [o for o in _ran(out) if o.command_name == "Library/open_member"] == []
    # Nobody ran open_member, so the deviation does not say the agent ran it (it said so before bd fix-fp7d).
    assert _binding(gated)["deviation"] == "unbound member_uid, and the agent did not run it either"
    assert "agent_ran" not in _binding(gated)


def test_an_unbound_required_input_the_agent_then_finds_says_the_agent_ran_it(
        gated, counted, monkeypatch, scripted_head):
    """bd fix-fp7d: the deviation of an unbound part reads the agent's own successful run of the command, as the
    deviation of a dispatch that did not succeed does; ``agent_ran`` carries its values."""
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means="Library/open_member", inputs={})
    gated.script.steps = [("execute_workflow_query", {"command": "open_member member_uid=m1"}), *_finish()]
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED
    assert [o.command_response.success for o in _ran(out) if o.command_name == "Library/open_member"] == [True]
    binding = _binding(gated)
    assert binding["deviation"] == "unbound member_uid, the agent ran it instead" and binding["match"] is False
    assert binding["agent_ran"] == {"member_uid": "m1"}


def test_an_unbound_required_input_whose_agent_run_failed_says_the_agent_did_not_run_it(
        gated, counted, monkeypatch, scripted_head):
    """bd fix-fp7d: a failed run of the command by the agent is not a run of it (open_member refuses m999)."""
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means="Library/open_member", inputs={})
    gated.script.steps = [("execute_workflow_query", {"command": "open_member member_uid=m999"}), *_finish() * 3]
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED
    assert [o.command_response.success for o in _ran(out) if o.command_name == "Library/open_member"] == [False]
    binding = _binding(gated)
    assert binding["deviation"] == "unbound member_uid, and the agent did not run it either"
    assert "agent_ran" not in binding


def test_a_command_that_refuses_goes_to_the_agent_with_the_refusal_in_its_trajectory(
        gated, counted, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    # open_member refuses a uid no member has (``fastworkflow.Refused``).
    _bound_after_the_gate(gated, monkeypatch, means="Library/open_member", inputs={"member_uid": "m999"})
    # The finish check holds the first finish once: the refused step is unmet (bd fix-eunu).
    gated.script.steps = _finish() * 2
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED
    (refused,) = [o for o in _ran(out) if o.command_name == "Library/open_member"]
    assert refused.command_response.success is False and "m999" in refused.command_response.response
    assert counted.steps == 2                               # the agent took the part over
    trajectory = gated.ctx._workflow_tool_agent.trajectory
    assert any("m999" in str(value) for key, value in trajectory.items() if key.startswith("observation_"))
    # The shown value ran and the command refused it: no deviation, its own message under `failed` (bd fix-noiw).
    binding = _binding(gated)
    assert binding["ran"] == {"member_uid": "m999"} and binding["match"] is True and binding["deviation"] is None
    assert binding["failed"] == refused.command_response.response.strip() and "agent_ran" not in binding
    assert out.answer != no_agent_mode.ran_note(refused.command_response.response, "Library/open_member")
    # The agent finished with no command succeeded in the part, so the answer is code's: what ran, that it did not
    # succeed, the command's own message (bd fix-eunu); the spans say so.
    assert out.answer == bound_command_step.not_done_answer(
        "Library/open_member", bound_command_step.command_text("Library/open_member", {"member_uid": "m999"}),
        refused.command_response.response, reached_command=True)
    assert {span.attributes.get("answered_by") for span in _spans(gated, tracing.SPAN_RUN_PART)} == {"code"}
    assert {span.attributes.get("written_by") for span in _spans(gated, tracing.SPAN_ANSWER)} == {"code"}


def test_a_command_that_raises_goes_to_the_agent(gated, counted, monkeypatch, scripted_head):
    from fastworkflow.examples.library.application.library import Library

    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch)

    def broken(self, query):
        raise RuntimeError("the member index is unavailable")

    monkeypatch.setattr(Library, "find_members", broken)
    gated.script.steps = _finish() * 2                      # the finish check holds once (bd fix-eunu)
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED
    runs = [o for o in _ran(out) if o.command_name == FIND_MEMBER]
    assert runs and not any(o.command_response.success for o in runs)
    assert counted.steps == 2
    # A command whose own code raised leaves no output with its values in the agent's run, so the record cannot tell
    # it from a refusal before the command ran: the deviation, as before bd fix-noiw.
    assert _binding(gated)["deviation"].startswith("code did not run it (step 1 failed)")


def test_a_command_with_no_path_to_its_context_goes_to_the_agent(gated, counted, monkeypatch, scripted_head):
    """show_fines is a Member command: from the library, the only way there opens a member, which needs a uid, so
    code makes no move (``context_navigation.code_path`` is None); the command is refused where it is and the agent
    takes over."""
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means="Member/show_fines", inputs={})
    gated.script.steps = _finish() * 3                     # the finish check sends the agent back to the step
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED
    assert counted.steps >= 1
    assert "not available in the current context" in str(gated.ctx._workflow_tool_agent.trajectory)
    assert [o for o in _ran(out) if o.command_name == "Member/show_fines" and o.success] == []
    # Nobody ran show_fines (asserted above), so the deviation does not say the agent ran it (it said so before).
    assert _binding(gated)["deviation"] == "code did not run it (no path for step 1), and the agent did not run it either"
    assert "agent_ran" not in _binding(gated)


# ----------------------------------------------------------------------
# Context navigation first (re-expressed from the code-steps cases, fix-6llp.3)
# ----------------------------------------------------------------------


def _step(gated, name, values=None, runs=None, outputs=None):
    return BoundCommandStep(name, values or {}, workflow=lambda: gated.wf,
                            runs=runs or (lambda index: []), outputs=outputs or (lambda: []), outputs_start=0)


def test_code_reaches_the_commands_context_by_a_no_value_path_first(gated, monkeypatch):
    from fastworkflow.core import context_navigation
    from fastworkflow.core.context_navigation import DescendEdge

    gated.wf.record = gated.library
    # An opener that needs no value leads from the library to a member: the one shortest path code takes.
    monkeypatch.setattr(context_navigation, "collect_descend_edges", lambda path: (
        DescendEdge("Library", "Library/open_member", "Member", needs=()),))
    step = _step(gated, "Member/show_fines")
    assert step.next() == ("Run by code to reach the context of step 1.", "open_member")
    assert step.next() == ("Step 1 of the plan, run by code.", "show_fines")
    assert step.own_answer is None                          # nothing reported back as run yet


def test_a_command_that_runs_where_the_workflow_is_needs_no_move(gated):
    gated.wf.record = gated.library
    step = _step(gated, FIND_MEMBER, {"query": "Ann"})
    assert step.next() == ("Step 1 of the plan, run by code.", "find_member query=Ann")


def test_a_path_that_needs_a_value_stops_code_with_the_refusal(gated, monkeypatch):
    from fastworkflow.core import context_navigation
    from fastworkflow.core.context_navigation import DescendEdge

    gated.wf.record = gated.library
    monkeypatch.setattr(context_navigation, "collect_descend_edges", lambda path: (
        DescendEdge("Library", "Library/open_member", "Member", needs=("member_uid",)),))
    step = _step(gated, "Member/show_fines")
    assert step.next() == ("Step 1 of the plan, run by code.", "show_fines")   # no move: the path needs a value
    step.ran(3, "show_fines is not available in the current context. Run open_member first.")
    assert step.stop == "no path for step 1" and step.own_answer is None
    assert step.next() is None


def test_entering_the_context_the_workflow_is_already_in_counts_as_done(gated, monkeypatch):
    from fastworkflow.core import context_navigation
    from fastworkflow.core.context_navigation import DescendEdge

    gated.wf.record = gated.library
    monkeypatch.setattr(context_navigation, "collect_descend_edges", lambda path: (
        DescendEdge("Library", "Library/open_member", "Member", needs=()),))
    step = _step(gated, "Member/show_fines")
    assert step.next()[1] == "open_member"
    step.ran(1, f"{ALREADY_IN_CONTEXT} 'Member': 'open_member' is how you enter it.")   # ran nothing: done
    assert step.stop is None
    assert step.next()[1] == "show_fines"


def test_a_step_answers_with_the_last_successful_run_of_its_own_command(gated):
    import fastworkflow

    def output(name, text, success=True):
        return fastworkflow.CommandOutput(command_name=name, command_response=fastworkflow.CommandResponse(
            response=text, success=success))

    outputs = [output("Library/find_book", "not this"), output(FIND_MEMBER, "Ann Lee (m2)")]
    step = _step(gated, FIND_MEMBER, {"query": "Ann"}, runs=lambda index: [{"success": True}],
                 outputs=lambda: outputs)
    step.next()
    step.ran(1, "Ann Lee (m2)")
    assert step.next() is None and step.finished
    assert step.own_answer == no_agent_mode.ran_note("Ann Lee (m2)", FIND_MEMBER)


# ----------------------------------------------------------------------
# What stays: the approval gate, the stop, no-agent mode
# ----------------------------------------------------------------------


def test_the_approval_gate_is_still_asked_and_the_yes_answers_with_the_commands_own_response(
        gated, counted, monkeypatch, scripted_head):
    """add_note carries an approval mark (REQUIRED_ALWAYS) in the annotated copy: the bound part's dispatch asks it,
    and after the yes the command's own response is the answer, still with no model call."""
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means="Record/add_note", inputs={"text": "Ann"},
                          record=gated.chores)
    gated.script.steps = _finish()
    asked = gated.ctx.process_turn(FIND)

    assert asked.status is TurnStatus.AWAITING_USER
    assert gated.chores.notes == gated.base                 # nothing ran before the yes
    done = gated.ctx.process_turn("yes")

    assert done.status is TurnStatus.COMPLETED
    assert gated.chores.notes[len(gated.base):] == ["Ann"]
    (added,) = [o for o in _ran(done) if o.command_name == "Record/add_note"]
    assert done.answer == no_agent_mode.ran_note(added.command_response.response, "Record/add_note")
    assert (counted.steps, counted.answers) == (0, 0)
    assert gated.script.steps == _finish()


def test_a_stop_after_the_command_ran_keeps_the_stopped_answer(gated, counted, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch)
    _stop_after_step(gated.ctx, 1)
    gated.script.steps = _finish()
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED
    assert out.answer.startswith(STOPPED_ANSWER)
    assert (counted.steps, counted.answers, counted.summaries) == (0, 0, 0)
    assert gated.ctx._turn_stopped is True
