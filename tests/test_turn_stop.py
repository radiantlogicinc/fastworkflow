"""A stop the user asks for ends a free-form agent run at its next step boundary (bd fix-sd2t.1).

Real components: the annotated library copy, the real agent and its real tools, the real gate and plan path. Only the
model's step choices are scripted (the ``todo`` and ``gated`` fixtures of the approval and gate tests), and the seams
those fixtures already script (the split, the planner's plan, the conversation summary) are counted here, so "no model
call after the stop" is read from the counters. No test calls a model.

The stop is asked for from where a real one arrives: between two steps (the agent's own end-of-step hook) or while a
model call is in flight (inside the scripted model step, before it returns the action it picked).
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from fastworkflow.agent import workflow_agent
from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine.suspension import STOPPED_ANSWER, STOPPED_NOT_RUN, STOPPED_SUMMARY
from fastworkflow.observability import tracing
from fastworkflow.review import approval_binding as ab
from tests.conftest import script_matcher
from tests.scripted_head import scripted_head  # noqa: F401 - the local head's answer for FIND
from tests.test_approval_binding import (  # noqa: F401 - the real agent on the annotated library copy, and the guards
    Script, _finish, annotated_library, no_live_model, no_model_call_for_parameters, todo)
from tests.test_round1_gate import (  # noqa: F401 - the gate restored, and its requests
    EMMA, FIND, FIND_ANSWER, JOKE, REMOTE_ANSWERS, _marker, _ran, _split_into, gated)
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

SHOW = ("execute_workflow_query", {"command": "show_book"})
#: A command that changes data, with no approval mark (the library's own @writes).
DAMAGE = ("execute_workflow_query", {"command": "report_damage <part>cover</part><details>torn</details>"})
#: A command that changes data and carries an approval mark in the annotated copy (REQUIRED_ALWAYS).
NOTE = ("execute_workflow_query", {"command": "add_note <text>Ann</text>"})
ASK = ("ask_user", {"clarification_request": "Which one?"})
#: A planning command called by the agent's own step: it runs in a nested frame with an agent of its own.
COUNT = ("execute_workflow_query", {"command": "count_books <query>Austen</query>"})


@pytest.fixture(autouse=True)
def no_draft_extraction(monkeypatch):
    """The draft's argument extraction is a model call: off, as in the gate's tests."""
    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "off")


@pytest.fixture
def counted(todo, monkeypatch):
    """Every model-backed seam of the ``todo`` context, counted: ``steps`` (the agent's step calls), ``answers`` (the
    answer-extract calls), ``summaries`` (the conversation summary) and ``plans`` (the planner's plan of a run). A
    scripted step may be a callable: it is called when the model is asked for that step, and returns the step, so a
    test can ask for the stop while the model call is in flight."""
    seen = SimpleNamespace(steps=0, answers=0, summaries=0, plans=[])
    scripted = Script.__call__

    def call(self, module, trajectory, **inputs):
        if any(module is agent.react for agent in self.agents):
            seen.steps += 1
            if self.steps and callable(self.steps[0]):
                self.steps[0] = self.steps[0]()
        else:
            seen.answers += 1
        return scripted(self, module, trajectory, **inputs)

    monkeypatch.setattr(Script, "__call__", call)

    def summary(user_query, actions, final):
        seen.summaries += 1
        return "a model's summary", "{}"

    monkeypatch.setattr(todo.ctx, "_extract_conversation_summary", summary)

    def plan(user_query, session, with_agent_inputs_and_trajectory=False, planner_lm=None, **kwargs):
        seen.plans.append(user_query)
        return user_query

    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps", plan)
    return seen


def _stopping(ctx, step, key=None):
    """A scripted step during whose model call the stop is asked for."""
    def asked():
        assert ctx.request_stop(key) is True
        return step
    return asked


def _stop_after_step(ctx, number: int):
    """Ask for the stop when the agent's step *number* (1-based) has ended, before the next one begins."""
    agent = ctx._workflow_tool_agent
    after, count = agent.on_step_end, [0]

    def ended():
        if after is not None:
            after()
        count[0] += 1
        if count[0] == number:
            assert ctx.request_stop() is True

    agent.on_step_end = ended


def _spans(todo, name):
    return [span for span in todo.sink.spans if span.name == name]


def _nothing_pending(todo):
    assert todo.ctx._waiting is None
    assert not todo.ctx.awaiting_user
    assert todo.ctx.has_pending_state() is False
    assert todo.store.active() is None
    assert len(todo.ctx._frame_stack()) == 1
    assert todo.ctx._workflow_tool_agent.export_suspended() is None


# ----------------------------------------------------------------------
# Between steps
# ----------------------------------------------------------------------


def test_a_stop_between_steps_ends_the_turn_with_what_ran_and_no_further_model_call(todo, counted):
    _stop_after_step(todo.ctx, 1)
    # A second step is scripted and must never be asked for.
    todo.script.steps = [SHOW, SHOW, *_finish()]
    out = todo.ctx.process_turn("show me this book twice")

    assert out.status is TurnStatus.COMPLETED
    assert out.failure_reason is None
    assert todo.ctx._turn_agent_result.exhausted is False
    assert out.answer.startswith(STOPPED_ANSWER)
    assert out.answer == f"{STOPPED_ANSWER}\n\nCommands run before the stop:\n- `show_book`: ok"
    # No model call after the stop: no second step, no answer extract, no summary, and no hand-off (its progress
    # check is a model call, and it would queue a second entry).
    assert (counted.steps, counted.answers, counted.summaries) == (1, 0, 0)
    assert todo.script.steps == [SHOW, *_finish()]
    assert todo.ctx._subtasks == []                      # the run's sub-task state was cleared: nothing was queued
    assert [output.command_name for output in _ran(out)] == ["Book/show_book"]
    agent = todo.ctx._workflow_tool_agent
    assert agent._stopped_last_run is True and agent._exhausted_last_run is False
    _nothing_pending(todo)


def test_a_stopped_turn_stores_a_code_written_summary_for_later_turns(todo, counted):
    _stop_after_step(todo.ctx, 1)
    todo.script.steps = [SHOW, SHOW]
    before = len(todo.ctx.conversation_history.messages)
    # The turn's own final output (``process_turn`` returns the TurnOutput, which does not carry its artifacts).
    final = todo.ctx._execute_message("show me this book twice")
    out = todo.ctx._build_turn_result(final).turn_output

    (entry,) = todo.ctx.conversation_history.messages[before:]
    # Third person: a later turn's model reads it. The answer shown to the user keeps "your request".
    assert STOPPED_SUMMARY == "The user stopped this turn before it finished."
    assert entry["conversation summary"] == (
        f"show me this book twice\n\n{STOPPED_SUMMARY}\n\nCommands run before the stop:\n- `show_book`: ok")
    assert "your" not in entry["conversation summary"] and out.answer.startswith(STOPPED_ANSWER)
    assert counted.summaries == 0
    traces = json.loads(entry["conversation_traces"])
    assert traces["user_query"] == "show me this book twice" and traces["final_agent_response"] == out.answer
    assert [action["command_name"] for action in traces["agent_workflow_interactions"]] == ["Book/show_book"]
    # The artifact a completed agent turn carries is kept: the summary, as stored.
    assert final.command_response.artifacts["conversation_summary"] == entry["conversation summary"]


def test_a_stop_before_any_command_ran_lists_nothing(todo, counted):
    todo.script.steps = [_stopping(todo.ctx, SHOW)]
    out = todo.ctx.process_turn("show me this book")
    assert out.status is TurnStatus.COMPLETED
    assert out.answer == STOPPED_ANSWER
    assert todo.ctx.conversation_history.messages[-1] == {
        "conversation summary": f"show me this book\n\n{STOPPED_SUMMARY}", "conversation_traces": None}
    assert (counted.answers, counted.summaries) == (0, 0)


def test_a_command_is_listed_with_the_parameters_it_ran_with(todo, counted):
    _stop_after_step(todo.ctx, 2)
    # Every value is given, so the command's values are read with no model call.
    damage = ("execute_workflow_query", {
        "command": "report_damage <part>cover</part><details>torn</details><withdraw>false</withdraw>"})
    todo.script.steps = [SHOW, damage, SHOW]
    out = todo.ctx.process_turn("show it and report the damage")
    assert out.status is TurnStatus.COMPLETED
    assert [(output.command_name, output.success) for output in _ran(out)] == [
        ("Book/show_book", True), ("Book/report_damage", True)]
    # The name and the values the command ran with, not the text the agent sent, and no result text.
    assert out.answer == (f"{STOPPED_ANSWER}\n\nCommands run before the stop:\n- `show_book`: ok\n"
                          "- `report_damage part=cover details=torn withdraw=False`: ok")
    assert counted.steps == 2 and counted.answers == 0
    _nothing_pending(todo)


LOANS = ("execute_workflow_query", {"command": "list_loans"})


def test_a_command_that_raised_and_then_ran_keeps_each_runs_own_result(todo, counted):
    """The same command raises, then runs: a raised command leaves a command output and NO action record, so a list
    that paired the action log with the outputs by name would give the second run the first one's ``failed``. The
    list is read from the command outputs alone: each line is its own run."""
    library = todo.chores.library

    def mended():
        todo.chores.library = library
        return LOANS

    todo.chores.library = None                  # the application is broken: list_loans raises on it
    _stop_after_step(todo.ctx, 2)
    todo.script.steps = [LOANS, mended, SHOW]
    out = todo.ctx.process_turn("who has this book")

    assert out.status is TurnStatus.COMPLETED
    # The agent's command tool tries a command that raised once more, so the broken step is two failed runs.
    assert [(output.command_name, output.success) for output in _ran(out)] == [
        ("Book/list_loans", False), ("Book/list_loans", False), ("Book/list_loans", True)]
    assert all("error_type" in output.command_response.artifacts for output in _ran(out)[:2])    # they raised
    # The fact the rule rests on: the raised run is in the turn's outputs and not in the action log.
    assert [record["command_name"] for record in todo.ctx.action_log] == ["Book/list_loans"]
    assert out.answer == (f"{STOPPED_ANSWER}\n\nCommands run before the stop:\n- `list_loans`: failed\n"
                          "- `list_loans`: failed\n- `list_loans`: ok")


def test_a_call_no_command_ran_for_is_not_listed(todo, counted):
    """A call whose value the command's declaration refuses, and a request no command fits, run no command: the
    routing answers them (``wildcard``), and the framework's own ``abort`` ends their question. None is listed."""
    _stop_after_step(todo.ctx, 3)
    todo.script.steps = [SHOW, ("execute_workflow_query", {"command": "open_book <book_uid>zz</book_uid>"}),
                         LOANS, SHOW]
    out = todo.ctx.process_turn("show it, open another and list the loans")
    assert out.status is TurnStatus.COMPLETED
    assert [output.command_name for output in _ran(out)] == [
        "Book/show_book", "wildcard", "wildcard", "Book/list_loans"]
    assert out.answer == (f"{STOPPED_ANSWER}\n\nCommands run before the stop:\n- `show_book`: ok\n"
                          "- `list_loans`: ok")


def test_the_list_of_commands_is_capped_at_the_last_ones(todo, counted, monkeypatch):
    from fastworkflow.engine import workflow_execution_context

    assert workflow_execution_context.STOPPED_COMMANDS_LISTED == 30
    monkeypatch.setattr(workflow_execution_context, "STOPPED_COMMANDS_LISTED", 2)
    _stop_after_step(todo.ctx, 3)
    todo.script.steps = [SHOW, LOANS, ("execute_workflow_query", {"command": "library_hours"}), SHOW]
    out = todo.ctx.process_turn("show me this book, its loans and the hours")
    assert out.status is TurnStatus.COMPLETED
    assert out.answer == (f"{STOPPED_ANSWER}\n\nCommands run before the stop (the last 2; 1 earlier one is not "
                          "listed):\n- `list_loans`: ok\n- `library_hours`: ok")
    assert counted.steps == 3


# ----------------------------------------------------------------------
# During a model call: the action it picked is not run
# ----------------------------------------------------------------------


@pytest.mark.parametrize("picked", [DAMAGE, NOTE, ASK], ids=["write", "approval_marked", "ask_user"])
def test_a_stop_during_a_model_call_does_not_run_the_action_it_picked(todo, counted, picked):
    todo.script.steps = [SHOW, _stopping(todo.ctx, picked), *_finish()]
    out = todo.ctx.process_turn("do it")

    assert out.status is TurnStatus.COMPLETED
    assert out.answer == f"{STOPPED_ANSWER}\n\nCommands run before the stop:\n- `show_book`: ok"
    # The picked action was not run: no note written, no command output, no question, no approval card.
    assert todo.chores.notes == todo.base
    assert [output.command_name for output in _ran(out)] == ["Book/show_book"]
    assert todo.store.records == []
    _nothing_pending(todo)
    # The step ended on its normal path: its trajectory is whole and its span is closed, with the observation.
    trajectory = todo.ctx._workflow_tool_agent.trajectory
    assert trajectory["tool_name_1"] == picked[0] and trajectory["tool_args_1"] == picked[1]
    assert trajectory["observation_1"] == STOPPED_NOT_RUN
    steps = _spans(todo, tracing.SPAN_STEP)
    assert [step.attributes.get("observation") for step in steps][-1] == STOPPED_NOT_RUN
    assert all(step.end_ns is not None and step.status != tracing.STATUS_OPEN for step in steps)
    assert todo.ctx.trace_span_stack == []
    # Nothing after it: the scripted finish was never asked for, and no answer or summary call was made.
    assert todo.script.steps == _finish()
    assert (counted.steps, counted.answers, counted.summaries) == (2, 0, 0)


def test_a_stop_during_the_model_call_that_picks_finish_writes_the_stopped_answer(todo, counted):
    todo.script.steps = [SHOW, _stopping(todo.ctx, ("finish", {}))]
    out = todo.ctx.process_turn("show me this book")
    assert out.status is TurnStatus.COMPLETED
    assert out.answer.startswith(STOPPED_ANSWER)
    assert (counted.answers, counted.summaries) == (0, 0)


# ----------------------------------------------------------------------
# After the run finished: the real answer stands
# ----------------------------------------------------------------------


def test_a_stop_after_the_run_finished_keeps_the_real_answer(todo, counted, monkeypatch):
    todo.script.steps = [SHOW, *_finish()]
    extract = todo.ctx._workflow_tool_agent._final_extract

    def extract_then_stop(input_args):
        answer = extract(input_args)
        assert todo.ctx.request_stop() is True       # the loop has ended and the answer is written
        return answer

    monkeypatch.setattr(todo.ctx._workflow_tool_agent, "_final_extract", extract_then_stop)
    out = todo.ctx.process_turn("show me this book")
    assert out.status is TurnStatus.COMPLETED
    assert out.answer == "the answer"
    assert todo.ctx._turn_stopped is False
    assert (counted.answers, counted.summaries) == (1, 1)
    assert todo.ctx.conversation_history.messages[-1]["conversation summary"] == "a model's summary"


# ----------------------------------------------------------------------
# The turn key, and the turn after
# ----------------------------------------------------------------------


def test_a_stale_turn_key_stops_nothing(todo, counted):
    todo.script.steps = [SHOW, *_finish()]
    first = todo.ctx.process_turn("show me this book")
    assert first.answer == "the answer"

    def stale_stop():
        # Asked for with the key of the turn before, while this turn runs: refused, and nothing is stopped.
        assert todo.ctx.current_turn_key != first.turn_key
        assert todo.ctx.request_stop(first.turn_key) is False
        return SHOW

    todo.script.steps = [stale_stop, *_finish()]
    second = todo.ctx.process_turn("show me this book again")
    assert second.status is TurnStatus.COMPLETED and second.answer == "the answer"
    assert todo.script.steps == []
    assert todo.ctx._turn_stopped is False


def test_the_running_turns_key_stops_it(todo, counted):
    def keyed_stop():
        assert todo.ctx.request_stop(todo.ctx.current_turn_key) is True
        return SHOW

    todo.script.steps = [keyed_stop]
    out = todo.ctx.process_turn("show me this book")
    assert out.answer == STOPPED_ANSWER
    assert out.turn_key == todo.ctx.current_turn_key


def test_a_stop_asked_for_between_turns_does_not_stop_the_next_turn(todo, counted):
    todo.script.steps = [SHOW, *_finish()]
    first = todo.ctx.process_turn("show me this book")
    # Late: the turn it was meant for has ended, and no call is in flight. With and without its key it is refused,
    # and nothing is recorded.
    assert todo.ctx.request_stop() is False
    assert todo.ctx.request_stop(first.turn_key) is False
    assert not todo.ctx._stop_event.is_set() and todo.ctx._stop_turn_key is None
    todo.script.steps = [SHOW, *_finish()]
    second = todo.ctx.process_turn("show me this book again")
    assert second.answer == "the answer" and todo.script.steps == []


def test_the_message_after_a_stopped_turn_runs_as_a_new_request(todo, counted):
    todo.script.steps = [SHOW, _stopping(todo.ctx, NOTE)]
    stopped = todo.ctx.process_turn("note it")
    assert stopped.answer.startswith(STOPPED_ANSWER) and todo.ctx._turn_stopped is True

    todo.script.steps = [SHOW, *_finish()]
    after = todo.ctx.process_turn("show me this book")
    assert after.status is TurnStatus.COMPLETED
    assert after.turn_key != stopped.turn_key
    assert after.answer == "the answer"                         # a new request, run to its end
    assert todo.script.steps == []
    assert todo.ctx._turn_stopped is False and not todo.ctx._stop_event.is_set()
    assert todo.ctx._workflow_tool_agent._stopped_last_run is False
    assert [output.command_name for output in _ran(after)] == ["Book/show_book"]
    # The new turn's agent was given the stopped turn's summary as its conversation (what ran is in it).
    assert "show_book`: ok" in todo.ctx.conversation_history.messages[-2]["conversation summary"]


# ----------------------------------------------------------------------
# How long a recorded request lives: dropped when its call ends and before a new turn's key is minted; kept for a reply
# ----------------------------------------------------------------------


def test_a_stop_naming_the_new_turns_key_right_after_it_is_minted_survives_the_turns_start(todo, counted, monkeypatch):
    """The earliest point anything outside the turn can read the new key is the turn's root span, emitted inside
    ``_begin_turn`` right after the key is minted. A stop naming it there must not be wiped by the turn's own start."""
    emit, asked = todo.sink.emit_span, []

    def emit_and_stop(span):
        emit(span)
        if span.name == tracing.SPAN_TURN and not asked:
            asked.append((span.trace_id, todo.ctx.request_stop(span.trace_id)))

    monkeypatch.setattr(todo.sink, "emit_span", emit_and_stop)
    todo.script.steps = [SHOW, *_finish()]
    out = todo.ctx.process_turn("show me this book")

    assert asked == [(out.turn_key, True)]                      # recorded for this turn, at its start
    assert out.status is TurnStatus.COMPLETED
    assert out.answer == STOPPED_ANSWER                         # and it stopped the turn at its first step boundary
    assert counted.steps == 0 and todo.script.steps == [SHOW, *_finish()]
    assert todo.ctx._turn_stopped is True                       # the latch stays readable after the call
    assert not todo.ctx._stop_event.is_set() and todo.ctx._stop_turn_key is None     # the request does not


def _suspended_on_a_question(todo):
    todo.script.steps = [ASK]
    asked = todo.ctx.process_turn("do it")
    assert asked.status is TurnStatus.AWAITING_USER and todo.ctx._waiting is not None
    assert not todo.ctx._stop_event.is_set()
    return asked


def test_a_stop_recorded_during_a_replys_run_stops_it_at_the_first_step(todo, counted, monkeypatch):
    """Was ``test_a_reply_to_a_question_clears_a_stop_asked_for_before_it``; the rule changed twice. A reply continues
    the suspended turn under the SAME key, and its call does not drop a request: a stop recorded once the reply's
    call is in flight is kept, the reply is taken as the answer to the question, and the run it resumes stops at
    its first step boundary."""
    asked = _suspended_on_a_question(todo)
    recorded = []

    # The planner reads the reply before the run goes on: the first seam inside the reply's call.
    def plan(user_query, session, with_agent_inputs_and_trajectory=False, planner_lm=None, **kwargs):
        recorded.append(todo.ctx.request_stop(asked.turn_key))
        return user_query

    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps", plan)
    steps_before = counted.steps
    todo.script.steps = [SHOW, *_finish()]
    out = todo.ctx.process_turn("the first one")

    assert recorded == [True]
    assert out.status is TurnStatus.COMPLETED and out.turn_key == asked.turn_key
    assert out.answer == STOPPED_ANSWER
    # The first step boundary: no model step was asked for, no command ran, no answer or summary call was made.
    assert counted.steps == steps_before and todo.script.steps == [SHOW, *_finish()]
    assert (counted.answers, counted.summaries) == (0, 0)
    assert [output.command_name for output in _ran(out)] == []
    # The answer was consumed by the question: its entry holds the reply, and the resumed step observed it.
    (entry,) = [output for output in out.command_outputs if output.is_ask_user]
    assert entry.question == "Which one?" and entry.user_reply == "the first one"
    assert {"agent_query": "Which one?", "user_response": "the first one"} in todo.ctx.action_log
    assert "the first one" in str(todo.ctx._workflow_tool_agent.trajectory["observation_0"])
    _nothing_pending(todo)
    assert todo.ctx._turn_stopped is True and not todo.ctx._stop_event.is_set()


def test_a_stop_while_a_turn_is_suspended_on_a_question_is_refused_and_the_reply_runs_whole(todo, counted):
    """No call is in flight while the question is out (also the instant before the reply's call has entered): the
    stop is refused, with and without the suspended turn's key, nothing is recorded, and the reply runs whole."""
    asked = _suspended_on_a_question(todo)
    assert todo.ctx.request_stop(asked.turn_key) is False
    assert todo.ctx.request_stop() is False
    assert not todo.ctx._stop_event.is_set() and todo.ctx._stop_turn_key is None
    todo.script.steps = [SHOW, *_finish()]
    out = todo.ctx.process_turn("the first one")
    assert out.status is TurnStatus.COMPLETED and out.turn_key == asked.turn_key
    assert out.answer == "the answer" and todo.script.steps == []
    assert todo.ctx._turn_stopped is False


def test_requests_from_another_thread_around_a_calls_end_never_reach_the_reply(todo, counted, monkeypatch):
    """A SMOKE test of the serialisation, not a proof: it can only fail, never show the race is absent. A second
    thread calls ``request_stop`` in a tight loop from after the run's last step boundary (the question is being put,
    the call is still in flight) until well after the call has returned, so its requests fall on both sides of the
    end-of-call drop. One written after the drop would leave a request for the suspended turn's key, and the reply
    would be stopped at its first step. Each round: no request is left once the call returned, and the reply runs
    whole. The threads are handed over with events (the turn waits until the second thread is asking; the test waits
    until it has asked again after the call), never with a sleep."""
    import threading

    ctx = todo.ctx
    hammering, quit_, idle, tick = threading.Event(), threading.Event(), threading.Event(), threading.Event()
    results, asked_count = [], [0]

    def hammer():
        while not quit_.is_set():
            while hammering.is_set():
                idle.clear()
                results.append(ctx.request_stop())
                results.append(ctx.request_stop(ctx.current_turn_key))
                asked_count[0] += 1
                tick.set()
            idle.set()
            hammering.wait(0.01)

    def more_requests(number: int) -> None:
        target = asked_count[0] + number
        while asked_count[0] < target:
            tick.clear()
            assert tick.wait(5), "the second thread stopped asking"

    note = ctx._note_agent_suspension

    def note_then_hammer(clarification):
        note(clarification)
        # Past the last step boundary of this run: a recorded stop cannot act in it. The call goes on only once the
        # second thread is asking.
        hammering.set()
        more_requests(3)

    monkeypatch.setattr(ctx, "_note_agent_suspension", note_then_hammer)
    thread = threading.Thread(target=hammer, daemon=True)
    thread.start()
    try:
        for round_ in range(25):
            todo.script.steps = [ASK]
            in_flight = len(results)
            asked = ctx.process_turn(f"do it {round_}")
            returned = len(results)
            more_requests(20)                   # the second thread goes on asking after the call has ended
            hammering.clear()
            assert idle.wait(5), "the second thread did not come to rest"
            assert asked.status is TurnStatus.AWAITING_USER
            assert True in results[in_flight:returned], "no request was recorded while the call was in flight"
            # Every request that began after the call returned was refused, and none is left.
            assert not any(results[returned + 2:]), f"round {round_}"
            assert not ctx._stop_event.is_set() and ctx._stop_turn_key is None, f"round {round_}"
            del results[:]
            todo.script.steps = [*_finish()]
            out = ctx.process_turn("the first one")
            assert out.turn_key == asked.turn_key and out.answer == "the answer", f"round {round_}"
            assert ctx._turn_stopped is False
    finally:
        quit_.set()
        hammering.clear()
        thread.join(5)
    assert not thread.is_alive()


def test_a_stop_recorded_during_a_run_is_gone_when_the_run_ends_and_the_next_turn_runs_whole(todo, counted, monkeypatch):
    todo.script.steps = [SHOW, *_finish()]
    agent = todo.ctx._workflow_tool_agent
    extract, seen = agent._final_extract, []

    def extract_then_stop(input_args):
        answer = extract(input_args)
        seen.append(todo.ctx.request_stop(todo.ctx.current_turn_key))      # recorded, too late to act in this run
        seen.append(todo.ctx._stop_event.is_set())
        return answer

    monkeypatch.setattr(agent, "_final_extract", extract_then_stop)
    first = todo.ctx.process_turn("show me this book")
    assert seen == [True, True] and first.answer == "the answer"
    assert not todo.ctx._stop_event.is_set() and todo.ctx._stop_turn_key is None       # dropped when the call ended
    assert todo.ctx.request_stop(first.turn_key) is False and not todo.ctx._stop_event.is_set()
    assert todo.ctx._turn_stopped is False

    monkeypatch.setattr(agent, "_final_extract", extract)
    todo.script.steps = [SHOW, *_finish()]
    second = todo.ctx.process_turn("show me this book again")
    assert second.status is TurnStatus.COMPLETED and second.answer == "the answer" and todo.script.steps == []


def test_a_stop_recorded_during_a_run_that_ends_on_a_question_does_not_reach_the_reply(todo, counted, monkeypatch):
    """Run N asks a question; the stop is recorded after its last step boundary (while the question is being put,
    still inside the call), so it cannot act in run N. It is dropped when the call ends, and the reply runs whole."""
    note, seen = todo.ctx._note_agent_suspension, []

    def note_then_stop(clarification):
        note(clarification)
        seen.append(todo.ctx.request_stop(todo.ctx.current_turn_key))
        seen.append(todo.ctx._stop_event.is_set())

    monkeypatch.setattr(todo.ctx, "_note_agent_suspension", note_then_stop)
    todo.script.steps = [ASK]
    asked = todo.ctx.process_turn("do it")
    assert asked.status is TurnStatus.AWAITING_USER and seen == [True, True]
    assert not todo.ctx._stop_event.is_set() and todo.ctx._stop_turn_key is None       # dropped when the call ended
    assert todo.ctx.request_stop(asked.turn_key) is False                              # and none can be written now
    assert not todo.ctx._stop_event.is_set()

    todo.script.steps = [SHOW, *_finish()]
    out = todo.ctx.process_turn("the first one")
    assert out.status is TurnStatus.COMPLETED and out.turn_key == asked.turn_key
    assert out.answer == "the answer" and todo.script.steps == []
    assert todo.ctx._turn_stopped is False


def test_the_request_is_dropped_when_the_call_raises(todo, counted, monkeypatch):
    def broken(message):
        assert todo.ctx.request_stop(todo.ctx.current_turn_key) is True
        raise RuntimeError("the turn broke")

    monkeypatch.setattr(todo.ctx, "_process_agent_message", broken)
    with pytest.raises(RuntimeError, match="the turn broke"):
        todo.ctx.process_turn("show me this book")
    assert not todo.ctx._stop_event.is_set() and todo.ctx._stop_turn_key is None


# ----------------------------------------------------------------------
# A split turn
# ----------------------------------------------------------------------


@pytest.fixture
def three_parts(gated, monkeypatch, scripted_head):
    """A turn of three parts on the plan path, run as drafted (an unattended turn opens no review): JOKE is ad hoc
    (the free-form agent), EMMA is bound to the planning command book_by_title, FIND to the execution command
    find_member. Returns the request."""
    script_matcher(monkeypatch, REMOTE_ANSWERS)
    scripted_head(FIND_ANSWER)
    return [JOKE, EMMA, FIND]


def _bound(gated):
    return [(item.means.kind, item.means.name) for item in gated.ctx._turn_subtask_plan.items]


def test_a_split_turn_stopped_in_its_first_part_does_not_run_the_later_parts(gated, counted, monkeypatch, three_parts):
    _split_into(monkeypatch, three_parts)
    # Part 1's model call is in flight when the stop is asked for; steps for the later parts are scripted and must
    # never be asked for.
    gated.script.steps = [_stopping(gated.ctx, ("execute_workflow_query", {"command": "list_branches"})),
                          *_finish(), *_finish(), *_finish()]
    out = gated.ctx.process_turn(" and ".join(three_parts), unattended=True)

    assert out.status is TurnStatus.COMPLETED
    assert _bound(gated) == [("from_scratch", ""), ("planning", "Library/book_by_title"),
                             ("plain", "Library/find_member")]
    # No command of any part ran, and the later parts were not started: no step, no plan, no answer, no summary.
    assert _ran(out) == []
    assert gated.script.steps == [*_finish(), *_finish(), *_finish()]
    assert (counted.steps, counted.answers, counted.summaries) == (1, 0, 0)
    assert counted.plans == [JOKE]                              # the planner planned part 1 only
    assert gated.ctx._turn_subtask_bindings == []               # neither bound command was called
    # Each part says what happened to it, and the block is not repeated per part (nothing ran: there is none).
    assert out.answer.count(STOPPED_ANSWER) == 1
    assert out.answer.count(STOPPED_NOT_RUN) == 2
    head, second, third = out.answer.split("### ")[1:]
    assert head.startswith("1. ") and head.rstrip().endswith(STOPPED_ANSWER)
    assert second.startswith("2. ") and second.rstrip().endswith(STOPPED_NOT_RUN)
    assert third.startswith("3. ") and third.rstrip().endswith(STOPPED_NOT_RUN)
    assert "Commands run before the stop" not in out.answer
    _nothing_pending(gated)


def test_a_split_turn_lists_what_ran_once_for_the_whole_turn(gated, counted, monkeypatch, three_parts):
    _split_into(monkeypatch, three_parts)
    _stop_after_step(gated.ctx, 1)
    gated.script.steps = [("execute_workflow_query", {"command": "list_branches"}), *_finish(), *_finish()]
    out = gated.ctx.process_turn(" and ".join(three_parts), unattended=True)

    assert out.status is TurnStatus.COMPLETED
    assert out.answer.count("Commands run before the stop:") == 1
    assert out.answer.endswith("Commands run before the stop:\n- `list_branches`: ok")
    assert out.answer.count(STOPPED_NOT_RUN) == 2
    assert [output.command_name for output in _ran(out)] == ["Library/list_branches"]
    assert (counted.steps, counted.answers, counted.summaries) == (1, 0, 0)
    # The parts as data still point at each part's own text in the answer (the block comes after them).
    parts = out.command_outputs[-1].command_response.artifacts["fw_sub_tasks"]
    assert [out.answer[part["start"]:part["end"]] for part in parts] == [
        STOPPED_ANSWER, STOPPED_NOT_RUN, STOPPED_NOT_RUN]


# ----------------------------------------------------------------------
# THE GUARD: a stop never acts inside a planning command
# ----------------------------------------------------------------------

#: A planning command whose one phase ends in a prose step, so the phase's agent takes a MODEL step inside the
#: command (the library's own planning commands are run by code alone and take none). Read-only; added to the copy.
SURVEY = "Library/branch_survey"
SURVEY_ANSWER = "The library has 2 branches."
_SURVEY_FILE = '''"""branch_survey: how many branches the library has, after weighing which one to suggest."""
from fastworkflow.planning import run

from .list_branches import Signature as ListBranches


class Signature:
    """Say how many branches the library has."""

    plain_utterances = [
        "survey the branches",
        "give me a survey of the library's branches",
        "run the branch survey",
        "how many branches does the survey find",
        "do a branch survey",
        "survey our branches for me",
        "branch survey please",
        "I need the survey of branches",
    ]


class PlanGenerator:
    def survey(self) -> ListBranches.Output:
        return [run("list_branches"), "weigh which branch a visitor should try first"]

    def __result__(self, survey):
        return f"The library has {survey.total} branches."
'''


@pytest.fixture
def branch_survey(annotated_library):
    """The planning command above, in the library copy. Ask for it BEFORE ``todo`` or ``gated``, which load the copy."""
    (annotated_library / "_commands" / "Library" / "branch_survey.py").write_text(_SURVEY_FILE)
    return SURVEY


def _stop_inside(ctx, seen):
    """A scripted ``finish`` of a planning command's phase, during whose model call the stop is asked for. It records
    where it was asked from, and that the predicate says no there."""
    def asked():
        seen.append((len(ctx._frame_stack()), ctx._top_frame().phase_run is not None))
        assert ctx.request_stop() is True
        assert ctx._stop_now() is False
        return ("finish", {})
    return asked


def test_a_stop_while_the_turns_planning_command_runs_lets_it_finish(branch_survey, gated, counted, monkeypatch):
    """The turn frame runs the planning command's phase on the SAME agent as a free-form run. The stop is asked for
    while that agent's model call is in flight inside the command: the step it picked runs, the command runs to its end
    and gives its own answer. This fails if the predicate ever acts inside a planning command."""
    _split_into(monkeypatch, ["branch_survey"])
    inside = []
    gated.script.steps = [_stop_inside(gated.ctx, inside)]
    out = gated.ctx.process_turn("branch_survey")

    assert inside == [(1, True)]                            # the turn frame's own agent, in the command's phase
    assert gated.ctx._turn_frame().agent.should_stop == gated.ctx._stop_now      # which carries the predicate
    assert out.status is TurnStatus.COMPLETED
    assert out.answer == SURVEY_ANSWER                      # the command's own __result__
    assert gated.ctx._turn_stopped is False
    assert gated.ctx._workflow_tool_agent._stopped_last_run is False
    assert [output.command_name for output in _ran(out)] == ["Library/list_branches", SURVEY]
    assert _ran(out)[-1].command_response.success is True
    assert gated.script.steps == []
    assert STOPPED_NOT_RUN not in str(gated.ctx._workflow_tool_agent.trajectory)
    assert _marker(gated) == "fast_path"                    # a single part bound by its exact name: no review


def test_a_stop_while_a_planning_part_runs_takes_effect_when_it_ends(branch_survey, gated, counted, monkeypatch):
    """A split turn whose FIRST part is a planning command: the stop asked for inside it lets it finish with its own
    answer, and only then stops the turn, so the later part is not run."""
    script_matcher(monkeypatch, REMOTE_ANSWERS)
    _split_into(monkeypatch, ["branch_survey", JOKE])
    inside = []
    gated.script.steps = [_stop_inside(gated.ctx, inside), *_finish()]
    out = gated.ctx.process_turn(f"branch_survey and {JOKE}", unattended=True)

    assert inside == [(1, True)]
    assert out.status is TurnStatus.COMPLETED
    assert _bound(gated) == [("planning", SURVEY), ("from_scratch", "")]
    # Part 1 is the planning command's own answer, whole; part 2 was not started; what ran is listed once.
    assert out.answer == (f"### 1. branch_survey\n{SURVEY_ANSWER}\n\n### 2. {JOKE}\n{STOPPED_NOT_RUN}\n\n"
                          "Commands run before the stop:\n- `list_branches`: ok\n- `branch_survey`: ok")
    assert gated.script.steps == _finish()                 # part 2's step was never asked for
    # The one answer call is the command's own phase finishing, inside it; nothing was asked of a model after it.
    assert (counted.steps, counted.answers, counted.summaries, counted.plans) == (1, 1, 0, [])
    assert gated.ctx._turn_stopped is True
    assert [output.command_name for output in _ran(out)] == ["Library/list_branches", SURVEY]
    assert _ran(out)[-1].command_response.success is True
    _nothing_pending(gated)


def test_a_stop_while_a_nested_planning_command_runs_lets_it_finish_then_stops_the_turn(branch_survey, todo, counted):
    """The free-form agent's step calls a planning command, which runs in a nested frame with its own agent. The stop
    is asked for during that agent's model call: the nested command finishes, its step completes with the command's
    answer, and the turn's agent stops at its next step boundary."""
    todo.wf.record = todo.library                           # the library's own commands, branch_survey among them
    inside = []
    # The turn agent's step, then the nested agent's one step, then a turn-agent step that must never be asked for.
    todo.script.steps = [("execute_workflow_query", {"command": "branch_survey"}),
                         _stop_inside(todo.ctx, inside), SHOW]
    out = todo.ctx.process_turn("survey the branches, then show a book")

    assert inside == [(2, True)]                            # asked from inside the nested frame's phase
    assert out.status is TurnStatus.COMPLETED
    surveys = [output for output in _ran(out) if output.command_name == SURVEY]
    assert len(surveys) == 1 and surveys[0].command_response.success is True
    assert surveys[0].command_response.response == SURVEY_ANSWER
    # The step that called it completed with the command's answer, not with the stopped observation.
    trajectory = todo.ctx._workflow_tool_agent.trajectory
    assert SURVEY_ANSWER in str(trajectory["observation_0"])
    assert STOPPED_NOT_RUN not in str(trajectory)
    # Only then the turn stopped: the next step was never asked for, and the answer lists what ran, once: the step
    # code ran inside the command, then the command itself.
    assert todo.script.steps == [SHOW]
    assert out.answer == (f"{STOPPED_ANSWER}\n\nCommands run before the stop:\n- `list_branches`: ok\n"
                          "- `branch_survey`: ok")
    # The one answer call is the nested command's own phase finishing; the turn's agent made none after the stop.
    assert (counted.steps, counted.answers, counted.summaries) == (2, 1, 0)
    _nothing_pending(todo)


# ----------------------------------------------------------------------
# A single-command (fast-path) agent turn: the same rule applies, it is NOT a no-op
# ----------------------------------------------------------------------
# One confident execution command is a one-item plan: it goes through ``_run_entry`` and then runs on the turn frame's
# agent with no planning command's phase (``_run_plain_means``, a loop whose one step code runs). So a stop acts on
# it as on any free-form run. A "/" turn is the no-op.


def _split_that_stops(monkeypatch, ctx, subtasks, recorded):
    """The planner's split, during which the stop is asked for: the turn's call is in flight and its key exists, and
    no part has started."""
    def split(user_query, **kwargs):
        recorded.append(ctx.request_stop(ctx.current_turn_key))
        return list(subtasks)

    monkeypatch.setattr("fastworkflow.agent.workflow_agent.split_into_subtasks", split)


def test_a_fast_path_command_is_not_run_when_the_stop_came_before_its_part_started(
        gated, counted, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    recorded = []
    _split_that_stops(monkeypatch, gated.ctx, [FIND], recorded)
    gated.script.steps = _finish()
    out = gated.ctx.process_turn(FIND)

    assert recorded == [True]
    assert _marker(gated) == "fast_path"
    (item,) = gated.ctx._turn_subtask_plan.items
    assert (item.means.kind, item.means.name) == ("plain", "Library/find_member")
    assert out.status is TurnStatus.COMPLETED
    assert out.answer == STOPPED_NOT_RUN                    # exactly the not-run line: nothing ran, so no block
    assert _ran(out) == []                                  # the command did not run
    assert (counted.steps, counted.answers, counted.summaries, counted.plans) == (0, 0, 0, [])
    assert gated.script.steps == _finish()
    assert gated.ctx._turn_subtask_bindings == []           # the bound command was never reached
    assert gated.ctx._turn_stopped is True
    _nothing_pending(gated)


def _drafted_with_its_value(gated, monkeypatch):
    """The gate's draft with the argument extraction on. That extraction is a model call, and this file runs with it
    off, so its result is given here: the real gate runs (fast path, the one-item plan bound to find_member), then
    the item gets the value the extractor would have drafted, and drafting is on from there, as in a real session.
    The run is then the product's: ``_run_plain_means`` with the reviewed value, one step run by code."""
    from fastworkflow.review.review_proposals import SubTaskInput

    gate = gated.ctx._subtask_gate

    def gate_then_draft(subtasks):
        asked = gate(subtasks)
        (item,) = gated.ctx._turn_subtask_plan.items
        item.inputs = [SubTaskInput(name="query", value="Ann Lee", drafted=True)]
        monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "on")
        return asked

    monkeypatch.setattr(gated.ctx, "_subtask_gate", gate_then_draft)


def test_a_fast_path_command_that_ran_is_listed_and_no_answer_is_written_after_the_stop(
        gated, counted, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _drafted_with_its_value(gated, monkeypatch)
    _stop_after_step(gated.ctx, 1)                          # the one step, which code runs, has ended
    gated.script.steps = _finish()                          # a model step, which must never be asked for
    out = gated.ctx.process_turn(FIND)

    assert _marker(gated) == "fast_path"
    assert out.status is TurnStatus.COMPLETED
    # The command ran, by code, and its output is the turn's.
    (found,) = _ran(out)
    assert found.command_name == "Library/find_member" and found.command_response.success is True
    assert "Ann Lee" in found.command_response.response
    steps = _spans(gated, tracing.SPAN_STEP)
    assert [step.attributes.get("run_by") for step in steps] == ["code"]
    assert out.answer == f"{STOPPED_ANSWER}\n\nCommands run before the stop:\n- `find_member query=Ann Lee`: ok"
    # No model call followed: no model step, no answer written from the output, no summary.
    assert (counted.steps, counted.answers, counted.summaries) == (0, 0, 0)
    assert gated.script.steps == _finish()
    # The binding record: the command ran with the reviewed value, so there is no deviation.
    (binding,) = gated.ctx._turn_subtask_bindings
    assert binding["deviation"] is None
    assert gated.ctx._turn_stopped is True
    _nothing_pending(gated)


def test_a_fast_path_planning_command_is_not_started_when_the_stop_came_before_it(
        branch_survey, gated, counted, monkeypatch):
    """The other half (once it runs, it finishes with its own answer and ``_turn_stopped`` stays False) is
    ``test_a_stop_while_the_turns_planning_command_runs_lets_it_finish``, the same turn with the stop asked for inside."""
    recorded = []
    _split_that_stops(monkeypatch, gated.ctx, ["branch_survey"], recorded)
    gated.script.steps = _finish()
    out = gated.ctx.process_turn("branch_survey")

    assert recorded == [True]
    assert _marker(gated) == "fast_path"
    assert _bound(gated) == [("planning", SURVEY)]
    assert out.status is TurnStatus.COMPLETED
    assert out.answer == STOPPED_NOT_RUN
    assert _ran(out) == []                                  # neither the command nor a step of it ran
    assert (counted.steps, counted.answers, counted.summaries, counted.plans) == (0, 0, 0, [])
    assert gated.script.steps == _finish()
    assert gated.ctx._turn_stopped is True
    _nothing_pending(gated)


def test_a_nested_frames_agent_is_never_given_the_predicate(gated):
    from fastworkflow.planning.plan_frame import PlanFrame

    frame = PlanFrame(kind="planning", command_name="Library/count_books", depth=1, alias="/count_books#1")
    gated.ctx._attach_nested_agent(frame)
    assert frame.agent.should_stop is None
    gated.ctx._arm_stop()
    assert gated.ctx._turn_frame().agent.should_stop == gated.ctx._stop_now
    assert frame.agent.should_stop is None


def test_request_stop_records_only_while_a_call_is_in_flight_and_may_be_repeated(todo, counted):
    """Was ``test_request_stop_takes_no_lock_and_may_be_repeated`` (it asserted True with nothing running)."""
    assert todo.ctx.request_stop() is False                 # no turn has ever run
    assert not todo.ctx._stop_event.is_set()
    seen = []

    def repeated():
        # From the turn's own thread, inside the call: the bookkeeping lock is not held by the call's work.
        seen.extend([todo.ctx.request_stop(), todo.ctx.request_stop(todo.ctx.current_turn_key),
                     todo.ctx.request_stop("not-a-turn-key"), todo.ctx._stop_event.is_set()])
        return SHOW

    todo.script.steps = [repeated]
    out = todo.ctx.process_turn("show me this book")
    assert seen == [True, True, False, True]
    assert out.answer == STOPPED_ANSWER
    assert todo.ctx.request_stop() is False and todo.ctx.request_stop(out.turn_key) is False     # the call has ended
    assert not todo.ctx._stop_event.is_set()


def test_the_stop_takes_effect_is_logged(todo, counted):
    import logging

    from fastworkflow.utils.logging import logger

    records = []

    class Collector(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler, level = Collector(level=logging.INFO), logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        todo.script.steps = [_stopping(todo.ctx, SHOW)]
        out = todo.ctx.process_turn("show me this book")
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    assert [text for text in records if "stopped at the user's request" in text] == [
        f"Turn {out.turn_key}: stopped at the user's request"]
