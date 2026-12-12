"""The CLI's turn control (fix-1ma8, fix-sd2t.2): ask a running turn to stop (the first Ctrl-C), stop waiting on it
(a second Ctrl-C, a per-turn deadline) and cancel a pending prompt (``//cancel``), on a real ``ChatSession`` and its
worker thread over the bundled hello_world test workflow, with no model call.

The engine cannot abort what is in flight, and a stop acts only on a free-form agent run, so what these tests pin
is what the CLI guarantees: the first Ctrl-C asks for the stop and the wait goes on to the turn's own end (a stopped
agent turn delivers its code-written answer, any other turn its real output); when the wait itself is stopped, the
abandoned turn's output never reaches a later prompt, the turn itself still runs to its end, an abandoned turn that
asks a question is cancelled rather than left blocked, and the session is usable for the next message.

The slow command is the workflow's own ``add_two_numbers`` (``FW_TEST_ADD_SLEEP_SECONDS`` makes it sleep, and
``FW_TEST_ADD_CALL_LOG`` records each run). A question is a blocking ``ask_user`` read made by the same function in a
copy of the workflow (``FW_TEST_ADD_ASK``): the real worker thread, the real ``_execute_message`` conversion of a
cancelled question.
"""
from __future__ import annotations

import _thread
import os
import queue
import shutil
import threading
import time
import uuid
from pathlib import Path

import pytest

import fastworkflow
from fastworkflow.engine.chat_session import ChatSession
from fastworkflow.run_cli.turn_wait import (
    StoppedTurnGrace, WaitOutcome, already_ended_message, interrupted_message, stop_requested_message,
    timed_out_message, wait_for_turn,
)

HELLO = Path(__file__).parent / "hello_world_workflow"
ADD = "/add_two_numbers first_num={a} second_num={b}"
_COPY_IGNORE = shutil.ignore_patterns("___workflow_contexts", "___convo_info", "__pycache__", "versions")


@pytest.fixture(autouse=True)
def _ctrl_c_raises_keyboard_interrupt():
    """A process started detached (``nohup ... &`` from a shell without job control) inherits SIGINT ignored, and
    Python then installs no handler: ``_thread.interrupt_main`` does nothing and every Ctrl-C test here would see its
    turn run to the end. Install Python's own handler for the test, and put back what was there."""
    import signal

    before = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, before)

_ASK_HOOK = '''
    if os.environ.get("FW_TEST_ADD_ASK"):
        from fastworkflow.agent.workflow_agent import _ask_user_tool
        import fastworkflow as _fw
        _ask_user_tool("Which one?", _fw.chat_session)
'''


_SLOW_INPUT = """
        from pydantic import model_validator as _mv

        @_mv(mode="after")
        def _slow_before_the_command_runs(self):
            # Runs while the parameters are bound, i.e. before any approval prompt or missing-value prompt.
            import os as _os, time as _t
            _t.sleep(float(_os.environ.get("FW_TEST_PRE_SLEEP", "0") or 0))
            return self
"""


def _copy_workflow(folder: Path, *, annotate_approval: bool = False, ask_hook: bool = False) -> str:
    shutil.copytree(HELLO, folder, ignore=_COPY_IGNORE, symlinks=True)
    # The trained versions are ~550 MB: link them rather than copy them. Nothing here trains.
    os.symlink(HELLO / "___command_info" / "versions", folder / "___command_info" / "versions")
    if ask_hook:
        path = folder / "application" / "add_two_numbers.py"
        text = path.read_text()
        marker = "    return a + b"
        assert text.count(marker) == 1
        path.write_text(text.replace(marker, _ASK_HOOK.lstrip("\n") + marker, 1))
    path = folder / "_commands" / "add_two_numbers.py"
    text = path.read_text()
    marker = "    class Input(BaseModel):\n"
    assert text.count(marker) == 1
    path.write_text(text.replace(marker, marker + _SLOW_INPUT.lstrip("\n"), 1))
    if annotate_approval:
        path = folder / "_commands" / "add_two_numbers.py"
        text = path.read_text()
        marker = "class ResponseGenerator:\n"
        assert text.count(marker) == 1
        path.write_text(text.replace(
            marker,
            "@fastworkflow.user_approval_for_execution(fastworkflow.UserApproval.REQUIRED_ALWAYS)\n" + marker, 1))
    return str(folder)


@pytest.fixture(scope="module")
def ask_workflow(tmp_path_factory) -> str:
    return _copy_workflow(tmp_path_factory.mktemp("cli_turn_ask") / "wf", ask_hook=True)


@pytest.fixture(scope="module")
def approval_workflow(tmp_path_factory) -> str:
    return _copy_workflow(tmp_path_factory.mktemp("cli_turn_approval") / "wf", annotate_approval=True)


@pytest.fixture(autouse=True)
def _package_chat_session_restored():
    """``_start`` binds the session to ``fastworkflow.chat_session`` (as ``fastworkflow run_cli`` does); put back what the
    name held, so a later test file still finds the submodule there."""
    missing = object()
    previous = vars(fastworkflow).get("chat_session", missing)
    yield
    if previous is missing:
        vars(fastworkflow).pop("chat_session", None)
    else:
        fastworkflow.chat_session = previous


def _start(workflow_path: str) -> ChatSession:
    fastworkflow.init({})
    session = ChatSession(run_as_agent=False)
    fastworkflow.chat_session = session
    session.start_workflow(workflow_path, workflow_id_str=str(uuid.uuid4()), keep_alive=True)
    return session


@pytest.fixture
def session(ask_workflow):
    chat = _start(ask_workflow)
    yield chat
    chat._keep_alive = False


@pytest.fixture
def call_log(tmp_path, monkeypatch) -> Path:
    log = tmp_path / "calls.log"
    monkeypatch.setenv("FW_TEST_ADD_CALL_LOG", str(log))
    return log


def _calls(log: Path) -> int:
    return len(log.read_text().splitlines()) if log.exists() else 0


def _send(chat: ChatSession, message: str, **wait) -> WaitOutcome:
    chat.user_message_queue.put(message)
    return wait_for_turn(chat, lambda event: None, **wait)


def _outputs(chat: ChatSession) -> list:
    found = []
    while True:
        try:
            found.append(chat.command_output_queue.get_nowait())
        except queue.Empty:
            return found


def _until(predicate, seconds: float = 15.0) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached in time")


def _interrupt_main_after(seconds: float) -> threading.Timer:
    """A real KeyboardInterrupt in this (the main) thread, as Ctrl-C raises it."""
    timer = threading.Timer(seconds, _thread.interrupt_main)
    timer.start()
    return timer


class _CtrlC:
    """Real KeyboardInterrupts in the main thread at each of *delays* seconds from now (the first asks the turn to
    stop, the second stops the wait)."""

    def __init__(self, *delays: float) -> None:
        self.timers = [_interrupt_main_after(delay) for delay in delays]

    def cancel(self) -> None:
        for timer in self.timers:
            timer.cancel()


def _is_idle(chat: ChatSession) -> bool:
    return not chat.interrupted_turn_running and chat.command_trace_queue.empty() \
        and chat.command_output_queue.empty()


# ----------------------------------------------------------------------
# The default path: no Ctrl-C, no deadline
# ----------------------------------------------------------------------


def test_a_turn_with_no_interrupt_and_no_deadline_ends_done_with_its_one_output(session, call_log):
    assert _send(session, ADD.format(a=2, b=3)) is WaitOutcome.DONE
    outputs = _outputs(session)
    assert [o.command_response.response for o in outputs] == ['Response: {"sum_of_two_numbers":5.0}']
    assert _calls(call_log) == 1
    assert not session.interrupted_turn_running
    assert session.command_trace_queue.empty()


def test_a_deadline_longer_than_the_turn_changes_nothing(session):
    assert _send(session, ADD.format(a=2, b=3), timeout_seconds=60) is WaitOutcome.DONE
    assert len(_outputs(session)) == 1


def test_abandoning_a_turn_that_has_just_ended_abandons_nothing(session):
    """Ctrl-C landing after the turn's sentinel is queued: the result is read as usual, nothing is discarded."""
    session.user_message_queue.put(ADD.format(a=2, b=3))
    _until(lambda: any(item is None for item in list(session.command_trace_queue.queue)))
    assert session.abandon_turn() is False
    assert not session.interrupted_turn_running
    assert wait_for_turn(session, lambda event: None) is WaitOutcome.DONE
    assert len(_outputs(session)) == 1


# ----------------------------------------------------------------------
# Ctrl-C
# ----------------------------------------------------------------------


def test_a_second_ctrl_c_returns_to_the_prompt_and_the_late_result_is_never_delivered(
        session, call_log, monkeypatch):
    """The first Ctrl-C asks the turn to stop (a "/" command does not act on it) and the wait goes on; the second
    is the abandon a single Ctrl-C was before fix-sd2t.2."""
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "1.5")
    told = []
    timer = _CtrlC(0.3, 0.6)
    try:
        started = time.monotonic()
        outcome = _send(session, ADD.format(a=1, b=1), on_stop_requested=lambda: told.append(time.monotonic()))
        waited = time.monotonic() - started
    finally:
        timer.cancel()
    assert outcome is WaitOutcome.INTERRUPTED
    assert len(told) == 1 and told[0] - started < 0.55, "told once, at the first Ctrl-C, before the second"
    assert 0.55 <= waited < 1.2, "the wait must end at the second interrupt, not at the first or the turn's end"
    assert session.interrupted_turn_running
    assert _outputs(session) == [] and session.command_trace_queue.empty()

    # The turn runs to its end in the worker: its side effect happens ...
    _until(lambda: not session.interrupted_turn_running)
    assert _calls(call_log) == 1
    # ... and nothing of it is delivered afterwards.
    time.sleep(0.2)
    assert _outputs(session) == [] and session.command_trace_queue.empty()

    # The session is usable: the next message gets its own, and only its own, result.
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "0")
    assert _send(session, ADD.format(a=2, b=3)) is WaitOutcome.DONE
    assert [o.command_response.response for o in _outputs(session)] == ['Response: {"sum_of_two_numbers":5.0}']
    assert _calls(call_log) == 2


def test_a_message_sent_while_the_interrupted_turn_runs_waits_for_it_and_gets_only_its_own_result(
        session, call_log, monkeypatch):
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "1.0")
    timer = _CtrlC(0.3, 0.5)
    try:
        assert _send(session, ADD.format(a=1, b=1)) is WaitOutcome.INTERRUPTED
    finally:
        timer.cancel()
    assert session.interrupted_turn_running

    assert _send(session, ADD.format(a=2, b=3)) is WaitOutcome.DONE
    assert [o.command_response.response for o in _outputs(session)] == ['Response: {"sum_of_two_numbers":5.0}']
    assert _calls(call_log) == 2, "both turns ran: the interrupted one to its end, in order"
    _until(lambda: _is_idle(session))


def test_interrupting_the_wait_for_an_earlier_interrupted_turn_drops_both_results(session, call_log, monkeypatch):
    """The second message waits behind the abandoned first turn. That turn is not the one this wait is for, so
    there is nothing to ask to stop: ONE Ctrl-C abandons the wait, as it did before fix-sd2t.2, and nobody is told
    a stop was requested."""
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "0.8")
    told = []
    for presses, told_after in (((0.2, 0.4), 1), ((0.2,), 1)):
        timer = _CtrlC(*presses)
        try:
            outcome = _send(session, ADD.format(a=1, b=1), on_stop_requested=lambda: told.append(1))
        finally:
            timer.cancel()
        assert outcome is WaitOutcome.INTERRUPTED
        assert len(told) == told_after
        assert session.request_stop() is False, "an abandoned turn is still finishing: nothing of this wait to stop"
    _until(lambda: not session.interrupted_turn_running)
    assert _calls(call_log) == 2
    time.sleep(0.2)
    assert _outputs(session) == [] and session.command_trace_queue.empty()
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "0")
    assert _send(session, ADD.format(a=2, b=3)) is WaitOutcome.DONE
    assert len(_outputs(session)) == 1


def test_an_interrupted_turn_that_asks_a_question_is_cancelled_not_left_blocked(session, call_log, monkeypatch):
    """The worker would block on ask_user for an answer nobody knows is wanted, and the next message would become
    that answer. The abandoned turn's question read raises the engine's CommandCancelledError instead, which
    ``_execute_message`` turns into a failed "Command cancelled" output and a cleared suspension."""
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "1.0")
    monkeypatch.setenv("FW_TEST_ADD_ASK", "1")
    timer = _CtrlC(0.3, 0.5)
    try:
        assert _send(session, ADD.format(a=1, b=1)) is WaitOutcome.INTERRUPTED
    finally:
        timer.cancel()
    _until(lambda: not session.interrupted_turn_running)
    assert not session.user_message_queue.question_pending
    assert _outputs(session) == [] and session.command_trace_queue.empty(), "the question was never shown"

    monkeypatch.delenv("FW_TEST_ADD_ASK")
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "0")
    assert _send(session, ADD.format(a=2, b=3)) is WaitOutcome.DONE
    assert [o.command_response.response for o in _outputs(session)] == ['Response: {"sum_of_two_numbers":5.0}']


# ----------------------------------------------------------------------
# The first Ctrl-C asks the turn to stop and the wait goes on (fix-sd2t.2)
# ----------------------------------------------------------------------


def test_nothing_is_asked_to_stop_when_no_turn_is_running(session):
    assert session.request_stop() is False
    assert session._core._stop_event.is_set() is False


def test_a_first_ctrl_c_on_a_turn_a_stop_does_not_act_on_leaves_it_to_finish_with_its_real_output(
        session, call_log, monkeypatch):
    """A "/" command runs to its end whatever is asked: the stop request is recorded, the user is told once, and the
    wait reads the command's own output."""
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "1.0")
    told = []
    timer = _CtrlC(0.3)
    try:
        started = time.monotonic()
        # Read while the slow command is still running: the core drops the request when its call ends.
        outcome = _send(session, ADD.format(a=2, b=3),
                        on_stop_requested=lambda: told.append(session._core._stop_event.is_set()))
        waited = time.monotonic() - started
    finally:
        timer.cancel()
    assert outcome is WaitOutcome.DONE
    assert waited >= 0.95, "the wait went on to the turn's own end"
    assert told == [True], "told once, with the request at the core while the turn ran"
    assert session._core._turn_stopped is False, "and it did not act on a '/' turn"
    _until(lambda: not session._gate.in_turn)
    assert session._core._stop_event.is_set() is False, "the request ended with its turn"
    assert [o.command_response.response for o in _outputs(session)] == ['Response: {"sum_of_two_numbers":5.0}']
    assert _calls(call_log) == 1
    assert not session.interrupted_turn_running and session.command_trace_queue.empty()

    # ... and the next turn runs with none.
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "0")
    assert _send(session, ADD.format(a=2, b=3)) is WaitOutcome.DONE
    assert session._core._stop_event.is_set() is False
    assert len(_outputs(session)) == 1


def test_a_first_ctrl_c_after_the_turn_ended_loses_nothing(session, call_log):
    """The Ctrl-C lands while the terminal shows the turn's last trace event, with the sentinel already queued:
    there is nothing to stop and nothing to abandon, nobody is told a stop was requested, and the result is read."""
    told, pressed = [], []

    def show(event) -> None:
        if pressed:
            return
        _until(lambda: any(item is None for item in list(session.command_trace_queue.queue)))
        pressed.append(1)
        _thread.interrupt_main()
        time.sleep(1.0)  # the KeyboardInterrupt is raised here, inside the wait
        raise AssertionError("the interrupt was not raised")

    session.user_message_queue.put(ADD.format(a=2, b=3))
    assert wait_for_turn(session, show, on_stop_requested=lambda: told.append(1)) is WaitOutcome.DONE
    assert pressed == [1], "the turn put a trace event before its sentinel, so the Ctrl-C was pressed"
    assert told == []
    assert session._core._stop_event.is_set() is False
    assert not session.interrupted_turn_running
    assert [o.command_response.response for o in _outputs(session)] == ['Response: {"sum_of_two_numbers":5.0}']
    assert _calls(call_log) == 1


def test_the_deadline_still_abandons_the_turn_after_a_first_ctrl_c(session, call_log, monkeypatch):
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "1.5")
    told = []
    timer = _CtrlC(0.2)
    try:
        started = time.monotonic()
        outcome = _send(session, ADD.format(a=1, b=1), timeout_seconds=0.6,
                        on_stop_requested=lambda: told.append(1))
        waited = time.monotonic() - started
    finally:
        timer.cancel()
    assert outcome is WaitOutcome.TIMED_OUT
    assert told == [1]
    assert 0.55 <= waited < 1.2, "at the deadline: not at the Ctrl-C, not at the turn's end"
    assert session.interrupted_turn_running
    _until(lambda: not session.interrupted_turn_running)
    assert _calls(call_log) == 1
    time.sleep(0.2)
    assert _outputs(session) == [] and session.command_trace_queue.empty()


def test_a_ctrl_c_while_the_user_is_being_told_is_the_second_one(session, call_log, monkeypatch):
    """The terminal prints the stop message inside the wait: a Ctrl-C landing there abandons the turn, it does not
    escape the wait."""
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "1.0")
    told = []

    def tell() -> None:
        told.append(1)
        _thread.interrupt_main()
        time.sleep(1.0)
        raise AssertionError("the interrupt was not raised")

    timer = _CtrlC(0.2)
    try:
        assert _send(session, ADD.format(a=1, b=1), on_stop_requested=tell) is WaitOutcome.INTERRUPTED
    finally:
        timer.cancel()
    assert told == [1]
    _until(lambda: not session.interrupted_turn_running)
    assert _outputs(session) == [] and session.command_trace_queue.empty()


# ----------------------------------------------------------------------
# ... on a free-form agent turn, which the stop does act on
# ----------------------------------------------------------------------
#
# A real ChatSession in agent mode on a copy of the library example: the real worker thread, the real agent and its
# real tools. Only the model's step choices are scripted, at the seam the engine's own stop tests script
# (tests/test_turn_stop.py, the ``todo`` fixture of tests/test_approval_binding.py), with the model-backed seams
# before the agent loop (the split, the planner's plan, the summary) answered in code. The scripted model call
# blocks until the test lets it return, so the Ctrl-C lands while a model call is in flight, from another thread,
# as a real one does.

LIBRARY = Path(fastworkflow.__file__).resolve().parent / "examples" / "library"
SHOW = ("execute_workflow_query", {"command": "show_book"})


class _AgentTurn:
    """The scripted model of one agent session, and the points a test waits on."""

    def __init__(self, chat: ChatSession) -> None:
        self.chat = chat
        self.core = chat._core
        self.steps: list = []
        self.asked = 0                       # model step calls made
        self.answers = 0                     # answer-extract model calls made
        self.in_flight = threading.Event()   # the blocking model call has begun
        self.release = threading.Event()     # ... and may return

    def blocking(self, step):
        """A scripted step whose model call stays in flight until ``release`` is set."""
        def call():
            self.in_flight.set()
            assert self.release.wait(30), "the test never released the model call"
            return step
        return call

    def __call__(self, module, trajectory, **inputs):
        import dspy

        if module is not self.core._workflow_tool_agent.react:
            self.answers += 1
            return dspy.Prediction(reasoning="", final_answer="the model's answer")
        self.asked += 1
        if not self.steps:
            raise AssertionError(f"the model was asked for a step after {trajectory}")
        step = self.steps.pop(0)
        tool, args = step() if callable(step) else step
        return dspy.Prediction(next_thought="scripted", next_tool_name=tool, next_tool_args=args)


@pytest.fixture
def agent_turn(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from fastworkflow.agent.workflow_agent import initialize_workflow_tool_agent
    from fastworkflow.core.command_routing import RoutingRegistry
    from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext
    from fastworkflow.examples.library.application.library import Library

    folder = tmp_path / "library"
    shutil.copytree(LIBRARY, folder, ignore=_COPY_IGNORE, symlinks=True)
    os.symlink(LIBRARY / "___command_info" / "versions", folder / "___command_info" / "versions")

    fastworkflow.init({})
    RoutingRegistry.clear_registry()
    monkeypatch.setattr(WorkflowExecutionContext, "_agent_dspy_context",
                        lambda self: (SimpleNamespace(model="test-model"), None))
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps",
                        lambda user_query, session, with_agent_inputs_and_trajectory=False, planner_lm=None,
                        **kwargs: user_query)
    monkeypatch.setattr("fastworkflow.agent.workflow_agent._what_can_i_do", lambda session: "commands")
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.split_into_subtasks",
                        lambda user_query, **kwargs: [user_query])

    chat = ChatSession(run_as_agent=True)
    fastworkflow.chat_session = chat
    chat.start_workflow(str(folder), workflow_id_str=str(uuid.uuid4()), keep_alive=True)
    core, workflow = chat._core, chat.app_workflow
    library = Library()
    workflow.root = library
    workflow.record = library.books["b1"]
    core._cme_workflow.context["run_as_agent"] = True
    workflow.context["run_as_agent"] = True

    monkeypatch.setattr(core, "_ensure_agent_initialized", lambda: None)
    monkeypatch.setattr(core, "_extract_conversation_summary", lambda user_query, actions, final: ("summary", "{}"))
    monkeypatch.setattr(core, "_refine_user_query", lambda message, history: message)
    monkeypatch.setattr(core, "_subtask_gate", lambda subtasks: None)
    core.push_active_workflow(workflow)
    try:
        agent = initialize_workflow_tool_agent(core)
    finally:
        core.pop_active_workflow()
    core._workflow_tool_agent = agent
    turn = _AgentTurn(chat)
    monkeypatch.setattr(agent, "_call_with_potential_trajectory_truncation", turn)
    yield turn
    turn.release.set()
    chat._keep_alive = False
    RoutingRegistry.clear_registry()


def _press_when(event: threading.Event, then_wait: float = 0.0) -> threading.Thread:
    """A real KeyboardInterrupt in the main thread once *event* is set (and *then_wait* seconds have passed)."""
    def press():
        if event.wait(30):
            time.sleep(then_wait)
            _thread.interrupt_main()

    thread = threading.Thread(target=press, daemon=True)
    thread.start()
    return thread


def test_agent_fixture_runs_a_whole_turn_with_no_ctrl_c(agent_turn):
    """The control for the tests below: the same scripted turn, not interrupted, runs both commands and gives the
    model's answer."""
    from tests.test_approval_binding import _finish

    agent_turn.release.set()
    agent_turn.steps = [SHOW, agent_turn.blocking(SHOW), *_finish()]
    assert _send(agent_turn.chat, "show me this book twice", timeout_seconds=60) is WaitOutcome.DONE
    (output,) = _outputs(agent_turn.chat)
    assert output.command_response.response == "the model's answer"
    assert agent_turn.core._turn_stopped is False
    assert (agent_turn.asked, agent_turn.answers, agent_turn.steps) == (3, 1, [])


def test_a_first_ctrl_c_stops_a_free_form_agent_turn_and_the_wait_reads_its_stopped_answer(agent_turn):
    from fastworkflow.engine.suspension import STOPPED_ANSWER
    from tests.test_approval_binding import _finish

    chat, core = agent_turn.chat, agent_turn.core
    # Step 1 runs show_book; the Ctrl-C lands while the model call of step 2 is in flight. The action that call
    # picks (a second show_book) and everything after it must not run.
    agent_turn.steps = [SHOW, agent_turn.blocking(SHOW), SHOW, *_finish()]
    told = []

    def tell() -> None:
        told.append(core._stop_event.is_set())
        agent_turn.release.set()  # the model call returns only after the stop was asked for and said

    presser = _press_when(agent_turn.in_flight)
    outcome = _send(chat, "show me this book twice", timeout_seconds=60, on_stop_requested=tell)
    presser.join(5)

    assert outcome is WaitOutcome.DONE, "the wait went on to the stopped turn's own end"
    assert told == [True], "told once, with the request already at the core"
    assert core._turn_stopped is True
    (output,) = _outputs(chat)
    assert output.command_response.response == (
        f"{STOPPED_ANSWER}\n\nCommands run before the stop:\n- `show_book`: ok")
    assert output.command_response.success is not False
    # No model call after the stop: the step in flight was the last one asked, and no answer was extracted.
    assert (agent_turn.asked, agent_turn.answers) == (2, 0)
    assert agent_turn.steps == [SHOW, *_finish()]
    assert not chat.interrupted_turn_running and chat.command_trace_queue.empty()
    assert chat.take_cancelled_unseen_notice() is False
    _until(lambda: not chat._gate.in_turn)
    assert chat.request_stop() is False, "the turn is over: nothing to stop"


def test_a_second_ctrl_c_abandons_the_agent_turn_which_still_stops_at_its_next_step(agent_turn):
    from tests.test_approval_binding import _finish

    chat, core = agent_turn.chat, agent_turn.core
    agent_turn.steps = [SHOW, agent_turn.blocking(SHOW), SHOW, *_finish()]
    told = threading.Event()
    count = []

    def tell() -> None:
        count.append(1)
        told.set()

    first = _press_when(agent_turn.in_flight)
    second = _press_when(told, then_wait=0.3)  # the model call is still in flight: the turn cannot end before it
    outcome = _send(chat, "show me this book twice", timeout_seconds=60, on_stop_requested=tell)
    first.join(5), second.join(5)

    assert outcome is WaitOutcome.INTERRUPTED
    assert count == [1]
    assert chat.interrupted_turn_running
    assert _outputs(chat) == [] and chat.command_trace_queue.empty()

    # The abandoned turn still has its stop request: let the model call return, and it ends at that step.
    agent_turn.release.set()
    _until(lambda: not chat.interrupted_turn_running)
    assert core._turn_stopped is True
    assert (agent_turn.asked, agent_turn.answers) == (2, 0)
    assert agent_turn.steps == [SHOW, *_finish()]
    time.sleep(0.2)
    assert _outputs(chat) == [] and chat.command_trace_queue.empty(), "its stopped answer is dropped with it"

    # The session is usable, and the stop did not carry over: the next turn runs whole.
    agent_turn.steps = [SHOW, *_finish()]
    assert _send(chat, "show me this book", timeout_seconds=60) is WaitOutcome.DONE
    (output,) = _outputs(chat)
    assert output.command_response.response == "the model's answer"
    assert core._turn_stopped is False and agent_turn.steps == []


# ----------------------------------------------------------------------
# The second Ctrl-C of a stop that arrives after the turn ended does not end the session
# ----------------------------------------------------------------------


class _Prompt:
    """A prompt read: each entry is a line the user submits, or KeyboardInterrupt for a Ctrl-C at the prompt (what
    ``PromptSession.prompt`` raises)."""

    def __init__(self, *entries) -> None:
        self.entries = list(entries)

    def __call__(self) -> str:
        entry = self.entries.pop(0)
        if entry is KeyboardInterrupt:
            raise KeyboardInterrupt
        return entry


def _stopped_wait(grace: StoppedTurnGrace, outcome: WaitOutcome = WaitOutcome.DONE) -> None:
    grace.stop_requested()
    grace.wait_returned(outcome)


def test_one_ctrl_c_at_the_first_prompt_after_a_stopped_turn_is_swallowed_and_the_next_one_is_not():
    grace, notes = StoppedTurnGrace(), []
    _stopped_wait(grace)
    prompt = _Prompt(KeyboardInterrupt, KeyboardInterrupt, "never read")
    with pytest.raises(KeyboardInterrupt):
        grace.read(prompt, lambda: notes.append(1))
    assert notes == [1], "the first was swallowed with one note; the second was raised"
    assert prompt.entries == ["never read"] and grace.armed is False


def test_after_the_swallowed_ctrl_c_the_prompt_is_read_again_and_its_line_is_the_message():
    grace, notes = StoppedTurnGrace(), []
    _stopped_wait(grace)
    assert grace.read(_Prompt(KeyboardInterrupt, "hello"), lambda: notes.append(1)) == "hello"
    assert notes == [1]
    with pytest.raises(KeyboardInterrupt):
        grace.read(_Prompt(KeyboardInterrupt), lambda: notes.append(1))
    assert notes == [1]


def test_a_ctrl_c_at_the_prompt_is_not_swallowed_when_no_stop_was_requested():
    grace, notes = StoppedTurnGrace(), []
    grace.wait_returned(WaitOutcome.DONE)
    with pytest.raises(KeyboardInterrupt):
        grace.read(_Prompt(KeyboardInterrupt), lambda: notes.append(1))
    with pytest.raises(KeyboardInterrupt):
        StoppedTurnGrace().read(_Prompt(KeyboardInterrupt), lambda: notes.append(1))
    assert notes == []


@pytest.mark.parametrize("outcome", [WaitOutcome.INTERRUPTED, WaitOutcome.TIMED_OUT])
def test_a_ctrl_c_at_the_prompt_is_not_swallowed_after_an_abandoned_turn(outcome):
    """The second Ctrl-C was taken by the wait (or the deadline ended it): none is still expected."""
    grace, notes = StoppedTurnGrace(), []
    _stopped_wait(grace, outcome)
    with pytest.raises(KeyboardInterrupt):
        grace.read(_Prompt(KeyboardInterrupt), lambda: notes.append(1))
    assert notes == []


def test_a_submitted_line_ends_the_grace():
    grace, notes = StoppedTurnGrace(), []
    _stopped_wait(grace)
    assert grace.read(_Prompt("//new"), lambda: notes.append(1)) == "//new"
    with pytest.raises(KeyboardInterrupt):
        grace.read(_Prompt(KeyboardInterrupt), lambda: notes.append(1))
    assert notes == []


def test_a_stop_request_does_not_carry_to_the_next_wait():
    grace, notes = StoppedTurnGrace(), []
    _stopped_wait(grace)
    grace.wait_returned(WaitOutcome.DONE)  # the next turn's wait, with no Ctrl-C in it
    with pytest.raises(KeyboardInterrupt):
        grace.read(_Prompt(KeyboardInterrupt), lambda: notes.append(1))
    assert notes == []


def test_a_ctrl_c_while_the_stopped_turns_output_is_shown_is_swallowed_once_and_the_later_steps_run():
    grace, notes, ran = StoppedTurnGrace(), [], []

    def interrupted() -> None:
        ran.append("printing")
        raise KeyboardInterrupt

    _stopped_wait(grace)
    grace.shielded([lambda: ran.append("fetched"), interrupted, lambda: ran.append("after")], lambda: notes.append(1))
    assert ran == ["fetched", "printing", "after"] and notes == [1]
    # That was the one: a Ctrl-C at the prompt that follows is raised.
    with pytest.raises(KeyboardInterrupt):
        grace.read(_Prompt(KeyboardInterrupt), lambda: notes.append(1))
    assert notes == [1]


def test_a_ctrl_c_while_output_is_shown_is_raised_when_no_stop_was_requested():
    grace, notes, ran = StoppedTurnGrace(), [], []

    def interrupted() -> None:
        raise KeyboardInterrupt

    grace.wait_returned(WaitOutcome.DONE)
    with pytest.raises(KeyboardInterrupt):
        grace.shielded([interrupted, lambda: ran.append("after")], lambda: notes.append(1))
    assert (ran, notes) == ([], [])


def test_the_grace_follows_a_real_stopped_wait(session, monkeypatch):
    """The pieces as ``run_cli`` wires them: the wait's callback arms the grace, and only for a turn that ended."""
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "0.8")
    grace = StoppedTurnGrace()
    timer = _CtrlC(0.3)
    try:
        outcome = _send(session, ADD.format(a=2, b=3), on_stop_requested=grace.stop_requested)
    finally:
        timer.cancel()
    grace.wait_returned(outcome)
    assert outcome is WaitOutcome.DONE and grace.armed is True
    assert len(_outputs(session)) == 1

    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "0")
    outcome = _send(session, ADD.format(a=2, b=3), on_stop_requested=grace.stop_requested)
    grace.wait_returned(outcome)
    assert outcome is WaitOutcome.DONE and grace.armed is False
    assert len(_outputs(session)) == 1


def test_the_already_ended_note_says_the_ctrl_c_was_ignored_and_what_the_next_does():
    text = already_ended_message()
    assert "already ended" in text and "ignored" in text and "Ctrl-C again to exit" in text and "\n" not in text


# ----------------------------------------------------------------------
# The per-turn deadline
# ----------------------------------------------------------------------


def test_the_deadline_stops_the_wait_and_the_late_result_is_dropped(session, call_log, monkeypatch):
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "1.5")
    started = time.monotonic()
    outcome = _send(session, ADD.format(a=1, b=1), timeout_seconds=0.4)
    waited = time.monotonic() - started
    assert outcome is WaitOutcome.TIMED_OUT
    assert 0.35 <= waited < 1.2
    assert session.interrupted_turn_running

    _until(lambda: not session.interrupted_turn_running)
    assert _calls(call_log) == 1
    time.sleep(0.2)
    assert _outputs(session) == [] and session.command_trace_queue.empty()
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "0")
    assert _send(session, ADD.format(a=2, b=3), timeout_seconds=30) is WaitOutcome.DONE


def test_the_stop_message_promises_no_early_end_and_says_what_a_second_ctrl_c_does():
    text = stop_requested_message()
    assert text.startswith("Stop requested.") and "\n" not in text
    assert "step in flight finishes first" in text
    assert "free-form agent run then ends at its next step" in text and "anything else runs to its end" in text
    assert "Ctrl-C again to stop waiting" in text and "output is discarded" in text


def test_the_messages_name_what_stopped_the_wait_and_what_is_guaranteed():
    assert "--timeout_seconds" in timed_out_message(2.5) and "2.5s" in timed_out_message(2.5)
    for text in (interrupted_message(), timed_out_message(30)):
        assert "still finishing" in text and "commands may still take effect" in text
        assert "will be discarded" in text and "next message runs after it" in text
    assert "\n" not in interrupted_message() and "\n" not in timed_out_message(30)


def test_run_accepts_the_deadline_flag_and_it_defaults_to_off():
    import argparse

    from fastworkflow.cli import add_run_parser

    parser = argparse.ArgumentParser()
    add_run_parser(parser.add_subparsers(dest="command"))
    assert parser.parse_args(["run_cli", "wf"]).timeout_seconds is None
    assert parser.parse_args(["run_cli", "wf", "--timeout_seconds", "90"]).timeout_seconds == 90.0


# ----------------------------------------------------------------------
# //cancel: the chat page's Cancel
# ----------------------------------------------------------------------


def test_cancel_ends_a_pending_question_through_the_engines_cancelled_command(session, call_log, monkeypatch):
    monkeypatch.setenv("FW_TEST_ADD_ASK", "1")
    assert _send(session, ADD.format(a=2, b=3), timeout_seconds=30) is WaitOutcome.DONE
    question = _outputs(session)
    assert [o.command_response.response for o in question] == ["Which one?"]

    # Read at once, the worker may not have begun the blocking read yet: the cancel waits for it.
    assert session.cancel_pending_prompt() == "question"
    assert wait_for_turn(session, lambda event: None, timeout_seconds=30) is WaitOutcome.DONE
    cancelled = _outputs(session)
    assert [o.command_response.response for o in cancelled] == ["Command cancelled: the question was cancelled"]
    assert cancelled[0].command_response.success is False
    assert not session.user_message_queue.question_pending
    assert session.cancel_pending_prompt() is None, "nothing is left pending"
    assert _calls(call_log) == 1, "the command was entered (it asked); it did not go on to a result"

    monkeypatch.delenv("FW_TEST_ADD_ASK")
    assert _send(session, ADD.format(a=2, b=3)) is WaitOutcome.DONE
    assert [o.command_response.response for o in _outputs(session)] == ['Response: {"sum_of_two_numbers":5.0}']
    assert _calls(call_log) == 2


def test_cancel_with_nothing_pending_does_nothing(session):
    assert session.cancel_pending_prompt() is None
    assert session.user_message_queue.empty()


def test_cancel_is_refused_while_an_interrupted_turn_is_still_finishing(session, monkeypatch):
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "1.0")
    assert _send(session, ADD.format(a=1, b=1), timeout_seconds=0.2) is WaitOutcome.TIMED_OUT
    assert session.cancel_pending_prompt() is None
    assert session.user_message_queue.empty()
    _until(lambda: not session.interrupted_turn_running)


def _reply_text(chat: ChatSession, message: str) -> tuple[str, bool]:
    assert _send(chat, message, timeout_seconds=30) is WaitOutcome.DONE
    outputs = _outputs(chat)
    assert len(outputs) == 1
    return outputs[0].command_response.response, outputs[0].command_response.success


def test_cancel_of_a_missing_value_prompt_is_what_typing_abort_does(session):
    prompt, _ = _reply_text(session, "/add_two_numbers first_num=2")
    assert "your request does not give the second num" in prompt and session._core.has_open_command()

    assert session.cancel_pending_prompt() == "clarification"
    assert wait_for_turn(session, lambda event: None, timeout_seconds=30) is WaitOutcome.DONE
    via_cancel = [o.command_response.response for o in _outputs(session)]
    assert not session._core.has_open_command()

    _reply_text(session, "/add_two_numbers first_num=2")
    typed, _ = _reply_text(session, "abort")
    assert via_cancel == [typed] == ["command aborted\n"]


def test_cancel_of_an_approval_is_what_typing_no_does(approval_workflow, call_log):
    chat = _start(approval_workflow)
    try:
        prompt, _ = _reply_text(chat, ADD.format(a=2, b=3))
        assert "approv" in prompt.lower() or "yes" in prompt.lower()
        assert _calls(call_log) == 0

        assert chat.cancel_pending_prompt() == "review"
        assert wait_for_turn(chat, lambda event: None, timeout_seconds=30) is WaitOutcome.DONE
        via_cancel = [o.command_response.response for o in _outputs(chat)]
        assert _calls(call_log) == 0, "a declined approval never runs the command"

        _reply_text(chat, ADD.format(a=2, b=3))
        typed, _ = _reply_text(chat, "no")
        assert via_cancel == [typed]
        assert chat.cancel_pending_prompt() is None
    finally:
        chat._keep_alive = False


# ----------------------------------------------------------------------
# An abandoned turn that ends with a prompt the user never saw
# ----------------------------------------------------------------------


def _sum_text() -> str:
    return 'Response: {"sum_of_two_numbers":5.0}'


def _abandon_a_turn_that_ends_in_an_approval(chat, monkeypatch, next_message_queued: bool) -> list:
    monkeypatch.setenv("FW_TEST_PRE_SLEEP", "0.7")
    assert _send(chat, ADD.format(a=2, b=3), timeout_seconds=0.2) is WaitOutcome.TIMED_OUT
    if next_message_queued:
        chat.user_message_queue.put("yes")  # queued while the abandoned turn is still running
    return []


def test_an_abandoned_turn_that_ends_in_an_approval_is_cancelled_before_the_next_message(
        approval_workflow, call_log, monkeypatch):
    """The prompt was never shown, so a following ``yes`` must not approve it: it is cancelled in the worker with the
    replies ``//cancel`` sends, and the ``yes`` is processed as a fresh message."""
    chat = _start(approval_workflow)
    try:
        _abandon_a_turn_that_ends_in_an_approval(chat, monkeypatch, next_message_queued=False)
        _until(lambda: not chat.interrupted_turn_running)
        assert _outputs(chat) == [] and chat.command_trace_queue.empty(), "its cancel output is dropped too"
        assert chat.cancel_pending_prompt() is None, "nothing is left pending"
        assert chat.take_cancelled_unseen_notice() is True
        assert chat.take_cancelled_unseen_notice() is False, "the notice is given once"

        monkeypatch.setenv("FW_TEST_PRE_SLEEP", "0")
        reply, _ = _reply_text(chat, "yes")
        assert _sum_text() not in reply
        assert _calls(call_log) == 0, "the gated command never ran"
    finally:
        chat._keep_alive = False


def test_the_cancel_comes_before_a_message_that_was_already_queued(approval_workflow, call_log, monkeypatch):
    chat = _start(approval_workflow)
    try:
        _abandon_a_turn_that_ends_in_an_approval(chat, monkeypatch, next_message_queued=True)
        assert wait_for_turn(chat, lambda event: None, timeout_seconds=60) is WaitOutcome.DONE
        replies = [o.command_response.response for o in _outputs(chat)]
        assert len(replies) == 1 and _sum_text() not in replies[0], "only the queued message's own result"
        assert _calls(call_log) == 0, "the queued yes approved nothing"
        assert chat.take_cancelled_unseen_notice() is True
        # The queued "yes" matched no command, so the which-command question it opened is what is pending now
        # (one pending record since bd fix-o1lg: it is saved with the session and can be cancelled like any
        # question). The approval is not pending: the queued yes approved nothing, as asserted above.
        assert chat.cancel_pending_prompt() == "clarification"
    finally:
        chat._keep_alive = False


def test_an_abandoned_turn_that_ends_at_a_missing_value_prompt_does_not_take_the_next_message_as_the_value(
        session, call_log, monkeypatch):
    """No model-free path to a plan review exists in the bundled test workflows (a review comes from the agent's
    sub-task gate, which needs the model), so the pending kind covered here is the open command (a missing value);
    a review is classified by the same ``_pending_cancel_reply`` as an approval."""
    # A slow first turn holds the worker; the missing-value message queues behind it and is abandoned too, so it
    # runs (and leaves its prompt open) while abandoned.
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "0.7")
    assert _send(session, ADD.format(a=1, b=1), timeout_seconds=0.2) is WaitOutcome.TIMED_OUT
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "0")
    assert _send(session, "/add_two_numbers first_num=2", timeout_seconds=0.2) is WaitOutcome.TIMED_OUT
    session.user_message_queue.put("3")  # would be the missing value if the prompt were still open
    calls_before = _calls(call_log)
    assert wait_for_turn(session, lambda event: None, timeout_seconds=60) is WaitOutcome.DONE
    outputs = _outputs(session)
    assert len(outputs) == 1
    assert _calls(call_log) == calls_before == 1, "only the first turn ran; 3 did not complete the command"
    assert session.take_cancelled_unseen_notice() is True


def test_a_turn_with_nothing_left_pending_is_not_touched_when_abandoned(session, call_log, monkeypatch):
    monkeypatch.setenv("FW_TEST_ADD_SLEEP_SECONDS", "0.6")
    assert _send(session, ADD.format(a=1, b=1), timeout_seconds=0.2) is WaitOutcome.TIMED_OUT
    _until(lambda: not session.interrupted_turn_running)
    assert session.take_cancelled_unseen_notice() is False


# ----------------------------------------------------------------------
# A reply to an approval reaches the terminal (the fix to the CLI hang)
# ----------------------------------------------------------------------


def test_a_reply_to_an_approval_is_delivered_once(approval_workflow, call_log):
    chat = _start(approval_workflow)
    try:
        _reply_text(chat, ADD.format(a=2, b=3))
        assert _send(chat, "no", timeout_seconds=30) is WaitOutcome.DONE
        assert len(_outputs(chat)) == 1
        time.sleep(0.3)
        assert _outputs(chat) == [] and chat.command_trace_queue.empty(), "no second delivery"
        assert chat._gate.sentinels == 1
    finally:
        chat._keep_alive = False


def test_a_turn_that_delivered_its_own_output_gets_nothing_extra(session):
    assert _send(session, ADD.format(a=2, b=3)) is WaitOutcome.DONE
    assert len(_outputs(session)) == 1
    time.sleep(0.3)
    assert _outputs(session) == [] and session.command_trace_queue.empty()
    assert session._gate.sentinels == 1


# ----------------------------------------------------------------------
# The real entry point, `python -m fastworkflow.run_cli`, over piped stdin
# ----------------------------------------------------------------------


class _Terminal:
    """A real ``fastworkflow.run_cli`` process on piped stdin/stdout (prompt_toolkit accepts a non-tty input and reads
    lines from it), with the output collected by a reader thread."""

    def __init__(self, workflow: str, tmp: Path):
        import subprocess
        import sys

        env_file = tmp / "run.env"
        env_file.write_text(f"LLM_AGENT=mistral/mistral-small-latest\nFASTWORKFLOW_STATE_ROOT={tmp / 'state'}\n")
        passwords = tmp / "run.passwords.env"
        passwords.write_text("LITELLM_API_KEY_AGENT=unused\n")
        self.chunks: list[str] = []
        self.process = subprocess.Popen(
            [sys.executable, "-m", "fastworkflow.run_cli", workflow, str(env_file), str(passwords), "--assistant"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            cwd=str(Path(__file__).parent.parent), env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        while chunk := self.process.stdout.read1(4096):
            self.chunks.append(chunk.decode(errors="replace"))

    @property
    def text(self) -> str:
        return "".join(self.chunks)

    def wait_for(self, marker: str, after: int = 0, seconds: float = 240) -> int:
        """Block until *marker* appears after offset *after*; the offset just past it."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if (at := self.text.find(marker, after)) >= 0:
                return at + len(marker)
            if self.process.poll() is not None and self.text.find(marker, after) < 0:
                break
            time.sleep(0.1)
        raise AssertionError(f"{marker!r} never appeared after offset {after}; output so far:\n{self.text[-3000:]}")

    def send(self, line: str) -> int:
        offset = len(self.text)
        self.process.stdin.write((line + "\n").encode())
        self.process.stdin.flush()
        return offset


def test_run_main_end_to_end_over_piped_stdin_cancel_then_a_normal_command_then_exit(tmp_path):
    workflow = _copy_workflow(tmp_path / "wf")
    terminal = _Terminal(workflow, tmp_path)
    try:
        at = terminal.wait_for("Tips")
        assert "//cancel" in terminal.text[:at + 600], "the tips line names //cancel"
        at = terminal.wait_for("User >", at)
        time.sleep(1.0)

        at = terminal.send("//cancel")
        terminal.wait_for("Nothing to cancel.", at)
        time.sleep(1.0)

        at = terminal.send("/add_two_numbers first_num=2")
        # The question names the command "add two numbers (add_two_numbers)" (bd fix-dxhw), so the terminal wraps its
        # first sentence; its second sentence fits on one line.
        terminal.wait_for("Which second num should I use?", at)
        time.sleep(1.5)

        at = terminal.send("//cancel")
        terminal.wait_for("command aborted", at)
        time.sleep(1.5)

        at = terminal.send("/add_two_numbers first_num=2 second_num=3")
        terminal.wait_for("sum_of_two_numbers", at)
        assert "5.0" in terminal.text[at:]
        time.sleep(1.5)

        terminal.send("//exit")
        assert terminal.process.wait(timeout=60) == 0
    finally:
        if terminal.process.poll() is None:
            terminal.process.kill()
