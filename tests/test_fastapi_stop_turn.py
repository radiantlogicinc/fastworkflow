"""POST /stop_turn and the MCP tool of the same name (bd fix-sd2t.3).

The endpoint only sets the engine's stop flag (``WorkflowExecutionContext.request_stop``, bd fix-sd2t.1) for the turn
the channel is running. These tests drive the real app through FastAPI's TestClient and the real MCP mount, on a copy
of the trained library example, with the real agent, its real tools and the real turn registry. Only the model's step
choices are scripted (the ``Script`` of the approval tests, installed on the channel's own context the way the ``todo``
fixture installs it), so no test calls a model.

A turn is really in flight when the stop is asked for: a scripted model step blocks on an event the test releases
after ``/stop_turn`` has answered, so the answer is given while the turn's task holds ``runtime.lock`` and its thread
is inside a model call.
"""
from __future__ import annotations

import asyncio
import concurrent.futures as cf
import importlib
import json
import os
import shutil
import sys
import threading
import time
import uuid
from types import SimpleNamespace

import dspy
import pytest
from fastapi.testclient import TestClient

from fastworkflow.agent.workflow_agent import initialize_workflow_tool_agent
from fastworkflow.engine.suspension import STOPPED_ANSWER
from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext
from tests.test_approval_binding import LIBRARY, Script, _finish
from tests.test_approval_endpoint_surfaces import _configure
from tests.test_approval_fastapi import _auth
from tests.test_mcp_long_turns import McpClient, body_of

SHOW = ("execute_workflow_query", {"command": "show_book"})
ASK = ("ask_user", {"clarification_request": "Which one?"})
SHOW_ACTION = {"command_name": "Book/show_book", "command": "show_book", "parameters": {}}
_COPY_IGNORE = shutil.ignore_patterns(
    "___workflow_contexts", "___convo_info", "__pycache__", "versions", "startup_action.json")
#: The answer of a turn nobody stopped: the scripted model's answer extract (``Script``).
REAL_ANSWER = "the answer"


@pytest.fixture(autouse=True)
def no_live_model(monkeypatch):
    import litellm

    def _refuse(*args, **kwargs):
        raise AssertionError("a live model call was attempted from a stop test")

    monkeypatch.setattr(litellm, "completion", _refuse)
    monkeypatch.setattr(litellm, "acompletion", _refuse)


@pytest.fixture
def app_module(tmp_path, monkeypatch, env_files):
    """The server on a copy of the trained library (its model versions linked, no startup command)."""
    env_file, passwords_file = env_files
    from fastworkflow.run_fastapi_mcp import jwt_manager, utils
    monkeypatch.setattr(jwt_manager, "EXPECT_ENCRYPTED_JWT", True)
    monkeypatch.setattr(utils, "_chat_approval_surface", utils.DEFAULT_CHAT_APPROVAL_SURFACE)
    folder = tmp_path / "library_copy"
    shutil.copytree(LIBRARY, folder, ignore=_COPY_IGNORE, symlinks=True)
    os.symlink(LIBRARY / "___command_info" / "versions", folder / "___command_info" / "versions")
    sys.argv = ["pytest", "--workflow_path", str(folder), "--env_file_path", env_file,
                "--passwords_file_path", passwords_file]
    import fastworkflow.run_fastapi_mcp.__main__ as main

    importlib.reload(main)
    from tests.fastapi_hermetic import init_fastapi_hermetic_env, restore_fastapi_env

    previous_env = init_fastapi_hermetic_env(env_file, passwords_file, tmp_path / "workflow_contexts")
    try:
        yield main
    finally:
        restore_fastapi_env(previous_env)


@pytest.fixture
def client(app_module, monkeypatch):
    uid = _configure(monkeypatch, "unsigned", "channel")
    # The agent's model handle: the scripted steps never use it (as ``initialized_fastworkflow`` does).
    monkeypatch.setattr(WorkflowExecutionContext, "_agent_dspy_context",
                        lambda self: (SimpleNamespace(model="test-model"), None))
    with TestClient(app_module.app) as test_client:
        test_client.uid = uid
        yield test_client


class BlockingScript(Script):
    """``Script`` whose step may be a callable: it is called when the model is asked for that step and returns the
    step, so a test can hold a model call open."""

    def __call__(self, module, trajectory, **inputs):
        if any(module is agent.react for agent in self.agents) and self.steps and callable(self.steps[0]):
            self.steps[0] = self.steps[0]()
        return super().__call__(module, trajectory, **inputs)


class Held:
    """A scripted step whose model call stays open until the test releases it."""

    def __init__(self, step):
        self.step = step
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self):
        self.entered.set()
        assert self.release.wait(30), "the test never released the model call"
        return self.step


def _runtime(app_module, channel_id):
    return asyncio.run(app_module.session_manager.get_session(channel_id))


def _channel(app_module, client, monkeypatch):
    """A channel on book b1 whose agent is the real one with a scripted model (the ``todo`` fixture's wiring, on the
    channel's own execution context)."""
    from fastworkflow.core.context_identity import context_class_for
    from fastworkflow.examples.library.application.library import Library

    channel_id = f"stop_{uuid.uuid4().hex[:8]}"
    init = client.post("/initialize", json={"channel_id": channel_id, "user_id": client.uid})
    assert init.status_code == 200, init.text
    runtime = _runtime(app_module, channel_id)
    ctx = runtime.execution_context
    wf = ctx.app_workflow
    library = Library()
    wf.root = library
    wf.record = library.books["b1"]
    ctx._cme_workflow.context["run_as_agent"] = True
    wf.context["run_as_agent"] = True
    monkeypatch.setattr(context_class_for(wf, "Book"), "instance_label_attr", "uid", raising=False)
    agent = initialize_workflow_tool_agent(ctx)
    ctx._workflow_tool_agent = agent
    monkeypatch.setattr(ctx, "_ensure_agent_initialized", lambda: None)
    script = BlockingScript(agent)
    monkeypatch.setattr(agent, "_call_with_potential_trajectory_truncation", script)
    # The model-backed seams before and after the agent loop (the LLM boundary), as the ``todo`` fixture sets them.
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps",
                        lambda user_query, session, with_agent_inputs_and_trajectory=False, planner_lm=None,
                        **kwargs: user_query)
    monkeypatch.setattr("fastworkflow.agent.workflow_agent._what_can_i_do", lambda session: "commands")
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.split_into_subtasks",
                        lambda user_query, **kwargs: [user_query])
    monkeypatch.setattr(ctx, "_extract_conversation_summary", lambda user_query, actions, final: ("summary", "{}"))
    monkeypatch.setattr(ctx, "_refine_user_query", lambda message, history: message)
    monkeypatch.setattr(ctx, "_subtask_gate", lambda subtasks: None)
    return SimpleNamespace(id=channel_id, headers=_auth(init.json()), runtime=runtime, ctx=ctx, script=script)


def _stop(client, channel, **body) -> dict:
    """One /stop_turn call that must answer at once; its body."""
    started = time.monotonic()
    response = client.post("/stop_turn", headers=channel.headers, **({"json": body} if body else {}))
    took = time.monotonic() - started
    assert response.status_code == 200, response.text
    assert took < 5, f"/stop_turn took {took:.1f}s"
    return response.json()


def _invoke(client, channel, query="show me this book twice", endpoint="invoke_agent") -> dict:
    """One turn to its end; the turn body (the output frame's data for the stream)."""
    response = client.post(f"/{endpoint}", headers=channel.headers, json={"user_query": query, "timeout_seconds": 60})
    assert response.status_code == 200, response.text
    if endpoint != "invoke_agent_stream":
        return response.json()
    frames = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    (output,) = [frame for frame in frames if frame["type"] == "output"]
    return {**output["data"], "logical_turn_key": output["logical_turn_key"], "frames": frames}


def _running_keys(app_module, channel) -> tuple[str, str]:
    """(execution key, logical key) of the turn running on the channel, as a second client reads them."""
    execn = app_module.turn_registry.active_execution(channel.id)
    assert execn is not None
    return execn.turn_key, channel.ctx.current_turn_key


def _in_flight(app_module, channel) -> None:
    assert channel.runtime.lock.locked(), "the running turn holds runtime.lock"
    assert app_module.turn_registry.has_active(channel.id)


# ----------------------------------------------------------------------
# A stop while the turn runs
# ----------------------------------------------------------------------


@pytest.mark.parametrize("endpoint", ["invoke_agent_stream", "invoke_agent"])
def test_a_stop_is_answered_while_the_turn_runs_and_the_turn_completes_stopped(app_module, client, monkeypatch, endpoint):
    channel = _channel(app_module, client, monkeypatch)
    held = Held(SHOW)
    # Step 1 runs show_book; step 2's model call is held open; its action and step 3 must never run.
    channel.script.steps = [SHOW, held, SHOW, *_finish()]
    with cf.ThreadPoolExecutor(1) as pool:
        call = pool.submit(_invoke, client, channel, endpoint=endpoint)
        assert held.entered.wait(30), "the turn never reached the held model call"
        _in_flight(app_module, channel)
        execution_key, logical_key = _running_keys(app_module, channel)

        answer = _stop(client, channel)

        # Answered while the turn is still in flight: its task holds the lock and its model call is still open.
        _in_flight(app_module, channel)
        assert not call.done()
        assert answer == {"channel_id": channel.id, "turn_running": True, "key_matched": None,
                          "stop_requested": True, "reason": None, "turn_key": execution_key,
                          "logical_turn_key": logical_key, "kind": endpoint}
        held.release.set()
        turn = call.result(timeout=30)

    assert turn["status"] == "completed" and turn["failure_reason"] is None
    assert turn["answer"] == f"{STOPPED_ANSWER}\n\nCommands run before the stop:\n- `show_book`: ok"
    assert [output["command_name"] for output in turn["command_outputs"]
            if output["command_name"].endswith("show_book")] == ["Book/show_book"]
    assert channel.script.steps == [SHOW, *_finish()], "nothing was asked of the model after the stop"
    assert turn["logical_turn_key"] == logical_key
    # The stopped turn is stored like any turn, and the channel is free again.
    stored = client.get(f"/turns/{logical_key}", headers=channel.headers)
    assert stored.status_code == 200 and stored.json()["answer"] == turn["answer"]
    assert stored.json()["status"] == "completed"
    assert not app_module.turn_registry.has_active(channel.id) and not channel.runtime.lock.locked()
    assert not channel.ctx._stop_event.is_set(), "the request ends with the call it was recorded in"

    # The next turn is not stopped: the flag was for that turn only.
    channel.script.steps = [SHOW, *_finish()]
    following = _invoke(client, channel, "show me this book")
    assert following["status"] == "completed" and following["answer"] == REAL_ANSWER
    assert channel.script.steps == []


@pytest.mark.parametrize("kind", ["execution", "logical"])
def test_either_key_of_the_running_turn_stops_it_and_a_key_of_no_running_turn_stops_nothing(
        app_module, client, monkeypatch, kind):
    channel = _channel(app_module, client, monkeypatch)
    channel.script.steps = [SHOW, *_finish()]
    earlier = _invoke(client, channel, "show me this book")
    assert earlier["answer"] == REAL_ANSWER

    held = Held(SHOW)
    channel.script.steps = [held, SHOW, *_finish()]
    with cf.ThreadPoolExecutor(1) as pool:
        call = pool.submit(_invoke, client, channel)
        assert held.entered.wait(30)
        execution_key, logical_key = _running_keys(app_module, channel)
        assert logical_key != earlier["logical_turn_key"]

        # A key that names no running turn: an unknown one, and each key of the turn before this one.
        for stale in ("no-such-turn", "", earlier["turn_key"], earlier["logical_turn_key"]):
            refused = _stop(client, channel, turn_key=stale)
            assert refused == {"channel_id": channel.id, "turn_running": True, "key_matched": False,
                               "stop_requested": False, "reason": "key_mismatch", "turn_key": execution_key,
                               "logical_turn_key": logical_key, "kind": "invoke_agent"}, stale
        assert not channel.ctx._stop_event.is_set(), "a key of no running turn recorded a stop"

        key = execution_key if kind == "execution" else logical_key
        first = _stop(client, channel, turn_key=key)
        again = _stop(client, channel, turn_key=key)         # twice is harmless
        assert first == again == {"channel_id": channel.id, "turn_running": True, "key_matched": True,
                                  "stop_requested": True, "reason": None, "turn_key": execution_key,
                                  "logical_turn_key": logical_key, "kind": "invoke_agent"}
        held.release.set()
        turn = call.result(timeout=30)

    assert turn["status"] == "completed" and turn["answer"] == STOPPED_ANSWER       # no command had run
    assert turn["turn_key"] == execution_key and turn["logical_turn_key"] == logical_key
    assert channel.script.steps == [SHOW, *_finish()]


def test_a_stop_reaches_a_turn_that_resumed_on_a_reply(app_module, client, monkeypatch):
    """A reply continues its turn under the same logical key, known before the work begins."""
    channel = _channel(app_module, client, monkeypatch)
    channel.script.steps = [ASK]
    asked = _invoke(client, channel)
    assert asked["status"] == "awaiting_user", asked

    held = Held(SHOW)
    channel.script.steps = [SHOW, held, SHOW, *_finish()]
    with cf.ThreadPoolExecutor(1) as pool:
        call = pool.submit(_invoke, client, channel, "the first one")
        assert held.entered.wait(30)
        answer = _stop(client, channel, turn_key=asked["logical_turn_key"])
        assert answer["stop_requested"] is True and answer["key_matched"] is True
        assert answer["logical_turn_key"] == asked["logical_turn_key"]
        held.release.set()
        turn = call.result(timeout=30)

    assert turn["status"] == "completed"
    assert turn["answer"] == f"{STOPPED_ANSWER}\n\nCommands run before the stop:\n- `show_book`: ok"
    assert turn["logical_turn_key"] == asked["logical_turn_key"]
    assert channel.script.steps == [SHOW, *_finish()]
    # The request went with the call it was recorded in: the next turn on the channel runs whole.
    assert not channel.ctx._stop_event.is_set()
    channel.script.steps = [SHOW, *_finish()]
    following = _invoke(client, channel, "show me this book")
    assert following["status"] == "completed" and following["answer"] == REAL_ANSWER
    assert following["logical_turn_key"] != asked["logical_turn_key"] and channel.script.steps == []


def test_a_stop_recorded_in_a_turn_that_then_asks_does_not_stop_the_reply_or_the_next_turn(
        app_module, client, monkeypatch):
    """A stop recorded while a planning-free agent turn runs acts in that call only. Here it is recorded during the
    model call that picks ``ask_user``: the question is not asked and the turn ends stopped. The message after it is
    a new request, and it runs whole."""
    channel = _channel(app_module, client, monkeypatch)
    held = Held(ASK)
    channel.script.steps = [held, SHOW, *_finish()]
    with cf.ThreadPoolExecutor(1) as pool:
        call = pool.submit(_invoke, client, channel)
        assert held.entered.wait(30)
        assert _stop(client, channel)["stop_requested"] is True
        held.release.set()
        turn = call.result(timeout=30)
    assert turn["status"] == "completed" and turn["answer"] == STOPPED_ANSWER
    assert not channel.ctx.awaiting_user and not channel.ctx._stop_event.is_set()

    channel.script.steps = [SHOW, SHOW, *_finish()]
    following = _invoke(client, channel, "show me this book twice")
    assert following["status"] == "completed" and following["answer"] == REAL_ANSWER
    assert following["logical_turn_key"] != turn["logical_turn_key"] and channel.script.steps == []


# ----------------------------------------------------------------------
# Nothing to stop
# ----------------------------------------------------------------------


def test_with_no_turn_running_nothing_is_recorded_and_the_next_turn_runs_whole(app_module, client, monkeypatch):
    channel = _channel(app_module, client, monkeypatch)
    nothing = {"channel_id": channel.id, "turn_running": False, "key_matched": None, "stop_requested": False,
               "reason": "no_turn_running", "turn_key": None, "logical_turn_key": None, "kind": None}
    assert _stop(client, channel) == nothing
    assert _stop(client, channel) == nothing

    channel.script.steps = [SHOW, SHOW, *_finish()]
    first = _invoke(client, channel)
    assert first["status"] == "completed" and first["answer"] == REAL_ANSWER and channel.script.steps == []

    # Between turns, with and without the finished turn's keys: still nothing, and the turn after runs whole.
    assert _stop(client, channel) == nothing
    for key in (first["turn_key"], first["logical_turn_key"]):
        assert _stop(client, channel, turn_key=key) == {**nothing, "key_matched": False}
    assert not channel.ctx._stop_event.is_set()
    channel.script.steps = [SHOW, SHOW, *_finish()]
    second = _invoke(client, channel)
    assert second["status"] == "completed" and second["answer"] == REAL_ANSWER and channel.script.steps == []


def test_a_stop_before_the_turn_has_begun_is_reported_as_not_recorded(app_module, client, monkeypatch):
    """The execution exists and holds the lock, but the workflow has not begun the turn: no logical key exists, and a
    stop with no key would name the turn before. Nothing is recorded, the answer says so, and the turn runs whole."""
    channel = _channel(app_module, client, monkeypatch)
    channel.script.steps = [SHOW, *_finish()]
    earlier = _invoke(client, channel, "show me this book")

    entered, release = threading.Event(), threading.Event()
    process_turn = channel.ctx.process_turn

    def late_start(*args, **kwargs):
        entered.set()
        assert release.wait(30)
        return process_turn(*args, **kwargs)

    monkeypatch.setattr(channel.ctx, "process_turn", late_start)
    channel.script.steps = [SHOW, SHOW, *_finish()]
    with cf.ThreadPoolExecutor(1) as pool:
        call = pool.submit(_invoke, client, channel)
        assert entered.wait(30)
        _in_flight(app_module, channel)
        execution_key = app_module.turn_registry.active_turn_key(channel.id)
        starting = {"channel_id": channel.id, "turn_running": True, "key_matched": None, "stop_requested": False,
                    "reason": "turn_starting", "turn_key": execution_key, "logical_turn_key": None,
                    "kind": "invoke_agent"}
        assert _stop(client, channel) == starting
        assert _stop(client, channel, turn_key=execution_key) == {**starting, "key_matched": True}
        # The context still names the turn before: its key is not this turn's.
        assert channel.ctx.current_turn_key == earlier["logical_turn_key"]
        assert _stop(client, channel, turn_key=earlier["logical_turn_key"]) == {
            **starting, "key_matched": False, "reason": "key_mismatch"}
        assert not channel.ctx._stop_event.is_set()
        release.set()
        turn = call.result(timeout=30)

    assert turn["status"] == "completed" and turn["answer"] == REAL_ANSWER and channel.script.steps == []


def test_a_stop_outside_the_turns_run_is_refused_and_never_reaches_the_reply(app_module, client, monkeypatch):
    """The execution is registered and its logical key is known, but no call is in flight on the context: after the
    run ended on a question and before the execution retires, and when the reply's execution holds the lock and its
    thread has not entered the call. The engine refuses both, the answer is ``turn_not_in_flight`` with the key, and
    the reply runs whole: a stop asked for after the question was produced does not stop its answer's run.

    Through the real route. The two instants are held open by a wrapper around the real ``process_turn`` that waits
    before calling it or after it returned; nothing of the turn itself is replaced."""
    channel = _channel(app_module, client, monkeypatch)
    process_turn = channel.ctx.process_turn
    hold = SimpleNamespace(before=None, after=None)

    def wait_at(point):
        if point is not None:
            point.entered.set()
            assert point.release.wait(30)

    def held_turn(*args, **kwargs):
        wait_at(hold.before)
        output = process_turn(*args, **kwargs)
        wait_at(hold.after)
        return output

    monkeypatch.setattr(channel.ctx, "process_turn", held_turn)

    def refused(execution_key, logical_key):
        not_in_flight = {"channel_id": channel.id, "turn_running": True, "key_matched": None,
                         "stop_requested": False, "reason": "turn_not_in_flight", "turn_key": execution_key,
                         "logical_turn_key": logical_key, "kind": "invoke_agent"}
        assert _stop(client, channel) == not_in_flight
        for key in (execution_key, logical_key):
            assert _stop(client, channel, turn_key=key) == {**not_in_flight, "key_matched": True}
        assert not channel.ctx._stop_event.is_set()

    # The run has ended on a question; the execution is still the channel's active one.
    hold.after = SimpleNamespace(entered=threading.Event(), release=threading.Event())
    channel.script.steps = [ASK]
    with cf.ThreadPoolExecutor(1) as pool:
        call = pool.submit(_invoke, client, channel)
        assert hold.after.entered.wait(30)
        _in_flight(app_module, channel)
        execution_key, logical_key = _running_keys(app_module, channel)
        assert channel.ctx.awaiting_user
        refused(execution_key, logical_key)
        hold.after.release.set()
        asked = call.result(timeout=30)
    assert asked["status"] == "awaiting_user" and asked["logical_turn_key"] == logical_key
    assert _stop(client, channel)["reason"] == "no_turn_running"

    # The reply's execution holds the lock; its thread has not entered the call yet.
    hold.after = None
    hold.before = SimpleNamespace(entered=threading.Event(), release=threading.Event())
    channel.script.steps = [SHOW, SHOW, *_finish()]
    with cf.ThreadPoolExecutor(1) as pool:
        call = pool.submit(_invoke, client, channel, "the first one")
        assert hold.before.entered.wait(30)
        _in_flight(app_module, channel)
        refused(app_module.turn_registry.active_turn_key(channel.id), logical_key)
        hold.before.release.set()
        reply = call.result(timeout=30)

    # Neither refused stop reached the reply's run.
    assert reply["status"] == "completed" and reply["answer"] == REAL_ANSWER
    assert reply["logical_turn_key"] == logical_key and channel.script.steps == []


def test_a_queued_execution_is_not_given_a_stop(app_module, client, monkeypatch):
    """Queued behind ``runtime.lock``: the registry has the execution, the work has not been given the context. The
    context still names the turn before, which a stop must not be recorded for. The execution is put in the real
    registry in the state ``start_or_get_active`` leaves it in (the test cannot hold the app's lock to queue a real
    one), and the decision is asked of the real function the route calls."""
    from fastworkflow.run_fastapi_mcp import turns

    channel = _channel(app_module, client, monkeypatch)
    channel.script.steps = [SHOW, *_finish()]
    earlier = _invoke(client, channel, "show me this book")
    registry = app_module.turn_registry
    queued = turns.TurnExecution(turn_key="queued-execution", channel_id=channel.id, kind="invoke_agent",
                                 idempotency_key="k")
    assert queued.exec_state is turns.ExecState.QUEUED
    registry._by_key[queued.turn_key] = queued
    registry._active_by_channel[channel.id] = queued.turn_key
    try:
        starting = {"turn_running": True, "key_matched": None, "stop_requested": False, "reason": "turn_starting",
                    "turn_key": "queued-execution", "logical_turn_key": None, "kind": "invoke_agent"}
        assert turns.request_turn_stop(registry, channel.runtime) == starting
        assert turns.request_turn_stop(registry, channel.runtime, "queued-execution") == {
            **starting, "key_matched": True}
        assert turns.request_turn_stop(registry, channel.runtime, earlier["logical_turn_key"]) == {
            **starting, "key_matched": False, "reason": "key_mismatch"}
        assert _stop(client, channel) == {"channel_id": channel.id, **starting}
        assert not channel.ctx._stop_event.is_set()
    finally:
        registry._by_key.pop(queued.turn_key, None)
        registry._active_by_channel.pop(channel.id, None)


def test_an_execution_that_runs_no_agent_is_not_given_a_stop(app_module, client, monkeypatch):
    """perform_action runs one command by name: there is no agent run to stop, so nothing is recorded."""
    channel = _channel(app_module, client, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    process_action_turn = channel.ctx.process_action_turn

    def held_action(*args, **kwargs):
        entered.set()
        assert release.wait(30)
        return process_action_turn(*args, **kwargs)

    monkeypatch.setattr(channel.ctx, "process_action_turn", held_action)
    with cf.ThreadPoolExecutor(1) as pool:
        call = pool.submit(client.post, "/perform_action", headers=channel.headers,
                           json={"action": SHOW_ACTION, "timeout_seconds": 60})
        assert entered.wait(30)
        execution_key = app_module.turn_registry.active_turn_key(channel.id)
        answer = _stop(client, channel)
        assert answer == {"channel_id": channel.id, "turn_running": True, "key_matched": None,
                          "stop_requested": False, "reason": "not_a_conversational_turn", "turn_key": execution_key,
                          "logical_turn_key": None, "kind": "perform_action"}
        assert not channel.ctx._stop_event.is_set()
        release.set()
        response = call.result(timeout=30)
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "completed" and response.json()["success"] is True


# ----------------------------------------------------------------------
# Auth and sessions
# ----------------------------------------------------------------------


def test_a_stop_needs_a_token_and_acts_only_on_its_own_channel(app_module, client, monkeypatch):
    channel = _channel(app_module, client, monkeypatch)
    other = _channel(app_module, client, monkeypatch)
    assert client.post("/stop_turn").status_code in (401, 403)
    assert client.post("/stop_turn", headers={"Authorization": "Bearer not-a-token"}).status_code == 401

    held = Held(SHOW)
    channel.script.steps = [held, *_finish()]
    with cf.ThreadPoolExecutor(1) as pool:
        call = pool.submit(_invoke, client, channel)
        assert held.entered.wait(30)
        execution_key, logical_key = _running_keys(app_module, channel)
        # Another channel's token, even holding this turn's keys, sees and stops nothing; a channel_id in the body
        # is not a parameter.
        for body in ({}, {"turn_key": execution_key}, {"turn_key": logical_key},
                     {"turn_key": execution_key, "channel_id": channel.id}):
            seen = _stop(client, other, **body)
            assert seen["channel_id"] == other.id and seen["turn_running"] is False
            assert seen["stop_requested"] is False and seen["turn_key"] is None
        assert not channel.ctx._stop_event.is_set()
        held.release.set()
        turn = call.result(timeout=30)
    assert turn["answer"] == REAL_ANSWER


def test_a_channel_with_no_live_session_is_a_404_and_no_session_is_made(app_module, client, monkeypatch):
    channel = _channel(app_module, client, monkeypatch)
    assert client.post("/end_session", headers=channel.headers).json()["ended"] is True
    assert _runtime(app_module, channel.id) is None

    response = client.post("/stop_turn", headers=channel.headers, json={"turn_key": "anything"})

    assert response.status_code == 404 and channel.id in response.json()["detail"]
    assert _runtime(app_module, channel.id) is None, "a stop must not create or restore a session"


# ----------------------------------------------------------------------
# MCP
# ----------------------------------------------------------------------


def test_the_tool_is_listed_over_mcp_and_stops_the_running_turn(app_module, client, monkeypatch):
    channel = _channel(app_module, client, monkeypatch)
    mcp = McpClient(client, channel.headers["Authorization"])

    tool = mcp.tools()["stop_turn"]
    text = tool["description"]
    for phrase in ("next step", "in flight finishes", "free-form agent work", "planning command",
                   "invoke_assistant", "no agent model", "COMPLETES", "lists the commands it ran",
                   "original invoke_agent call", "get_turn", "turn_starting", "turn_not_in_flight", "Safe to repeat",
                   "An invoke_assistant turn ignores it", "is not ignored: the command is not started when the stop "
                   "is already recorded", "one that has started runs to its end",
                   "a turn that is that one planning command ends with its own answer"):
        assert phrase in text, phrase
    # A one-command agent turn is not listed among what ignores a stop.
    assert "confident of) ignores it" not in text
    assert list(tool["inputSchema"].get("properties") or {}) == ["turn_key"]
    assert not tool["inputSchema"].get("required")

    nothing = body_of(mcp.call("stop_turn", {}))
    assert nothing == {"channel_id": channel.id, "turn_running": False, "key_matched": None, "stop_requested": False,
                       "reason": "no_turn_running", "turn_key": None, "logical_turn_key": None, "kind": None}
    refused = mcp.call("stop_turn", {"channel_id": channel.id})
    assert refused["isError"] is True and refused["structuredContent"]["unknown_arguments"] == ["channel_id"]

    held = Held(SHOW)
    channel.script.steps = [SHOW, held, SHOW, *_finish()]
    caller = McpClient(client, channel.headers["Authorization"])
    with cf.ThreadPoolExecutor(1) as pool:
        call = pool.submit(caller.call, "invoke_agent", {"user_query": "show me this book twice"})
        assert held.entered.wait(30)
        execution_key, logical_key = _running_keys(app_module, channel)
        wrong = mcp.call("stop_turn", {"turn_key": "no-such-turn"})
        assert wrong["structuredContent"]["reason"] == "key_mismatch" and not wrong.get("isError")
        stopped = mcp.call("stop_turn", {"turn_key": execution_key})
        assert not stopped.get("isError")
        assert stopped["structuredContent"] == body_of(stopped) == {
            "channel_id": channel.id, "turn_running": True, "key_matched": True, "stop_requested": True,
            "reason": None, "turn_key": execution_key, "logical_turn_key": logical_key,
            "kind": "invoke_agent_stream"}
        held.release.set()
        result = call.result(timeout=30)

    # The stopped turn's result arrives on the original call, completed and not an error.
    assert not result.get("isError")
    turn = result["structuredContent"]
    assert turn["status"] == "completed" and turn["logical_turn_key"] == logical_key
    assert turn["answer"] == f"{STOPPED_ANSWER}\n\nCommands run before the stop:\n- `show_book`: ok"


def test_the_route_is_in_the_openapi_document_and_is_an_mcp_tool(app_module):
    from fastworkflow.run_fastapi_mcp import mcp_specific

    operation = app_module.app.openapi()["paths"]["/stop_turn"]["post"]
    assert operation["operationId"] == "stop_turn"
    assert {"200", "401", "404"} <= set(operation["responses"])
    assert "stop_turn" not in mcp_specific.EXCLUDED_OPERATIONS
    assert "stop_turn" in mcp_specific.TOOL_DESCRIPTIONS and "stop_turn" not in mcp_specific.TURN_TOOLS
