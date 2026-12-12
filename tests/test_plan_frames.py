"""The turn frame's behaviours that outlived the PlanFrame stack (design 3.5): the step numbering of a multi-part
turn and the step floor, an ask_user suspension resumed on a fresh context, and a restored session's next turn.
"""

from __future__ import annotations

import copy
import json
import uuid
from contextlib import suppress
from types import SimpleNamespace

import pytest

import fastworkflow
from fastworkflow.engine.command_executor import CommandExecutor
from fastworkflow.observation_offloading.state import (
    archive_for_path,
    observability_db_path,
    scope_for_host,
)
from fastworkflow.session.state_serialization import validate_state
from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext
from tests.helpers_agent_env import Model
from tests.helpers_library_env import LibraryRunner, _library_workflow
from tests.test_turn_result_capture import (  # noqa: F401 - shared fixtures
    initialized_fastworkflow,
    todo_workflow_path,
)

@pytest.fixture(autouse=True)
def no_review_gate(monkeypatch):
    """This module tests how sub-tasks and plan frames run. The sub-task review gate (fix-3rsq.plan-review.2.6) runs
    before them, so each turn here starts with the gate passed (the fast path's run); the gate has its own tests in
    tests/test_round1_gate.py."""
    monkeypatch.setattr(WorkflowExecutionContext, "_subtask_gate", lambda self, subtasks: None)


#: The turn frame's sub-task fields, the ones the turn frame keeps in the existing top-level keys.
TURN_SUBTASK_FIELDS = ("subtasks", "origins", "subtask_index", "subtask_answers", "subtask_exhausted")



def _turn_subtask_state(ctx: WorkflowExecutionContext) -> dict:
    turn = ctx._turn_frame()
    return {name: copy.deepcopy(getattr(turn, name)) for name in TURN_SUBTASK_FIELDS}


@pytest.fixture
def library_sessions(monkeypatch, initialized_fastworkflow):
    """Builds real agent-mode contexts on a library copy and tears them down after the test.

    The LLM boundary is faked as the repo's tests fake it: the ReAct steps are scripted
    (``Model``), commands run through ``LibraryRunner``, and the planner, splitter and
    summary calls return fixed text. The agent is the one the app builds
    (``_ensure_agent_initialized``), so it carries the step floor a real turn's agent has.
    """
    made = []

    def make(folder: str, *, subtasks: list[str] | None = None, startup: bool = True):
        ctx = WorkflowExecutionContext(run_as_agent=True)
        wf = fastworkflow.Workflow.create(folder, workflow_id_str=f"plan-frames-{uuid.uuid4().hex}")
        ctx.bind_app_workflow(wf)
        ctx.push_active_workflow(wf)
        runner = LibraryRunner(wf)
        monkeypatch.setattr(
            CommandExecutor, "invoke_command",
            classmethod(lambda cls, session, command: runner(session, command)),
        )
        if startup:
            runner(ctx, "startup")
            runner.sent.clear()
        monkeypatch.setattr(
            "fastworkflow.agent.workflow_agent.build_query_with_next_steps",
            lambda user_query, session, **kwargs: user_query,
        )
        from tests.conftest import script_command

        script_command(monkeypatch, lambda text: None)
        monkeypatch.setattr(
            "fastworkflow.agent.workflow_agent.split_into_subtasks",
            lambda query, **_: list(subtasks or [query]),
        )
        monkeypatch.setattr(
            ctx, "_extract_conversation_summary",
            lambda user_query, actions, final: ("summary", "{}"),
        )
        ctx._ensure_agent_initialized()
        agent = ctx.workflow_tool_agent
        model = Model(agent)
        monkeypatch.setattr(agent, "_call_with_potential_trajectory_truncation", model)
        session = SimpleNamespace(ctx=ctx, wf=wf, runner=runner, agent=agent, model=model)
        made.append(session)
        return session

    yield make

    for session in made:
        with suppress(Exception):
            session.ctx.pop_active_workflow()
        with suppress(Exception):
            session.ctx.close()


def _archived_steps(ctx: WorkflowExecutionContext) -> list[tuple[int, str]]:
    rows = archive_for_path(observability_db_path(ctx)).command_runs(scope_for_host(ctx))
    return [(row["step_index"], row["command"]) for row in rows]


def _multi_subtask_turn(folder: str, library_sessions, *, floor_kept: bool):
    session = library_sessions(folder, subtasks=["find Dune", "find Dune again"])
    if not floor_kept:
        session.agent.step_floor = None
    # Two sub-tasks, each a search and a finish, in the Library context both need. A finish
    # step takes a step index of its own, so the second sub-task's search is step 3.
    session.model.run("find_book query=Dune")
    session.model.run("list_branches")
    session.model.finish()
    session.model.run("find_book query=Dune")
    session.model.finish()

    result = session.ctx.process_turn("look up Dune, then look up Dune again")

    return SimpleNamespace(
        status=result.status,
        answer=result.answer,
        steps=_archived_steps(session.ctx),
        trajectory_keys=[sorted(entry["trajectory"]) for entry in session.model.asked],
        step_floor_set=session.agent.step_floor is not None,
    )


def test_a_multi_subtask_turn_numbers_its_steps_the_same_with_and_without_the_step_floor(
    tmp_path, library_sessions
):
    built = _multi_subtask_turn(_library_workflow(tmp_path / "built"), library_sessions,
                                floor_kept=True)
    unset = _multi_subtask_turn(_library_workflow(tmp_path / "unset"), library_sessions,
                                floor_kept=False)

    assert built.step_floor_set is True
    assert unset.step_floor_set is False
    assert built.status == TurnStatus.COMPLETED and unset.status == TurnStatus.COMPLETED
    assert built.steps == unset.steps
    assert built.trajectory_keys == unset.trajectory_keys
    assert built.answer == unset.answer
    # The two sub-tasks number their steps in one run, the second from the step after the first's last.
    assert built.steps == [(0, "Library/find_book"), (1, "Library/list_branches"),
                           (3, "Library/find_book")]


def test_an_ask_user_suspension_resumes_on_a_fresh_context_with_the_step_floor_set(
    tmp_path, library_sessions
):
    folder = _library_workflow(tmp_path / "wf")
    first = library_sessions(folder)
    first.model.run("find_book query=Dune")
    first.model.steps.append(("ask", "ask_user", {"clarification_request": "Which Dune?"}))

    suspended = first.ctx.process_turn("look up Dune")

    assert suspended.status == TurnStatus.AWAITING_USER
    assert first.ctx.awaiting_user
    session_key = "plan-frames-resume"
    blob = json.loads(json.dumps(first.ctx.serialize_state(channel_id=session_key)))
    validate_state(blob)

    resumed = library_sessions(folder, startup=False)
    resumed.ctx.apply_serialized_state(blob)

    assert resumed.ctx.awaiting_user
    assert resumed.agent is resumed.ctx.workflow_tool_agent
    assert resumed.agent.step_floor is not None
    resumed.ctx.serialize_state(channel_id=session_key)

    resumed.model.steps.append(("done", "finish", {}))
    result = resumed.ctx.process_turn("the blue one")

    assert result.status == TurnStatus.COMPLETED
    assert not resumed.ctx.awaiting_user
    assert "the answer" in result.answer


def test_a_library_turn_restores_with_no_nested_frames_and_the_next_turn_runs(
    tmp_path, library_sessions
):
    folder = _library_workflow(tmp_path / "wf")
    first = library_sessions(folder)
    first.model.run("find_book query=Dune")
    first.model.finish()
    done = first.ctx.process_turn("look up Dune")
    assert done.status == TurnStatus.COMPLETED
    # A completed turn leaves no sub-task state behind: _process_agent_message clears it.
    assert _turn_subtask_state(first.ctx)["subtasks"] == []
    # So the turn frame is given the sub-task state a split turn holds mid-run, for the restore to carry.
    turn = first.ctx._turn_frame()
    turn.subtasks = ["find Dune", "find Dune again"]
    turn.origins = [0, 1]
    turn.subtask_index = 1
    turn.subtask_answers = ["Dune is b1"]
    first.ctx._next_step = 3
    subtask_state = _turn_subtask_state(first.ctx)
    next_step = first.ctx._next_step

    blob = json.loads(json.dumps(first.ctx.serialize_state(channel_id="plan-frames-library")))
    validate_state(blob)

    # The restored session runs startup as a fresh app would, which puts the workflow in
    # the Library context. apply_serialized_state does not restore the workflow's navigation
    # position (see the strict xfail below), so this is what lets the next turn's find run.
    restored = library_sessions(folder)
    restored.ctx.apply_serialized_state(blob)

    assert _turn_subtask_state(restored.ctx) == subtask_state
    assert restored.ctx._next_step == next_step

    restored.model.run("find_book query=Dune")
    restored.model.finish()
    again = restored.ctx.process_turn("look up Dune again")

    assert again.status == TurnStatus.COMPLETED
    assert "the answer" in again.answer
    assert restored.runner.sent == ["find_book query=Dune"]


@pytest.mark.xfail(
    strict=True,
    reason="pre-existing, not Phase 4 (tracking issue fix-cgs): apply_serialized_state does not restore the workflow's "
           "command context (workflow_execution_context.py, the 'navigation depth may not match' "
           "debug log). A restored session starts where a new workflow starts, not where its turn left it.",
)
def test_a_restored_session_resumes_in_the_command_context_its_turn_left(tmp_path, library_sessions):
    folder = _library_workflow(tmp_path / "wf")
    first = library_sessions(folder)
    first.model.run("find_book query=Dune")
    first.model.finish()
    assert first.ctx.process_turn("look up Dune").status == TurnStatus.COMPLETED
    left_in = first.wf._current_command_context_name
    blob = json.loads(json.dumps(first.ctx.serialize_state(channel_id="plan-frames-navigation")))

    restored = library_sessions(folder, startup=False)
    restored.ctx.apply_serialized_state(blob)

    assert restored.wf._current_command_context_name == left_in
