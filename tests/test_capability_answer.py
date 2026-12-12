"""A capability question ("what can you do?") goes the normal way: the agent answers it, and no capability listing
is written in code."""
from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import fastworkflow
from tests.test_turn_result_capture import no_review_gate  # noqa: F401 - the review gate is off for these turns
from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext


@pytest.fixture
def agent_ctx(monkeypatch):
    fastworkflow.init({})
    from fastworkflow.core.command_routing import RoutingRegistry

    RoutingRegistry.clear_registry()
    ctx = WorkflowExecutionContext(run_as_agent=True)
    wf = fastworkflow.Workflow.create(
        str(Path(__file__).parent.joinpath("todo_list_workflow").resolve()),
        workflow_id_str=f"capability-{uuid.uuid4().hex}",
    )
    ctx.bind_app_workflow(wf)
    agent = MagicMock(return_value=SimpleNamespace(final_answer="Agent answer"))
    ctx._workflow_tool_agent = agent
    planned = []
    monkeypatch.setattr(ctx, "_ensure_agent_initialized", lambda: None)
    monkeypatch.setattr(WorkflowExecutionContext, "_agent_dspy_context",
                        lambda self: (SimpleNamespace(model="test-model"), None))
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.split_into_subtasks",
                        lambda query, **kwargs: planned.append(query) or [query])
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps",
                        lambda user_query, session, **kwargs: user_query)
    yield ctx, agent, planned
    RoutingRegistry.clear_registry()


def test_a_capability_question_goes_the_normal_way(agent_ctx):
    # every workflow plans the question
    ctx, agent, planned = agent_ctx

    turn = ctx.process_turn("what can you do?")

    assert planned == ["what can you do?"] and agent.called
    assert turn.answer == "Agent answer"


def test_a_capability_question_carries_no_capabilities_artifact(agent_ctx):
    ctx, agent, planned = agent_ctx
    turn = ctx.process_turn("what can you do?")      # the turn goes the normal way
    assert turn.answer == "Agent answer"
    assert "capabilities" not in {k for o in turn.command_outputs for k in o.command_response.artifacts}
