"""A ``Refused`` from a command's code is its failed output, and the planner's command listing keeps each context's
own description of a command.
"""
import shutil
import uuid
from pathlib import Path

import pytest

import fastworkflow
from fastworkflow.agent import workflow_agent
from fastworkflow.engine.command_executor import call_response_generator
from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401 - shared fixture


def test_refused_from_a_response_generator_is_a_failed_output():
    class Generator:
        def __call__(self, workflow, command, input):
            raise fastworkflow.Refused("no detail view here")

    out = call_response_generator(Generator(), None, "show", None)
    assert out.command_response.success is False
    assert out.command_response.response == "no detail view here"
    assert issubclass(fastworkflow.Refused, ValueError)

    class Crash:
        def __call__(self, workflow, command, input):
            raise ValueError("HTTP 503")

    with pytest.raises(ValueError):
        call_response_generator(Crash(), None, "show", None)


EXAMPLE_TODO = str(Path(__file__).resolve().parent / "example_workflow")


@pytest.mark.usefixtures("initialized_fastworkflow")
def test_a_command_in_two_contexts_keeps_each_contexts_description(tmp_path):
    # set_properties is in TodoItem and TodoList; each context's Signature gives it its own description.
    folder = tmp_path / "todo_wf"
    shutil.copytree(EXAMPLE_TODO, folder)
    nouns = (("TodoItem", "item"), ("TodoList", "list"))
    for context, noun in nouns:
        path = folder / "_commands" / context / "set_properties.py"
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace(
            "class Signature:\n", f'class Signature:\n    """Set the properties of the open {noun}."""\n\n', 1),
            encoding="utf-8")
    workflow = fastworkflow.Workflow.create(str(folder), workflow_id_str=f"todo_{uuid.uuid4().hex[:8]}")
    ctx = WorkflowExecutionContext(run_as_agent=True)
    ctx.bind_app_workflow(workflow)
    ctx.push_active_workflow(workflow)
    try:
        listing = workflow_agent.planner_commands_text(workflow)
    finally:
        ctx.pop_active_workflow()

    for context, noun in nouns:
        section = f"Commands available after entering the {context} context (not callable until then):\n"
        block = listing.split(section, 1)[1].split("\nCommands available", 1)[0]
        assert f"- set_properties\n  Set the properties of the open {noun}.\n" in block
