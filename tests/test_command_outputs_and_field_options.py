"""What an execution command returns, and the field options and their extractor sentences on an execution command's
``Input``. The library's composite commands are tested in ``tests/test_library_idiom_commands.py``.
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path

import pytest
from dotenv import dotenv_values

import fastworkflow
from fastworkflow.agent.workflow_agent import _what_can_i_do, planner_commands_text
from fastworkflow.core import workflow_checks
from fastworkflow.engine.command_executor import CommandExecutor
from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext
from fastworkflow.parameters import command_arguments
from fastworkflow.parameters.signatures import InputForParamExtraction

from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401 - the fixture, imported by name
from tests.test_field_sources import _build_workflow
from tests.helpers_library_env import LibraryRunner, _library_workflow


@pytest.fixture(scope="module")
def retail_workflow_path() -> str:
    return str(
        Path(__file__).parent.parent.joinpath("fastworkflow", "examples", "retail_workflow").resolve()
    )


_TEXT_ONLY_OUTPUT_CMD = '''import fastworkflow
from pydantic import BaseModel, Field

from fastworkflow import CommandOutput, CommandResponse


class Signature:
    """Execution command that declares Output but returns text only."""

    class Input(BaseModel):
        query: str = Field(default="x", description="query")

    class Output(BaseModel):
        value: str = Field(description="a value")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return CommandResponse(response="text only")
'''


def test_text_only_return_from_execution_command_is_a_call_error(tmp_path, caplog):
    # fix-3rsq.declared-output-required: an execution command that declares an Output must return it.
    root = Path(__file__).resolve().parent.parent
    env_vars = dict(dotenv_values(root / "fastworkflow" / "examples" / "fastworkflow.env"))
    fastworkflow.init(env_vars=env_vars)
    folder = _build_workflow(
        tmp_path,
        "wf_text_only",
        extra_commands={"text_only_output": _TEXT_ONLY_OUTPUT_CMD},
    )
    fastworkflow.RoutingRegistry.clear_registry()
    fastworkflow.RoutingRegistry.get_definition(folder, load_cached=False)
    workflow = fastworkflow.Workflow.create(
        folder, workflow_id_str=f"text-only-{uuid.uuid4().hex}"
    )
    action = fastworkflow.Action(
        command_name="text_only_output",
        command="run text only",
        parameters={"query": "a"},
    )
    try:
        for _ in range(2):
            with pytest.raises(TypeError) as raised:
                CommandExecutor.perform_action(workflow, action)
            assert str(raised.value).startswith(
                "text_only_output declares an Output but returned CommandResponse without output; return the Output, "
                "or CommandResponse(response=..., output=<Output>)")
        assert not [r for r in caplog.records if "declares an Output but returned none" in r.message]
    finally:
        fastworkflow.RoutingRegistry.clear_registry()


def test_retail_find_user_by_email_does_not_emit_missing_output_warning(
    retail_workflow_path, caplog, tmp_path,
):
    """Retail lookup commands that populate ``CommandResponse.output`` must not warn."""
    root = Path(__file__).resolve().parent.parent
    env_vars = {
        **dotenv_values(root / "fastworkflow" / "examples" / "fastworkflow.env"),
        "FASTWORKFLOW_STATE_ROOT": str(tmp_path / "workflow_contexts"),
    }
    fastworkflow.init(env_vars=env_vars)
    fastworkflow.RoutingRegistry.clear_registry()
    fastworkflow.RoutingRegistry.get_definition(retail_workflow_path, load_cached=False)
    workflow = fastworkflow.Workflow.create(
        retail_workflow_path,
        workflow_id_str=f"retail-output-{uuid.uuid4().hex}",
    )
    action = fastworkflow.Action(
        command_name="find_user_id_by_email",
        command="Find user id for john.doe@example.com",
        parameters={"email": "john.doe@example.com"},
    )
    try:
        with caplog.at_level(logging.WARNING):
            result = CommandExecutor.perform_action(workflow, action)
        assert result.command_response.output is not None
        assert not any(
            "declares an Output but returned none" in r.message for r in caplog.records
        )
    finally:
        fastworkflow.RoutingRegistry.clear_registry()


# ---------------------------------------------------------------------------
# Field options on an execution command's Input, and the sentences the extractor reads
# ---------------------------------------------------------------------------

IN_REQUEST_TITLE = '''from pydantic import BaseModel, Field


class Signature:
    """Look up a book by title."""

    class Input(BaseModel):
        title: str = Field(description="the book's title",
                           json_schema_extra={"copied_from_command_text": True})


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return f"looked up {command_parameters.title}"
'''


def _library_with(tmp_path, name: str, text: str) -> str:
    """A library copy with ``Library/<name>`` written from *text*, loaded as a workflow's commands are."""
    folder = _library_workflow(tmp_path)
    Path(folder, "_commands", "Library", f"{name}.py").write_text(text, encoding="utf-8")
    fastworkflow.RoutingRegistry.clear_registry()
    return folder


def _by_title(tmp_path):
    command = command_arguments.stated_input(_library_with(tmp_path, "by_title", IN_REQUEST_TITLE),
                                                  "Library/by_title")
    assert command is not None
    return command


def test_in_request_on_a_str_field_loads(tmp_path):
    assert _by_title(tmp_path).param("title").in_request


def test_copied_from_command_text_on_a_bool_field_is_a_load_error(tmp_path):
    bad = '''from pydantic import BaseModel, Field


class Signature:
    """Bad flag."""

    class Input(BaseModel):
        flag: bool = Field(default=False, description="whether",
                           json_schema_extra={"copied_from_command_text": True})


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
'''
    folder = _library_with(tmp_path, "bad_copied_from_command_text", bad)
    problems = workflow_checks.load_problems(folder)
    (line,) = [p for p in problems if "bad_copied_from_command_text" in p]
    assert "option copied_from_command_text does not apply to field 'flag' of type bool" in line
    assert not line.workflow_wide


def test_in_request_str_must_be_written_in_the_request(tmp_path):
    command = _by_title(tmp_path)
    request = "who wrote Dune"
    args, _ = command_arguments.check_arguments(command, {"title": "Dune"}, request)
    assert args["title"] == "Dune"
    with pytest.raises(command_arguments.CommandInputError, match="title='Emma' is not written in the request"):
        command_arguments.check_arguments(command, {"title": "Emma"}, request)


def test_in_request_str_rule_sentence_is_for_the_extractor_not_the_field_description(tmp_path):
    command = _by_title(tmp_path)
    # The field's own description says what the value is; the rule sentence is the extractor's (3.4).
    desc = command.input_model.model_fields["title"].description
    assert desc == "the book's title"
    assert command_arguments.IN_REQUEST_STR_SENTENCE not in desc
    assert command_arguments.extraction_sentences(command.param("title")) == (
        command_arguments.IN_REQUEST_STR_SENTENCE,)


ALL_RULE_SENTENCES = (
    command_arguments.IN_REQUEST_STR_SENTENCE,
    command_arguments.IN_REQUEST_INT_SENTENCE,
    command_arguments.SUBJECT_SENTENCE,
    command_arguments.BOOL_SENTENCE,
)

#: An execution command with a field for each option that has a rule sentence: a record named in the request, an int
#: copied from it, a bool the classifier confirms.
RULE_CHECK_SOURCE = '''from pydantic import BaseModel, Field


class Signature:
    """Say how many copies of a book the request asks about, and whether it is on loan."""

    class Input(BaseModel):
        title: str = Field(description="the book's title",
                           json_schema_extra={"record_named_in_command_text": True})
        copies: int = Field(default=1, description="how many copies the request asks about",
                            json_schema_extra={"copied_from_command_text": True})
        loaned: bool = Field(default=False, description="whether the request asks about loans",
                             json_schema_extra={"classifier_confirms": True})


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "checked"
'''


def test_each_rule_sentence_reaches_only_the_extractor_of_the_field_whose_check_states_it(
        tmp_path, initialized_fastworkflow):
    folder = _library_with(tmp_path, "rule_check", RULE_CHECK_SOURCE)
    model = fastworkflow.RoutingRegistry.get_definition(folder).get_command_class(
        "Library/rule_check", fastworkflow.ModuleType.COMMAND_PARAMETERS_CLASS)

    # The sentences by field: each option's own, on the fields whose checks state them (the bool type's for a bool).
    sentences = command_arguments.option_sentences(model)
    assert command_arguments.SUBJECT_SENTENCE in sentences["title"]
    assert command_arguments.IN_REQUEST_INT_SENTENCE in sentences["copies"]
    assert command_arguments.BOOL_SENTENCE in sentences["loaned"]

    # The extractor's descriptions: the field's own, then its sentences.
    signature = InputForParamExtraction.create_signature_from_pydantic_model(model)
    described = {name: field.json_schema_extra["desc"] for name, field in signature.output_fields.items()}
    assert described["title"].startswith("the book's title. ")
    assert command_arguments.SUBJECT_SENTENCE in described["title"]
    assert described["copies"].startswith(
        "how many copies the request asks about. " + command_arguments.IN_REQUEST_INT_SENTENCE)
    assert described["loaned"].startswith(
        "whether the request asks about loans. " + command_arguments.BOOL_SENTENCE)
    # The field's own description, which the listings read, carries none of them.
    assert model.model_fields["title"].description == "the book's title"

    # The run's listings show none of them: the executor's and the planner's.
    workflow = fastworkflow.Workflow.create(folder, workflow_id_str=f"rc_{uuid.uuid4().hex[:8]}")
    ctx = WorkflowExecutionContext(run_as_agent=True)
    ctx.bind_app_workflow(workflow)
    ctx.push_active_workflow(workflow)
    try:
        LibraryRunner(workflow)(ctx, "startup")
        executor_listing = _what_can_i_do(ctx)
    finally:
        ctx.pop_active_workflow()
    planner_listing = planner_commands_text(workflow)
    assert "- rule_check\n" in executor_listing
    for listing in (executor_listing, planner_listing):
        assert not any(s in listing for s in ALL_RULE_SENTENCES)
