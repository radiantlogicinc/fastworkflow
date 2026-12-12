"""An agent's command text escaped once too often is read with that layer undone (bd fix-1x9s).

A model (seen in DSPy's JSON retry mode) can write a whole command text with one escape layer too many:
``show_person name=\\"Ann Lee\\"``. The key=value reader kept ``\\"Ann Lee\\"`` (its first and last characters
are not the same quote), and the guard of a ``record_named_in_command_text`` field, reading the still-escaped text,
"completed" the value to ``Ann Lee\\``. ``rules.without_extra_escape_layer`` undoes the layer once where the agent's
text arrives (``execute_workflow_query``), only when every quote in the text is escaped, so the readers and the
guards read one text.

Real components throughout: the rule itself, a real workflow written to a temp folder and run through the agent's
own command tool (``initialize_workflow_tool_agent``), and the real renderer and reader of a step code writes
(``bound_command_step.command_text``, ``fill.fill_from_agent_text``). No model is called.
"""
from __future__ import annotations

import textwrap
import uuid
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

import fastworkflow
from fastworkflow.engine.bound_command_step import command_text, unwritable
from fastworkflow.parameters.fill import fill_from_agent_text
from fastworkflow.parameters.rules import without_extra_escape_layer


# ---------------------------------------------------------------- the rule

@pytest.mark.parametrize("sent, read", [
    # every quote escaped: one layer undone
    (r'cmd name=\"Ann Lee\" city=\"Oslo\"', 'cmd name="Ann Lee" city="Oslo"'),
    (r'cmd name=\"X\"', 'cmd name="X"'),
    (r"cmd name=\'Ann Lee\'", "cmd name='Ann Lee'"),
    (r'''cmd name=\"O\'Brien\"''', '''cmd name="O'Brien"'''),
    # the layer doubled the backslashes of a value too: they are halved
    (r'cmd path=\"C:\\Users\\ann\"', r'cmd path="C:\Users\ann"'),
    # a single backslash that escapes no quote or backslash stays (no \n or \t turned into a control character)
    (r'cmd path=\"C:\Users\new\"', r'cmd path="C:\Users\new"'),
    (r'cmd pattern=\"^\d+$\"', r'cmd pattern="^\d+$"'),
])
def test_a_text_whose_every_quote_is_escaped_loses_one_layer(sent, read):
    assert without_extra_escape_layer(sent) == read


@pytest.mark.parametrize("sent", [
    r'cmd name="a \"b\" c"',              # a quote inside a quoted value, escaped as it should be
    r"""cmd name='a \"b\" c'""",          # the other quote around it: the ' are not escaped
    r'cmd q=\"x\" r="y"',                 # one quote not escaped: the text is not over-escaped
    r'''cmd name=\"O'Brien\"''',          # an apostrophe not escaped: left as written
    r'cmd name=\\"x\\"',                  # an escaped backslash before each quote: the quotes are not escaped
    r'cmd path=C:\Users\ann',             # no quote at all
    r'cmd pattern=^\d+$',
    '<name>x</name>',
    'cmd <name>Ann Lee</name>',
    'cmd name="Ann Lee"',
    "",
])
def test_a_text_with_an_unescaped_quote_or_none_is_unchanged(sent):
    assert without_extra_escape_layer(sent) == sent


# ---------------------------------------------------------------- end to end: the agent's own command tool

SHOW_PERSON = textwrap.dedent('''
    from pydantic import BaseModel, Field


    class Signature:
        """Show a person by name."""
        plain_utterances = ["show Ann Lee", "who is Raj Patel", "look up Mia Chen"]

        class Input(BaseModel):
            name: str = Field(description="the person's name", examples=["Ann Lee"],
                              json_schema_extra={"record_named_in_command_text": True})
            city: str = Field(default="", description="the city", examples=["Oslo"])


    class ResponseGenerator:
        def __call__(self, workflow, command, input):
            return f"shown: [{input.name}] city=[{input.city}]"
''')


@pytest.fixture
def tool(tmp_path, monkeypatch):
    """The agent's command tool on an agent-mode context over a one-command workflow, with a turn begun."""
    from fastworkflow.agent.workflow_agent import initialize_workflow_tool_agent
    from fastworkflow.core.command_routing import RoutingRegistry
    from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext

    folder = tmp_path / "people"
    (folder / "_commands").mkdir(parents=True)
    (folder / "_commands" / "show_person.py").write_text(SHOW_PERSON)
    fastworkflow.init({})
    RoutingRegistry.clear_registry()
    monkeypatch.setattr(WorkflowExecutionContext, "_agent_dspy_context",
                        lambda self: (SimpleNamespace(model="test-model"), None))
    context = WorkflowExecutionContext(run_as_agent=True)
    workflow = fastworkflow.Workflow.create(str(folder), workflow_id_str=f"escaped-{uuid.uuid4().hex}")
    context.bind_app_workflow(workflow)
    context.push_active_workflow(workflow)
    context._begin_turn("show the person")
    context._workflow_tool_agent = initialize_workflow_tool_agent(context)

    def run(command: str):
        observation = context._workflow_tool_agent.tools["execute_workflow_query"](command=command)
        return observation, context._turn_outputs[-1]

    yield run
    RoutingRegistry.clear_registry()


@pytest.mark.parametrize("name", ["Ann Lee", "Maria Fernanda de la Cruz Okafor-Smith"])
def test_an_over_escaped_call_binds_the_name_with_no_note_and_no_refusal(tool, name):
    observation, output = tool(rf'show_person name=\"{name}\" city=\"Oslo\"')
    assert output.success
    assert (output.command_parameters.name, output.command_parameters.city) == (name, "Oslo")
    assert f"shown: [{name}] city=[Oslo]" in observation
    assert not (output.command_response.artifacts or {}).get("argument_notes")


def test_the_same_call_written_plainly_reads_the_same(tool):
    _, plain = tool('show_person name="Ann Lee" city="Oslo"')
    assert (plain.command_parameters.name, plain.command_parameters.city) == ("Ann Lee", "Oslo")


# ---------------------------------------------------------------- round trip of the line a step code writes

class Two(BaseModel):
    name: str
    other: str = ""


#: Every kind of value a reviewed step can carry; the ones ``unwritable`` refuses are not dispatched.
VALUES = ["Ann Lee", "C:\\Users\\ann\\x.txt", "C:\\new\\tab", "^\\d+$", "O'Brien", 'say "hi"', "a=b", "x, y",
          "when ready", "Acme (EU)", "X\\", "\\", "null", "None", "Ann other=Bob", "tab\there",
          'a \\"b\\" c', "it\\'s", 'x\\"', "\\'quoted\\'", "ünïcode é", "Maria Fernanda de la Cruz Okafor-Smith"]


@pytest.mark.parametrize("value", [v for v in VALUES if unwritable({"name": v}) is None])
@pytest.mark.parametrize("other", ["z", "two words", 'say "hi"'])
def test_the_line_a_step_writes_reads_back_as_its_values(value, other):
    line = command_text("cmd", {"name": value, "other": other})
    # the line code writes is never taken for an over-escaped text, so the agent's tool passes it through unchanged
    assert without_extra_escape_layer(line) == line
    filled = fill_from_agent_text(line, Two, "cmd", by_code=True)
    assert filled is not None, line
    assert (filled.params.name, filled.params.other) == (value, other), line
