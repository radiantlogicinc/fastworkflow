"""A span carries exactly the keys its contract declares (bd fix-5eaq), and `fw.command` always says how its command
was resolved and its values read (bd fix-w2h4).

The static half extends `tests/test_span_contract_versioning.py`'s scan: a bag handed on to a helper BY POSITION is
followed to the parameter that receives it (`validate_parameters` hands the `fw.parameters` bag to
`_check_option_arguments`, which hands it to `_write_guarded`, which writes `argument_notes`), and the keys an
attribute enricher adds land on the spans that write the key it reads (`messages` -> `trajectory_manifest`,
`prompt_slots_ref`). Each rule has a self-test on a sample, so the scan is seen to catch what it claims.

The runtime half runs the real hello_world workflow (exact command names, no trained head and no model call needed)
through `CommandExecutor.invoke_command` and `process_action_turn` into a recording sink.
"""

from __future__ import annotations

import ast
import uuid
from pathlib import Path

import pydantic
import pytest
from dotenv import dotenv_values

import fastworkflow
from fastworkflow.observability import tracing
from fastworkflow.engine.command_executor import CommandExecutor
from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext
from tests import test_span_contract_versioning as scan

HELLO_WORLD = str(Path(__file__).parent.parent / "fastworkflow" / "examples" / "hello_world")

#: `fw.command`'s values, as its contract notes (v9, v10) list them.
RESOLVED_BY = {"name", "fuzzy", "model", "question", "foreign_name", "reply", "caller", "approval", "none"}
PARAMETERS_READ_BY = {"typed", "model", "stored_merge", "caller", "approval", "none"}


# ----------------------------------------------------------------------
# The scan follows a positional hand-off and an enricher
# ----------------------------------------------------------------------


def _keys_of_sample(source: str) -> set[str]:
    module = ast.parse(source)
    scan.TREES["<sample>"] = module
    try:
        emit = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "emit")
        call = emit.body[-1].value
        return scan._dict_keys(call.keywords[0].value, "<sample>", set())
    finally:
        del scan.TREES["<sample>"]


def test_a_bag_handed_on_by_position_is_followed_to_the_parameter_that_receives_it():
    """A key written by a helper the bag reaches positionally, at any depth and under another name, is the span's."""
    keys = _keys_of_sample(
        "def _sample_fill_first(note, target):\n"
        "    target['by_position'] = 1\n"
        "    _sample_fill_second(target)\n"
        "def _sample_fill_second(bag_by_another_name):\n"
        "    bag_by_another_name['two_deep'] = 2\n"
        "class Holder:\n"
        "    def _sample_method(self, unrelated, diagnostics):\n"
        "        diagnostics['through_a_method'] = 3\n"
        "        unrelated['not_the_bag'] = 4\n"
        "def emit(host, holder):\n"
        "    bag = {'known': 0}\n"
        "    _sample_fill_first('x', bag)\n"
        "    holder._sample_method({}, bag)\n"
        "    tracing.end_span(host, span, attributes=bag)\n"
    )
    assert keys == {"known", "by_position", "two_deep", "through_a_method"}


def test_a_call_through_the_class_does_not_shift_the_parameter_that_receives_the_bag():
    keys = _keys_of_sample(
        "class SampleHolder:\n"
        "    def _sample_through_class(self, diagnostics):\n"
        "        diagnostics['through_the_class'] = 1\n"
        "def emit(host, holder):\n"
        "    bag = {'known': 0}\n"
        "    SampleHolder._sample_through_class(holder, bag)\n"
        "    tracing.end_span(host, span, attributes=bag)\n"
    )
    assert keys == {"known", "through_the_class"}


def test_a_classmethod_called_through_its_class_binds_cls_and_a_staticmethod_binds_nothing():
    keys = _keys_of_sample(
        "class SampleHolder:\n"
        "    @classmethod\n"
        "    def _sample_classmethod(cls, diagnostics, unrelated):\n"
        "        diagnostics['through_a_classmethod'] = 1\n"
        "        unrelated['not_the_bag'] = 2\n"
        "    @staticmethod\n"
        "    def _sample_staticmethod(diagnostics, unrelated):\n"
        "        diagnostics['through_a_staticmethod'] = 3\n"
        "        unrelated['not_the_bag'] = 4\n"
        "def emit(host, holder):\n"
        "    bag = {'known': 0}\n"
        "    SampleHolder._sample_classmethod(bag, {})\n"
        "    holder._sample_staticmethod(bag, {})\n"
        "    tracing.end_span(host, span, attributes=bag)\n"
    )
    assert keys == {"known", "through_a_classmethod", "through_a_staticmethod"}


def test_a_bag_handed_to_a_callee_the_scan_cannot_find_fails_the_scan():
    with pytest.raises(scan._Unresolved):
        _keys_of_sample(
            "def emit(host, keeper):\n"
            "    bag = {'known': 0}\n"
            "    _sample_nowhere_defined(bag)\n"
            "    tracing.end_span(host, span, attributes=bag)\n"
        )


@pytest.mark.parametrize("callee, call", [
    ("def _sample_escape(*pieces):\n    pieces[0]['lost'] = 1\n", "_sample_escape(bag)"),
    ("def _sample_escape(**options):\n    options['notes']['lost'] = 1\n", "_sample_escape(notes=bag)"),
    ("def _sample_escape(target):\n    return target\n", "_sample_escape(bag)"),
    ("class SampleKeeper:\n    def _sample_escape(self, target):\n        self.kept = target\n",
     "keeper._sample_escape(bag)"),
])
def test_a_bag_the_scan_cannot_follow_fails_the_scan(callee, call):
    """A bag that lands in `*args`/`**kwargs`, is returned, or is stored on an attribute is not skipped silently."""
    with pytest.raises(scan._Unresolved):
        _keys_of_sample(
            callee
            + "def emit(host, keeper):\n"
            + "    bag = {'known': 0}\n"
            + f"    {call}\n"
            + "    tracing.end_span(host, span, attributes=bag)\n"
        )


def test_the_scan_sees_the_notes_the_parameter_checks_write():
    assert "argument_notes" in scan._emitted_attributes()[tracing.SPAN_PARAMETERS]


def test_an_enricher_adds_its_keys_to_the_spans_that_write_what_it_reads():
    module = ast.parse(
        "REF = 'sample_ref'\n"
        "def _sample_enricher(attributes):\n"
        "    if attributes.get('sample_source') is None:\n"
        "        return None\n"
        "    return AttributeEnrichment(additions={REF: 1, 'sample_extra': 2})\n"
    )
    assert scan._enrichments({"<sample>": module}) == [({"sample_source"}, {"sample_ref", "sample_extra"})]


def test_the_enrichers_keys_are_on_the_model_call_span_only():
    """`messages` is written by `fw.llm.call` alone, so the two enrichers' keys are its keys; the prompt pieces the slot
    enricher hands the store (`ATTR_PROMPT_SLOT_TEXTS`) are taken off before the span is stored, so no span has them."""
    discovered = scan._emitted_attributes()
    enriched = {"trajectory_manifest", "prompt_slots_ref"}
    assert enriched <= discovered[tracing.SPAN_LLM_CALL]
    assert [name for name, keys in discovered.items() if keys & enriched] == [tracing.SPAN_LLM_CALL]
    assert not [name for name, keys in discovered.items() if tracing.ATTR_PROMPT_SLOT_TEXTS in keys]


# ----------------------------------------------------------------------
# fw.command: the three keys on every exit
# ----------------------------------------------------------------------


class RecordingTraceSink:
    def __init__(self):
        self.spans: list[tracing.Span] = []

    def emit_span(self, span: tracing.Span) -> None:
        self.spans.append(span)

    def emit_turn_record(self, record) -> bool:
        return True

    def record_conversation_label(self, *args) -> None:
        pass

    def commands(self) -> list[dict]:
        return [span.attributes for span in self.spans if span.name == tracing.SPAN_COMMAND]


@pytest.fixture
def hello(no_planner_key):
    fastworkflow.init(dict(dotenv_values(str(Path(HELLO_WORLD).parent / "fastworkflow.env"))))
    from fastworkflow.core.command_routing import RoutingRegistry

    RoutingRegistry.clear_registry()
    sink = RecordingTraceSink()
    workflow = fastworkflow.Workflow.create(HELLO_WORLD, workflow_id_str=f"complete-{uuid.uuid4().hex}")
    ctx = WorkflowExecutionContext(run_as_agent=False, trace_sink=sink)
    ctx.bind_app_workflow(workflow)
    ctx._begin_turn("span contract completeness")
    ctx.push_active_workflow(workflow)
    yield ctx, sink
    ctx.pop_active_workflow()
    RoutingRegistry.clear_registry()


def _three(attributes: dict) -> tuple:
    return attributes["resolved_by"], attributes["parameters_read_by"], attributes["parameters_valid"]


def test_a_core_command_says_how_it_was_resolved_and_that_it_read_no_values(hello):
    ctx, sink = hello
    CommandExecutor.invoke_command(ctx, "abort")
    assert _three(sink.commands()[-1]) == ("name", "none", True)


def test_a_reply_to_a_parameter_question_says_it_was_a_reply(hello):
    """The message answers the question pending before it, and no decision is made for it: `reply`."""
    ctx, sink = hello
    asked = CommandExecutor.invoke_command(ctx, "add_two_numbers first_num=5")
    assert not asked.success
    assert _three(sink.commands()[-1]) == ("name", "typed", False)
    CommandExecutor.invoke_command(ctx, "abort")
    assert _three(sink.commands()[-1]) == ("reply", "none", True)


def test_a_direct_action_says_its_values_were_valid_or_refused(hello):
    ctx, sink = hello
    ctx.process_action_turn(fastworkflow.Action(
        command_name="add_two_numbers", command="add", parameters={"first_num": 1, "second_num": 2}))
    assert _three(sink.commands()[-1]) == ("caller", "caller", True)
    with pytest.raises(pydantic.ValidationError, match="first_num"):     # the value is refused before the dispatch
        ctx.process_action_turn(fastworkflow.Action(
            command_name="add_two_numbers", command="add", parameters={"first_num": "abc", "second_num": 2}))
    assert _three(sink.commands()[-1]) == ("caller", "caller", False)


def test_every_command_span_stores_a_listed_value(hello):
    ctx, sink = hello
    CommandExecutor.invoke_command(ctx, "add_two_numbers first_num=5, second_num=3")
    CommandExecutor.invoke_command(ctx, "abort")
    CommandExecutor.invoke_command(ctx, "add_two_numbers first_num=5")
    CommandExecutor.invoke_command(ctx, "abort")
    ctx.process_action_turn(fastworkflow.Action(
        command_name="add_two_numbers", command="add", parameters={"first_num": 1, "second_num": 2}))
    commands = sink.commands()
    assert len(commands) == 5
    for attributes in commands:
        assert attributes["resolved_by"] in RESOLVED_BY
        assert attributes["parameters_read_by"] in PARAMETERS_READ_BY
        assert isinstance(attributes["parameters_valid"], bool)
