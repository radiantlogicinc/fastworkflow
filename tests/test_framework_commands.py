"""The framework's own commands are system machinery (fix-3rsq.plan-review.1, coordinator correction). Its review
command ``review_subtasks`` is an execution command that is:

(a) not loaded into the internal command_metadata_extraction (CME) workflow;
(b) not head labels, and not counted by the artifact construction check or the training signature, so no
    workflow needs a retrain because of them;
(c) not listed to the agent or the user (routing listings, the agent's name resolution, labels);
(d) still resolvable by the framework through the loader and the executor when called explicitly, and marked by
    an explicit ``framework`` flag on the command metadata.

Integration tests on the real routing, loader, snapshots and artifact check. No model is called.
"""
from __future__ import annotations

from pathlib import Path

import fastworkflow
from fastworkflow.core.command_directory import CommandDirectory
from fastworkflow.train.artifact_versioning import construction_record_problem
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401 - the routing registry

pytestmark = __import__('pytest').mark.usefixtures('initialized_fastworkflow')

FRAMEWORK = ("review_subtasks",)
LIBRARY = str(Path(fastworkflow.__file__).resolve().parent / "examples" / "library")
HELLO_WORLD = str(Path(fastworkflow.__file__).resolve().parent / "examples" / "hello_world")
CME = fastworkflow.get_internal_workflow_path("command_metadata_extraction")


def test_a_the_internal_cme_workflow_never_loads_the_framework_commands():
    directory = CommandDirectory.load(CME)
    assert not [name for name in FRAMEWORK if name in directory.map_command_2_metadata]
    assert not [name for name, meta in directory.map_command_2_metadata.items() if meta.framework]


def test_b_the_construction_check_passes_for_the_cme_and_hello_world_with_the_framework_folder_present():
    assert construction_record_problem(CME) is None
    assert construction_record_problem(HELLO_WORLD) is None
    assert construction_record_problem(LIBRARY) is None


def test_b_the_framework_commands_are_not_counted_as_commands_of_a_workflow():
    directory = CommandDirectory.load(LIBRARY)
    for name in FRAMEWORK:
        entry = directory.map_command_2_metadata[name]
        assert entry.framework is True                                    # a framework execution command
        assert name not in directory.get_execution_commands()            # never routed, listed or trained
    routing = fastworkflow.RoutingRegistry.get_definition(LIBRARY)
    assert not [name for names in routing.contexts.values() for name in names if name in FRAMEWORK]


def test_c_the_framework_commands_are_not_in_the_agent_listing():
    routing = fastworkflow.RoutingRegistry.get_definition(LIBRARY)
    for context in ("*", "Library", "Book"):
        assert not [name for name in FRAMEWORK if name in routing.get_command_names(context)]


def test_c_the_agent_cannot_name_a_framework_command_as_a_tool():
    routing = fastworkflow.RoutingRegistry.get_definition(LIBRARY)
    assert "review_subtasks" not in routing.get_command_names("*")
    assert "review_subtasks" not in routing.routing_definition_map           # no context routes it
    assert "review_subtasks" in CommandDirectory.load(LIBRARY).map_command_2_metadata      # the loader still has it


def test_c_a_framework_command_is_not_a_label_of_the_intent_model():
    from fastworkflow.train.model_pipeline_training import trained_command_labels

    routing = fastworkflow.RoutingRegistry.get_definition(LIBRARY)
    for context in routing.contexts:
        labels = trained_command_labels(context, routing)
        assert not labels & set(FRAMEWORK), context
    assert "Library/note_member" in trained_command_labels("Library", routing)   # an app command is a label


def test_d_the_framework_commands_resolve_through_the_loader_when_called_explicitly():
    routing = fastworkflow.RoutingRegistry.get_definition(LIBRARY)
    assert routing.get_command_class("review_subtasks", fastworkflow.ModuleType.RESPONSE_GENERATION_INFERENCE) is not None
    assert routing.get_command_class("review_subtasks", fastworkflow.ModuleType.COMMAND_PARAMETERS_CLASS) is not None


def test_d_the_flag_is_on_the_metadata_only_for_framework_commands():
    directory = CommandDirectory.load(LIBRARY)
    assert directory.map_command_2_metadata["review_subtasks"].framework is True
    assert directory.map_command_2_metadata["Library/note_member"].framework is False


FRAMEWORK_NAMES = {"review_subtasks", "review_proposal"}


def test_e_the_training_report_has_no_row_for_a_framework_command_and_the_gate_does_not_refuse_it():
    from fastworkflow.train import __main__ as trainer
    from fastworkflow.train.training_report import build_report

    report = build_report(LIBRARY)
    assert not [row.command_name for row in report.rows if row.command_name in FRAMEWORK_NAMES]
    blocking = {row.command_name for row in report.blocking_rows}
    assert not blocking & FRAMEWORK_NAMES
    # The completeness gate itself, called directly: it refuses only for the library's own rows, never for these.
    if report.has_blocking_problems:
        try:
            trainer._require_publishable_training_report(report)
        except trainer.TrainingDataError as error:
            assert not any(name in str(error) for name in FRAMEWORK_NAMES)
    else:
        trainer._require_publishable_training_report(report)


def test_e_the_parameter_example_commands_exclude_framework_commands():
    from fastworkflow.train.__main__ import _get_commands_with_parameters

    names = set(_get_commands_with_parameters(
        str(Path(LIBRARY, "___command_info", "command_directory.json"))))
    assert not names & FRAMEWORK_NAMES
    assert "add_note" in names                                             # an app execution command still trains
