"""FW_DISABLE_PLANNING_COMMANDS (bd fix-o4w2, phase 1): a workflow's planning commands are withheld at run time.

With the switch on, nothing offers, picks or runs one: no scope's planning names, the agent's listing and exact names,
the splitter's job list, the plan listings and a trained head's answer. The framework's own review commands and the
authoring tools are unaffected, and with the switch off nothing changes.
"""

from __future__ import annotations

import logging

import pytest

from fastworkflow.agent import workflow_agent
from fastworkflow.agent.workflow_agent import _explicit_agent_command, _what_can_i_do
from fastworkflow.core import planning_switch
from fastworkflow.core.command_routing import RoutingRegistry
from fastworkflow.core.context_navigation import command_on_path
from fastworkflow.intent.intent_detector import ClassifierEngine
from fastworkflow.planning import planning_commands

from tests.test_planning_commands import planning_catalog_library  # noqa: F401 - the fixture, imported by name
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401 - the fixture, imported by name

APP_PLANNING = {"Library/book_by_title", "Library/book_loans", "Book/loan_report", "Record/record_notes"}


@pytest.fixture
def switch_on(monkeypatch):
    monkeypatch.setenv(planning_switch.SETTING, "true")


def _framework_planning(folder: str) -> set[str]:
    every = planning_commands.resolve_field_sources(folder).planning_commands
    return {name for name, command in every.items() if planning_commands.is_framework_planning_command(command)}


@pytest.mark.parametrize("raw, disabled", [
    ("true", True), ("TRUE", True), (" yes ", True), ("1", True),
    ("false", False), ("0", False), ("no", False), ("", False),
])
def test_the_setting_reads_true_and_false(monkeypatch, raw, disabled):
    monkeypatch.setenv(planning_switch.SETTING, raw)
    assert planning_switch.planning_commands_disabled() is disabled


def test_unset_means_planning_commands_stay(monkeypatch):
    monkeypatch.delenv(planning_switch.SETTING, raising=False)
    monkeypatch.setattr("fastworkflow.raw_env_var", lambda name: None)
    assert planning_switch.planning_commands_disabled() is False


def test_another_value_warns_once_and_means_false(monkeypatch, caplog):
    monkeypatch.setenv(planning_switch.SETTING, "sometimes")
    monkeypatch.setattr(planning_switch, "_warned", set())
    with caplog.at_level(logging.WARNING):
        assert planning_switch.planning_commands_disabled() is False
        assert planning_switch.planning_commands_disabled() is False
    assert sum("FW_DISABLE_PLANNING_COMMANDS='sometimes'" in r.getMessage() for r in caplog.records) == 1


def test_with_the_switch_off_every_planning_command_is_offered(planning_catalog_library, monkeypatch):
    monkeypatch.setenv(planning_switch.SETTING, "false")
    folder = planning_catalog_library.folder
    crd = RoutingRegistry.get_definition(folder)
    assert crd.withheld_planning() == frozenset()
    assert "Library/book_by_title" in crd.get_planning_command_names("Library")
    assert APP_PLANNING <= {name for name, _, _ in workflow_agent.load_planning_commands(folder)}
    assert workflow_agent._job_types_for(folder) != "(none)"


def test_no_scope_offers_a_withheld_planning_command(planning_catalog_library, switch_on):
    crd = RoutingRegistry.get_definition(planning_catalog_library.folder)
    assert crd.withheld_planning() == frozenset(APP_PLANNING)
    for context in ("*", "Library", "Book", "Member", "Record"):
        assert not set(crd.get_planning_command_names(context)) & APP_PLANNING
    # the execution commands are untouched
    assert "Library/find_book" in crd.get_command_names("Library")


def test_the_agent_and_the_splitter_see_no_withheld_planning_command(planning_catalog_library, switch_on):
    state = planning_catalog_library
    loaded = {name for name, _, _ in workflow_agent.load_planning_commands(state.folder)}
    assert not loaded & APP_PLANNING
    assert loaded == _framework_planning(state.folder) & loaded   # only the framework's own may remain
    assert workflow_agent._job_types_for(state.folder) == "(none)"
    assert not set(workflow_agent.planning_names_on_path(state.wf)) & APP_PLANNING
    listing = _what_can_i_do(state.ctx)
    assert "book_by_title" not in listing and "book_loans" not in listing
    assert "find_book" in listing


def test_a_withheld_planning_command_named_exactly_is_an_unknown_command(planning_catalog_library, switch_on):
    wf = planning_catalog_library.wf
    assert command_on_path(wf, "book_by_title") is None
    # A token that names no command of the workflow is not a command name: it goes to the NLU as text, unchanged,
    # where no exact name, close spelling or head answer reaches the withheld command.
    assert _explicit_agent_command("book_by_title title=Dune", wf) == "book_by_title title=Dune"
    assert _explicit_agent_command("find_book", wf) == "find_book"
    # off, the same token is the command
    planning_switch_off = pytest.MonkeyPatch()
    planning_switch_off.setenv(planning_switch.SETTING, "false")
    try:
        assert command_on_path(wf, "book_by_title") is not None
    finally:
        planning_switch_off.undo()


class _HeadAnswering:
    """A trained head's answer, as the router gives it (the label and the facts ``decide`` reads)."""

    def __init__(self, label: str):
        self.label = label

    def predict_with_details(self, utterance):
        return [self.label], {"confident": True, "topk_labels": [self.label], "topk_scores": [0.97]}


def test_a_head_answer_naming_a_withheld_planning_command_is_not_here(planning_catalog_library, switch_on):
    engine = ClassifierEngine(_HeadAnswering("Library/book_by_title"),
                              workflow_folderpath=planning_catalog_library.folder)
    answer = engine.decide("which book is called Dune")
    assert answer.kind == "not_mine" and not answer.confident


def test_a_head_answer_naming_a_planning_command_stands_with_the_switch_off(planning_catalog_library, monkeypatch):
    monkeypatch.setenv(planning_switch.SETTING, "false")
    engine = ClassifierEngine(_HeadAnswering("Library/book_by_title"),
                              workflow_folderpath=planning_catalog_library.folder)
    answer = engine.decide("which book is called Dune")
    assert answer.kind == "match" and answer.labels == ["Library/book_by_title"]


def test_the_authoring_tools_still_see_every_planning_command(planning_catalog_library, switch_on):
    folder = planning_catalog_library.folder
    assert APP_PLANNING <= {name for name, _, _ in workflow_agent.every_planning_command(folder)}
    assert APP_PLANNING <= set(planning_commands.resolve_field_sources(folder).planning_commands)


def test_the_slash_path_does_not_find_a_withheld_planning_command_by_name(planning_catalog_library, switch_on):
    """A "/" message or a direct action naming a withheld planning command is not answered as a planning command
    (no "is a planning command; it runs in agent mode" text describing it): the name is no planning command here."""
    from fastworkflow.engine.command_executor import _resolve_planning_command_name

    folder = planning_catalog_library.folder
    assert _resolve_planning_command_name(folder, "book_by_title") is None
    assert _resolve_planning_command_name(folder, "Library/book_by_title") is None


def test_the_slash_path_finds_a_planning_command_by_name_with_the_switch_off(planning_catalog_library, monkeypatch):
    from fastworkflow.engine.command_executor import _resolve_planning_command_name

    monkeypatch.setenv(planning_switch.SETTING, "false")
    assert _resolve_planning_command_name(planning_catalog_library.folder, "book_by_title") == "Library/book_by_title"


def test_the_command_schema_listing_holds_no_withheld_planning_command(planning_catalog_library, monkeypatch):
    from fastworkflow.run_fastapi_mcp.mcp_server import command_schema_listing

    folder = planning_catalog_library.folder
    monkeypatch.setenv(planning_switch.SETTING, "false")
    assert APP_PLANNING <= set(command_schema_listing(folder))
    monkeypatch.setenv(planning_switch.SETTING, "true")
    listing = command_schema_listing(folder)
    assert not set(listing) & APP_PLANNING and "Library/find_book" in listing
