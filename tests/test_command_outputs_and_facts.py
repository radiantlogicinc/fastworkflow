"""Command outputs carried and archived as JSON (fix-hia1.1).

Offline, no model call. The commands and models are a neutral library example.
"""
from __future__ import annotations

import sqlite3
from types import SimpleNamespace
from typing import Optional

import dspy
import pytest
from pydantic import BaseModel

import fastworkflow
from fastworkflow import CommandOutput, CommandResponse
from fastworkflow.observability import tracing
from fastworkflow.observability import store as observability_store
from fastworkflow.observation_offloading import (
    RuntimeHandleArchive,
    RuntimeHandleScope,
    archive_step,
    command_run_record,
)
from fastworkflow.agent.tool_agent import build_compacting_step
from fastworkflow.observation_offloading.labels import alias_line
from fastworkflow.observation_offloading.state import (
    note_command_run,
    reset_observation_state,
)
from fastworkflow.agent.react import fastWorkflowReAct
from fastworkflow.agent.workflow_agent import _hold_command_run

pytestmark = pytest.mark.usefixtures("reference_agent_window")

SCOPE = RuntimeHandleScope(channel_id="fixture-channel", turn_key="fixture-turn")
SHELF = "Shelf C4"


class ListBooks:
    class Input(BaseModel):
        start: Optional[int] = None

    class Output(BaseModel):
        book_uids: list[str]
        titles: list[str]
        total: int


class FindBook:
    class Input(BaseModel):
        query: str

    class Output(BaseModel):
        uid: str


SIGNATURES = {"Shelf/list_books": ListBooks, "Library/find_book": FindBook}


@pytest.fixture(autouse=True)
def _clean_state():
    reset_observation_state()
    yield
    reset_observation_state()


@pytest.fixture
def store(tmp_path):
    return RuntimeHandleArchive(str(tmp_path / "observability.sqlite3"))


def run(command, *, output=None, parameters=None, success=True, context=SHELF):
    return command_run_record(command_name=command, success=success, context_clause=context,
                              context_name=context.split(" ")[0] if context else "",
                              parameters=parameters, output=output)


def execute_step(index, command, text):
    return {
        f"tool_name_{index}": "execute_workflow_query",
        f"tool_args_{index}": {"command": command},
        f"observation_{index}": alias_line(f"O{index}") + text,
    }


# ----------------------------------------------------------------------
# CommandResponse.output
# ----------------------------------------------------------------------


def test_a_command_response_carries_its_output_and_defaults_to_none():
    out = ListBooks.Output(book_uids=["b1"], titles=["Dune"], total=1)
    assert CommandResponse(response="1 book").output is None
    assert CommandResponse(response="1 book", output=out).output is out
    dumped = CommandResponse(response="1 book", output=out).model_dump(mode="json")
    assert dumped["output"] == {"book_uids": ["b1"], "titles": ["Dune"], "total": 1}
    restored = CommandResponse.model_validate(dumped)
    assert restored.output == dumped["output"]


# ----------------------------------------------------------------------
# The archive
# ----------------------------------------------------------------------


def test_a_command_with_an_output_is_archived_as_json_beside_unchanged_text(store):
    trajectory = execute_step(0, "list_books", "1 book.\nb1  Dune")
    out = ListBooks.Output(book_uids=["b1"], titles=["Dune"], total=1)
    note_command_run(SCOPE, "O0", run("Shelf/list_books", output=out,
                                      parameters=ListBooks.Input(start=None)))
    assert archive_step(trajectory, 0, scope=SCOPE, selected_archive=store)

    assert store.get(SCOPE, "O0")["text"] == "1 book.\nb1  Dune"
    assert trajectory["observation_0"] == alias_line("O0") + "1 book.\nb1  Dune"
    assert store.command_runs(SCOPE) == [{
        "alias": "O0", "step_index": 0, "ordinal": 0, "command": "Shelf/list_books",
        "success": True, "context_clause": SHELF, "context_name": "Shelf",
        "input": {"start": None},
        "output": {"book_uids": ["b1"], "titles": ["Dune"], "total": 1},
    }]


def test_a_command_without_an_output_is_archived_as_before(store, tmp_path):
    plain = RuntimeHandleArchive(str(tmp_path / "plain.sqlite3"))
    archive_step(execute_step(0, "show_details", "title: Dune"), 0, scope=SCOPE, selected_archive=plain)
    note_command_run(SCOPE, "O0", run("Book/show_details"))
    archive_step(execute_step(0, "show_details", "title: Dune"), 0, scope=SCOPE, selected_archive=store)

    assert store.get(SCOPE, "O0") == plain.get(SCOPE, "O0")
    assert store.command_runs(SCOPE)[0]["output"] is None
    assert plain.command_runs(SCOPE) == []


def test_an_archive_with_the_older_persist_signature_still_works():
    seen = {}

    class OlderArchive:
        def persist(self, scope, *, alias, command_name, step_index, text, text_sha256,
                    context_clause=None, context_changed=False):
            seen["text"] = text

        def persist_event(self, scope, event):
            pass

    assert archive_step(execute_step(0, "show_details", "title: Dune"), 0,
                        scope=SCOPE, selected_archive=OlderArchive())
    assert seen["text"] == "title: Dune"


def test_command_run_json_is_redacted_like_the_text(store, monkeypatch):
    secret = "sk-" + "a" * 24
    note_command_run(SCOPE, "O0", run("Library/find_book", output={"uid": secret},
                                      parameters={"query": "Dune"}))
    archive_step(execute_step(0, "find_book", "b1"), 0, scope=SCOPE, selected_archive=store)
    assert store.command_runs(SCOPE)[0]["output"] == {"uid": "[REDACTED]"}


def test_old_rows_and_a_store_from_before_the_runs_table_still_read(tmp_path):
    path = tmp_path / "observability.sqlite3"
    first = RuntimeHandleArchive(str(path))
    archive_step(execute_step(0, "show_details", "title: Dune"), 0, scope=SCOPE, selected_archive=first)
    # The DB as an earlier build of this schema version left it: no runs table.
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE offload_command_runs")
    assert first.command_runs(SCOPE) == []
    assert first.get(SCOPE, "O0")["text"] == "title: Dune"

    reopened = RuntimeHandleArchive(str(path))
    assert reopened.get(SCOPE, "O0")["text"] == "title: Dune"
    assert reopened.command_runs(SCOPE) == []
    assert observability_store.ObservabilityStore(str(path)).has_feature(
        observability_store.FEATURE_OFFLOAD_COMMAND_RUNS_V1)
    note_command_run(SCOPE, "O1", run("Book/show_details"))
    archive_step(execute_step(1, "show_details", "title: Dune"), 1, scope=SCOPE,
                 selected_archive=reopened)
    assert [r["alias"] for r in reopened.command_runs(SCOPE)] == ["O1"]


def test_forgetting_a_channel_erases_its_command_runs(store):
    note_command_run(SCOPE, "O0", run("Library/find_book", output={"uid": "b1"}))
    archive_step(execute_step(0, "find_book", "b1"), 0, scope=SCOPE, selected_archive=store)
    observability_store.ObservabilityStore(store.db_path).forget_channel(SCOPE.channel_id)
    assert store.command_runs(SCOPE) == []


class _Signature(dspy.Signature):
    user_query: str = dspy.InputField()
    answer: str = dspy.OutputField()


def test_the_execute_step_holds_its_command_output_for_the_archive(store):
    """The real ReAct loop and compaction hook; only the reasoning call is scripted."""
    host = SimpleNamespace(
        current_turn_key=SCOPE.turn_key,
        observability_channel_id=SCOPE.channel_id,
        observability_experiment_claim={},
        trace_span_stack=[],
    )
    out = FindBook.Output(uid="b1")

    def execute_workflow_query(command: str) -> str:
        """Run one command against the workflow."""
        command_output = CommandOutput(
            command_response=CommandResponse(response="b1  Dune", output=out),
            command_name="Library/find_book",
            command_parameters=FindBook.Input(query="Dune"),
        )
        _hold_command_run(host, command_output, "Library")
        return alias_line("O0") + "b1  Dune"

    agent = fastWorkflowReAct(
        _Signature, tools=[execute_workflow_query], max_iters=3,
        on_step_complete=build_compacting_step(
            host, selected_archive=store, on_step_complete=lambda idx, trajectory: False),
    )
    host.workflow_tool_agent = agent
    agent.react = lambda **kwargs: SimpleNamespace(
        next_thought="find it", next_tool_name="execute_workflow_query",
        next_tool_args={"command": "find_book query=Dune"})
    trajectory = agent.trajectory  # the loop's own, as forward() runs it
    with tracing.host_scope(host):
        agent._run_loop(trajectory, 0, {"user_query": "find Dune"}, 3, 0)

    assert trajectory["observation_0"] == alias_line("O0") + "b1  Dune"
    [stored] = store.command_runs(SCOPE)
    assert (stored["command"], stored["input"], stored["output"]) == (
        "Library/find_book", {"query": "Dune"}, {"uid": "b1"})
