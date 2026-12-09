"""A command typed by its name is matched by name, before the classifier.

The defect this guards: the
CME's intent stage built its exact-name candidate set from the routed commands only, so a command absent from that set
never exact-matched and fell through to the classifier. A command is matched, guarded and walked up by its name: in its
own context, in the root context, from another context through the global scope, and a sibling's command is named after
its owner.

Every test here is integration: a real library copy with a real `RoutingDefinition`, the real
`CommandNamePrediction`. The only double is the classifier, which raises if it is ever consulted: the claim under test
is that a name never reaches it.
"""

import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

import fastworkflow
from fastworkflow.intent import router as intent_router
from fastworkflow._workflows.command_metadata_extraction.intent_detection import (
    MATCHER_LAYER_KNOWN_NAME_FOREIGN_CONTEXT,
    CommandNamePrediction,
)
from fastworkflow.core.command_routing import RoutingRegistry
from fastworkflow.agent.workflow_agent import planner_commands_text
from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext
from tests.test_intent_detection_foreign_context import (
    _refusing_router as refusing_router,
)
from tests.helpers_library_env import LIBRARY, LibraryRunner, _library_workflow
from tests.test_turn_result_capture import (  # noqa: F401 - shared fixture
    initialized_fastworkflow,
)

COUNT_BOOKS = "Library/count_books"
ROOT_COMMAND = "library_hours"
FREE_TEXT = "library_hours when is the Central branch open on Saturday"


@pytest.fixture
def name_match_env(tmp_path, initialized_fastworkflow, monkeypatch):
    """A library copy with Library/count_books, Book/loan_report and the root command library_hours (all execution
    commands; the example's own files).

    The startup command leaves the workflow in Library, the context the live agent was in.
    The classifier is replaced by a double that raises if consulted (see `refusing_router`).
    """
    own = ("_commands/Library/count_books.py", "_commands/Book/loan_report.py")
    folder = _library_workflow(
        tmp_path, extra_commands=own,
        command_texts={rel: Path(LIBRARY, rel).read_text(encoding="utf-8") for rel in own},
    )
    RoutingRegistry.clear_registry()
    RoutingRegistry.get_definition(folder, load_cached=False)
    wf = fastworkflow.Workflow.create(folder, workflow_id_str=f"pn_{uuid.uuid4().hex[:8]}")
    ctx = WorkflowExecutionContext(run_as_agent=True)
    ctx.bind_app_workflow(wf)
    ctx.push_active_workflow(wf)
    LibraryRunner(wf)(ctx, "startup")
    yield SimpleNamespace(ctx=ctx, wf=wf, folder=folder)
    ctx.pop_active_workflow()
    RoutingRegistry.clear_registry()


@pytest.fixture
def classifier_consulted(name_match_env, monkeypatch):
    """Route every classifier consultation to a double that records it and raises."""
    consulted: list[str] = []
    monkeypatch.setattr(intent_router, "CommandRouter", refusing_router(consulted))
    return consulted


@pytest.fixture
def predictor(name_match_env):
    return CommandNamePrediction(name_match_env.ctx._cme_workflow)


def _predict(predictor, utterance: str):
    """The intent loop's decision for *utterance* from where the workflow stands, and the span facts."""
    output = predictor.predict(utterance)
    return output, predictor.trace


def _stand_in_the_root(name_match_env):
    """The root ('*') context: the workflow has no current record, so only the global scope is on the path."""
    name_match_env.wf.record = None


# ---------------------------------------------------------------------------
# The exact-name layer
# ---------------------------------------------------------------------------

def test_a_command_is_matched_by_name_in_its_own_context(predictor, classifier_consulted):
    output, trace = _predict(predictor, "count_books query=Jane Austen")

    assert output.command == COUNT_BOOKS
    assert output.kind != "core"
    assert trace["matcher_layer"] == "exact_prefix"
    assert classifier_consulted == []


def test_a_root_command_is_matched_by_name_in_the_root_context(name_match_env, predictor, classifier_consulted):
    _stand_in_the_root(name_match_env)
    output, trace = _predict(predictor, f"{ROOT_COMMAND} branch=Central")

    assert output.command == ROOT_COMMAND and output.context == "*"
    assert trace["matcher_layer"] == "exact_prefix"
    assert classifier_consulted == []


def test_free_text_after_a_root_command_name_still_matches_the_name(name_match_env, predictor, classifier_consulted):
    """The name, then the request in free words, no key=value."""
    _stand_in_the_root(name_match_env)
    output, trace = _predict(predictor, FREE_TEXT)

    assert output.command == ROOT_COMMAND
    assert trace["matcher_layer"] == "exact_prefix"
    assert classifier_consulted == []


# ---------------------------------------------------------------------------
# The foreign-context guard: a command owned elsewhere is named, not guessed
# ---------------------------------------------------------------------------

def test_a_root_command_typed_in_another_context_is_found_in_the_global_scope(predictor, classifier_consulted):
    """The global scope is on every lookup path (asked last), so the root command is not foreign to Library: it is
    decided by name, in the scope it lives in, with no climb and no classifier."""
    output, trace = _predict(predictor, FREE_TEXT)

    assert output.command == ROOT_COMMAND
    assert (output.context, output.decided_by) == ("*", "exact_name")
    assert trace["matcher_layer"] == "exact_prefix"
    assert classifier_consulted == []


def test_a_sibling_command_is_named_after_its_owner(predictor, classifier_consulted):
    output, trace = _predict(predictor, "loan_report Dune")

    assert output.command is None and output.decided_by == "foreign_name"
    assert trace["matcher_layer"] == MATCHER_LAYER_KNOWN_NAME_FOREIGN_CONTEXT
    assert "Book" in trace["known_name_owner_contexts"]
    assert "Library" not in trace["known_name_owner_contexts"]
    assert "loan_report" in output.hint
    assert classifier_consulted == []


def test_a_routed_command_still_resolves_by_name_in_its_context(predictor, classifier_consulted):
    output, trace = _predict(predictor, "find_book query=Dune")

    assert output.command == "Library/find_book"
    assert trace["matcher_layer"] == "exact_prefix"
    assert classifier_consulted == []


def test_a_routed_command_typed_in_the_root_is_still_foreign(name_match_env, predictor, classifier_consulted):
    _stand_in_the_root(name_match_env)
    output, trace = _predict(predictor, "find_book query=Dune")

    assert output.command is None
    assert trace["known_name_owner_contexts"] == ["Library"]
    assert classifier_consulted == []


def test_a_library_command_is_named_on_the_listing_by_the_name_a_step_calls_it_by(name_match_env):
    assert "- count_books\n" in planner_commands_text(name_match_env.wf)
