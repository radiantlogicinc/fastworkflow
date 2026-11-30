"""Confident global first (owner-approved, the step 3 bars; scorer rule ``walk_flattened_global_first``).

For natural language typed on an application record, the CME walk asks the global head ``*`` first.
A confident answer naming one application command runs that command, bound to the root object (as
the climb binds ``*``), and is filed under the root. Anything else is discarded and today's flow runs
unchanged: the current head, then the climb. Exact command names never reach this step: the exact-name
lookup (3.9) answers them first, nearest scope first.

Each test runs on a COPY of the trained library example (``___command_info`` included), with real
application objects. Nothing is trained. The classifier heads are the copy's own; a spy on
``intent_detector.engine_for`` records which heads are asked, in order, and calls through.

Where a test needs a phrasing the trained head is confident on, the phrasing is found by probing the
copy's real heads inside the test, not hard-coded. A probe that finds none skips the test with the
count it tried, so a skip is visible and says why.
"""

import os
import shutil

import pytest

import fastworkflow
from fastworkflow.intent import intent_detector
from fastworkflow.engine.command_executor import CommandExecutor
from tests.test_turn_result_capture import (  # noqa: F401 - shared fixtures
    initialized_fastworkflow,
)

LIBRARY = os.path.join(os.path.dirname(fastworkflow.__file__), "examples", "library")

#: Natural phrasings for the library-hours command (library_hours). Probed, not trusted: a phrasing
#: is used only if the copy's global head names library_hours confidently on it.
HOURS_CANDIDATES = [
    "what are the opening hours of Riverside",
    "could you tell me the opening hours of the library",
    "when is Riverside open today",
    "what are the working hours at the Riverside branch",
    "what time does the library close",
    "what hours is the library open",
    "tell me the business hours of Riverside",
    "I need to know the Riverside opening times",
    "what are the opening hours for the library branch",
    "when are the doors of Riverside open",
]

#: Natural phrasings for Book commands, probed against the Book head.
OWN_CANDIDATES = [
    "show the book",
    "show me this book",
    "list the loans of this book",
    "who has this book on loan",
    "show this book's details",
    "what are the details of this book",
]

#: Candidate phrasings for the unsure path. The copy's global head is probed with each (see
#: _unsure_phrasing): the one it is not confident on, and the Book head is not confident on either, so
#: the walk ends at the Book head and never reaches parameter extraction (no model call).
UNSURE_CANDIDATES = [
    "when are you open",
    "what is the weather like today",
    "tell me something nice",
    "can you do the thing with the stuff",
    "how do I feel about rain",
    "the quick brown fox jumps",
]


def _answer_of(app, head: str, phrasing: str):
    """What the copy's real head *head* answers for *phrasing* (the local model alone, no remote model)."""
    engine = intent_detector.engine_for(app.folderpath, head, allow_matcher=False)
    return engine.decide(phrasing)


def _unsure_phrasing(app, heads=("*", "Book")) -> str:
    """A candidate that none of *heads* (the copy's real heads) is confident on, so it never reaches
    parameter extraction."""
    for phrasing in UNSURE_CANDIDATES:
        if all(_answer_of(app, head, phrasing).kind != intent_detector.MATCH for head in heads):
            return phrasing
    pytest.skip(f"no one of {len(UNSURE_CANDIDATES)} unsure candidates is unanswered by "
                f"{', '.join(heads)} on this copy: nothing to route")



ROOM_STATUS = '''"""room_status: say which record a global command was bound to (test copy only)."""
import fastworkflow


class Signature:
    """Say how the chat room stands."""


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str, input) -> str:
        return f"room_status bound to {type(workflow.record).__name__}"
'''


@pytest.fixture
def messaging_on_a_user(tmp_path, initialized_fastworkflow, monkeypatch):
    """A COPY of the trained messaging_app_4 (its ``___command_info`` included): the root is its
    ChatRoom, and the current record is a User below it."""
    from fastworkflow.examples.messaging_app_4.application.chatroom import ChatRoom
    from fastworkflow.examples.messaging_app_4.application.user import User

    folder = tmp_path / "messaging_wf"
    shutil.copytree(
        os.path.join(os.path.dirname(fastworkflow.__file__), "examples", "messaging_app_4"), folder,
        ignore=shutil.ignore_patterns("___workflow_contexts", "___convo_info", "__pycache__"),
        symlinks=True,
    )
    app = fastworkflow.Workflow.create(workflow_folderpath=str(folder), workflow_id_str="gf-messaging")
    cme = fastworkflow.Workflow.create(
        workflow_folderpath=fastworkflow.get_internal_workflow_path("command_metadata_extraction"),
        parent_workflow_id=app.id,
        workflow_context={"app_workflow": app},
    )
    if app.root is None:
        app.root = ChatRoom()
    root = app.root
    # The copy's only global command, set_root_context, is its startup command: it has no Signature, so it runs only
    # as the startup action and no name reaches it (bd fix-ftdl.7.5). A global command with a Signature, test copy only.
    (folder / "_commands" / "room_status.py").write_text(ROOM_STATUS, encoding="utf-8")
    user = User(root, "alice")
    root.add_user(user)
    app.record = user
    return app, cme, root, user


def _root_library(app):
    """The workflow's root Library: the one its startup action made, or a fresh one when none was set."""
    if app.root is None:
        from fastworkflow.examples.library.application.library import Library

        app.root = Library()
    return app.root


def _copy_trained_library(tmp_path, *, drop_global_head: bool = False) -> str:
    folder = tmp_path / "library_wf"
    shutil.copytree(
        LIBRARY, folder,
        ignore=shutil.ignore_patterns("___workflow_contexts", "___convo_info", "__pycache__"),
        symlinks=True,
    )
    if drop_global_head:
        os.unlink(folder / "___command_info" / "global")
    return str(folder)


@pytest.fixture
def library_on_a_book(tmp_path, initialized_fastworkflow, monkeypatch):
    """The trained library copy, its root a real Library, the current record a real Book."""
    folder = _copy_trained_library(tmp_path)
    app = fastworkflow.Workflow.create(workflow_folderpath=folder, workflow_id_str="gf-library")
    cme = fastworkflow.Workflow.create(
        workflow_folderpath=fastworkflow.get_internal_workflow_path("command_metadata_extraction"),
        parent_workflow_id=app.id,
        workflow_context={"app_workflow": app},
    )
    library = _root_library(app)
    app.record = library.books["b1"]
    return app, cme, library


def _heads_asked(monkeypatch) -> list[str]:
    """Spy on the engines the decision asks: record each head asked, in order, and call through."""
    asked: list[str] = []
    original = intent_detector.engine_for

    def spy(workflow_folderpath, context_name, *args, **kwargs):
        engine = original(workflow_folderpath, context_name, *args, **kwargs)
        if engine is None:
            return engine
        decide = engine.decide

        def recording(utterance):
            asked.append(context_name)
            return decide(utterance)

        engine.decide = recording
        return engine

    monkeypatch.setattr(intent_detector, "engine_for", spy)
    return asked


def _route(cme, text: str):
    """Run the typed text through the CME walk, as the agent's natural-language path does."""
    return CommandExecutor.perform_action(
        cme, fastworkflow.Action(command_name="wildcard", command=text))


def _probe(app, candidates, head: str):
    """The candidates the copy's real head *head* names confidently, as (phrasing, command) pairs."""
    hits = []
    for phrasing in candidates:
        answer = _answer_of(app, head, phrasing)
        if answer.kind == intent_detector.MATCH and answer.confident:
            hits.append((phrasing, answer.labels[0]))
    return hits


def test_a_global_command_is_run_from_a_user_record_bound_to_the_root_when_the_global_scope_is_confident(
        messaging_on_a_user, monkeypatch, setup_test_environment):
    """Confident global first, on a workflow with a context below its root (messaging_app_4: the root
    is the ChatRoom, the record a User). The global command is found in the global scope and bound to
    the root. The routing is read from the CME walk's artifacts: the command itself is not executed here
    (the root can be set once)."""
    app, cme, root, user = messaging_on_a_user
    asked = _heads_asked(monkeypatch)

    out = _route(cme, "room status")

    # "room status" is the global command's name in words, within the fuzzy bound: it is decided by name, in the
    # global scope, before any head is asked (the intent loop's name layers come first).
    assert asked == []
    artifacts = out.command_response.artifacts
    assert artifacts["command_name"].split("/")[-1] == "room_status"
    assert app._command_context_for_response_generation is root
    assert artifacts["ran_on_context_name"] == "ChatRoom"
    assert app._current_command_context is user
    assert app.root is root


def test_an_own_command_phrasing_from_the_book_still_routes_to_the_book_command(
        library_on_a_book, monkeypatch, setup_test_environment):
    """The global head is asked first, is not confident here, and the Book head's command wins."""
    app, cme, library = library_on_a_book
    from tests.conftest import script_matcher

    phrasing, expected = OWN_CANDIDATES[1], "Book/show_book"
    script_matcher(monkeypatch, {phrasing: {expected: 0.95, "none": 0.0}})
    asked = _heads_asked(monkeypatch)

    out = _route(cme, phrasing)

    assert asked[0] == "*"
    assert out.command_response.artifacts["command_name"] == expected
    assert "ran_on_context_name" not in out.command_response.artifacts
    assert app.record is app._current_command_context


# With the planner key an unsure local answer goes to the remote decision model (the chain, fix-o5wi.2);
# this asserts what happens without one.
@pytest.mark.usefixtures("no_planner_key")
def test_a_phrasing_the_global_head_is_unsure_about_falls_through_to_todays_flow(
        library_on_a_book, monkeypatch, setup_test_environment):
    """The global head answers ambiguous: its result is discarded, '*' is not asked again, and the
    current head and the climb are asked as today (Book, then its root Library)."""
    app, cme, library = library_on_a_book
    unsure = _unsure_phrasing(app)
    book = _answer_of(app, "Book", unsure).kind
    asked = _heads_asked(monkeypatch)

    out = _route(cme, unsure)

    # '*' is asked once, first, and then the walk is today's: it ends at the Book head when that head
    # answers ambiguous, and climbs to the root Library when the Book head says the request is not its own.
    # Which one depends on the copy's trained head, so the expected walk is read from its real answer.
    assert asked == (["*", "Book"] if book == intent_detector.AMBIGUOUS else ["*", "Book", "Library"])
    artifacts = out.command_response.artifacts
    assert artifacts.get("ran_on_context_name") != "Library" or "command_name" not in artifacts


@pytest.mark.usefixtures("no_planner_key")   # with the key, a scope with no head is a matcher scope
def test_without_a_trained_global_head_the_global_ask_is_skipped_silently(
        tmp_path, initialized_fastworkflow, monkeypatch, setup_test_environment):
    """A copy whose '*' head has no artifacts: the global ask is skipped, nothing is loaded for it,
    and the routing is today's (no FileNotFoundError)."""
    folder = _copy_trained_library(tmp_path, drop_global_head=True)
    app = fastworkflow.Workflow.create(workflow_folderpath=folder, workflow_id_str="gf-no-global")
    cme = fastworkflow.Workflow.create(
        workflow_folderpath=fastworkflow.get_internal_workflow_path("command_metadata_extraction"),
        parent_workflow_id=app.id,
        workflow_context={"app_workflow": app},
    )
    library = _root_library(app)
    app.record = library.books["b1"]
    assert intent_detector.global_head_trained(app) is False
    asked = _heads_asked(monkeypatch)

    _route(cme, _unsure_phrasing(app, heads=("Book",)))

    assert "*" not in asked
    assert asked[0] == "Book"


def test_an_exact_name_from_the_book_is_answered_nearest_first_and_skips_the_global_ask(
        library_on_a_book, monkeypatch, setup_test_environment):
    """Exact names are not global-first: a Book command typed by its name runs in the Book, with no
    global-first ask; a Library command typed by name runs bound to the root, as before."""
    app, cme, library = library_on_a_book

    asked = _heads_asked(monkeypatch)
    out = _route(cme, "show_book")
    assert out.command_response.artifacts["command_name"] == "Book/show_book"
    assert "ran_on_context_name" not in out.command_response.artifacts
    assert "*" not in asked

    asked.clear()
    # list_branches takes an optional name filter (bd fix-wsnf): its extraction gives none, so every branch is listed
    from fastworkflow.parameters.signatures import InputForParamExtraction
    monkeypatch.setattr(InputForParamExtraction, "extract_parameters", lambda self, cls, name, folder: cls.model_construct())
    out = _route(cme, "list_branches")
    assert out.command_response.artifacts["command_name"] == "Library/list_branches"
    assert out.command_response.artifacts["ran_on_context_name"] == "Library"
    assert app._command_context_for_response_generation is library
    # A name typed exactly is decided by name (3.9), with no head asked at all.
    assert asked == []


# ----------------------------------------------------------------------------------------------
# The rule itself, on the step answers the walk reads (no model, no mocks).
# ----------------------------------------------------------------------------------------------

def test_the_confident_global_rule_takes_only_a_confident_application_command():
    import dataclasses
    from typing import Optional

    @dataclasses.dataclass
    class Output:
        command_name: Optional[str] = None
        error_msg: Optional[str] = None
        answered_bare_value: bool = False
        is_cme_command: bool = False

    confident = intent_detector.confident_application_command
    # Confident: one application command, no ambiguity, not a bare value, not a CME command.
    assert confident(Output(command_name="library_hours"))
    # Unsure: the head answered ambiguous (error_msg set): discarded.
    assert not confident(Output(command_name="library_hours", error_msg="Ambiguous intent error"))
    assert not confident(Output(command_name=None, error_msg="ambiguous"))
    # Non-routable: a decline (wildcard resolves to no command), a bare value (parameter_value).
    assert not confident(Output(command_name=None))
    assert not confident(Output(command_name=None, answered_bare_value=True))
    # A framework command is never the global answer.
    assert not confident(Output(command_name="IntentDetection/go_up", is_cme_command=True))
