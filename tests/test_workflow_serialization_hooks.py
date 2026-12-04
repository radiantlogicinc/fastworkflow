"""Round-trip the bundled workflows through their serialization hooks.

Each workflow is driven by its own commands until it holds a live command
context, projected with ``project_command_contexts``, and restored into a
*different* ``Workflow``. Nothing here calls a ``Context`` hook directly: what
is under test is that the framework's projection and its restore agree, and in
particular that the current context comes back as a node *inside* the restored
anchor rather than as an equal copy of one.
"""

from __future__ import annotations

import logging
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest

import fastworkflow
from fastworkflow.session import serialization_hooks
from fastworkflow.core.command_routing import RoutingRegistry
from fastworkflow.session.serialization_hooks import ProjectionOutcome
from fastworkflow.session.state_serialization import validate_state
from fastworkflow.utils.logging import logger

EXAMPLES = Path(fastworkflow.__file__).parent / "examples"
TESTS = Path(__file__).parent


@pytest.fixture
def initialized_fastworkflow(tmp_path):
    fastworkflow.init({"FASTWORKFLOW_STATE_ROOT": str(tmp_path / "workflow_contexts")})
    RoutingRegistry.clear_registry()
    serialization_hooks.reset_warnings()
    yield
    RoutingRegistry.clear_registry()
    serialization_hooks.reset_warnings()


@pytest.fixture
def todo_list_json_preserved():
    """Undo the writes create_todo_list makes to the workflow's own JSON file."""
    filepath = TESTS / "todo_list_workflow" / "application" / "todo_list.json"
    original = filepath.read_text()
    yield
    filepath.write_text(original)


def make_workflow(folderpath: Path) -> fastworkflow.Workflow:
    """A workflow with an id of its own, so that "fresh" really is a new object.

    Given no id, Workflow.create derives one from the folder name and hands back
    the live instance already registered under it — which would be the very
    workflow a restore is supposed to be independent of.
    """
    return fastworkflow.Workflow.create(
        str(folderpath), workflow_id_str=f"hooks-{uuid.uuid4().hex}"
    )


def run_command(workflow: fastworkflow.Workflow, command_name: str, command: str, **parameters):
    """Run one of the workflow's own commands, dispatching as perform_action does.

    Not perform_action itself: parameters are supplied here already valid, so
    parameter extraction (and the validation hook that runs in it, which
    messaging_app_4's set_current_user uses for its fuzzy user lookup) is not
    what these tests exercise. The response generator gets the three arguments
    of its one signature: the filled Input, or None for a command with no Input.
    """
    routing = RoutingRegistry.get_definition(workflow.folderpath)
    generator = routing.get_command_class(
        command_name, fastworkflow.ModuleType.RESPONSE_GENERATION_INFERENCE
    )()
    parameters_class = routing.get_command_class(
        command_name, fastworkflow.ModuleType.COMMAND_PARAMETERS_CLASS
    )

    workflow._command_context_for_response_generation = workflow._current_command_context
    if parameters_class is None:
        return generator(workflow, command, None)
    # Checked field by field, as a binding is (bound_fields: no model validators, so a validator's lookup does
    # not rewrite a value the test set): the Input is what the response generator receives.
    from fastworkflow.parameters.input_validation import bound_fields

    filled = parameters_class.model_construct(**bound_fields(parameters_class, parameters))
    return generator(workflow, command, filled)


def project(workflow: fastworkflow.Workflow):
    """Project the workflow's contexts and check the record is durable-safe."""
    projection = serialization_hooks.project_command_contexts(workflow)
    assert projection.outcome is ProjectionOutcome.SERIALIZABLE, projection.reason
    assert projection.is_checkpointable

    record = projection.as_record()
    validate_state({"context": record})
    return projection, record


@contextmanager
def captured_warnings():
    """Collect WARNING records from the fastWorkflow logger.

    caplog cannot see them: that logger sets propagate=False, so its records
    never reach the root handler pytest installs.
    """
    records: list[logging.LogRecord] = []

    class Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = Collector(level=logging.WARNING)
    logger.addHandler(handler)
    try:
        yield records
    finally:
        logger.removeHandler(handler)


# ---------------------------------------------------------------------------
# simple_workflow_template — root is a cyclic, identity-keyed WorkItem tree
# ---------------------------------------------------------------------------

def test_simple_workflow_template_round_trip(initialized_fastworkflow):
    folderpath = EXAMPLES / "simple_workflow_template"
    workflow = make_workflow(folderpath)

    run_command(workflow, "startup", "startup")
    run_command(workflow, "WorkItem/add_child_workitem", "add bug b1",
                workitem_type="Bug", id="b1")
    run_command(workflow, "WorkItem/go_to_workitem", "go to the task",
                path="/Story[index=0]/Task[index=0]")
    run_command(workflow, "WorkItem/mark_as_complete", "done", is_complete=True)
    run_command(workflow, "WorkItem/go_to_workitem", "go to bug b1", path="/Bug[id=b1]")

    live_root = workflow.root
    assert workflow._current_command_context is not live_root

    projection, record = project(workflow)
    assert projection.anchor_is_root
    assert projection.current_locator == "/Bug[id=b1]"
    assert projection.response_locator == "/Story[index=0]/Task[index=0]"

    restored = make_workflow(folderpath)
    assert serialization_hooks.restore_command_contexts(restored, record)

    root = restored.root
    assert root is not live_root
    assert root.get_absolute_path() == "/"
    assert [child.type for child in root._children] == ["Story", "Bug"]

    story = root.get_workitem("/Story[index=0]")
    task = root.get_workitem("/Story[index=0]/Task[index=0]")
    bug = root.get_workitem("/Bug[id=b1]")

    # Identity, not equality: the slots must be nodes of the restored tree.
    assert restored._current_command_context is bug
    assert restored._command_context_for_response_generation is task

    # The links a JSON snapshot cannot carry.
    assert bug.parent is root
    assert task.parent is story
    assert story.parent is root
    assert root.index_of(story) == 0
    assert root.index_of(bug) == 1
    assert story.index_of(task) == 0

    # The schema is shared by the whole tree, not copied per node.
    assert story._workflow_schema is root._workflow_schema
    assert task._workflow_schema is root._workflow_schema

    # min_cardinality children are restored, not re-created on top of the snapshot.
    assert root.get_child_count("Story") == 1
    assert story.get_child_count("Task") == 1

    assert bug.id == "b1"
    assert task.is_complete is True
    assert story.is_complete is True
    assert root.is_complete is False
    assert bug.is_complete is False


def test_simple_workflow_template_survives_data_and_new_children(initialized_fastworkflow):
    """Application state added after startup has to come back too."""
    folderpath = EXAMPLES / "simple_workflow_template"
    workflow = make_workflow(folderpath)

    run_command(workflow, "startup", "startup")
    run_command(workflow, "WorkItem/go_to_workitem", "go to the story",
                path="/Story[index=0]")
    run_command(workflow, "WorkItem/add_child_workitem", "add task t9",
                workitem_type="Task", id="t9")
    workflow._current_command_context["notes"] = "carried across the round trip"

    _, record = project(workflow)

    restored = make_workflow(folderpath)
    assert serialization_hooks.restore_command_contexts(restored, record)

    story = restored.root.get_workitem("/Story[index=0]")
    assert [child.id for child in story._children] == [None, "t9"]
    assert story["notes"] == "carried across the round trip"


# ---------------------------------------------------------------------------
# todo_list_workflow — root is a TodoListManager, current descends into it
# ---------------------------------------------------------------------------

def test_todo_list_workflow_round_trip(initialized_fastworkflow, todo_list_json_preserved):
    folderpath = TESTS / "todo_list_workflow"
    workflow = make_workflow(folderpath)

    run_command(workflow, "startup", "startup")
    run_command(workflow, "TodoListManager/create_todo_list", "new list chores",
                description="chores")
    run_command(workflow, "TodoList/add_child_todolist", "add kitchen",
                description="kitchen", assign_to="Sam", is_complete=False)
    run_command(workflow, "TodoList/add_child_todoitem", "add laundry",
                description="laundry", assign_to="Sam", is_complete=False)

    live_root = workflow.root
    assert workflow._current_command_context is not live_root

    projection, record = project(workflow)
    assert projection.anchor_is_root
    assert projection.current_locator == "2/1/1"
    assert projection.response_locator == "2/1"

    restored = make_workflow(folderpath)
    assert serialization_hooks.restore_command_contexts(restored, record)

    manager = restored.root
    assert manager is not live_root
    assert {id_: lst.description for id_, lst in manager.lists.items()} == {
        1: "groceries",
        2: "chores",
    }

    chores = manager.get_todo_list(2)
    kitchen = chores.get_child_by_id(1)
    laundry = kitchen.get_child_by_id(1)

    # Identity, not equality: the slots must be nodes of the restored hierarchy.
    assert restored._current_command_context is laundry
    assert restored._command_context_for_response_generation is kitchen

    assert laundry.parent is kitchen
    assert kitchen.parent is chores
    assert chores.parent is manager
    assert laundry.description == "laundry"
    assert laundry.assign_to == "Sam"


def test_todo_list_workflow_restore_ignores_the_json_file(
    initialized_fastworkflow, todo_list_json_preserved
):
    """The snapshot wins over the file, which lags every unsaved mutation."""
    folderpath = TESTS / "todo_list_workflow"
    workflow = make_workflow(folderpath)

    run_command(workflow, "startup", "startup")
    run_command(workflow, "TodoListManager/create_todo_list", "new list chores",
                description="chores")
    # add_child_todoitem does not save, so this item exists only in memory.
    run_command(workflow, "TodoList/add_child_todoitem", "add laundry",
                description="laundry", assign_to="Sam", is_complete=False)

    _, record = project(workflow)

    restored = make_workflow(folderpath)
    assert serialization_hooks.restore_command_contexts(restored, record)

    chores = restored.root.get_todo_list(2)
    assert [child.description for child in chores.children] == ["laundry"]


# ---------------------------------------------------------------------------
# messaging_app_4 — root is a ChatRoom, current moves to one of its users
# ---------------------------------------------------------------------------

def test_messaging_app_4_round_trip(initialized_fastworkflow):
    folderpath = EXAMPLES / "messaging_app_4"
    workflow = make_workflow(folderpath)

    # set_current_user's fuzzy user lookup is its validation hook now, not a db_lookup key on the field (fix-3rsq.one-hook)
    signature = RoutingRegistry.get_definition(workflow.folderpath).get_command_class(
        "ChatRoom/set_current_user", fastworkflow.ModuleType.INPUT_FOR_PARAM_EXTRACTION_CLASS)
    extra = signature.Input.model_fields["user_name"].json_schema_extra or {}
    assert "db_lookup" not in extra
    assert not hasattr(signature, "validate_extracted_parameters")
    assert signature.Input.__pydantic_decorators__.model_validators   # the Input's validator (spec 3.1)

    run_command(workflow, "set_root_context", "start the chat room")
    run_command(workflow, "ChatRoom/add_user", "add Alice",
                user_name="Alice", is_premium_user=False)
    run_command(workflow, "ChatRoom/add_user", "add Bob Smith",
                user_name="Bob Smith", is_premium_user=True)
    run_command(workflow, "ChatRoom/set_current_user", "Bob Smith is the current user",
                user_name="Bob Smith")

    live_root = workflow.root
    assert workflow._current_command_context is not live_root

    projection, record = project(workflow)
    assert projection.anchor_is_root
    assert projection.current_locator == "Bob Smith"
    assert projection.response_locator == serialization_hooks.ANCHOR_LOCATOR

    restored = make_workflow(folderpath)
    assert serialization_hooks.restore_command_contexts(restored, record)

    chatroom = restored.root
    assert chatroom is not live_root
    assert chatroom.list_users() == ["Alice", "Bob Smith"]

    bob = restored._current_command_context
    # Identity, not equality: current, the room's members and its current_user
    # all have to be the same object.
    assert bob is chatroom.users[1]
    assert chatroom.current_user is bob
    assert bob.chatroom is chatroom
    assert restored._command_context_for_response_generation is chatroom

    # The subclass decides which commands the context exposes, so it must survive.
    assert type(bob).__name__ == "PremiumUser"
    assert type(chatroom.users[0]).__name__ == "User"


# ---------------------------------------------------------------------------
# messaging_app_2 — root is a User and current never leaves it
# ---------------------------------------------------------------------------

def test_messaging_app_2_round_trip(initialized_fastworkflow):
    folderpath = EXAMPLES / "messaging_app_2"
    workflow = make_workflow(folderpath)

    run_command(workflow, "initialize_user", "login as Carol", name="Carol")
    run_command(workflow, "User/send_message", "message jane",
                to="jane.doe@xyz.edu", message="hello there")

    live_root = workflow.root
    assert workflow._current_command_context is live_root

    projection, record = project(workflow)
    assert projection.anchor_is_root
    assert projection.current_locator == serialization_hooks.ANCHOR_LOCATOR
    assert projection.response_locator == serialization_hooks.ANCHOR_LOCATOR

    restored = make_workflow(folderpath)
    assert serialization_hooks.restore_command_contexts(restored, record)

    user = restored.root
    assert user is not live_root
    assert user.name == "Carol"
    assert restored._current_command_context is user
    assert restored.record is user


# ---------------------------------------------------------------------------
# messaging_app_3 — no root at all; the current context is the anchor
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "is_premium_user, expected_context",
    [(False, "User"), (True, "PremiumUser")],
)
def test_messaging_app_3_round_trip(initialized_fastworkflow, is_premium_user, expected_context):
    folderpath = EXAMPLES / "messaging_app_3"
    workflow = make_workflow(folderpath)

    run_command(workflow, "initialize_user", "login as Dave",
                name="Dave", is_premium_user=is_premium_user)
    # PremiumUser inherits this command, so it stays qualified under User.
    run_command(workflow, "User/send_message", "message jane",
                to="jane.doe@xyz.edu", message="hello there")

    live_current = workflow._current_command_context
    assert workflow.root is None

    projection, record = project(workflow)
    assert projection.anchor_is_root is False
    assert projection.context_name == expected_context
    assert projection.current_locator == serialization_hooks.ANCHOR_LOCATOR

    restored = make_workflow(folderpath)
    assert serialization_hooks.restore_command_contexts(restored, record)

    user = restored._current_command_context
    assert user is not live_current
    assert user.name == "Dave"
    assert type(user).__name__ == expected_context
    # A workflow that only ever set a current context must not acquire a root.
    assert restored.root is None


# ---------------------------------------------------------------------------
# The trichotomy: an absent hook is not the same as a declared no-op
# ---------------------------------------------------------------------------

class Widget:
    """Anchor whose context class never implemented get_state."""


class Gadget:
    """Anchor whose context class declared its state ephemeral."""


NO_HOOK_CONTEXT = '''
class Context:
    pass
'''

EPHEMERAL_CONTEXT = '''
import fastworkflow


class Context:
    state_version = 1

    @classmethod
    def get_state(cls, record):
        return fastworkflow.EPHEMERAL
'''

POKE_COMMAND = '''
import fastworkflow


class ResponseGenerator:
    def __call__(self, workflow, command, input) -> fastworkflow.CommandResponse:
        return fastworkflow.CommandResponse(response="poked")
'''


def write_scratch_workflow(tmp_path: Path) -> Path:
    """A workflow whose two contexts sit on opposite sides of the trichotomy.

    Written here rather than copied from a bundled workflow so that no trained
    ___command_info comes with it; nothing in it is ever trained or routed
    through intent detection.
    """
    folderpath = tmp_path / "scratch_workflow"
    commands = folderpath / "_commands"
    for context_name, context_body in (("Widget", NO_HOOK_CONTEXT),
                                       ("Gadget", EPHEMERAL_CONTEXT)):
        context_folder = commands / context_name
        context_folder.mkdir(parents=True)
        (context_folder / f"_{context_name}.py").write_text(context_body)
        (context_folder / "poke.py").write_text(POKE_COMMAND)
    return folderpath


def test_context_without_get_state_pins_and_warns_once(initialized_fastworkflow, tmp_path):
    workflow = make_workflow(write_scratch_workflow(tmp_path))
    workflow.root = Widget()

    projection = serialization_hooks.project_command_contexts(workflow)
    assert projection.outcome is ProjectionOutcome.HOOK_ABSENT
    assert not projection.is_checkpointable
    assert projection.context_name == "Widget"

    with captured_warnings() as records:
        serialization_hooks.warn_if_pinned(workflow, projection)
        serialization_hooks.warn_if_pinned(workflow, projection)

    assert len(records) == 1
    message = records[0].getMessage()
    assert "Widget" in message
    assert "fastworkflow.EPHEMERAL" in message


@pytest.mark.parametrize("outcome", [ProjectionOutcome.LOCATOR_MISSING, ProjectionOutcome.LOCATOR_UNSTABLE])
def test_a_locator_pin_advises_the_locator_pair_not_ephemeral(initialized_fastworkflow, tmp_path, outcome):
    """The root has get_state; what it lacks is a working get_locator/find_by_locator pair. Returning EPHEMERAL would
    leave a savable root unsaved, so the warning does not advise it."""
    workflow = make_workflow(write_scratch_workflow(tmp_path))
    projection = serialization_hooks._pinned(outcome, "Widget", "the current context is not the anchor")

    with captured_warnings() as records:
        serialization_hooks.warn_if_pinned(workflow, projection)

    assert len(records) == 1
    message = records[0].getMessage()
    assert "Add or fix get_locator/find_by_locator in _commands/Widget/_Widget.py" in message
    assert "EPHEMERAL" not in message and "get_state" not in message


def test_context_declaring_ephemeral_pins_without_warning(initialized_fastworkflow, tmp_path):
    workflow = make_workflow(write_scratch_workflow(tmp_path))
    workflow.root = Gadget()

    projection = serialization_hooks.project_command_contexts(workflow)
    assert projection.outcome is ProjectionOutcome.DECLARED_EPHEMERAL
    assert not projection.is_checkpointable
    assert projection.context_name == "Gadget"

    with captured_warnings() as records:
        serialization_hooks.warn_if_pinned(workflow, projection)

    assert records == []

    # Nothing was projected, so nothing is restored — silently, by design.
    restored = make_workflow(workflow.folderpath)
    assert serialization_hooks.restore_command_contexts(restored, projection.as_record()) is False
    assert restored.root is None


# ---------------------------------------------------------------------------
# bd fix-ftdl.7.17: hooks come in pairs; a class no object can be needs no hook; a declared choice is not warned
# ---------------------------------------------------------------------------

class Gizmo:
    """Anchor whose context class saves state but cannot rebuild it."""


SAVES_BUT_CANNOT_REBUILD = '''
class Context:
    @classmethod
    def get_state(cls, record):
        return {"saved": True}
'''

NOT_OCCUPIABLE = '''
class Context:
    """A base no object ever is."""
    occupiable = False
'''


def _library_copy(tmp_path: Path, context_edits: dict[str, str]) -> Path:
    """A copy of the library example with *context_edits* appended to the named context class files (the methods are
    written at class level, four spaces in)."""
    import shutil

    folder = tmp_path / "library_hooks"
    shutil.copytree(EXAMPLES / "library", folder, ignore=shutil.ignore_patterns(
        "___command_info", "___workflow_contexts", "___convo_info", "__pycache__"), symlinks=True)
    for context, text in context_edits.items():
        path = folder / "_commands" / context / f"_{context}.py"
        path.write_text(path.read_text() + text)
    return folder


def test_a_saved_state_that_nothing_can_rebuild_pins_and_names_the_missing_hook(initialized_fastworkflow, tmp_path):
    # It used to be saved, then fail at restore with a misnamed UnsupportedStateVersion, losing the conversation.
    folderpath = write_scratch_workflow(tmp_path)
    folder = folderpath / "_commands" / "Gizmo"
    folder.mkdir()
    (folder / "_Gizmo.py").write_text(SAVES_BUT_CANNOT_REBUILD)
    (folder / "poke.py").write_text(POKE_COMMAND)
    workflow = make_workflow(folderpath)
    workflow.root = Gizmo()

    projection = serialization_hooks.project_command_contexts(workflow)
    assert projection.outcome is ProjectionOutcome.HOOK_ABSENT
    assert not projection.is_checkpointable
    assert projection.reason == "context class 'Gizmo' has get_state but no from_state hook, so its saved state " \
                                "could not be restored"


def test_a_half_locator_pair_or_a_lone_from_state_is_a_load_problem(initialized_fastworkflow, tmp_path):
    from fastworkflow.planning.command_preview import load_problems

    folder = _library_copy(tmp_path, {
        "Member": "\n    @classmethod\n    def get_locator(cls, record):\n        return record.uid\n",
        "Book": "\n    @classmethod\n    def find_by_locator(cls, anchor, locator):\n        return None\n",
    })
    problems = load_problems(str(folder))
    assert ("Member: has get_locator but no find_by_locator; the two hooks come as a pair: write both, or "
            "neither") in problems
    assert ("Book: has find_by_locator but no get_locator; the two hooks come as a pair: write both, or "
            "neither") in problems
    assert not any(problem.startswith(("Library:", "Record:")) for problem in problems)

    class RebuildsButNeverSaves:
        @classmethod
        def from_state(cls, state, workflow, *, state_version):
            return None

    assert serialization_hooks.hook_pair_problems(RebuildsButNeverSaves) == [
        "has from_state but no get_state; the two hooks come as a pair: write both, or neither"]


def test_the_startup_list_leaves_out_a_class_no_object_can_be(initialized_fastworkflow, tmp_path):
    # Record is occupiable = False: no object is a plain Record, so it never needs a hook (one declaration, not two).
    from fastworkflow.run_fastapi_mcp import checkpoint

    folderpath = write_scratch_workflow(tmp_path)
    folder = folderpath / "_commands" / "Mixin"
    folder.mkdir()
    (folder / "_Mixin.py").write_text(NOT_OCCUPIABLE)
    (folder / "poke.py").write_text(POKE_COMMAND)
    assert checkpoint.contexts_without_state_hook(str(folderpath)) == ["Widget"]


def test_a_session_declared_ephemeral_is_not_warned_about(initialized_fastworkflow, tmp_path):
    from fastworkflow.run_fastapi_mcp import checkpoint

    checkpoint.reset_warnings()
    workflow = make_workflow(write_scratch_workflow(tmp_path))
    declared = checkpoint.Eligibility(False, "Gadget declared its state ephemeral",
                                      serialization_hooks.ContextProjection(ProjectionOutcome.DECLARED_EPHEMERAL))
    pinned = checkpoint.Eligibility(False, "context class 'Widget' has no get_state hook",
                                    serialization_hooks.ContextProjection(ProjectionOutcome.HOOK_ABSENT))
    with captured_warnings() as records:
        checkpoint.warn_pinned_once("c1", workflow.folderpath, declared)
        checkpoint.warn_pinned_once("c2", workflow.folderpath, pinned)
    assert [r.getMessage() for r in records] == [
        "Channel c2 cannot be checkpointed and will not be evicted: context class 'Widget' has no get_state hook"]
    checkpoint.reset_warnings()


# ---------------------------------------------------------------------------
# bd fix-ftdl.8.12: a locator the rebuilt root cannot resolve, or resolves to another class, is refused
# ---------------------------------------------------------------------------

def _bug_record(initialized_fastworkflow_unused=None):
    folderpath = EXAMPLES / "simple_workflow_template"
    workflow = make_workflow(folderpath)
    run_command(workflow, "startup", "startup")
    run_command(workflow, "WorkItem/add_child_workitem", "add bug b1", workitem_type="Bug", id="b1")
    run_command(workflow, "WorkItem/go_to_workitem", "go to bug b1", path="/Bug[id=b1]")
    _, record = project(workflow)
    return folderpath, record


def test_the_record_names_the_context_of_each_slot(initialized_fastworkflow):
    _, record = _bug_record()
    assert record["current_context"] == "WorkItem"
    assert record["response_context"] in ("WorkItem", None)


def test_a_current_locator_the_rebuilt_root_cannot_resolve_is_refused(initialized_fastworkflow):
    folderpath, record = _bug_record()
    record = {**record, "current_locator": "/Bug[id=gone]"}
    restored = make_workflow(folderpath)
    with pytest.raises(fastworkflow.UnsupportedStateVersion, match="found nothing for the current locator '/Bug\\[id=gone\\]'"):
        serialization_hooks.restore_command_contexts(restored, record)
    assert restored._current_command_context is None      # nothing was applied


def test_a_locator_that_resolves_to_another_context_is_refused(initialized_fastworkflow):
    folderpath, record = _bug_record()
    record = {**record, "current_context": "SomeOtherContext"}
    restored = make_workflow(folderpath)
    with pytest.raises(fastworkflow.UnsupportedStateVersion, match="SomeOtherContext.*WorkItem"):
        serialization_hooks.restore_command_contexts(restored, record)


def test_a_record_saved_before_the_slot_context_names_still_restores(initialized_fastworkflow):
    folderpath, record = _bug_record()
    old = {k: v for k, v in record.items() if k not in ("current_context", "response_context")}
    restored = make_workflow(folderpath)
    assert serialization_hooks.restore_command_contexts(restored, old)
    assert restored._current_command_context is restored.root.get_workitem("/Bug[id=b1]")


def test_a_response_locator_the_rebuilt_root_cannot_resolve_leaves_the_response_slot_empty(initialized_fastworkflow):
    """The response slot (the record the last command was bound to) may be one the checkpoint does not hold, such as the
    child just left with go_up: it restores empty and the next turn sets it; only the current slot is refused."""
    folderpath, record = _bug_record()
    restored = make_workflow(folderpath)
    gone = {**record, "response_locator": "/Bug[id=gone]", "response_context": "WorkItem"}
    assert serialization_hooks.restore_command_contexts(restored, gone)
    assert restored._command_context_for_response_generation is None
    assert restored._current_command_context is restored.root.get_workitem("/Bug[id=b1]")
    other = make_workflow(folderpath)
    assert serialization_hooks.restore_command_contexts(other, {**record, "response_context": "SomeOtherContext"})
    assert other._command_context_for_response_generation is None
