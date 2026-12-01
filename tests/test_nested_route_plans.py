"""Route plans count one ``go_up`` per record, not per context name (bd fix-71mn).

A record can sit inside a record of its own context: in the library a junior member's card (Mia Chen, m3) sits on
her guardian's card (Raj Patel, m2), and a todo list can sit inside another todo list. ``go_up`` moves one record out,
so from Mia Chen the library is two ``go_up`` away. The route planner (``context_navigation.plan_navigation``) reads
the live chain with one position per record (``live_route_chain``), and every position of a context offers that
context's descend edges.

Real workflows only, copied to ``tmp_path`` (the library example and ``tests/todo_list_workflow``); no model is called.
"""
from __future__ import annotations

import os
import shutil
import sys
import uuid

import pytest

import fastworkflow
from fastworkflow.core import context_navigation
from fastworkflow.core.context_navigation import (
    code_path,
    collect_descend_edges,
    live_context_chain,
    live_route_chain,
    navigation_steps_to_context,
    plan_navigation,
)
from fastworkflow.engine.command_executor import CommandExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBRARY = os.path.join(ROOT, "fastworkflow", "examples", "library")
TODO = os.path.join(ROOT, "tests", "todo_list_workflow")


@pytest.fixture(autouse=True)
def _restore_sys_path(monkeypatch):
    """Loading a workflow prepends its parent folder to sys.path; undo it per test."""
    monkeypatch.setattr(sys, "path", list(sys.path))


def _copy(source: str, destination) -> str:
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", "___*"))
    return str(destination)


@pytest.fixture
def library(tmp_path) -> str:
    return _copy(LIBRARY, tmp_path / "library")


@pytest.fixture
def todo(tmp_path) -> str:
    return _copy(TODO, tmp_path / "todo_list_workflow")


def _create(folder: str, name: str):
    if fastworkflow.RoutingRegistry is None:
        fastworkflow.init({})
    return fastworkflow.Workflow.create(folder, workflow_id_str=f"nested-route-{name}-{uuid.uuid4().hex}")


def _library_on(folder: str, member_uid: str):
    workflow = _create(folder, member_uid)
    CommandExecutor.perform_action(workflow, fastworkflow.workflow_startup_action(folder))
    output = CommandExecutor.perform_action(workflow, fastworkflow.Action(
        command_name="Library/open_member", command="Library/open_member", parameters={"member_uid": member_uid}))
    assert output.command_response.success, output.command_response.response
    return workflow


def _todo_lists(folder: str, depth: int, item: bool = False):
    """A todo workflow standing on a list *depth* lists deep under the manager (or on an item of that list)."""
    from tests.todo_list_workflow.application.todo_list import TodoList
    from tests.todo_list_workflow.application.todo_manager import TodoListManager
    from tests.todo_list_workflow.application.todo_item import TodoItem

    workflow = _create(folder, f"todo-{depth}")
    manager = TodoListManager(file_path=os.path.join(folder, "lists.json"), load_from_file=False)
    parent = manager
    for number in range(1, depth + 1):
        todo_list = TodoList(number, f"list {number}")
        todo_list.parent = parent
        parent = todo_list
    workflow.root = manager
    if item:
        leaf = TodoItem(99, "wash up")
        leaf.parent = parent
        workflow.record = leaf
    else:
        workflow.record = parent
    return workflow


# ------------------------------------------------------------------ 1. the library, from Mia Chen

def test_from_a_junior_member_the_library_is_two_go_ups(library):
    workflow = _library_on(library, "m3")
    member = workflow._current_command_context
    assert member.uid == "m3" and member.guardian.uid == "m2"

    assert live_route_chain(workflow) == ("Member", "Member", "Library", "*")
    assert live_context_chain(workflow) == ("Member", "Library", "*")    # the deduped names are kept for their readers

    assert navigation_steps_to_context(workflow, "Member", "Library") == "go_up, then go_up"
    assert code_path(workflow, "Library/count_overdue") == ["go_up", "go_up"]
    text = context_navigation.unavailable_command_message(workflow, "count_overdue", "Member", ["Library"])
    assert "to 'Library': go_up, then go_up." in text


def test_from_an_adult_member_the_library_is_one_go_up(library):
    """No nesting: the plan is what it always was."""
    workflow = _library_on(library, "m2")

    assert live_route_chain(workflow) == ("Member", "Library", "*")
    assert navigation_steps_to_context(workflow, "Member", "Library") == "go_up"
    assert code_path(workflow, "Library/count_overdue") == ["go_up"]


# ------------------------------------------------------------------ 2. the todo list nesting example

def test_from_a_nested_todo_list_the_manager_is_two_go_ups(todo):
    workflow = _todo_lists(todo, 2)

    assert live_route_chain(workflow) == ("TodoList", "TodoList", "TodoListManager", "*")
    assert navigation_steps_to_context(workflow, "TodoList", "TodoListManager") == "go_up, then go_up"
    assert code_path(workflow, "list_todo_lists") == ["go_up", "go_up"]


# ------------------------------------------------------------------ 3. depth is not hard-coded

@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_each_nested_list_is_one_more_go_up(todo, depth):
    workflow = _todo_lists(todo, depth)

    assert live_route_chain(workflow) == ("TodoList",) * depth + ("TodoListManager", "*")
    assert navigation_steps_to_context(workflow, "TodoList", "TodoListManager") == ", then ".join(["go_up"] * depth)
    assert code_path(workflow, "list_todo_lists") == ["go_up"] * depth


def test_a_target_on_the_chain_more_than_once_is_reached_at_its_nearest_record(todo):
    """From an item of the innermost of three lists, 'TodoList' is the list just above: one go_up."""
    workflow = _todo_lists(todo, 3, item=True)

    assert live_route_chain(workflow) == ("TodoItem", "TodoList", "TodoList", "TodoList", "TodoListManager", "*")
    assert navigation_steps_to_context(workflow, "TodoItem", "TodoList") == "go_up"
    assert navigation_steps_to_context(workflow, "TodoItem", "TodoListManager") == "go_up, then go_up, then go_up, then go_up"


# ------------------------------------------------------------------ 4. every position of a context offers its descends

def test_every_position_of_a_repeated_context_offers_its_descend_edges(todo):
    """Standing on an item of a list inside a list, both list positions open an item; the descend lands on the
    context by name, and a descend from a climbed position (not the current one) is part of a route."""
    workflow = _todo_lists(todo, 2, item=True)
    chain = live_route_chain(workflow)
    edges = collect_descend_edges(todo)
    assert chain == ("TodoItem", "TodoList", "TodoList", "TodoListManager", "*")

    graph, climbs, start = context_navigation._route_graph("TodoItem", chain, edges)

    assert start == ("TodoItem", -1)
    assert climbs["TodoList"] == [("TodoList", 1), ("TodoList", 2)]
    for position in climbs["TodoList"]:
        opens = {(move.command, landing) for landing, move in graph[position] if move.kind == "descend"}
        assert ("get_child_by_id", ("TodoItem", -1)) in opens, position
    outer = graph[("TodoList", 2)]
    assert [landing for landing, move in outer if move.kind == "ascend"] == [("TodoListManager", -1)]

    # A route whose descend is taken from a climbed list position: a context only a TodoList enters, from a
    # TodoItem two lists deep, is one go_up and then the opener (from the list position, not the current record).
    chain_edges = (*edges, context_navigation.DescendEdge("TodoList", "open_board", "Board"))
    path = plan_navigation("TodoItem", ["Board"], chain, chain_edges)["Board"]
    assert [step.command for step in path] == ["go_up", "open_board"]


def test_a_descend_from_the_outer_position_is_used_when_only_that_climb_reaches_the_rest(todo):
    """From a list nested in a list, the manager's opener is reached by climbing past BOTH lists: the outer list's
    go_up, then the manager's descend. A deduped chain stopped one record short."""
    workflow = _todo_lists(todo, 2)
    edges = (*collect_descend_edges(todo), context_navigation.DescendEdge("TodoListManager", "open_archive", "Archive"))

    path = plan_navigation("TodoList", ["Archive"], live_route_chain(workflow), edges)["Archive"]

    assert [(step.command, step.enters) for step in path] == [
        ("go_up", "TodoList"), ("go_up", "TodoListManager"), ("open_archive", "Archive")]


# ------------------------------------------------------------------ a chain with no repeat plans as before

def test_a_chain_with_no_repeat_plans_as_it_did():
    edges = (
        context_navigation.DescendEdge("*", "open_library", "Library"),
        context_navigation.DescendEdge("Library", "open_shelf", "Shelf", needs=("shelf_uid",)),
        context_navigation.DescendEdge("Library", "open_catalog", "Catalog"),
    )
    paths = plan_navigation("Shelf", ["Library", "Catalog", "*", "Shelf", "Nowhere"], ("Shelf", "Library", "*"), edges)

    assert [s.command for s in paths["Library"]] == ["go_up"]
    assert [s.command for s in paths["Catalog"]] == ["go_up", "open_catalog"]
    assert [s.command for s in paths["*"]] == ["reset_context"]
    assert paths["Shelf"] == ()
    assert paths["Nowhere"] is None
