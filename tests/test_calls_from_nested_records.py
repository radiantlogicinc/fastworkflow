"""Commands called by name from a record under the library root (3.9 Calls by exact name, fix-04jl).

Two rules about the lookup path from a record the root encloses, and are tested here on execution commands: an enclosing
context's command is called by its name in place, and a refusal of a command off the path names the way back
through the root.
"""

from __future__ import annotations

import os
import shutil
import uuid

import pytest

import fastworkflow
import fastworkflow.agent.workflow_agent as workflow_agent
from fastworkflow.engine.command_executor import CommandExecutor, CommandNotFoundError
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401 - fixture

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBRARY = os.path.join(ROOT, "fastworkflow", "examples", "library")

#: Names other test files read from here.
BOOK_LOANS = "Library/book_loans"
BOOK_BY_TITLE = "Library/book_by_title"
BOOK_BY_TITLE_FILE = "_commands/Library/book_by_title.py"


@pytest.fixture
def on_a_book(tmp_path, initialized_fastworkflow):
    """A library copy standing on the Book b1, opened from the Library root by the execution command open_book."""
    folder = str(tmp_path / "library")
    shutil.copytree(LIBRARY, folder, ignore=shutil.ignore_patterns("__pycache__", "___*"))
    workflow = fastworkflow.Workflow.create(folder, workflow_id_str=f"on-a-book-{uuid.uuid4().hex}")
    CommandExecutor.perform_action(workflow, fastworkflow.workflow_startup_action(folder))
    CommandExecutor.perform_action(workflow, fastworkflow.Action(
        command_name="Library/open_book", command="open_book book_uid=b1", parameters={"book_uid": "b1"}))
    assert workflow._current_command_context_name == "Book"
    return workflow


def _refusal_text(workflow, command: str) -> str:
    """The refusal the agent tool gives *command* in the workflow's current context, as text."""
    with pytest.raises(CommandNotFoundError) as refused:
        workflow_agent._explicit_agent_command(command, workflow)
    return str(refused.value)


def test_a_library_command_is_callable_from_the_book_record(on_a_book):
    """Library is the Book's enclosing record, so Library commands (find_book, author_books) are on the lookup path
    and are called by their names, in place: no refusal and no navigation. A command of the sibling Member context is
    off the path, and is refused with the navigation sentence."""
    wf = on_a_book
    assert workflow_agent._explicit_agent_command("find_book", wf) == "find_book"
    assert workflow_agent._explicit_agent_command("author_books", wf) == "author_books"
    assert wf._current_command_context_name == "Book"

    refused = _refusal_text(wf, "list_member_loans")
    assert refused.startswith(
        "Command 'list_member_loans' is not available in the current context 'Book'. "
        "It is available in: 'Member'.")


def test_a_refusal_from_a_record_under_the_root_names_the_way_back_through_the_root(on_a_book):
    """fix-04jl: from the Book opened from the Library root, live_context_chain names the root
    ('Book', 'Library', '*'), so the refusal offers go_up to Library and then open_member (which needs member_uid) to
    reach Member, and does not say there is no way."""
    refused = _refusal_text(on_a_book, "list_member_loans")

    assert "No declared navigation path" not in refused
    assert "go_up" in refused
    assert "open_member" in refused
    assert "member_uid" in refused
