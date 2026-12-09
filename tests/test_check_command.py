"""``fastworkflow check`` lists the command files that do not load, the kind-list warnings and the notices, and checks
that the object model page is current; ``fastworkflow object_model`` writes that page.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from fastworkflow import cli
from fastworkflow.core import object_model_view
from fastworkflow.core import workflow_checks

LIBRARY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(workflow_checks.__file__))), "examples", "library")
TUTORIAL_WORKFLOW = Path(__file__).resolve().parent / "books_workflow"


def _run_cli(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["fastworkflow", *argv])
    try:
        cli.main()
    except SystemExit as exit_:
        return int(exit_.code or 0)
    return 0


def _library_copy(tmp_path, name: str) -> str:
    """A copy of the library example (its commands are execution commands)."""
    folder = tmp_path / name / "library"
    shutil.copytree(LIBRARY, folder, ignore=shutil.ignore_patterns("__pycache__", "___*"))
    return str(folder)


def test_the_default_object_model_dir_is_docs_object_models_next_to_the_workflow(tmp_path):
    workflow = str(tmp_path / "wf")
    assert workflow_checks.default_object_model_dir(workflow) == os.path.join(str(tmp_path), "docs", "object_models")


def test_the_library_page_writes_and_checks_clean_in_a_tmp_dir(tmp_path, monkeypatch):
    out = tmp_path / "library_pages"
    assert _run_cli(monkeypatch, "object_model", LIBRARY, "--out", str(out)) == 0
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*")) == ["library.md"]
    assert _run_cli(monkeypatch, "check", LIBRARY, "--out", str(out)) == 0


def test_check_fails_on_a_missing_or_stale_object_model_and_passes_on_a_fresh_one(tmp_path, monkeypatch, capsys):
    library = _library_copy(tmp_path, "lib")
    out = tmp_path / "pages"
    assert _run_cli(monkeypatch, "check", library, "--out", str(out)) == 1
    assert "missing: library.md" in capsys.readouterr().out
    assert _run_cli(monkeypatch, "object_model", library, "--out", str(out)) == 0
    assert _run_cli(monkeypatch, "check", library, "--out", str(out)) == 0
    assert object_model_view.check_object_model(library, str(out)) == []

    written = Path(object_model_view.object_model_path(library, str(out)))
    written.write_text(written.read_text(encoding="utf-8") + "\nedited\n", encoding="utf-8")
    capsys.readouterr()
    assert _run_cli(monkeypatch, "check", library, "--out", str(out)) == 1
    assert "stale: library.md" in capsys.readouterr().out


def test_with_no_out_check_reads_the_default_page_only_when_it_exists(tmp_path, monkeypatch, capsys):
    """A workflow that keeps no page is not failed for it; once the default page exists it must be current."""
    library = _library_copy(tmp_path, "lib")
    default_page = tmp_path / "lib" / "docs" / "object_models" / "library.md"
    assert _run_cli(monkeypatch, "check", library) == 0
    assert "object model page" not in capsys.readouterr().out
    assert _run_cli(monkeypatch, "object_model", library) == 0
    assert default_page.is_file()
    capsys.readouterr()
    assert _run_cli(monkeypatch, "check", library) == 0
    assert "is current" in capsys.readouterr().out
    default_page.write_text(default_page.read_text(encoding="utf-8") + "\nedited\n", encoding="utf-8")
    assert _run_cli(monkeypatch, "check", library) == 1
    assert "stale: library.md" in capsys.readouterr().out


def test_object_model_writes_the_page_alone_and_the_old_groups_are_gone(tmp_path, monkeypatch, capsys):
    library = _library_copy(tmp_path, "lib")
    out = str(tmp_path / "pages")
    assert _run_cli(monkeypatch, "object_model", library, "--out", out) == 0
    assert sorted(os.listdir(out)) == ["library.md"]
    capsys.readouterr()
    for group in ("command", "skill"):
        assert _run_cli(monkeypatch, group, "preview", library, "--out", out) == 2
        assert f"invalid choice: '{group}'" in capsys.readouterr().err


# --- kind-list warnings (`fastworkflow check`): a str field whose description lists kind words ---

KIND_LIST_STR = '''
from pydantic import BaseModel, Field


class Signature:
    """File a request about one thing."""

    class Input(BaseModel):
        resource_type: str = Field(description="which kind of thing the request is about. One of: book, member, branch")
        query: str = Field(description="free text to search for")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return f"looked up {command_parameters.query}"
'''

KIND_LIST_LITERAL = KIND_LIST_STR.replace(
    "resource_type: str = Field(description=\"which kind of thing the request is about. One of: book, member, branch\")",
    "resource_type: Literal[\"book\", \"member\", \"branch\"] = Field(description=\"which kind of thing the request is about\")",
).replace("from pydantic import BaseModel, Field", "from typing import Literal\n\nfrom pydantic import BaseModel, Field")


@pytest.fixture
def kind_list_copy(tmp_path):
    """A copy of the tutorial workflow (its contexts are the kind words) with one command
    whose str field lists kinds, and one whose field is a Literal of the same words."""
    folder = tmp_path / "kind_list_wf"
    shutil.copytree(TUTORIAL_WORKFLOW, folder,
                    ignore=shutil.ignore_patterns("___command_info", "__pycache__", "versions"))
    (folder / "_commands" / "file_request.py").write_text(KIND_LIST_STR, encoding="utf-8")
    (folder / "_commands" / "file_request_fixed.py").write_text(KIND_LIST_LITERAL, encoding="utf-8")
    return str(folder)


def test_a_str_field_whose_description_lists_kind_words_warns_and_a_literal_does_not(kind_list_copy):
    warnings = workflow_checks.check_kind_list_warnings(kind_list_copy)

    listed = [w for w in warnings if "file_request input 'resource_type'" in w]
    assert len(listed) == 1
    assert "lists kind words (book, branch, member)" in listed[0]
    assert "Literal" in listed[0]
    assert not [w for w in warnings if "file_request_fixed" in w]


def test_the_kind_list_warning_alone_leaves_check_at_exit_zero(kind_list_copy, tmp_path, monkeypatch, capsys):
    out = str(tmp_path / "pages")
    assert _run_cli(monkeypatch, "object_model", kind_list_copy, "--out", out) == 0
    capsys.readouterr()

    assert _run_cli(monkeypatch, "check", kind_list_copy, "--out", out) == 0
    printed = capsys.readouterr().out
    assert "warning: file_request input 'resource_type'" in printed
    assert "is current" in printed


def test_a_command_file_that_does_not_import_is_a_listed_problem_not_a_raise(tmp_path, monkeypatch, capsys):
    """Building the routing definition imports every command file; a file that does not import is a
    problem line (the line HEAD printed for it), so run, train and the server print it instead of crashing."""
    library = _library_copy(tmp_path, "lib")
    with open(os.path.join(library, "_commands", "Library", "author_books.py"), "a", encoding="utf-8") as handle:
        handle.write("\nimport nonexistent_module_xyz_123\n")
    problems = workflow_checks.load_problems(library)
    assert len(problems) == 1, problems
    # the one rule for a mistake inside one command file: ``<command>: <file>: <message>`` (bd fix-ftdl.2)
    assert problems[0] == ("Library/author_books: _commands/Library/author_books.py: ModuleNotFoundError: "
                           "No module named 'nonexistent_module_xyz_123'"), problems
    assert _run_cli(monkeypatch, "check", library) == 1
    out = capsys.readouterr().out
    assert "  Library/author_books: _commands/Library/author_books.py: ModuleNotFoundError:" in out
    assert "Traceback" not in out


def test_a_retired_declaration_is_a_listed_problem_not_a_raise(tmp_path, monkeypatch, capsys):
    """An execution command written with the retired approval spelling fails the load of that command only
    (bd fix-ftdl.2); load_problems lists it as ``<command>: <file>: <message>``."""
    library = _library_copy(tmp_path, "lib")
    startup = os.path.join(library, "_commands", "startup.py")
    text = open(startup, encoding="utf-8").read()
    text = text.replace("class ResponseGenerator:\n", 'class ResponseGenerator:\n    approval = "mandatory"\n\n', 1)
    open(startup, "w", encoding="utf-8").write(text)
    problems = workflow_checks.load_problems(library)
    # startup does not load, so the workflow's startup_action.json names a command that does not load: two lines
    assert [p.split(": ", 1)[0] for p in problems] == ["startup", "startup_action.json"], problems
    assert "_commands/startup.py: approval = \"mandatory\" is removed" in problems[0], problems
    assert _run_cli(monkeypatch, "check", library) == 1
    out = capsys.readouterr().out
    assert "_commands/startup.py: approval = \"mandatory\" is removed" in out and "Traceback" not in out


def test_a_retired_context_declaration_is_a_listed_problem_not_a_raise(tmp_path):
    """A context class with the removed instance_label classmethod is a problem line, not a raise."""
    folder = tmp_path / "todo_copy"
    source = Path(__file__).resolve().parent / "todo_list_workflow"
    shutil.copytree(source, folder, ignore=shutil.ignore_patterns("__pycache__", "*.json", "___*"))
    item_path = folder / "_commands" / "TodoItem" / "_TodoItem.py"
    item_path.write_text(item_path.read_text(encoding="utf-8").replace(
        "    @classmethod\n    def get_parent",
        "    @classmethod\n    def instance_label(cls, record):\n"
        "        return str(record.id)\n\n    @classmethod\n    def get_parent", 1), encoding="utf-8")
    problems = workflow_checks.load_problems(str(folder))
    assert problems and "instance_label is removed" in problems[0], problems
