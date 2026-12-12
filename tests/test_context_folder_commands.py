"""Commands in context folders (``_commands/<Context>/<name>.py``) of a library copy: the copied execution commands
load with their field sources, a folder nested deeper than a context is ignored, and the passwords template names
``JEV_API_KEY``.
"""
from __future__ import annotations

import logging
import os
import shutil

from dotenv import dotenv_values

from fastworkflow.core.command_directory import CommandDirectory
from fastworkflow.observation_offloading.facts import workflow_signatures
from fastworkflow.parameters import field_sources

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBRARY = os.path.join(ROOT, "fastworkflow", "examples", "library")

_COPIED_COMMANDS = (
    "_commands/library_hours.py",
    "_commands/startup.py",
    "_commands/_shared/__init__.py", "_commands/_shared/names.py",   # the name checks (bd fix-wsnf)
    "_commands/_shared/branches.py",      # count_overdue's branch check (bd fix-i438.13)
    "_commands/_shared/record_hooks.py",  # the snapshot hooks Book and Member inherit (bd fix-hx18.14)
    "_commands/Library/count_overdue.py",
    "_commands/Library/find_book.py",
    "_commands/Library/find_member.py",
    "_commands/Library/open_book.py",
    "_commands/Library/open_member.py",
    "_commands/Book/show_book.py",
    "_commands/Member/show_member.py",
    "_commands/Record/show_notes.py",
)

_COPIED_CONTEXT_CLASSES = (
    "_commands/Library/_Library.py",
    "_commands/Book/_Book.py",
    "_commands/Member/_Member.py",
    "_commands/Record/_Record.py",
)

BRANCH_APP_ADDITION = """

class Branch(Library):
    \"\"\"One branch of a library: inherits ``Library`` and holds the parent ``Library``.\"\"\"

    def __init__(self, library: Library, name: str = "Central") -> None:
        super().__init__()
        self.library = library
        self.name = name
"""

BRANCH_CONTEXT = """from ...application.library import Branch, Library


class Context:
    inherits = ["Library"]
    parents = ["Library"]

    @classmethod
    def get_parent(cls, record: Branch) -> Library:
        return record.library

    @classmethod
    def get_displayname(cls, record: Branch) -> str:
        return f"Branch: {record.name}"
"""

BRANCH_COMMAND = """import fastworkflow
from pydantic import BaseModel, Field


class Signature:
    \"\"\"Show the open branch's name.\"\"\"

    class Output(BaseModel):
        branch: str = Field(description="the branch name")


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 command_parameters: None) -> Signature.Output:
        return Signature.Output(branch="Central")
"""

def _library_workflow(tmp_path) -> str:
    """Build a library test workflow in *tmp_path* with root and ``Library`` commands and a ``Branch`` context."""
    folder = tmp_path / "library_wf"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(os.path.join(LIBRARY, "__init__.py"), folder / "__init__.py")
    shutil.copy2(os.path.join(LIBRARY, "startup_action.json"), folder / "startup_action.json")
    shutil.copytree(os.path.join(LIBRARY, "application"), folder / "application")
    app_lib = folder / "application" / "library.py"
    app_lib.write_text(app_lib.read_text(encoding="utf-8") + BRANCH_APP_ADDITION, encoding="utf-8")

    # the copied context classes carry the library's inherits; BRANCH_CONTEXT declares Branch's
    commands_dir = folder / "_commands"
    commands_dir.mkdir(parents=True, exist_ok=True)

    for rel in (*_COPIED_CONTEXT_CLASSES, *_COPIED_COMMANDS):
        src = os.path.join(LIBRARY, rel)
        dst = folder / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    branch_dir = commands_dir / "Branch"
    branch_dir.mkdir(parents=True, exist_ok=True)
    (branch_dir / "_Branch.py").write_text(BRANCH_CONTEXT, encoding="utf-8")
    (branch_dir / "branch_name.py").write_text(BRANCH_COMMAND, encoding="utf-8")

    return str(folder)


def test_copied_execution_commands_all_load_their_signatures(tmp_path):
    folder = _library_workflow(tmp_path)
    expected = {
        rel.removeprefix("_commands/").removesuffix(".py")
        for rel in _COPIED_COMMANDS
        if not rel.endswith("/startup.py") and "/_shared/" not in rel
    } | {"Branch/branch_name"}
    signatures = workflow_signatures(folder)
    assert expected <= set(signatures)
    for name in expected:
        assert signatures[name].__name__ == "Signature"

    resolution = field_sources.resolve_field_sources(folder)
    assert resolution.errors == ()
    assert signatures["Library/open_book"].Input.model_fields["book_uid"].json_schema_extra[
        "available_from"
    ] == ["Library/find_book.book_uids"]
    assert signatures["Library/open_member"].Input.model_fields["member_uid"].json_schema_extra[
        "available_from"
    ] == ["Library/find_member.member_uids"]


def test_folder_nested_deeper_than_a_context_is_skipped_silently(tmp_path, caplog):
    # CommandDirectory's rules for _commands/ apply: one context level, a deeper folder is not read, no warning.
    folder = _library_workflow(tmp_path)
    nested = tmp_path / "library_wf" / "_commands" / "Library" / "Deep"
    nested.mkdir()
    (nested / "ignored.py").write_text(BRANCH_COMMAND, encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        directory = CommandDirectory.load(folder, hydrate_utterances=False)
    names = set(directory.map_command_2_metadata)
    assert "Library/count_overdue" in names and "Branch/branch_name" in names
    assert not any("ignored" in name or "Deep" in name for name in names), names
    assert caplog.text == ""


def test_passwords_template_has_commented_jev_api_key():
    template_path = os.path.join(ROOT, "fastworkflow", "examples", "fastworkflow.passwords.env")
    with open(template_path, encoding="utf-8") as handle:
        lines = [line.strip() for line in handle]
    assert any(line.startswith("#") and "JEV_API_KEY=" in line for line in lines)
    parsed = dotenv_values(template_path)
    assert "JEV_API_KEY" not in parsed
