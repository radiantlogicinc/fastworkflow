"""The ``@writes`` marks: which commands change data (``command_writes.write_commands``), their load checks, and the
policy layer reading them.
"""
from __future__ import annotations

import os

import pytest

import fastworkflow
from fastworkflow.core import workflow_checks
from fastworkflow.core import command_writes
from fastworkflow.core.command_directory import CommandLoadError
from fastworkflow.core.command_routing import RoutingRegistry
from tests.helpers_library_env import LIBRARY, _library_workflow
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401 - shared fixture

AUTHOR_BOOKS = "Library/author_books"
NOTE_MEMBER = "Library/note_member"
WRITES_FILES = (
    "_commands/_shared/__init__.py", "_commands/_shared/wording.py", "_commands/_shared/names.py", "_commands/_shared/branches.py",
    "_commands/_shared/record_hooks.py",
)


def test_the_library_declares_its_writes_with_the_mark(
        initialized_fastworkflow):
    # add_note carries @writes, and so does note_member (a composite that calls add_note);
    # author_books reaches no write: it is read-only.
    RoutingRegistry.clear_registry()
    writes = command_writes.write_commands(LIBRARY)
    # bd fix-hx18.7: report_damage and waive_fine carry @writes too, and fine_review's reminder step runs add_note
    assert writes == {"Record/add_note", NOTE_MEMBER, "Book/report_damage", "Member/waive_fine", "Library/fine_review"}
    assert AUTHOR_BOOKS not in writes


def test_the_retired_writes_attribute_fails_the_load_naming_the_decorator(tmp_path):
    RoutingRegistry.clear_registry()
    path = os.path.join(LIBRARY, "_commands", "Record", "add_note.py")
    text = open(path, encoding="utf-8").read().replace(
        "@fastworkflow.writes\nclass ResponseGenerator:\n", "class ResponseGenerator:\n    writes = True\n", 1)
    assert "writes = True" in text
    folder = _library_workflow(tmp_path, command_texts={"_commands/Record/add_note.py": text})
    # that command does not load and is listed; the workflow loads (bd fix-ftdl.2)
    problems = [p for p in workflow_checks.load_problems(folder) if p.startswith("Record/add_note: ")]
    assert len(problems) == 1 and "writes = True is removed: write @writes" in problems[0], problems
    with pytest.raises(CommandLoadError, match=r"writes = True is removed: write @writes"):
        RoutingRegistry.get_definition(folder).get_command_class(
            "Record/add_note", fastworkflow.ModuleType.RESPONSE_GENERATION_INFERENCE)
    RoutingRegistry.clear_registry()


# ----------------------------------------------------------------------
# bd fix-ftdl.7.6: the policy layer's writing commands are the @writes marks (one list)
# ----------------------------------------------------------------------

_TABLE_HEAD = (
    "from fastworkflow.policy.policy_decision import ContractFacts, DecisionTable\n"
    "TABLE = DecisionTable(version='writes-test/1', rows=())\n"
)


def _with_policy_table(tmp_path, body: str) -> str:
    # note_member as the library has it: an execution command that carries @writes
    note_member = "_commands/Library/note_member.py"
    text = open(os.path.join(LIBRARY, note_member), encoding="utf-8").read()
    folder = _library_workflow(tmp_path, extra_commands=WRITES_FILES, command_texts={note_member: text})
    os.makedirs(os.path.join(folder, "_policy"), exist_ok=True)
    with open(os.path.join(folder, "_policy", "table.py"), "w", encoding="utf-8") as handle:
        handle.write(_TABLE_HEAD + body)
    return folder


def test_the_policy_reads_the_writes_marks(tmp_path):
    from fastworkflow.policy.policy_loader import load_policy

    RoutingRegistry.clear_registry()
    folder = _with_policy_table(tmp_path, "FACTS = ContractFacts(failure_pattern='Error')\n")
    _point, facts = load_policy(folder)
    # By qualified name and by leaf name (the policy rows read the name the agent called).
    assert facts.is_write("Record/add_note") and facts.is_write("add_note")
    assert facts.is_write("note_member")                 # an execution command that carries @writes
    assert not facts.is_write("find_book") and not facts.is_write("author_books")
    assert facts.reports_failure("Error: no such member")   # the table's other facts are kept
    RoutingRegistry.clear_registry()


def test_a_policy_table_that_lists_its_own_writing_commands_fails_the_load(tmp_path):
    from fastworkflow.policy.policy_decision import PolicyError
    from fastworkflow.policy.policy_loader import load_policy

    RoutingRegistry.clear_registry()
    folder = _with_policy_table(tmp_path, "FACTS = ContractFacts(write_commands=frozenset({'add_note'}))\n")
    with pytest.raises(PolicyError, match=r"FACTS\.write_commands is removed: mark each command that changes "
                                          r"data with @fastworkflow\.writes"):
        load_policy(folder)
    RoutingRegistry.clear_registry()
