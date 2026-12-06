"""Phase 13 step helpers (``run``, ``run(..., all_pages=True)``, ``run(..., named=...)``, ``when``, ``do_not_run``):
their ``Step`` strings and ``.note()``, value quoting, unknown-keyword load checks, and
``pick`` reading the listing the call read across phases and pages."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import types
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.planning import planning_commands, planning_phases, command_preview
from fastworkflow.agent import workflow_agent
from fastworkflow.observability import tracing
from fastworkflow._workflows.command_metadata_extraction.parameter_extraction import (
    ParameterExtraction,
)
from fastworkflow.engine import command_executor as command_executor_module
from fastworkflow.parameters.signatures import InputForParamExtraction
from fastworkflow.engine.command_executor import (
    CommandExecutor,
    _resolve_planning_command_name,
    call_response_generator,
)
from fastworkflow.examples.library._commands.Library.find_book import Signature as FindBook
from fastworkflow.examples.library._commands.Library.open_book import Signature as OpenBook
from fastworkflow.examples.library._commands.Record.add_note import Signature as AddNote
from fastworkflow.observation_offloading import finish_check
from fastworkflow.observation_offloading.facts import workflow_signatures
from fastworkflow.observation_offloading.state import (
    archive_for_path,
    observability_db_path,
    scope_for_host,
)
from fastworkflow.planning.plan_frame import runs_outside_ranges
from fastworkflow.planning import (
    StepFormError,
    count_and_names_read,
    do_not_run,
    run,
    when,
)
from fastworkflow.planning import Step, command_inputs_for_steps, planned
from fastworkflow.planning.planning_commands import PlanningCommandCallPlan, PlanningCommandFormatError, call_phases
from fastworkflow.planning.planning_phases import Placeholder, step_paging
from fastworkflow.core.turn import TurnStatus
from fastworkflow.utils import python_utils
from fastworkflow.agent.react import fastWorkflowReAct
from fastworkflow.agent.workflow_agent import core_command_names, initialize_workflow_tool_agent
from tests.test_turn_result_capture import no_review_gate  # noqa: F401 - the review gate is off for these turns
from tests.test_planning_command_code_steps import Model
from tests.test_planning_command_phases import RecordingSink
from tests.test_turn_result_capture import (  # noqa: F401 - shared fixtures
    _make_agent_ctx,
    _set_agents,
    initialized_fastworkflow,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBRARY = os.path.join(ROOT, "fastworkflow", "examples", "library")

_COPIED_PLANNING_COMMANDS = (
    "_commands/Library/overdue_summary.py",
    "_commands/Book/loan_report.py",
)

_COPIED_COMMANDS = (
    "_commands/library_hours.py",
    "_commands/startup.py",
    "_commands/_shared/__init__.py", "_commands/_shared/wording.py", "_commands/_shared/branches.py", "_commands/_shared/names.py",
    "_commands/_shared/record_hooks.py",  # the snapshot hooks Book and Member inherit (bd fix-hx18.14)
    "_commands/Library/count_overdue.py",
    "_commands/Library/find_book.py",
    "_commands/Library/find_member.py",
    "_commands/Library/list_branches.py",
    "_commands/Library/open_book.py",
    "_commands/Library/open_member.py",
    "_commands/Book/list_loans.py",
    "_commands/Book/show_book.py",
    "_commands/Member/list_member_loans.py",
    "_commands/Member/show_member.py",
    "_commands/Record/add_note.py",
    "_commands/Record/show_notes.py",
)

_COPIED_CONTEXT_CLASSES = (
    "_commands/Library/_Library.py",
    "_commands/Book/_Book.py",
    "_commands/Member/_Member.py",
    "_commands/Record/_Record.py",
)


def _library_workflow(
    tmp_path,
    extra_planning_commands: dict[str, str] | None = None,
    extra_commands: tuple[str, ...] = (),
    command_texts: dict[str, str] | None = None,
) -> str:
    """Build a runnable copy of the library workflow in *tmp_path*.

    *command_texts* maps a library command file (relative to the library folder) to the text
    the copy holds in its place: a test copy of a library command with a change in it.
    """
    folder = tmp_path / "library_wf"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(os.path.join(LIBRARY, "__init__.py"), folder / "__init__.py")
    shutil.copy2(os.path.join(LIBRARY, "startup_action.json"), folder / "startup_action.json")
    shutil.copytree(os.path.join(LIBRARY, "application"), folder / "application")

    commands_dir = folder / "_commands"
    commands_dir.mkdir(parents=True, exist_ok=True)
    for rel in dict.fromkeys((*_COPIED_CONTEXT_CLASSES, *_COPIED_COMMANDS, *extra_commands,
                              *(command_texts or {}))):
        src = os.path.join(LIBRARY, rel)
        dst = folder / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel in (command_texts or {}):
            dst.write_text(command_texts[rel], encoding="utf-8")
        else:
            shutil.copy2(src, dst)

    planning_commands_dir = folder / "_commands"
    planning_commands_dir.mkdir(parents=True, exist_ok=True)
    for name, text in (extra_planning_commands or {}).items():
        planning_command_path = planning_commands_dir / f"{name}.py"
        planning_command_path.parent.mkdir(parents=True, exist_ok=True)
        planning_command_path.write_text(text, encoding="utf-8")

    return str(folder)


# ----------------------------------------------------------------------
# Step 1: the helpers, their Step strings, .note(), classification, quoting
# ----------------------------------------------------------------------

def test_each_helper_returns_the_step_text_and_marks_its_helper():
    s_run = run("find_book", query="Dune")
    assert s_run == "find_book query=Dune"
    assert isinstance(s_run, Step) and isinstance(s_run, str) and s_run.helper == "run"

    s_bare = run("list_branches")
    assert s_bare == "list_branches" and isinstance(s_bare, Step) and s_bare.helper == "run"

    s_full = run("list_loans", member_uid=Placeholder("member.uid"), all_pages=True)
    assert s_full == "list_loans member_uid=<member.uid> (full list)"
    assert isinstance(s_full, Step) and s_full.helper == "run"

    s_pick_open = run("open_book", named="Dune")
    assert s_pick_open == "open_book with the uid of the Dune match"
    assert isinstance(s_pick_open, Step) and s_pick_open.helper == "run"

    s_pick_uid = run("open_book", named="Dune", book_uid="b1")
    assert s_pick_uid == "open_book book_uid=b1"
    assert isinstance(s_pick_uid, Step) and s_pick_uid.helper == "run"

    s_when = when("the member has loans", run("list_member_loans"))
    assert s_when == "only when the member has loans, list_member_loans"
    assert isinstance(s_when, Step) and s_when.helper == "when"

    s_dnr = do_not_run("add_note")
    assert s_dnr == "do not run add_note"
    assert isinstance(s_dnr, Step) and s_dnr.helper == "do_not_run"

    noted = s_run.note("the first page")
    assert noted == "find_book query=Dune (the first page)"
    assert isinstance(noted, Step) and noted.helper == "run"


def test_the_runtime_classifiers_read_full_list_when_and_do_not_run():
    commands = ["find_book", "list_loans", "list_member_loans", "add_note"]
    plan = "\n".join([
        f"1. {run('list_loans', all_pages=True)}",
        f"2. {when('the member has loans', run('list_member_loans'))}",
        f"3. {do_not_run('add_note')}",
    ])
    steps = finish_check.parse_plan(plan, commands)
    assert [(s.number, s.kind, s.command) for s in steps] == [
        (1, finish_check.KIND_COMMAND, "list_loans"),
        (2, finish_check.KIND_CONDITIONAL, "list_member_loans"),
        (3, finish_check.KIND_SKIPPED, "add_note"),
    ]

    class LoansInput(BaseModel):
        start: int = 0

    paging, every_page = step_paging(
        steps[0], lambda name: [LoansInput] if name == "list_loans" else []
    )
    assert paging == ["start"] and every_page is True


def test_run_and_full_list_quote_parser_characters_and_keep_plain_names_and_placeholders():
    # A name of several words is quoted (it could hold a condition word); a single plain word is not; None is
    # left out; placeholders are written unquoted.
    assert run("find_member", query="Raj Patel") == 'find_member query="Raj Patel"'
    assert run("find_book", query="Dune", start=None) == "find_book query=Dune"
    assert run("find_book", query=Placeholder("title")) == "find_book query=<title>"
    assert run("find_book", query="<title>") == "find_book query=<title>"
    assert run("add_note", text="   ") == "add_note text=   "

    # Values holding "(", ";", "=", ", ", brackets, quotes or "..." are quoted.
    assert run("add_note", text="prefers email (not phone)") == (
        'add_note text="prefers email (not phone)"'
    )
    assert run("add_note", text="x; y") == 'add_note text="x; y"'
    assert run("add_note", text="a=b") == 'add_note text="a=b"'
    assert run("add_note", text="Lee, Ann") == 'add_note text="Lee, Ann"'
    assert run("add_note", text="see [1]") == 'add_note text="see [1]"'
    assert run("add_note", text="see {a}") == 'add_note text="see {a}"'
    assert run("add_note", text="see <link>") == 'add_note text="see <link>"'
    assert run("add_note", text="wait...") == 'add_note text="wait..."'
    assert run("add_note", text='say "hi"') == """add_note text='say "hi"'"""
    assert run("find_book", query="Dune (1965)", all_pages=True) == (
        'find_book query="Dune (1965)" (full list)'
    )


def test_an_unknown_keyword_raises_step_form_error_and_reports_in_step_command_problems(tmp_path):
    bad_command = '''from pydantic import BaseModel, Field
from fastworkflow.planning import run


class Signature:
    """Search for a book."""

    class Input(BaseModel):
        title: str = Field(description="the book's title")


class PlanGenerator:
    def search(self, input):
        return [run("find_books", query=input.title),
                run("find_book", title=input.title)]
'''
    quoted_note = '''from pydantic import BaseModel, Field
from fastworkflow.planning import run


class Signature:
    """Add a note with an equals sign."""

    class Input(BaseModel):
        member: str = Field(description="the member's name")


class PlanGenerator:
    def note(self, input):
        return [run("add_note", text="a=b"),
                run("add_note", text="x, y=z"),
                run("add_note", text="see (a=b)")]
'''
    folder = _library_workflow(
        tmp_path,
        {"Library/bad_command": bad_command, "Record/quoted_note": quoted_note},
    )
    sigs = workflow_signatures(folder)

    with command_inputs_for_steps(sigs):
        assert run("find_book", query="Dune") == "find_book query=Dune"
        with pytest.raises(
            StepFormError,
            match="a step passes title to 'find_book', whose Signature.Input has no such field",
        ):
            run("find_book", title="Dune")
        with pytest.raises(
            StepFormError,
            match="a step passes branch to 'list_branches', whose Signature.Input has no such field",
        ):
            run("list_branches", branch="Central")

    bad_path = os.path.join(folder, "_commands", "Library", "bad_command.py")
    loaded_bad = workflow_agent._read_planning_command_file("Library/bad_command", bad_path, folder)
    problems = [
        p.replace(folder + os.sep, "")
        for p in workflow_agent.step_command_problems(loaded_bad.command, folder)
    ]
    assert problems == [
        "_commands/Library/bad_command.py: a step runs 'find_books', which is not a command of the workflow",
        "_commands/Library/bad_command.py: a step passes title to 'find_book', whose Signature.Input has no such field",
    ]

    # Quoted values holding "a=b", "x, y=z", or "see (a=b)" do not report spurious keys.
    note_path = os.path.join(folder, "_commands", "Record", "quoted_note.py")
    loaded_note = workflow_agent._read_planning_command_file("Record/quoted_note", note_path, folder)
    assert workflow_agent.step_command_problems(loaded_note.command, folder) == []


# ----------------------------------------------------------------------
# Step 2: a note that holds a condition is a preview --check warning
# ----------------------------------------------------------------------

def test_a_note_holding_a_condition_warns_on_preview_check_and_when_or_bare_only_do_not(tmp_path, capsys):
    bad_note = '''from pydantic import BaseModel, Field
from fastworkflow.planning import run


class Signature:
    """Add a note."""

    class Input(BaseModel):
        text: str = Field(description="the note")


class PlanGenerator:
    def note(self, input):
        return [run("add_note", text=input.text).note("only when the member asked")]
'''
    bad_hand_note = '''from pydantic import BaseModel, Field


class Signature:
    """Renew a loan."""

    class Input(BaseModel):
        loan: str = Field(description="the loan")


class PlanGenerator:
    def check(self, input):
        return ["show_notes (if the member has any)"]
'''
    good_steps = '''from pydantic import BaseModel, Field
from fastworkflow.planning import run, when

from .find_book import Signature as FindBook


class Signature:
    """Check loans and notes."""

    class Input(BaseModel):
        title: str = Field(description="the book's title")
        text: str = Field(description="the note")


class PlanGenerator:
    def find(self, input) -> FindBook.Output:
        return [
            run("find_book", query=input.title).note("the first page"),
            run("find_book", query=input.title).note("first page only"),
        ]

    def details(self, input, find):
        if not find.book_uids:
            return []
        return [
            run("add_note", text=input.text).note("the number only"),
            run("add_note", text=input.text).note("only if the member asked"),
            run("list_loans", all_pages=True),
            when("the member asked", run("add_note", text=input.text)),
        ]
'''
    folder = _library_workflow(
        tmp_path,
        {
            "Record/bad_note": bad_note,
            "Record/bad_hand_note": bad_hand_note,
            "Library/good_steps": good_steps,
        },
    )
    sigs = workflow_signatures(folder)

    bad_path = os.path.join(folder, "_commands", "Record", "bad_note.py")
    loaded_bad = workflow_agent._read_planning_command_file("Record/bad_note", bad_path, folder)
    assert workflow_agent.step_command_problems(loaded_bad.command, folder) == []
    bad_note_warnings = [
        w.replace(folder + os.sep, "")
        for w in planning_commands.check_note_condition_steps(loaded_bad.command, sigs)
    ]
    assert bad_note_warnings == [
        "_commands/Record/bad_note.py: phase 'note', step 'add_note text=<text> (only when the member asked)': "
        "the note holds a condition, but code never reads a note, so add_note would run every time. "
        'Decide it in code with if, or write when("the member asked", "add_note text=<text>") for the agent to decide'
    ]

    hand_path = os.path.join(folder, "_commands", "Record", "bad_hand_note.py")
    loaded_hand = workflow_agent._read_planning_command_file("Record/bad_hand_note", hand_path, folder)
    assert workflow_agent.step_command_problems(loaded_hand.command, folder) == []
    hand_warnings = [
        w.replace(folder + os.sep, "")
        for w in planning_commands.check_note_condition_steps(loaded_hand.command, sigs)
    ]
    assert hand_warnings == [
        "_commands/Record/bad_hand_note.py: phase 'check', step 'show_notes (if the member has any)': "
        "the note holds a condition, but code never reads a note, so show_notes would run every time. "
        'Decide it in code with if, or write when("the member has any", "show_notes") for the agent to decide'
    ]

    loaded_good = workflow_agent._read_planning_command_file(
        "Library/good_steps",
        os.path.join(folder, "_commands", "Library", "good_steps.py"),
        folder,
    )
    assert workflow_agent.step_command_problems(loaded_good.command, folder) == []
    assert any("only when find.book_uids" in s for s in loaded_good.command.template)
    good_warnings = planning_commands.check_note_condition_steps(loaded_good.command, sigs)
    assert len(good_warnings) == 1
    assert "only if the member asked" in good_warnings[0]
    assert not any("first page only" in w for w in good_warnings)
    assert not any("the number only" in w for w in good_warnings)
    assert {name for name, _, _ in workflow_agent.load_planning_commands(folder)} == {
        "Record/bad_note",
        "Record/bad_hand_note",
        "Library/good_steps",
    }

    out_dir = str(tmp_path / "previews")
    command_preview.write_previews(folder, out_dir)
    capsys.readouterr()
    rc = command_preview.preview_main(
        argparse.Namespace(workflow_folder=folder, out=out_dir, check=True)
    )
    assert rc == 0
    note_lines = [
        line.replace(folder + os.sep, "")
        for line in capsys.readouterr().out.splitlines()
        if "the note holds a condition" in line
    ]
    assert len(note_lines) == 3
    assert {line.split(":")[0] for line in note_lines} == {
        "_commands/Record/bad_note.py",
        "_commands/Record/bad_hand_note.py",
        "_commands/Library/good_steps.py",
    }


def test_pick_without_named_is_a_planning_command_load_error(tmp_path):
    bad_pick = '''from pydantic import BaseModel, Field
from fastworkflow.planning import run

from .find_book import Signature as FindBook


class Signature:
    """Open a book without naming the row."""

    class Input(BaseModel):
        title: str = Field(description="the book's title")


class PlanGenerator:
    def find(self, input) -> FindBook.Output:
        return [run("find_book", query=input.title)]

    def book(self, input, find):
        return [run("open_book", named="")]
'''
    folder = _library_workflow(tmp_path, {"Library/bad_pick": bad_pick})
    path = os.path.join(folder, "_commands", "Library", "bad_pick.py")
    with pytest.raises(
        PlanningCommandFormatError,
        match=r"bad_pick\.py: phase 'book' fails while its template is built .*"
        r"run\('open_book'\): named= is the name the row is picked by",
    ):
        workflow_agent._read_planning_command_file("Library/bad_pick", path, folder)
    assert {name for name, _, _ in workflow_agent.load_planning_commands(folder)} == set()


# ----------------------------------------------------------------------
# Step 3: the examples guard, and quoted values in code-run steps
# ----------------------------------------------------------------------

def test_code_runs_quoted_values_and_example_values_while_hand_typed_and_cme_keep_their_guards(
    library_env,
):
    # 1. Values holding "(", "a=b", "<link>", "...", ';', and '"' bind whole when written with run(),
    # and so does a value equal to one of the field's examples ("the cover is torn").
    special_values = [
        "prefers email (not phone)",
        "a=b",
        "see <link>",
        "wait...",
        'say "hi"',
        "the cover is torn",  # equal to AddNote.Input.text's examples[0]
    ]

    class WriteNotes:
        def find(self, input) -> FoundBooks:
            return [run("find_book", query=input.title)]

        def open(self, input, find) -> OpenedBook:
            return [run("open_book", named=input.title)]

        def notes(self, open):
            return [run("add_note", text=v).note("for the record") for v in special_values]

        def __result__(self, open):
            return f"Notes were added to {open.book_uid}."

    # LibraryRunner reads wf.context["by_code"], which run_execute_workflow_query sets for
    # code-run steps and clears in its finally block.
    orig_extract = ParameterExtraction._extract_parameters_from_key_values
    library_env.planning_command = _build_planning_command(WriteNotes)

    # First verify the parser without code_written takes a value equal to an example like any other
    # (bd fix-qjne.21 follow-up: no examples guard), declines placeholders,
    # and drops the trailing parenthetical on the unquoted f-string form.
    example_bound = orig_extract('add_note text="the cover is torn"', AddNote.Input, "add_note")
    assert example_bound is not None and example_bound.text == "the cover is torn"
    assert orig_extract('add_note text="see <link>"', AddNote.Input, "add_note") is None
    assert orig_extract('add_note text="wait..."', AddNote.Input, "add_note") is None
    assert orig_extract('add_note text="a=b"', AddNote.Input, "add_note") is not None
    fstring_step = f"add_note text={'prefers email (not phone)'}"
    fstring_bound = orig_extract(fstring_step, AddNote.Input, "add_note")
    assert fstring_bound is not None and fstring_bound.text == "prefers email"
    fstring_plan_step = finish_check.parse_plan(f"1. {fstring_step}", ["add_note"])[0]
    assert planning_phases.code_step(fstring_plan_step, AddNote.Input) == "add_note text=prefers email"

    # Now run the skill end-to-end through the phase runner and verify every note bound whole.
    lib = library_env.wf.root
    before_notes = list(lib.books["b1"].notes)
    result = library_env.ctx.process_turn("look up Dune")

    assert result.status == TurnStatus.COMPLETED
    assert library_env.model.asked == []
    added = lib.books["b1"].notes[len(before_notes):]
    assert added == special_values
    # None of the ".note('for the record')" text was sent to the command.
    assert all("for the record" not in c for c in library_env.runner.sent)
    # After the turn, by_code is cleared from the workflow context, and a user-typed
    # command path takes an example value like any other.
    assert "by_code" not in library_env.wf.context
    user_code_written = bool(library_env.wf.context.get("by_code"))
    user_bound = orig_extract(
        'add_note text="the cover is torn"',
        AddNote.Input,
        "add_note",
        code_written=user_code_written,
    )
    assert user_bound is not None and user_bound.text == "the cover is torn"


def test_the_cme_takes_an_example_value_in_a_step_the_agent_wrote(library_env):
    """Agent ``execute_workflow_query`` has no examples guard any more (bd fix-qjne.21 follow-up): a value equal to
    one of the field's examples binds like any other."""
    lib = library_env.wf.root
    book_cls = type(lib.books["b1"])
    lib.books["b5"] = book_cls(lib, "b5", "Dune", "Frank Herbert", 1, "Riverside")

    class Plan:
        def find(self, input) -> FoundBooks:
            return [run("find_book", query=input.title)]

        def book(self, input, find):
            return [run("open_book", named=input.title)]

        def __result__(self):
            return "The book was opened."

    library_env.planning_command = _build_planning_command(Plan)
    before_notes = list(lib.books["b1"].notes)
    library_env.model.run("open_book book_uid=b1")
    library_env.model.run("add_note text=the cover is torn")
    library_env.model.run("add_note text=spine is cracked")
    library_env.model.finish()
    result = library_env.ctx.process_turn("look up Dune")

    assert result.status == TurnStatus.COMPLETED
    assert lib.books["b1"].notes[len(before_notes):] == ["the cover is torn", "spine is cracked"]
    assert "add_note text=the cover is torn" in library_env.runner.sent
    assert "add_note text=spine is cracked" in library_env.runner.sent
    assert "by_code" not in library_env.wf.context


# ----------------------------------------------------------------------
# Step 1a: pick from the listing the call read
# ----------------------------------------------------------------------

def test_pick_without_uid_and_error_forms():
    assert run("open_book", named="Dune") == "open_book with the uid of the Dune match"
    assert run("open_book", named="Dune", book_uid=None) == (
        "open_book with the uid of the Dune match"
    )
    assert run("open_book", named="Dune", book_uid="b2") == "open_book book_uid=b2"
    assert run("open_book") == "open_book"   # no named=: a plain step
    with pytest.raises(StepFormError, match="named= is the name the row is picked by"):
        run("open_book", named="  ")

    class OpenBookInput(BaseModel):
        book_uid: str

    with command_inputs_for_steps({"Library/open_book": SimpleNamespace(Input=OpenBookInput)}):
        with pytest.raises(StepFormError):
            run("open_book", named="Dune", book_uid="b1", member_uid="m1")
        with pytest.raises(StepFormError):
            run("open_book", named="Dune", title="Dune")
    class TwoFieldInput(BaseModel):
        book_uid: str
        copies: int = 1

    with command_inputs_for_steps({"open_book": SimpleNamespace(Input=TwoFieldInput)}):
        with pytest.raises(StepFormError, match="takes no other input"):
            run("open_book", named="Dune", copies=2)

    with command_inputs_for_steps({"Library/open_book": SimpleNamespace(Input=OpenBookInput)},
                                  collect=True) as (_, steps):
        run("open_book", named="Dune")
    assert steps == [("open_book", ())]   # no input passed: the row is opened by name


def _qualified(workflow, name: str):
    routing = fastworkflow.RoutingRegistry.get_definition(workflow.folderpath)
    for ctx in (workflow._current_command_context_name, "*"):
        for candidate in routing.get_command_names(ctx):
            if candidate.split("/")[-1] == name:
                return candidate
    for candidate in routing.routing_definition_map:
        if candidate != "wildcard" and candidate.split("/")[-1] == name:
            return candidate
    return None


class LibraryRunner:
    """Runs the library copy's commands in code, as the NLU would route them."""

    def __init__(self, wf):
        self.wf = wf
        self.sent: list[str] = []
        #: When set, append ``Next page: start=…`` to ``find_book`` observations that still
        #: have rows (the library command returns JSON only; code reads paging from the text).
        self.name_find_book_next_pages = False

    def __call__(self, session, command: str):
        self.sent.append(command)
        wf = self.wf
        name = command.split()[0]
        if name in ("go_up", "reset_context"):
            if name == "reset_context" or wf.get_parent(wf._current_command_context) is None:
                wf.record = wf.root
            else:
                wf.record = wf.get_parent(wf._current_command_context)
            return fastworkflow.CommandOutput(
                command_name=f"IntentDetection/{name}",
                command_response=fastworkflow.CommandResponse(
                    response=f"Context is now '{wf._current_command_context_displayname}'"
                ),
            )
        # As the CME walk does (3.9): a name on the lookup path runs bound to the record
        # of its scope; a name of the current scope runs on the current object.
        from fastworkflow.core.context_navigation import command_on_path

        found = command_on_path(wf, name)
        if found is not None and len(found[1]) == 1:
            scope, (qualified,) = found
            bound_record = scope.record
        else:
            qualified = _qualified(wf, name)
            bound_record = wf._current_command_context
        routing = fastworkflow.RoutingRegistry.get_definition(wf.folderpath)
        cls = routing.get_command_class(qualified, fastworkflow.ModuleType.COMMAND_PARAMETERS_CLASS)
        gen_cls = routing.get_command_class(
            qualified, fastworkflow.ModuleType.RESPONSE_GENERATION_INFERENCE
        )
        params = None
        if cls is not None:
            by_code = bool(wf.context.get("by_code"))
            params = (
                ParameterExtraction._extract_parameters_from_key_values(
                    command, cls, name, code_written=by_code
                )
                or ParameterExtraction._extract_parameters_from_bare(command, cls, name)
            )
        wf._command_context_for_response_generation = bound_record
        raw = call_response_generator(gen_cls(), wf, command, params)
        if isinstance(raw, fastworkflow.CommandOutput):
            out = raw
        elif isinstance(raw, BaseModel):
            out = fastworkflow.CommandOutput(
                command_name=qualified,
                command_parameters=params,
                command_response=fastworkflow.CommandResponse(
                    response=raw.model_dump_json(), output=raw
                ),
            )
        else:
            out = fastworkflow.CommandOutput(
                command_name=qualified,
                command_parameters=params,
                command_response=fastworkflow.CommandResponse(response=str(raw)),
            )
        out.command_name = qualified
        out.command_parameters = params
        if self.name_find_book_next_pages and name == "find_book":
            data = out.command_response.output
            if data is not None and hasattr(data, "book_uids") and hasattr(data, "total"):
                shown = (out.command_parameters.start or 0) + len(data.book_uids)
                if shown < data.total:
                    out.command_response.response = (
                        f"{out.command_response.response}\nNext page: start={shown}"
                    )
        return out


def script_every_agent(monkeypatch, model) -> None:
    """Send every agent's model calls to *model*, the nested frames' agents included.

    A planning command's frame builds its agent when the call runs, so no agent exists to
    patch in advance. The class method is patched instead, and *model* is told which agent
    asks (``model.agent``) before each call, so its scripted steps read that agent's modules.
    """
    def call(agent, *args, **kwargs):
        model.agent = agent
        return model(*args, **kwargs)

    monkeypatch.setattr(fastWorkflowReAct, "_call_with_potential_trajectory_truncation", call)


def script_command_extraction(monkeypatch, wf, extracted: dict[str, dict] | None = None) -> None:
    """Stand in for the command-extraction hop (the CME's ``wildcard`` action) on a copy.

    A copy has no trained intent models, so the NLU cannot run there. This takes the
    command name and its ``name key=value`` arguments the way the NLU's extraction would
    hand them over, and the rest of the dispatch is real: ``_invoke_command_impl`` decides
    what the name is (planning or execution) and what runs. The arguments then go through
    the CME's one validation step, ``InputForParamExtraction.validate_parameters``; a refusal
    comes back as the failed output the CME gives. *extracted* maps a qualified command name
    to the values the extraction returned in place of the parsed ones (a value the step does
    not write, for one). Every other action is passed through to
    ``CommandExecutor.perform_action`` unchanged.
    """
    original = CommandExecutor.perform_action

    def extract(cls, workflow, action):
        if action.command_name != "wildcard":
            return original(workflow, action)
        name = action.command.split()[0].lstrip("/")
        # Planning commands are not in the routing map (_qualified finds execution commands only).
        qualified = (_resolve_planning_command_name(wf.folderpath, name)
                     or _qualified(wf, name))
        if qualified is None:
            return fastworkflow.CommandOutput(
                command_response=fastworkflow.CommandResponse(
                    response=f"Unknown command {name}", success=False),
                command_handled=True,
            )
        if qualified in core_command_names():
            # A core command (go_up, reset_context) is not routed to the app workflow: the
            # wildcard runs it on the CME workflow, which holds app_workflow in its context, and
            # hands the executor its output as handled (wildcard.py, the startup_action path).
            core = original(workflow, fastworkflow.Action(command_name=qualified,
                                                          command=action.command))
            core.command_response.artifacts["command_handled"] = True
            return core
        # What the CME's wildcard command does for a routed command (3.9): a name on the lookup
        # path runs bound to the record of its scope; any other name runs on the current object.
        from fastworkflow.core.context_navigation import command_on_path

        found = command_on_path(wf, name)
        if found is not None and len(found[1]) == 1:
            qualified = found[1][0]
            wf._command_context_for_response_generation = found[0].record
        else:
            wf._command_context_for_response_generation = wf._current_command_context
        routing = fastworkflow.RoutingRegistry.get_definition(wf.folderpath)
        cls_params = routing.get_command_class(
            qualified, fastworkflow.ModuleType.COMMAND_PARAMETERS_CLASS)
        params = None
        if cls_params is not None:
            params = (
                ParameterExtraction._extract_parameters_from_key_values(
                    action.command, cls_params, name, code_written=False)
                or ParameterExtraction._extract_parameters_from_bare(action.command, cls_params, name)
            )
            for field_name, value in (extracted or {}).get(qualified, {}).items():
                setattr(params, field_name, value)
            if params is not None:
                is_valid, error_msg, _, _ = InputForParamExtraction.create(
                    wf, qualified, action.command).validate_parameters(wf, qualified, params)
                if not is_valid:
                    return fastworkflow.CommandOutput(
                        command_name=qualified,
                        command_response=fastworkflow.CommandResponse(
                            response=f"PARAMETER EXTRACTION ERROR FOR COMMAND '{qualified}'\n{error_msg}",
                            success=False),
                    )
        return fastworkflow.CommandOutput(
            command_response=fastworkflow.CommandResponse(
                response="",
                artifacts={"command_name": qualified, "cmd_parameters": params,
                           "command": action.command},
            ),
            success=True,
            command_handled=False,
        )

    monkeypatch.setattr(CommandExecutor, "perform_action", classmethod(extract))

    # fix-3rsq.12.early: the executor frames a returned Signature.Output itself (design 3.14), so this
    # test seam no longer wraps the call; the library's commands run through the real executor.


@pytest.fixture
def library_env(tmp_path, initialized_fastworkflow, monkeypatch):
    """A runnable library workflow in *tmp_path* driven through the real phase runner."""
    folder = _library_workflow(tmp_path)
    ctx, wf = _make_agent_ctx(folder, monkeypatch)
    sink = RecordingSink()
    ctx.set_trace_sink(sink)
    ctx.push_active_workflow(wf)

    runner = LibraryRunner(wf)
    runner(ctx, "startup")

    agent = initialize_workflow_tool_agent(ctx)
    _set_agents(ctx, agent)
    model = Model(agent)
    monkeypatch.setattr(agent, "_call_with_potential_trajectory_truncation", model)
    monkeypatch.setattr(
        CommandExecutor,
        "invoke_command",
        classmethod(lambda cls, session, command: runner(session, command)),
    )

    state = SimpleNamespace(
        ctx=ctx,
        wf=wf,
        sink=sink,
        agent=agent,
        model=model,
        runner=runner,
        planning_command=None,
        args={"title": "Dune"},
    )

    def fake_plan(user_query, session, with_agent_inputs_and_trajectory=False,
                  planner_lm=None, planning_command=None, **kwargs):
        if planning_command is None:
            return user_query
        call = PlanningCommandCallPlan(
            plan="",
            args=dict(state.args),
            notes=[],
            prediction=None,
            phases=call_phases(planning_command, dict(state.args)),
            steps_after=[],
            steps_before=[],
        )
        session._phased_planning_command_call = (planning_command, call)
        session._initial_plan_text = ""
        return user_query

    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps", fake_plan)
    from tests.conftest import script_plan

    script_plan(monkeypatch, lambda text: state.planning_command)
    monkeypatch.setattr(
        "fastworkflow.agent.workflow_agent.split_into_subtasks",
        lambda *args, **kwargs: ["look up the book"],
    )
    monkeypatch.setattr("fastworkflow.planning.planning_phases.write_answer", lambda query: "written")

    runner.sent.clear()
    yield state
    ctx.pop_active_workflow()


def _real_planning_command(qualified_name: str, rel_under_library: str):
    fpath = os.path.join(LIBRARY, rel_under_library)
    mod = python_utils.get_module(fpath, LIBRARY)
    return planning_commands.command_from_module(qualified_name, mod, fpath)


def _make_library_runner_env(
    tmp_path,
    initialized_fastworkflow,
    monkeypatch,
    *,
    extra_planning_commands: dict[str, str] | None = None,
    extra_commands: tuple[str, ...] = (),
    args: dict | None = None,
    real_dispatch: bool = False,
    command_texts: dict[str, str] | None = None,
    extracted: dict[str, dict] | None = None,
    real_folder: bool = False,
):
    """Like ``library_env``, on a copy that may include extra commands or skills.

    With *real_folder* the library folder itself runs (no copy; *extra_planning_commands*,
    *extra_commands* and *command_texts* must be empty), so the caller keeps its state root
    outside the folder.

    With *real_dispatch* the executor's own dispatch runs every command: the extraction
    hop is scripted (``script_command_extraction``, which takes *extracted*) and the nested
    frames' agents answer from ``state.nested`` (``script_every_agent``); ``state.runner``
    then only starts the library. Without it, ``LibraryRunner`` stands in for
    ``CommandExecutor.invoke_command``. *command_texts* replaces library command files in
    the copy (``_library_workflow``).
    """
    if real_folder:
        assert not (extra_planning_commands or extra_commands or command_texts), "the real folder is not a copy"
        folder = LIBRARY
    else:
        folder = _library_workflow(tmp_path, extra_planning_commands=extra_planning_commands,
                                   extra_commands=extra_commands, command_texts=command_texts)
    ctx, wf = _make_agent_ctx(folder, monkeypatch)
    sink = RecordingSink()
    ctx.set_trace_sink(sink)
    ctx.push_active_workflow(wf)

    runner = LibraryRunner(wf)
    runner(ctx, "startup")

    agent = initialize_workflow_tool_agent(ctx)
    _set_agents(ctx, agent)
    model = Model(agent)
    monkeypatch.setattr(agent, "_call_with_potential_trajectory_truncation", model)
    nested = Model(None)
    if real_dispatch:
        script_command_extraction(monkeypatch, wf, extracted)
        script_every_agent(monkeypatch, nested)
    else:
        monkeypatch.setattr(
            CommandExecutor,
            "invoke_command",
            classmethod(lambda cls, session, command: runner(session, command)),
        )

    state = SimpleNamespace(
        ctx=ctx,
        wf=wf,
        sink=sink,
        agent=agent,
        model=model,
        nested=nested,
        runner=runner,
        planning_command=None,
        args=args or {},
    )

    def fake_plan(user_query, session, with_agent_inputs_and_trajectory=False,
                  planner_lm=None, planning_command=None, **kwargs):
        if planning_command is None:
            return user_query
        call = PlanningCommandCallPlan(
            plan="",
            args=dict(state.args),
            notes=[],
            prediction=None,
            phases=call_phases(planning_command, dict(state.args)),
            steps_after=[],
            steps_before=[],
        )
        session._phased_planning_command_call = (planning_command, call)
        session._initial_plan_text = ""
        return user_query

    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps", fake_plan)
    from tests.conftest import script_plan

    script_plan(monkeypatch, lambda text: state.planning_command)
    monkeypatch.setattr(
        "fastworkflow.agent.workflow_agent.split_into_subtasks",
        lambda *args, **kwargs: ["look up the book"],
    )
    monkeypatch.setattr("fastworkflow.planning.planning_phases.write_answer", lambda query: "written")

    runner.sent.clear()
    return state


@pytest.fixture
def library_proof_env(tmp_path, initialized_fastworkflow, monkeypatch):
    state = _make_library_runner_env(
        tmp_path,
        initialized_fastworkflow,
        monkeypatch,
        extra_commands=_COPIED_PLANNING_COMMANDS,
    )
    yield state
    state.ctx.pop_active_workflow()


def _note_member_without_in_request() -> str:
    path = os.path.join(LIBRARY, "_commands", "Library", "note_member.py")
    text = open(path, encoding="utf-8").read()
    return text.replace(
        'member: str = Field(description="the member\'s name",\n'
        '                            json_schema_extra={"copied_from_command_text": True})',
        'member: str = Field(description="the member\'s name")',
    )


#: The phases' typed outputs: whole command Outputs (the facts are those commands' fields).
FoundBooks = FindBook.Output
OpenedBook = OpenBook.Output


def _build_planning_command(plan_cls, args_fields: dict[str, tuple[type, object]] | None = None):
    fields = args_fields or {"title": (str, Field(description="the book's title"))}
    input_cls = type(
        "Input",
        (BaseModel,),
        {
            "__annotations__": {k: t for k, (t, _) in fields.items()},
            **{k: v for k, (_, v) in fields.items()},
        },
    )
    sig_cls = type("Signature", (), {"__doc__": "Look up a book.", "Input": input_cls})
    module = types.ModuleType("book_lookup")
    module.Signature, module.PlanGenerator = sig_cls, plan_cls
    return planning_commands.command_from_module(
        "Library/book_lookup", module, "_commands/Library/book_lookup.py"
    ).command


def test_pick_in_a_later_phase_runs_by_code_on_the_one_exact_match(library_env):
    class Plan:
        def find(self, input) -> FoundBooks:
            return [run("find_book", query=input.title)]

        def book(self, input, find) -> OpenedBook:
            return [run("open_book", named=input.title)]

        def __result__(self, book):
            return f"{book.title} ({book.book_uid}) was opened."

    library_env.planning_command = _build_planning_command(Plan)
    result = library_env.ctx.process_turn("look up Dune")

    assert result.status == TurnStatus.COMPLETED
    assert library_env.model.asked == []
    # find_book query=Dune returned b1 ("Dune") and b2 ("Dune Messiah"); pick opened b1 in code.
    assert library_env.runner.sent == ["find_book query=Dune", "open_book book_uid=b1"]
    spans = library_env.sink.named(tracing.SPAN_PHASE)
    assert [s.attributes["phase"] for s in spans] == ["find", "book"]
    assert spans[1].attributes["code_stop"] == "done"
    assert spans[1].attributes["facts"] == {
        "book_uid": "b1", "title": "Dune", "author": "Frank Herbert", "copies": 3}


def test_pick_goes_to_the_agent_when_two_rows_or_none_match(library_env):
    class Plan:
        def find(self, input) -> FoundBooks:
            return [run("find_book", query=input.title)]

        def book(self, input, find):
            return [run("open_book", named=input.title)]

    library_env.planning_command = _build_planning_command(Plan)

    # 1. Two rows titled "Dune": add a second edition in the tmp copy's in-memory library.
    lib = library_env.wf.root
    book_cls = type(lib.books["b1"])
    lib.books["b5"] = book_cls(lib, "b5", "Dune", "Frank Herbert", 1, "Riverside")

    library_env.model.run("open_book book_uid=b1")
    library_env.model.finish()
    result = library_env.ctx.process_turn("look up Dune")

    assert result.status == TurnStatus.COMPLETED
    assert len(library_env.model.asked) == 2
    assert "1. open_book with the uid of the Dune match" in library_env.model.asked[0]["query"]
    spans = library_env.sink.named(tracing.SPAN_PHASE)
    assert spans[1].attributes["code_stop"] == "open step 1"

    # 2. No row matches the named title ("Dune" when only "Dune 1" and "Dune Messiah" exist).
    del lib.books["b5"]
    lib.books["b1"].title = "Dune 1"
    library_env.wf.record = lib
    library_env.runner.sent.clear()
    library_env.model.asked.clear()
    library_env.model.run("open_book book_uid=b1")
    library_env.model.finish()

    result2 = library_env.ctx.process_turn("look up Dune")
    assert result2.status == TurnStatus.COMPLETED
    assert len(library_env.model.asked) == 2
    assert "1. open_book with the uid of the Dune match" in library_env.model.asked[0]["query"]


def test_pick_chooses_the_listing_whose_uid_list_fits_the_command_parameter(library_env):
    # find_member query=Dune runs after find_book query=Dune and finds a member named Dune,
    # but open_book's book_uid parameter still picks from find_book's book_uids.
    lib = library_env.wf.root
    member_cls = type(lib.members["m1"])
    lib.members["m9"] = member_cls(lib, "m9", "Dune")

    class Plan:
        def find(self, input) -> FoundBooks:
            return [
                run("find_book", query=input.title),
                run("find_member", query=input.title),
            ]

        def book(self, input, find) -> OpenedBook:
            return [run("open_book", named=input.title)]

        def __result__(self, book):
            return f"{book.book_uid} was opened."

    library_env.planning_command = _build_planning_command(Plan)
    result = library_env.ctx.process_turn("look up Dune")

    assert result.status == TurnStatus.COMPLETED
    assert library_env.model.asked == []
    assert library_env.runner.sent == [
        "find_book query=Dune",
        "find_member query=Dune",
        "open_book book_uid=b1",
    ]


def test_pick_uses_an_explicit_uid_as_given(library_env):
    class Plan:
        def find(self, input) -> FoundBooks:
            return [run("find_book", query=input.title)]

        def book(self, input, find) -> OpenedBook:
            return [run("open_book", named=input.title, book_uid=find.book_uids[-1])]

        def __result__(self, book):
            return f"{book.book_uid} was opened."

    library_env.planning_command = _build_planning_command(Plan)
    result = library_env.ctx.process_turn("look up Dune")

    assert result.status == TurnStatus.COMPLETED
    assert library_env.model.asked == []
    assert library_env.runner.sent == ["find_book query=Dune", "open_book book_uid=b2"]


def test_pick_joins_pages_of_a_full_list_listing(library_env, monkeypatch):
    # Shrink PAGE_SIZE to 1 on the tmp copy's library module so find_book query="Frank Herbert"
    # has b1 ("Dune") on page 1 and b2 (renamed "Frank Herbert") on page 2, and run("open_book",
    # named="Frank Herbert") in the next phase picks b2 from the joined pages.
    lib = library_env.wf.root
    lib_mod = sys.modules[type(lib).__module__]
    monkeypatch.setattr(lib_mod, "PAGE_SIZE", 1)
    lib.books["b2"].title = "Frank Herbert"
    # Real find_book only returns structured Output (book_uids, total); it does not write
    # "Next page: start=…" in the response. Code reads that phrase from the observation text,
    # so the harness names the next page the way paged commands do elsewhere in the suite.
    library_env.runner.name_find_book_next_pages = True

    class AuthorPlan:
        def find(self, input) -> FoundBooks:
            return [run("find_book", query="Frank Herbert", all_pages=True)]

        def book(self, input, find) -> OpenedBook:
            return [run("open_book", named="Frank Herbert")]

        def __result__(self, book):
            return f"{book.book_uid} was opened."

    library_env.planning_command = _build_planning_command(AuthorPlan)

    result = library_env.ctx.process_turn("look up Frank Herbert")
    assert result.status == TurnStatus.COMPLETED
    assert library_env.model.asked == []
    assert library_env.runner.sent == [
        'find_book query="Frank Herbert"',
        'find_book query="Frank Herbert" start=1',
        "open_book book_uid=b2",
    ]


@pytest.mark.parametrize("child_range", [True, False], ids=["child_range", "no_child_range"])
def test_pick_skips_a_child_listing_inside_a_child_range(library_env, monkeypatch, child_range):
    # The find phase lists Dune in code (step 0), then the agent lists it again (step 1), as a
    # child's run would. That second run finds a second "Dune" (b5), so its listing has two
    # exact matches and the parent's has one. With step 1 in a child range on the top frame,
    # the pick reads the parent's listing and opens b1 in code; without it, the pick reads
    # the later listing, finds two matches, and goes to the agent.
    lib = library_env.wf.root
    book_cls = type(lib.books["b1"])
    runner = library_env.runner

    def add_second_dune_before_the_second_listing(cls, session, command):
        if runner.sent == ["find_book query=Dune"]:
            lib.books["b5"] = book_cls(lib, "b5", "Dune", "Frank Herbert", 1, "Riverside")
            if child_range:
                # The child's run is about to take step 1: its range is recorded now, after
                # the turn's run start has cleared the ranges.
                library_env.ctx._top_frame().child_step_ranges = [[1, 1]]
        return runner(session, command)

    monkeypatch.setattr(CommandExecutor, "invoke_command",
                        classmethod(add_second_dune_before_the_second_listing))

    class Plan:
        def find(self, input) -> FoundBooks:
            return [run("find_book", query=input.title), "look up the Dune books again"]

        def book(self, input, find) -> OpenedBook:
            return [run("open_book", named=input.title)]

        def __result__(self, book):
            return f"{book.book_uid} was opened."

    library_env.planning_command = _build_planning_command(Plan)
    library_env.model.run("find_book query=Dune")
    library_env.model.finish()
    if not child_range:
        library_env.model.run("open_book book_uid=b1")
        library_env.model.finish()

    result = library_env.ctx.process_turn("look up Dune")

    # The steps are where the test said: the parent's listing at 0, the second at 1, the pick at 3.
    rows = archive_for_path(observability_db_path(library_env.ctx)).command_runs(
        scope_for_host(library_env.ctx))
    assert [(row["step_index"], row["command"]) for row in rows] == [
        (0, "Library/find_book"), (1, "Library/find_book"), (3, "Library/open_book")]
    assert result.status == TurnStatus.COMPLETED
    book_span = library_env.sink.named(tracing.SPAN_PHASE)[1]
    if child_range:
        assert book_span.attributes["code_stop"] == "done"
        assert book_span.attributes["steps_by_code"] == 1
        assert library_env.runner.sent == [
            "find_book query=Dune", "find_book query=Dune", "open_book book_uid=b1"]
        assert len(library_env.model.asked) == 2
    else:
        assert book_span.attributes["code_stop"] == "open step 1"
        assert book_span.attributes["steps_by_code"] == 0
        assert "1. open_book with the uid of the Dune match" in library_env.model.asked[2]["query"]


def test_runs_outside_ranges_keeps_runs_outside_every_range():
    def row(step_index, command):
        return {"alias": f"O{step_index}", "step_index": step_index, "ordinal": 1,
                "command": command, "success": True, "context_clause": None,
                "context_name": None, "input": {"query": "Dune"}, "output": None}

    runs = [row(2, "Library/find_book"), row(3, "Library/find_book"),
            row(4, "Library/find_member"), row(5, "Library/find_book"), row(6, "Library/find_book")]
    no_step = {"alias": "", "ordinal": 1, "command": "Library/find_book", "success": True}
    runs_with_no_step = [*runs, no_step]

    assert runs_outside_ranges(runs_with_no_step, []) == runs_with_no_step
    kept = runs_outside_ranges(runs_with_no_step, [[3, 5]])
    assert [run.get("step_index") for run in kept] == [2, 6, None]
    assert kept == [runs[0], runs[4], no_step]


# ----------------------------------------------------------------------
# Step 4: preview --check warns on hand-typed forms without failing
# ----------------------------------------------------------------------

def test_hand_typed_forms_get_their_warnings_and_preview_check_exits_zero(tmp_path, capsys):
    hand_typed = '''from pydantic import BaseModel, Field


class Signature:
    """Exercise every hand-typed step form."""

    class Input(BaseModel):
        title: str = Field(description="the book's title")
        text: str = Field(default="prefers email (not phone)", description="the note")


class PlanGenerator:
    def branches(self):
        return ["list_branches"]

    def search(self, input):
        return [
            f"find_book query={input.title}",
            f"add_note text={'prefers email (not phone)'}",
            "open_book with the uid of the <title> match",
            "list_loans (full list)",
            "only when the book has notes, show_notes",
            "do not run add_note",
            "say what was found",
        ]
'''
    helper_written = '''from pydantic import BaseModel, Field
from fastworkflow.planning import do_not_run, run, when

from .find_book import Signature as FindBook


class Signature:
    """Exercise every helper-written step form."""

    class Input(BaseModel):
        title: str = Field(description="the book's title")
        text: str = Field(description="the note")


class PlanGenerator:
    def branches(self):
        return [run("list_branches")]

    def find(self, input) -> FindBook.Output:
        return [run("find_book", query=input.title).note("the first page")]

    def book(self, input, find):
        if not find.book_uids:
            return []
        return [
            run("open_book", named=input.title),
            run("list_loans", all_pages=True),
            when("the member asked", run("add_note", text=input.text)),
            do_not_run("add_note"),
            "say what was found",
        ]
'''
    folder = _library_workflow(
        tmp_path,
        {
            "Library/hand_typed": hand_typed,
            "Library/helper_written": helper_written,
        },
    )
    out_dir = str(tmp_path / "previews")
    command_preview.write_previews(folder, out_dir)
    capsys.readouterr()

    # preview --check exits 0 and prints the warnings for hand_typed, none for helper_written.
    rc = command_preview.preview_main(
        argparse.Namespace(workflow_folder=folder, out=out_dir, check=True)
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    rel_lines = [
        line.replace(folder + os.sep, "")
        for line in stdout.splitlines()
        if "written by hand" in line
    ]
    assert rel_lines == [
        "_commands/Library/hand_typed.py: phase 'branches', step 'list_branches': written by hand; write run(...) so that code reads it as you mean",
        "_commands/Library/hand_typed.py: phase 'search', step 'find_book query=<title>': written by hand; write run(...) so that code reads it as you mean",
        "_commands/Library/hand_typed.py: phase 'search', step 'add_note text=prefers email (not phone)': written by hand; write run(...) so that code reads it as you mean",
        "_commands/Library/hand_typed.py: phase 'search', step 'open_book with the uid of the <title> match': written by hand; write run(..., named=...) so that code reads it as you mean",
        "_commands/Library/hand_typed.py: phase 'search', step 'list_loans (full list)': written by hand; write run(..., all_pages=True) so that code reads it as you mean",
        "_commands/Library/hand_typed.py: phase 'search', step 'only when the book has notes, show_notes': written by hand; write when(...) so that code reads it as you mean",
        "_commands/Library/hand_typed.py: phase 'search', step 'do not run add_note': written by hand; write do_not_run(...) so that code reads it as you mean",
    ]
    assert not any("helper_written" in line for line in rel_lines)

    # Also verify the library's loadable planning commands (overdue_summary, Book/loan_report) get no warnings.
    sigs = workflow_signatures(LIBRARY)
    for qname, rel_path in (
        ("Book/loan_report", "fastworkflow/examples/library/_commands/Book/loan_report.py"),
        ("Library/overdue_summary", "fastworkflow/examples/library/_commands/Library/overdue_summary.py"),
    ):
        fpath = os.path.join(ROOT, rel_path)
        mod = python_utils.get_module(fpath, LIBRARY)
        sf = planning_commands.command_from_module(qname, mod, fpath)
        assert planning_commands.check_hand_typed_steps(sf, sigs) == []


# ----------------------------------------------------------------------
# Library proof (13.10)
# ----------------------------------------------------------------------

# Pins today's load state for every library ``PlanGenerator``; update rows when Phase 3
# (``find_record`` union return) and Phase 11 (``in_request`` on str fields) land — do not
# delete ``test_library_planning_commands_load_inventory``.
# The ``find_record`` union return annotation loads since Phase 3 step 3a.
# ``in_request`` on ``str`` fields loads since Phase 3 step fix-3rsq.3.9.
_LIBRARY_PLANNING_INVENTORY = (
    ("Book/loan_report", "_commands/Book/loan_report.py", True, "", ""),
    ("Book/shelf_report", "_commands/Book/shelf_report.py", True, "", ""),
    ("Library/overdue_summary", "_commands/Library/overdue_summary.py", True, "", ""),
    ("Library/author_books", "_commands/Library/author_books.py", True, "", ""),
    ("Library/book_by_title", "_commands/Library/book_by_title.py", True, "", ""),
    ("Library/book_loans", "_commands/Library/book_loans.py", True, "", ""),
    ("Library/count_books", "_commands/Library/count_books.py", True, "", ""),
    ("Library/find_record", "_commands/Library/find_record.py", True, "", ""),
    ("Library/member_report", "_commands/Library/member_report.py", True, "", ""),
    ("Library/note_member", "_commands/Library/note_member.py", True, "", ""),
)


def test_library_planning_commands_load_inventory():
    """Every ``PlanGenerator`` under the real library folder: load status for 13.10."""
    sigs = workflow_signatures(LIBRARY)
    for qname, rel, expect_load, err_key, phase in _LIBRARY_PLANNING_INVENTORY:
        fpath = os.path.join(LIBRARY, rel)
        text = open(fpath, encoding="utf-8").read()
        imports_planning = "fastworkflow.planning" in text
        assert imports_planning, f"{qname} should import from fastworkflow.planning"
        hand = []
        try:
            sf = _real_planning_command(qname, rel)
            problems = workflow_agent.step_command_problems(sf.command, LIBRARY)
            loads = not problems
            hand = planning_commands.check_hand_typed_steps(sf, sigs)
        except PlanningCommandFormatError as error:
            loads = False
            assert err_key in str(error), (qname, error)
        assert loads == expect_load, qname
        if loads:
            assert hand == [], qname
        if not expect_load:
            assert phase
    # Phase 5 (fix-3rsq.5.10): the folder loads with no field-source error, and every row that
    # loads is a planning command the runtime can run (Library/book_loans calls book_by_title).
    res = planning_commands.resolve_field_sources(LIBRARY)
    assert res.errors == ()
    loaded = {qname for qname, _, expect_load, _, _ in _LIBRARY_PLANNING_INVENTORY if expect_load}
    assert loaded <= set(res.planning_commands)


def test_library_overdue_summary_from_real_module_runs_code_steps(library_proof_env):
    sf = _real_planning_command("Library/overdue_summary", "_commands/Library/overdue_summary.py")
    assert workflow_agent.step_command_problems(sf.command, LIBRARY) == []
    assert planning_commands.check_hand_typed_steps(sf, workflow_signatures(LIBRARY)) == []

    library_proof_env.planning_command = sf.command
    library_proof_env.args = {}
    result = library_proof_env.ctx.process_turn("library overview")

    assert result.status == TurnStatus.COMPLETED
    # bd fix-i438.12: one count per branch the first phase listed (a fan-out), the answer written by code
    assert library_proof_env.runner.sent == ["list_branches", "count_overdue branch=Central",
                                             "count_overdue branch=Riverside"]
    assert library_proof_env.model.asked == []


def test_library_loan_report_from_real_module_runs_full_list_on_open_book(library_proof_env):
    # The ``__result__`` answer on tutorial page 14 (lines 103-108) needs Phase 3: a phase
    # annotated ``-> ListLoans.Output`` must hand on ``list_loans``'s Output (``full_list``
    # pages joined). That is asserted in Phase 3 tests; here we prove only the full_list
    # code step. The turn may still complete with phase failure text until Phase 3 lands.
    sf = _real_planning_command("Book/loan_report", "_commands/Book/loan_report.py")
    assert workflow_agent.step_command_problems(sf.command, LIBRARY) == []
    assert planning_commands.check_hand_typed_steps(sf, workflow_signatures(LIBRARY)) == []

    library_proof_env.runner(library_proof_env.ctx, "open_book book_uid=b1")
    library_proof_env.planning_command = sf.command
    library_proof_env.args = {}
    library_proof_env.runner.sent.clear()
    result = library_proof_env.ctx.process_turn("who has this book")

    assert result.status == TurnStatus.COMPLETED
    assert library_proof_env.model.asked == []
    assert library_proof_env.runner.sent == ["list_loans"]
    spans = library_proof_env.sink.named(tracing.SPAN_PHASE)
    assert len(spans) == 1
    assert spans[0].attributes["code_stop"] == "done"
    assert spans[0].attributes["steps_by_code"] == 1
    assert spans[0].attributes["steps"] == "1. list_loans (full list)"


def test_library_note_member_pick_without_uid_on_test_copy(tmp_path, initialized_fastworkflow, monkeypatch):
    state = _make_library_runner_env(
        tmp_path,
        initialized_fastworkflow,
        monkeypatch,
        extra_planning_commands={"Library/note_member": _note_member_without_in_request()},
    )
    try:
        planning_command_path = os.path.join(
            str(tmp_path / "library_wf"),
            "_commands",
            "Library",
            "note_member.py",
        )
        loaded = workflow_agent._read_planning_command_file("Library/note_member", planning_command_path, state.wf.folderpath)
        assert workflow_agent.step_command_problems(loaded.command, state.wf.folderpath) == []

        lib = state.wf.root
        before = list(lib.members["m2"].notes)
        state.planning_command = loaded.command
        state.args = {"member": "Raj Patel", "text": "card renewed"}
        result = state.ctx.process_turn("note on Raj Patel")

        assert result.status == TurnStatus.COMPLETED
        assert state.runner.sent == [
            'find_member query="Raj Patel"',
            "open_member member_uid=m2",
            'add_note text="card renewed"',
        ]
        assert state.model.asked == []
        assert lib.members["m2"].notes == before + ["card renewed"]
    finally:
        state.ctx.pop_active_workflow()


