"""The CME's key=value parser takes an example value like any other in a step the agent wrote, and the library's
composite execution commands run one call by code."""
from __future__ import annotations

from fastworkflow._workflows.command_metadata_extraction.parameter_extraction import ParameterExtraction
from fastworkflow.core.turn import TurnStatus
from fastworkflow.examples.library._commands.Record.add_note import Signature as AddNote
from tests.test_turn_result_capture import no_review_gate  # noqa: F401 - the review gate is off for these turns
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401 - shared fixture
from tests.helpers_library_env import LIBRARY, library_env  # noqa: F401 - moved helpers and fixtures
from tests.helpers_cli import no_model  # noqa: F401 - any model call fails the composite tests


# ----------------------------------------------------------------------
# The examples guard is gone, and quoted values in agent-written steps
# ----------------------------------------------------------------------

def test_the_cmes_parser_takes_example_values_and_keeps_its_guards_on_hand_typed_values(library_env):
    """The CME's key=value parser takes a value equal to one of the field's examples like any other (bd fix-qjne.21
    follow-up: no examples guard), declines placeholders, and drops the trailing parenthetical on the unquoted form."""
    orig_extract = ParameterExtraction._extract_parameters_from_key_values

    example_bound = orig_extract('add_note text="the cover is torn"', AddNote.Input, "add_note")
    assert example_bound is not None and example_bound.text == "the cover is torn"
    assert orig_extract('add_note text="see <link>"', AddNote.Input, "add_note") is None
    assert orig_extract('add_note text="wait..."', AddNote.Input, "add_note") is None
    assert orig_extract('add_note text="a=b"', AddNote.Input, "add_note") is not None
    fstring_step = f"add_note text={'prefers email (not phone)'}"
    fstring_bound = orig_extract(fstring_step, AddNote.Input, "add_note")
    assert fstring_bound is not None and fstring_bound.text == "prefers email"
    # a user-typed command (no ``by_code`` on the workflow) takes an example value like any other
    assert not library_env.wf.context.get("by_code")
    user_bound = orig_extract('add_note text="the cover is torn"', AddNote.Input, "add_note", code_written=False)
    assert user_bound is not None and user_bound.text == "the cover is torn"


def test_the_cme_takes_an_example_value_in_a_step_the_agent_wrote(library_env):
    """Agent ``execute_workflow_query`` has no examples guard any more (bd fix-qjne.21 follow-up): a value equal to
    one of the field's examples binds like any other."""
    lib = library_env.wf.root
    book_cls = type(lib.books["b1"])
    lib.books["b5"] = book_cls(lib, "b5", "Dune", "Frank Herbert", 1, "Riverside")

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
# The library's composites
# ----------------------------------------------------------------------

def test_library_overdue_summary_is_a_composite_that_answers_by_code(tmp_path, no_model):
    # The library's overdue_summary, a composite execution command: one call counts every branch and writes its own answer, with no model.
    from tests.helpers_cli import _copy, run_command

    library = _copy(LIBRARY, tmp_path / "library")
    result = run_command(library, "overdue_summary")
    assert result.output.branches == ["Central", "Riverside"]
    assert sum(result.output.overdue) == result.output.total
    assert result.text.startswith("The library has 2 branches: Central and Riverside.")


def test_library_loan_report_is_a_composite_on_the_open_book(tmp_path, no_model):
    # Book/loan_report reads every loan of the open book in one call.
    from tests.helpers_cli import _copy, run_command

    library = _copy(LIBRARY, tmp_path / "library")
    result = run_command(library, "loan_report", start_with=["open_book book_uid=b1"])
    assert result.output.title == "Dune"
    assert result.output.total == len(result.output.borrowers) == len(result.output.due_dates)
    assert result.text.startswith("Dune")


def test_library_note_member_is_a_writing_composite_that_finds_the_member_by_name(tmp_path, no_model):
    # Library/note_member finds the member by name and adds the note on that member's record, and the workflow stays on the Library record.
    from fastworkflow.core.command_writes import write_commands
    from tests.helpers_cli import _copy, run_command

    library = _copy(LIBRARY, tmp_path / "library")
    result = run_command(library, "note_member", {"member": "Raj Patel", "text": "card renewed"})
    assert (result.output.added, result.output.member, result.output.member_uid) == (True, "Raj Patel", "m2")
    assert result.output.text == "card renewed" and result.command_output.success
    assert type(result.command_output.command_response.output).__name__ == "Output"
    assert "Raj Patel" in result.text
    assert "Library/note_member" in write_commands(library)


