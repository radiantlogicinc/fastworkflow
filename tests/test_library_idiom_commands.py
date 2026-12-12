"""The library commands that are the shipped examples of the design idioms (bd fix-hx18.7).

Each idiom the library did not use before has one command here: late fees (``Member/show_fines`` with the
``ui`` display hints and an ``Enum``, ``Member/waive_fine`` with the approval mark and the classifier options,
``fine_rate`` with the older ``generate_utterances`` form), ``Book/report_damage`` (the two input widgets and
``classifier_decides``), ``Library/search_notes`` (``command_text_after_command_name`` and ``examples_by``), and two
composite execution commands, ``Library/fine_review`` (``@writes``, a
``classifier_decides`` reminder, ``record_named_in_command_text``) and ``Library/first_on_shelf``.

Integration: a copy of the real library workflow, run by code with no model (``tests.helpers_cli.run_command``, which
runs an execution command through the executor), its real load checks
(``workflow_checks.load_problems``) and its real Output schemas. No test calls a model.
"""
from __future__ import annotations

import pytest


from fastworkflow.core.command_routing import RoutingRegistry
from tests.helpers_cli import LIBRARY, RunCommandError, _copy, no_model  # noqa: F401 - the no-model seam
from tests.helpers_cli import run_command

NEW_COMMANDS = ["fine_rate", "Member/show_fines", "Member/waive_fine", "Book/report_damage",
                "Library/search_notes", "Library/fine_review", "Library/first_on_shelf"]


@pytest.fixture
def library(tmp_path) -> str:
    yield _copy(LIBRARY, tmp_path / "library")
    RoutingRegistry.clear_registry()


def _ui(model, field: str) -> dict:
    return model.model_json_schema()["properties"][field].get("ui", {})


# ---------------------------------------------------------------- every new command loads


def test_every_new_command_loads_with_no_problem(library):
    from fastworkflow.core.workflow_checks import load_problems

    assert [p for p in load_problems(library) if any(c in str(p) for c in NEW_COMMANDS)] == []
    routing = RoutingRegistry.get_definition(library, load_cached=False)
    names = set(routing.command_directory.map_command_2_utterance_metadata)
    assert set(NEW_COMMANDS) <= names


# ---------------------------------------------------------------- show_fines: the Output display hints and an Enum


def test_show_fines_returns_the_member_s_fees_with_an_enum_status(library, no_model):
    result = run_command(library, "Member/show_fines", start_with=["open_member member_uid=m2"])
    out = result.output
    assert (out.member_uid, out.owed, out.share) == ("m2", 3.0, 46.2)
    assert out.status.value == "owing"
    assert (out.titles, out.days_late, out.fees, out.book_uids) == (["Dune"], [12], [3.0], ["b1"])
    # the response is a sentence for the person; the Output keeps the Enum for the card
    assert "Raj Patel (m2) owes $3.00 in late fees (46.2% of all late fees owed to the library)" in result.text

    clear = run_command(library, "Member/show_fines", start_with=["open_member member_uid=m1"]).output
    assert (clear.owed, clear.status.value, clear.titles) == (0.0, "clear", [])


def test_show_fines_declares_every_output_display_hint(library):
    from fastworkflow.examples.library._commands.Member.show_fines import Signature

    out = Signature.Output
    assert _ui(out, "owed") == {"hero": True, "format": "currency", "currency": "USD"}
    assert _ui(out, "share") == {"format": "percent"}
    assert _ui(out, "member_uid") == {"format": "code"}
    assert _ui(out, "status") == {"format": "badge", "tones": {"clear": "good", "owing": "bad", "waived": "neutral"}}
    assert _ui(out, "book_uids") == {"hidden": True}
    assert {_ui(out, f).get("table") for f in ("titles", "days_late", "fees")} == {"fines"}
    assert _ui(out, "fees")["format"] == "currency"


# ---------------------------------------------------------------- waive_fine: approval, writes, classifier options


def test_waive_fine_asks_for_approval_in_its_own_words_and_runs_nothing(library, no_model):
    result = run_command(library, "Member/waive_fine", {"title": "Persuasion", "reason": "first_time"},
                      start_with=["open_member member_uid=m3"])
    assert result.output is None
    assert 'with the fee on "Persuasion", reason first_time. Reply yes to approve or no to decline' in result.text
    fees = run_command(library, "Member/show_fines", start_with=["open_member member_uid=m3"]).output
    assert fees.owed == 3.5


def test_waive_fine_waives_the_fee_and_notes_it_when_the_gate_is_off(library, no_model, monkeypatch):
    monkeypatch.setenv("FW_APPROVAL_BINDING", "off")   # the process-wide switch: no question is asked
    result = run_command(library, "Member/waive_fine",
                      {"title": "Dune", "reason": "staff_error", "comment": "return was not checked in"},
                      start_with=["open_member member_uid=m2"])
    assert (result.output.waived, result.output.owed) == (3.0, 0.0)

    waived = ["open_member member_uid=m2", "waive_fine title=Dune reason=staff_error"]
    fees = run_command(library, "Member/show_fines", start_with=waived).output
    assert (fees.owed, fees.status.value, fees.fees) == (0.0, "waived", [0.0])
    notes = run_command(library, "Record/show_notes", start_with=waived).output
    assert notes.notes[-1] == "late fee of $3.00 on Dune waived (staff_error)"


def test_waive_fine_marks_and_options(library):
    from fastworkflow.examples.library._commands.Member.waive_fine import ResponseGenerator, Signature

    fields = Signature.Input.model_fields
    confirms = fields["reason"].json_schema_extra["classifier_confirms"]
    assert set(confirms["meanings"]) == set(confirms["words"]) == {"staff_error", "first_time", "hardship"}
    assert fields["comment"].json_schema_extra == {"classifier_confirms_given": True}
    assert fields["title"].json_schema_extra == {"copied_from_command_text": True}
    assert ResponseGenerator.approval_template == 'the fee on "{title}", reason {reason}'


def test_the_waived_fees_survive_a_snapshot(library):
    from fastworkflow.examples.library.application.library import Library

    shelf = Library()
    assert shelf.fees_owed() == 6.5
    assert shelf.waive("b4", "m3") == 3.5
    restored = Library.from_state_dict(shelf.to_state_dict())
    assert (restored.waived, restored.fees_owed(), restored.fees_owed("m3")) == ({("b4", "m3")}, 3.0, 0.0)
    # a snapshot written before fees existed has no "waived" key
    old = shelf.to_state_dict()
    del old["waived"]
    assert Library.from_state_dict(old).waived == set()


# ---------------------------------------------------------------- report_damage: widgets and classifier_decides


def test_report_damage_declares_a_textarea_and_a_radio_widget(library):
    from fastworkflow.examples.library._commands.Book.report_damage import Signature

    schema = Signature.Input.model_json_schema()["properties"]
    assert schema["details"]["ui"] == {"widget": "textarea"}
    assert schema["part"]["ui"] == {"widget": "radio"} and len(schema["part"]["enum"]) == 6
    assert Signature.Input.model_fields["withdraw"].json_schema_extra == {"classifier_decides": True}


@pytest.mark.usefixtures("no_planner_key")
def test_report_damage_notes_the_damage_and_without_a_classifier_withdraw_keeps_its_default(library, no_model):
    # classifier_decides: only the classifier sets it; a value given for it is ignored, so with no JEV_API_KEY the
    # copy stays on the shelf whatever the input says
    result = run_command(library, "Book/report_damage", {"part": "water", "details": "pages stuck together",
                                                      "withdraw": True},
                      start_with=["open_book book_uid=b1"])
    assert (result.output.notes, result.output.copies) == (2, 3)


# ---------------------------------------------------------------- search_notes: the text after the command name


def test_search_notes_takes_the_text_after_its_name_with_no_model(library):
    from fastworkflow.examples.library._commands.Library.search_notes import Signature
    from fastworkflow.parameters.fill import from_positional

    bound = from_positional("search_notes large print", Signature.Input, "Library/search_notes")
    assert (bound.words, bound.where) == ("large print", "both")
    assert Signature.Input.model_fields["words"].json_schema_extra["examples_by"] == {
        "where": {"books": ["large-print", "torn cover"], "members": ["email reminders", "card renewed"]}}


@pytest.mark.parametrize("given, uids", [
    ({"words": "large print"}, ["b1"]),                         # a hyphen reads as a space
    ({"words": "reminders"}, ["m2"]),
    ({"words": "reminders", "where": "books"}, []),
])
def test_search_notes_finds_the_notes_that_hold_the_words(library, no_model, given, uids):
    assert run_command(library, "Library/search_notes", given).output.uids == uids


# ---------------------------------------------------------------- fine_rate: the older utterance members


def test_fine_rate_answers_and_fills_its_templates_per_branch(library, no_model):
    from fastworkflow.examples.library._commands.fine_rate import Signature

    assert run_command(library, "fine_rate").output.per_day == 0.25
    assert Signature.template_utterances[0] == "what is the late fee at {branch}"
    assert callable(Signature.generate_utterances)


# ---------------------------------------------------------------- fine_review: a composite execution command


def test_fine_review_of_a_member_who_owes_nothing_adds_no_reminder(library, no_model):
    result = run_command(library, "fine_review", {"member": "Ann Lee"})
    assert result.answer == "Ann Lee owes no late fees."
    assert (result.output.owed, result.output.reminded, result.output.notes) == (0.0, False, [])


def test_fine_review_answers_the_fees_and_the_record_s_notes_in_code(library, no_model):
    """Without a classifier, remind keeps its default (False): the facts, and no note is written."""
    result = run_command(library, "fine_review", {"member": "Raj Patel"})
    assert result.answer == ("Raj Patel owes $3.00 in late fees (Dune, 12 days late, $3.00).\n"
                             "Their record says: prefers email reminders.")
    out = result.output
    assert (out.member_uid, out.titles, out.days_late, out.fees, out.reminded) == ("m2", ["Dune"], [12], [3.0], False)


def test_fine_review_notes_a_reminder_when_remind_is_decided(library, no_model):
    """The write branch: remind (which only a classifier decides) adds the reminder note to the member's record, and
    the session stays on the library."""
    import fastworkflow
    from fastworkflow.examples.library._commands.Library import fine_review

    workflow = _started(library)
    # a direct call runs on the caller's binding, as a dispatch of a Library command binds the library
    workflow._command_context_for_response_generation = workflow.root
    out = fastworkflow.call_response_generator(
        fine_review.ResponseGenerator(), workflow, "review Raj Patel's fees and remind him",
        fine_review.Signature.Input.model_construct(member="Raj Patel", remind=True), command_name="Library/fine_review")
    response = out.command_response
    assert response.success and response.output.reminded
    assert response.output.notes == ["prefers email reminders", fine_review.REMINDER]
    assert 'A reminder was noted on their record ("reminded about unpaid late fees").' in response.response
    assert workflow.root.members["m2"].notes[-1] == fine_review.REMINDER
    assert workflow._current_command_context is workflow.root
    # a member who owes nothing gets no reminder, whatever remind says
    clear = fastworkflow.call_response_generator(
        fine_review.ResponseGenerator(), workflow, "remind Ann Lee",
        fine_review.Signature.Input.model_construct(member="Ann Lee", remind=True), command_name="Library/fine_review")
    assert clear.command_response.output.reminded is False and workflow.root.members["m1"].notes == []


def test_fine_review_declarations():
    from fastworkflow.core.command_declarations import declares_writes
    from fastworkflow.examples.library._commands.Library.fine_review import ResponseGenerator, Signature

    fields = Signature.Input.model_fields
    assert fields["member"].json_schema_extra == {"record_named_in_command_text": True, "classifier_confirms": True}
    assert fields["remind"].json_schema_extra == {"classifier_decides": True} and fields["remind"].default is False
    assert "advice" not in fields          # advice is the agent's
    assert declares_writes(ResponseGenerator)


def test_a_misspelt_member_is_refused_with_the_closest_name(library):
    with pytest.raises(RunCommandError, match="did you mean Mia Chen"):
        run_command(library, "fine_review", {"member": "Mia Chn"})


# ---------------------------------------------------------------- first_on_shelf: the first book with a free copy


def test_first_on_shelf_names_the_first_book_with_a_free_copy(library, no_model):
    result = run_command(library, "first_on_shelf", {"query": "Austen"})
    assert result.answer == "Emma by Jane Austen has 1 copy on the shelf at Riverside."


def test_first_on_shelf_says_when_every_copy_is_out(library, no_model):
    result = run_command(library, "first_on_shelf", {"query": "Persuasion"})
    assert result.answer == "Every copy of the 1 book matching Persuasion is on loan."


def test_first_on_shelf_takes_the_books_in_catalogue_order(library, no_model):
    """Dune (3 copies, 2 out) comes before Dune Messiah: the first book with a free copy is named."""
    out = run_command(library, "first_on_shelf", {"query": "Dune"}).output
    assert (out.matched, out.title, out.on_shelf, out.branch) == (2, "Dune", 1, "Central")


# ---------------------------------------------------------------- the six idioms of fix-hx18.14


def _started(folder: str):
    """A real session on the library copy, started by its startup action."""
    import uuid

    import fastworkflow
    from fastworkflow.engine.command_executor import CommandExecutor

    if fastworkflow.RoutingRegistry is None:
        fastworkflow.init({})
    workflow = fastworkflow.Workflow.create(folder, workflow_id_str=f"idioms-{uuid.uuid4().hex}")
    CommandExecutor.perform_action(workflow, fastworkflow.workflow_startup_action(folder))
    return workflow


def _act(workflow, command_name: str, request: str = "", **parameters):
    """Run *command_name* with *parameters*; *request* is the request text (a ``copied_from_command_text`` value must be in it)."""
    import fastworkflow
    from fastworkflow.engine.command_executor import CommandExecutor

    return CommandExecutor.perform_action(
        workflow, fastworkflow.Action(command_name=command_name, command=request or command_name, parameters=parameters))


def test_waive_fine_s_validator_corrects_the_title_to_the_book_s_spelling(library, no_model, monkeypatch):
    """Correct: the validator assigns the book's own spelling, which the run and the note use."""
    monkeypatch.setenv("FW_APPROVAL_BINDING", "off")
    corrected = ["open_member member_uid=m2", "waive_fine title=dune reason=first_time"]
    notes = run_command(library, "Record/show_notes", start_with=corrected).output
    assert notes.notes[-1] == "late fee of $3.00 on Dune waived (first_time)"


def test_waive_fine_s_validator_asks_again_for_a_title_with_no_overdue_loan(library, no_model, monkeypatch):
    """Refuse a field: the title is asked for again, naming the overdue books."""
    monkeypatch.setenv("FW_APPROVAL_BINDING", "off")
    with pytest.raises(RunCommandError) as error:
        run_command(library, "Member/waive_fine", {"title": "Emma", "reason": "staff_error"},
                 start_with=["open_member member_uid=m2"])
    assert ("Raj Patel has no overdue loan of 'Emma'; the overdue books are Dune. "
            "Which title should I use?") in str(error.value)


def test_waive_fine_s_validator_refuses_the_call_for_a_member_with_no_overdue_loan(library, no_model, monkeypatch):
    """Refuse with no field: no answer can fix it, so nobody is asked."""
    monkeypatch.setenv("FW_APPROVAL_BINDING", "off")
    with pytest.raises(RunCommandError) as error:
        run_command(library, "Member/waive_fine", {"title": "Dune", "reason": "staff_error"},
                 start_with=["open_member member_uid=m1"])
    assert "Ann Lee has no overdue loan, so there is no late fee to waive." in str(error.value)
    assert "Which title" not in str(error.value)


def test_the_workflow_settings_declare_the_book_and_member_uid_formats(library):
    from fastworkflow.agent.workflow_agent import split_settings

    patterns = split_settings(library).identifier_patterns
    assert len(patterns) == 2 and all(not p.pattern.startswith("^") for p in patterns)
    message = "show b3, then open m2 and note it for member 12"
    assert [match for p in patterns for match in p.findall(message)] == ["b3", "m2"]


def test_a_junior_member_s_record_sits_in_the_guardian_s_record(library):
    """Nested records: Member lists itself in its parents; the climb from Mia Chen passes Raj Patel's card."""
    from fastworkflow.core import context_navigation
    from fastworkflow.core.command_context_model import read_declarations

    assert read_declarations(library)["Member"].parents == ("Library", "Member")
    workflow = _started(library)
    _act(workflow, "Library/open_member", member_uid="m3")
    chain = [(context, getattr(record, "uid", None)) for record, context in context_navigation.live_chain(workflow)]
    assert chain == [("Member", "m3"), ("Member", "m2"), ("Library", None)]
    mia = workflow._current_command_context
    assert workflow.get_parent(mia).uid == "m2" and workflow.get_parent(workflow.get_parent(mia)) is workflow.root
    # a Library command still climbs from the nested record, and runs on the library
    assert _act(workflow, "Library/count_overdue").command_response.success
    assert workflow._current_command_context is mia


def test_the_guardian_survives_a_snapshot_and_an_older_snapshot_still_loads():
    from fastworkflow.examples.library.application.library import Library

    restored = Library.from_state_dict(Library().to_state_dict())
    assert restored.members["m3"].guardian is restored.members["m2"]
    assert restored.members["m2"].guardian is None
    old = Library().to_state_dict()
    for member in old["members"]:
        del member["guardian"]     # written before junior cards
    assert all(m.guardian is None for m in Library.from_state_dict(old).members.values())


def test_book_and_member_inherit_their_snapshot_hooks_from_one_shared_base(library):
    from fastworkflow.examples.library._commands.Book._Book import Context as BookContext
    from fastworkflow.examples.library._commands.Member._Member import Context as MemberContext
    from fastworkflow.examples.library._commands._shared.record_hooks import InLibraryHooks
    from fastworkflow.examples.library.application.library import Library
    from fastworkflow.run_fastapi_mcp import checkpoint

    assert checkpoint.contexts_without_state_hook(library) == []
    shelf = Library()
    for context, record in ((BookContext, shelf.books["b3"]), (MemberContext, shelf.members["m3"])):
        assert issubclass(context, InLibraryHooks) and "get_state" not in vars(context)
        assert "get_parent" in vars(context)          # each writes its own get_parent
        back = context.from_state(context.get_state(record), None, state_version=context.state_version)
        assert (type(back).__name__, back.uid) == (type(record).__name__, record.uid)


def test_show_fines_and_waive_fine_subclass_one_owed_output(library):
    from fastworkflow.examples.library._commands.Member.show_fines import Signature as ShowFines
    from fastworkflow.examples.library._commands.Member.waive_fine import Signature as WaiveFine
    from fastworkflow.examples.library._commands._shared.fines import Owed

    assert issubclass(ShowFines.Output, Owed) and issubclass(WaiveFine.Output, Owed)
    assert _ui(WaiveFine.Output, "owed") == _ui(ShowFines.Output, "owed") == {
        "hero": True, "format": "currency", "currency": "USD"}
    assert list(WaiveFine.Output.model_fields) == ["owed", "waived"]


def test_report_damage_answers_in_its_own_words_with_a_damage_report_artifact(library, no_model):
    workflow = _started(library)
    _act(workflow, "Library/open_book", book_uid="b3")
    response = _act(workflow, "Book/report_damage", part="spine", details="the spine is split").command_response
    assert response.success
    assert response.response == "Noted damage to the spine of Emma; the library owns 2 copies now."
    assert (response.output.notes, response.output.copies) == (1, 2)
    assert response.artifacts == {"damage_report": {"book_uid": "b3", "title": "Emma", "part": "spine",
                                                    "details": "the spine is split", "withdrawn": False}}


def test_first_on_shelf_and_branch_books_share_the_input(library, no_model):
    from fastworkflow.examples.library._commands.Library.branch_books import Signature as BranchSignature
    from fastworkflow.examples.library._commands.Library.first_on_shelf import Signature as FirstSignature
    from fastworkflow.examples.library._commands._shared.book_search import BookWords

    assert issubclass(BranchSignature.Input, BookWords) and issubclass(FirstSignature.Input, BookWords)
    assert list(BranchSignature.Input.model_fields) == ["query", "branch"]
    result = run_command(library, "branch_books", {"query": "Austen", "branch": "Riverside"})
    assert result.answer == ("Yes. Riverside holds Emma by Jane Austen (2 copies, 1 on loan); "
                             "Persuasion by Jane Austen (1 copy, 1 on loan).")


@pytest.mark.parametrize("query", ["", "Riverside branch", "the Riverside branch"])
def test_branch_books_with_no_words_lists_every_book_the_branch_holds(library, no_model, query):
    """Words that only name the branch are no book: the branch's whole shelf is the answer."""
    result = run_command(library, "branch_books", {"query": query, "branch": "Riverside"})
    assert result.answer == ("Riverside holds 2 books: Emma by Jane Austen (2 copies, 1 on loan); "
                             "Persuasion by Jane Austen (1 copy, 1 on loan).")
    assert (result.output.query, result.output.titles) == ("", ["Emma", "Persuasion"])


def test_the_misspelt_word_check_is_shared_too(library):
    with pytest.raises(RunCommandError, match="did you mean"):
        run_command(library, "branch_books", {"query": "Austn", "branch": "Central"})


# ---------------------------------------------------------------- the library's composite commands
# Each is an execution command that reads the application directly, answers a person in one sentence and returns a
# typed Output.


def test_loan_report_names_each_borrower_with_the_due_date(library, no_model):
    result = run_command(library, "Book/loan_report", start_with=["open_book book_uid=b1"])
    assert result.answer == "Dune: Ann Lee has it until 2026-11-02 and Raj Patel has it until 2026-10-20."
    out = result.output
    assert (out.borrowers, out.due_dates, out.total) == (["Ann Lee", "Raj Patel"], ["2026-11-02", "2026-10-20"], 2)
    assert run_command(library, "Book/loan_report", start_with=["open_book book_uid=b2"]).answer == (
        "No one has Dune Messiah on loan.")


def test_book_by_title_picks_the_book_by_its_title_and_ends_on_it(library, no_model):
    workflow = _started(library)
    response = _act(workflow, "Library/book_by_title", "who wrote Dune", title="Dune").command_response
    assert response.success
    assert response.response == ("Dune is by Frank Herbert; the library owns 3 copies, held at the Central branch, "
                                 "2 on loan.")
    output = response.output
    assert type(output).__qualname__ == "Signature.Output" and "found" in type(output).model_fields   # the copy's own
    assert (output.found, output.book_uid, output.title, output.author, output.copies, output.branch) == (
        True, "b1", "Dune", "Frank Herbert", 3, "Central")
    # @descends_to("Book"): the session is on the book it found, so the book's own commands act on it next
    assert (workflow._current_command_context_name, workflow._current_command_context.uid) == ("Book", "b1")


def test_book_by_title_finds_nothing_or_names_the_matches(library, no_model):
    missing = run_command(library, "book_by_title", {"title": "Zzyzx Nonexistent Volume"})
    assert missing.answer == "No book matches Zzyzx Nonexistent Volume." and missing.output.found is False
    several = run_command(library, "book_by_title", {"title": "Austen"})
    assert several.answer == "No book is titled exactly Austen; 2 books (Emma, Persuasion) match it."
    assert (several.output.found, several.output.matches) == (False, ["Emma", "Persuasion"])


def test_book_loans_names_the_borrowers_due_dates_and_where_the_book_is(library, no_model):
    assert run_command(library, "book_loans", {"title": "Persuasion"}).answer == (
        "Persuasion is on loan to 1 borrower: Mia Chen (due 2026-10-18); the library owns 1 copy, held at the "
        "Riverside branch.")
    assert run_command(library, "book_loans", {"title": "Dune Messiah"}).answer == (
        "No one has Dune Messiah on loan; the library owns 1 copy, held at the Central branch.")


def test_author_books_names_every_book_with_its_copies(library, no_model):
    result = run_command(library, "author_books", {"author": "Frank Herbert"})
    assert result.answer == "The books by Frank Herbert: Dune (3 copies); Dune Messiah (1 copy)."
    assert (result.output.titles, result.output.copies, result.output.book_uids) == (
        ["Dune", "Dune Messiah"], [3, 1], ["b1", "b2"])


def test_count_books_counts_and_names_the_matches(library, no_model):
    result = run_command(library, "count_books", {"query": "Jane Austen"})
    assert result.answer == "Jane Austen matches 2 books (Emma, Persuasion)."
    assert (result.output.total, result.output.titles) == (2, ["Emma", "Persuasion"])


def test_member_report_lists_the_loans_with_due_dates_and_the_notes(library, no_model):
    result = run_command(library, "member_report", {"member": "Raj Patel", "loans": True, "notes": True})
    assert result.answer == ("Raj Patel has 2 books on loan: Dune (due 2026-10-20) and Emma (due 2026-11-05).\n"
                             "Raj Patel's record holds 1 note (prefers email reminders).")
    out = result.output
    assert (out.member_uid, out.on_loan, out.titles, out.due_dates, out.notes) == (
        "m2", 2, ["Dune", "Emma"], ["2026-10-20", "2026-11-05"], ["prefers email reminders"])
    # without loans or notes asked for: the count only
    assert run_command(library, "member_report", {"member": "Mia Chen"}).answer == "Mia Chen has 1 book on loan."


def test_member_report_refuses_a_request_about_everyone(library):
    with pytest.raises(RunCommandError, match="names no one member"):
        run_command(library, "member_report", {"member": "everyone"})


def test_note_member_writes_the_note_on_the_member_s_record(library, no_model):
    from fastworkflow.core.command_declarations import declares_writes
    from fastworkflow.examples.library._commands.Library.note_member import ResponseGenerator

    assert declares_writes(ResponseGenerator)
    workflow = _started(library)
    response = _act(workflow, "Library/note_member", "note on Ann Lee: card renewed", member="Ann Lee",
                    text="card renewed").command_response
    assert response.success
    assert response.response == 'Added the note "card renewed" to Ann Lee\'s record, which now holds 1 note.'
    assert workflow.root.members["m1"].notes == ["card renewed"]
    assert (response.output.member_uid, response.output.total) == ("m1", 1)
    assert workflow._current_command_context is workflow.root     # it ends where it started


def test_find_record_searches_the_kind_asked_about(library, no_model):
    book = run_command(library, "find_record", {"name": "Emma", "kind": "book"})
    assert book.answer == "Emma matches 1 book (Emma)."
    member = run_command(library, "find_record", {"name": "Lee", "kind": "member"})
    assert member.answer == "Lee matches 1 member (Ann Lee)."
    assert (member.output.uids, member.output.names, member.output.total) == (["m1"], ["Ann Lee"], 1)


@pytest.mark.parametrize("given, answer", [
    ({}, "The library has 2 branches: Central and Riverside. Overdue loans: Central 1, Riverside 1; "
         "2 across the library."),
    ({"branch": "riverside"}, "The library has 2 branches: Central and Riverside. Riverside has 1 overdue loan "
                              "(2 across the library)."),
])
def test_overdue_summary_names_the_branches_and_counts_the_overdue_loans(library, no_model, given, answer):
    result = run_command(library, "overdue_summary", given)
    assert result.answer == answer
    assert (result.output.branches, result.output.overdue, result.output.total) == (["Central", "Riverside"], [1, 1], 2)


def test_shelf_report_says_where_the_book_is_and_who_has_it(library, no_model):
    result = run_command(library, "Book/shelf_report", start_with=["open_book book_uid=b4"])
    assert result.answer == "Persuasion is held at Riverside, 1 copy; on loan to 1 borrower: Mia Chen (due 2026-10-18)."
    assert (result.output.branch, result.output.copies, result.output.borrowers) == ("Riverside", 1, ["Mia Chen"])


def test_the_library_loads_with_no_problem(library):
    """Every command of the library example loads."""
    from fastworkflow.core.workflow_checks import load_problems

    assert load_problems(library) == []
