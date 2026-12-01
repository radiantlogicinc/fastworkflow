"""The library commands that are the shipped examples of the design idioms (bd fix-hx18.7).

Each idiom the library did not use before has one command here: late fees (``Member/show_fines`` with the
``ui`` display hints and an ``Enum``, ``Member/waive_fine`` with the approval mark and the classifier options,
``fine_rate`` with the older ``generate_utterances`` form), ``Book/report_damage`` (the two input widgets and
``classifier_decides``), ``Library/search_notes`` (``command_text_after_command_name`` and ``examples_by``), and two
planning commands, ``Library/fine_review`` (``@phase(optional=True)``, ``when()``, ``do_not_run()``,
``ANSWER_BY_MODEL``, ``record_named_in_command_text``) and ``Library/first_on_shelf`` (``@phase(until=...)``).

Integration: a copy of the real library workflow, run by code with no model (``fastworkflow.planning.run_code``), its
real load checks (``command_preview.load_problems``) and its real Output schemas. No test calls a model.
"""
from __future__ import annotations

import pytest


from fastworkflow.core.command_routing import RoutingRegistry
from fastworkflow.planning import run_code
from fastworkflow.planning.planning_code_run import RunCodeError
from tests.test_run_code import LIBRARY, _copy, no_model  # noqa: F401 - the no-model seam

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
    from fastworkflow.planning.command_preview import load_problems

    assert [p for p in load_problems(library) if any(c in str(p) for c in NEW_COMMANDS)] == []
    routing = RoutingRegistry.get_definition(library, load_cached=False)
    names = set(routing.command_directory.map_command_2_utterance_metadata)
    assert set(NEW_COMMANDS) <= names


# ---------------------------------------------------------------- show_fines: the Output display hints and an Enum


def test_show_fines_returns_the_member_s_fees_with_an_enum_status(library, no_model):
    result = run_code(library, "Member/show_fines", start_with=["open_member member_uid=m2"])
    out = result.output
    assert (out.member_uid, out.owed, out.share) == ("m2", 3.0, 46.2)
    assert out.status.value == "owing"
    assert (out.titles, out.days_late, out.fees, out.book_uids) == (["Dune"], [12], [3.0], ["b1"])
    assert '"status":"owing"' in result.text   # the Enum's plain value in the response JSON

    clear = run_code(library, "Member/show_fines", start_with=["open_member member_uid=m1"]).output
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
    result = run_code(library, "Member/waive_fine", {"title": "Persuasion", "reason": "first_time"},
                      start_with=["open_member member_uid=m3"])
    assert result.output is None
    assert 'with the fee on "Persuasion", reason first_time. Reply yes to approve or no to decline' in result.text
    fees = run_code(library, "Member/show_fines", start_with=["open_member member_uid=m3"]).output
    assert fees.owed == 3.5


def test_waive_fine_waives_the_fee_and_notes_it_when_the_gate_is_off(library, no_model, monkeypatch):
    monkeypatch.setenv("FW_APPROVAL_BINDING", "off")   # the process-wide switch: no question is asked
    result = run_code(library, "Member/waive_fine",
                      {"title": "Dune", "reason": "staff_error", "comment": "return was not checked in"},
                      start_with=["open_member member_uid=m2"])
    assert (result.output.waived, result.output.owed) == (3.0, 0.0)

    waived = ["open_member member_uid=m2", "waive_fine title=Dune reason=staff_error"]
    fees = run_code(library, "Member/show_fines", start_with=waived).output
    assert (fees.owed, fees.status.value, fees.fees) == (0.0, "waived", [0.0])
    notes = run_code(library, "Record/show_notes", start_with=waived).output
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
    result = run_code(library, "Book/report_damage", {"part": "water", "details": "pages stuck together",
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
    assert run_code(library, "Library/search_notes", given).output.uids == uids


# ---------------------------------------------------------------- fine_rate: the older utterance members


def test_fine_rate_answers_and_fills_its_templates_per_branch(library, no_model):
    from fastworkflow.examples.library._commands.fine_rate import Signature

    assert run_code(library, "fine_rate").output.per_day == 0.25
    assert Signature.template_utterances[0] == "what is the late fee at {branch}"
    assert callable(Signature.generate_utterances)


# ---------------------------------------------------------------- fine_review: optional, when, do_not_run, ANSWER_BY_MODEL


def test_fine_review_of_a_member_who_owes_nothing_skips_the_reminder(library, no_model):
    result = run_code(library, "fine_review", {"member": "Ann Lee"})
    assert "Phase remind: skipped (its method returned [])" in result.text
    assert result.answer == "Ann Lee owes no late fees."


def test_fine_review_stops_at_the_conditional_reminder(library, no_model):
    """Code cannot judge when(): it runs the steps before it and stops there; do_not_run follows it."""
    result = run_code(library, "fine_review", {"member": "Raj Patel"})
    assert ("  1. only when the request asks to remind the member about the fees, "
            'add_note text="reminded about unpaid late fees"') in result.text
    assert "  2. do not run waive_fine" in result.text
    assert result.open_step is not None and result.answer == ""
    assert "facts: Output(notes=['prefers email reminders'], total=1)" in result.text


def test_fine_review_leaves_advice_to_a_model(library, no_model):
    """__result__ returns ANSWER_BY_MODEL when the request asks for advice: run by code, no model writes it."""
    result = run_code(library, "fine_review", {"member": "Ann Lee", "advice": True})
    assert "returned ANSWER_BY_MODEL, so a model writes it" in result.text
    assert result.answer == ""


def test_fine_review_declarations():
    from fastworkflow.examples.library._commands.Library.fine_review import PlanGenerator, Signature

    assert PlanGenerator.notes.__phase_options__ == {"optional": True}
    extra = Signature.Input.model_fields["member"].json_schema_extra
    assert extra == {"record_named_in_command_text": True, "classifier_confirms": True}


def test_a_misspelt_member_is_refused_with_the_closest_name(library):
    with pytest.raises(RunCodeError, match="did you mean Mia Chen"):
        run_code(library, "fine_review", {"member": "Mia Chn"})


# ---------------------------------------------------------------- first_on_shelf: a fan-out with until=


def test_first_on_shelf_names_the_first_book_with_a_free_copy(library, no_model):
    result = run_code(library, "first_on_shelf", {"query": "Austen"})
    assert result.answer == "Emma by Jane Austen has 1 copy on the shelf at Riverside."


def test_first_on_shelf_says_when_every_copy_is_out(library, no_model):
    result = run_code(library, "first_on_shelf", {"query": "Persuasion"})
    assert result.answer == "Every copy of the 1 book matching Persuasion is on loan."


def test_first_on_shelf_stops_once_a_book_is_free():
    from fastworkflow.examples.library._commands.Library.first_on_shelf import PlanGenerator

    until = PlanGenerator.shelf.__phase_options__["until"]

    class Book:
        def __init__(self, on_shelf):
            self.on_shelf = on_shelf

    assert until([Book(0)]) is False and until([Book(0), Book(2)]) is True


# ---------------------------------------------------------------- the six idioms of fix-hx18.14, and shared phases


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


def _act(workflow, command_name: str, **parameters):
    import fastworkflow
    from fastworkflow.engine.command_executor import CommandExecutor

    return CommandExecutor.perform_action(
        workflow, fastworkflow.Action(command_name=command_name, command=command_name, parameters=parameters))


def test_waive_fine_s_validator_corrects_the_title_to_the_book_s_spelling(library, no_model, monkeypatch):
    """Correct: the validator assigns the book's own spelling, which the run and the note use."""
    monkeypatch.setenv("FW_APPROVAL_BINDING", "off")
    corrected = ["open_member member_uid=m2", "waive_fine title=dune reason=first_time"]
    notes = run_code(library, "Record/show_notes", start_with=corrected).output
    assert notes.notes[-1] == "late fee of $3.00 on Dune waived (first_time)"


def test_waive_fine_s_validator_asks_again_for_a_title_with_no_overdue_loan(library, no_model, monkeypatch):
    """Refuse a field: the title is asked for again, naming the overdue books."""
    monkeypatch.setenv("FW_APPROVAL_BINDING", "off")
    with pytest.raises(RunCodeError) as error:
        run_code(library, "Member/waive_fine", {"title": "Emma", "reason": "staff_error"},
                 start_with=["open_member member_uid=m2"])
    assert ("Raj Patel has no overdue loan of 'Emma'; the overdue books are Dune. "
            "Which title should I use?") in str(error.value)


def test_waive_fine_s_validator_refuses_the_call_for_a_member_with_no_overdue_loan(library, no_model, monkeypatch):
    """Refuse with no field: no answer can fix it, so nobody is asked."""
    monkeypatch.setenv("FW_APPROVAL_BINDING", "off")
    with pytest.raises(RunCodeError) as error:
        run_code(library, "Member/waive_fine", {"title": "Dune", "reason": "staff_error"},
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


def test_first_on_shelf_and_branch_books_share_the_find_phase(library, no_model):
    from fastworkflow.examples.library._commands.Library.branch_books import PlanGenerator as BranchBooks
    from fastworkflow.examples.library._commands.Library.branch_books import Signature as BranchSignature
    from fastworkflow.examples.library._commands.Library.first_on_shelf import PlanGenerator as FirstOnShelf
    from fastworkflow.examples.library._commands._shared.book_search import BookSearch, BookWords

    for generator in (BranchBooks, FirstOnShelf):
        assert issubclass(generator, BookSearch) and "find" not in vars(generator)
    assert issubclass(BranchSignature.Input, BookWords)
    assert list(BranchSignature.Input.model_fields) == ["query", "branch"]
    result = run_code(library, "branch_books", {"query": "Austen", "branch": "Riverside"})
    assert result.answer == ("Yes. Riverside holds Emma by Jane Austen (2 copies, 1 on loan); "
                             "Persuasion by Jane Austen (1 copy, 1 on loan).")
    assert [line.strip() for line in result.text.splitlines() if line.strip().startswith("Phase")][:1] == [
        "Phase find"]


def test_branch_books_words_its_cap_note_with_a_function_of_input():
    from fastworkflow.examples.library._commands.Library.branch_books import PlanGenerator, Signature
    from fastworkflow.planning import _decided

    noun = PlanGenerator.book.__phase_options__["noun"]
    assert callable(noun)
    given = Signature.Input.model_construct(query="Austen", branch="Central")
    assert _decided(noun, given) == "books matching Austen"


def test_the_misspelt_word_check_is_shared_too(library):
    with pytest.raises(RunCodeError, match="did you mean"):
        run_code(library, "branch_books", {"query": "Austn", "branch": "Central"})
