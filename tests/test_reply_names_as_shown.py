"""The readers accept a name as the questions show it (bd fix-3ybn).

A parameter question shows a field's name with spaces ("Which member uid should I use?"), the review shows step inputs,
and the which-command question a command's name. The readers take the shown spelling: a field name written with spaces,
hyphens, dashes or another case is the field whose key (``rules.member_key``) it has, but only among the fields the
question listed (the reply reader) or the inputs step N can take (the review's typed and read edits); and a which-command
reply that ends with the command's qualified name in parentheses, or is its leaf with the context in parentheses, picks
that command. Never a field the question did not list. Code only: no model is called.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import fastworkflow
from fastworkflow.intent import intent_clarification as ic
from fastworkflow.parameters import read as pread
from fastworkflow.review import review_engine as re_
from fastworkflow.review import review_proposals as rp
from fastworkflow.review.review_engine import Change
from fastworkflow.review.review_proposals import Means, SubTask, SubTaskInput, SubTaskProposal

LIBRARY = Path(__file__).resolve().parent.parent / "fastworkflow" / "examples" / "library"


# ---- 1. the parameter reply reader -----------------------------------------------------------------------------------

@pytest.mark.parametrize("reply", [
    "member_uid: m7", "member uid: m7", "Member UID: m7", "member-uid: m7", "member–uid = m7", "MEMBER  UID=m7",
])
def test_one_open_field_named_as_shown(reply):
    read = pread.read(reply, ["member_uid", "note"], ["member_uid"])
    assert read.kind == pread.VALUES and read.values == {"member_uid": "m7"} and read.named


@pytest.mark.parametrize("reply", [
    "member uid: m7\nnote: hi", "Member UID: m7, Note: hi", "member-uid=m7\nNOTE=hi",
])
def test_several_open_fields_named_as_shown(reply):
    read = pread.read(reply, ["member_uid", "note"], ["member_uid", "note"])
    assert read.kind == pread.VALUES and read.values == {"member_uid": "m7", "note": "hi"}


def test_a_name_the_question_did_not_list_fills_nothing():
    # one open field: the whole reply is its value, as before
    read = pread.read("member uid: m7", ["note"], ["note"])
    assert read.values == {"note": "member uid: m7"} and not read.named
    # two open fields: a line naming neither is not read as a name line
    assert pread.read("member uid: m7\nnote: hi", ["note", "title"], ["note", "title"]).values == {"note": "hi"}


def test_an_author_title_names_its_field():
    slots = {"member_uid": pread.Slot(title="Borrower ID")}
    for reply in ("borrower id: m7", "Borrower-ID = m7", "member uid: m7"):
        read = pread.read(reply, ["member_uid", "note"], ["member_uid", "note"], slots=slots)
        assert read.values == {"member_uid": "m7"}, reply


def test_named_values_takes_the_shown_spelling():
    assert pread.named_values("Member UID: m7\ntitle: Dune", ["member_uid"]) == {"member_uid": "m7"}
    assert pread.named_values("borrower id: m7", ["member_uid"], {"member_uid": "Borrower id"}) == {"member_uid": "m7"}


def test_two_listed_fields_with_one_key_take_neither():
    assert pread.named_values("a b: x", ["a_b", "a__b"]) == {}


def test_a_comma_reply_of_plain_values_is_read_in_order_as_before():
    read = pread.read("Jane Austen, Emma", ["author", "title"], ["author", "title"])
    assert read.values == {"author": "Jane Austen", "title": "Emma"}


# ---- 2. the review's typed and read edits ----------------------------------------------------------------------------

@pytest.fixture
def library_scope(tmp_path):
    folder = tmp_path / "library"
    shutil.copytree(LIBRARY, folder, ignore=shutil.ignore_patterns("___command_info", "__pycache__", "___*"))
    fastworkflow.init({"FASTWORKFLOW_STATE_ROOT": str(tmp_path / "state")})
    fastworkflow.RoutingRegistry.clear_registry()
    fastworkflow.RoutingRegistry.get_definition(str(folder), load_cached=False)
    with rp.workflow_scope(str(folder)):
        yield str(folder)
    fastworkflow.RoutingRegistry.clear_registry()


def _proposal() -> SubTaskProposal:
    return SubTaskProposal(items=[SubTask(goal="open the book", means=Means(kind="plain", name="Library/open_book"))])


@pytest.mark.parametrize("reply", [
    "change 1: book_uid=b7", "change 1: book uid=b7", "change 1: Book UID=b7", "change 1: book-uid=b7",
    "change 1: BOOK_UID=b7", "change 1: inputs=book uid=b7", "change 1: inputs=Book-UID=b7",
])
def test_a_typed_edit_names_the_input_as_shown(library_scope, reply):
    proposal = _proposal()
    edits = re_._normalize_parsed_subtask_edits(proposal, re_.parse_edits(reply))
    assert edits == [Change(index=1, field="inputs", value="book_uid=b7")]
    edited = re_.apply_edits(proposal, edits)
    assert [(each.name, each.value) for each in edited.items[0].inputs] == [("book_uid", "b7")]


def test_a_shown_name_after_a_change_takes_the_same_step(library_scope):
    edits = re_._normalize_parsed_subtask_edits(_proposal(), re_.parse_edits("change 1: goal=open it; book uid=b7"))
    assert edits == [Change(index=1, field="goal", value="open it"), Change(index=1, field="inputs", value="book_uid=b7")]


@pytest.mark.parametrize("reply", ["change 1: member uid=m7", "change 1: the book=b7"])
def test_a_spaced_name_step_n_cannot_take_is_refused_with_the_valid_names(library_scope, reply):
    with pytest.raises(re_.EditParseError, match="Its inputs are: book_uid"):
        re_._normalize_parsed_subtask_edits(_proposal(), re_.parse_edits(reply))


@pytest.mark.parametrize("field", ["book uid", "Book UID", "book-uid", "BOOK_UID"])
def test_a_read_edit_names_the_input_as_shown(library_scope, field):
    proposal = _proposal()
    assert rp._edited_input_name(proposal, 1, field) == "book_uid"
    edit = rp._engine_edit(rp.ProposedEdit(op="change", index=1, field=field, value="b7"), proposal=proposal)
    assert edit == Change(index=1, field="inputs", value="book_uid=b7")
    whole = rp._engine_edit(rp.ProposedEdit(op="change", index=1, field="inputs", value=f"{field}=b7"),
                            proposal=proposal)
    assert whole == Change(index=1, field="inputs", value="book_uid=b7")


def test_a_read_edit_of_a_name_step_n_cannot_take_is_still_refused(library_scope):
    with pytest.raises(rp.InvalidReadEdit, match="Its inputs are: book_uid"):
        rp._edited_input_name(_proposal(), 1, "member uid")


def test_a_quoted_value_that_holds_a_name_line_is_left_as_written(library_scope):
    # an input the step holds is one of its names too
    item = SubTask(goal="open the book", means=Means(kind="plain", name="Library/open_book"),
                   inputs=[SubTaskInput(name="note_text", value="x")])
    assert {"book_uid", "note_text"} <= set(rp._input_names_of(item))
    text = rp.canonical_input_names(item, "note text='book uid: b9', Book UID=b2")
    assert text == "note_text='book uid: b9', book_uid=b2"


# ---- 3. the which-command reader -------------------------------------------------------------------------------------

CANDIDATES = ["Library/branch_books", "Library/book_by_title", "Library/open_book", "Book/show_book"]
SHARED = ["TodoList/set_properties", "TodoItem/set_properties"]


@pytest.mark.parametrize("reply, candidates, picked", [
    ("Open Book (Library/open_book)", CANDIDATES, "Library/open_book"),
    ("open book (library/open_book)", CANDIDATES, "Library/open_book"),
    ("(Library/open_book)", CANDIDATES, "Library/open_book"),
    ("Show book (Book/show_book)", CANDIDATES, "Book/show_book"),
    ("set properties (TodoList)", SHARED, "TodoList/set_properties"),
    ("Set Properties (TodoItem)", SHARED, "TodoItem/set_properties"),
    ("set_properties (todolist)", SHARED, "TodoList/set_properties"),
    ("Set properties (TodoList) (TodoList/set_properties)", SHARED, "TodoList/set_properties"),
])
def test_a_reply_that_names_the_command_as_shown_picks_it(reply, candidates, picked):
    assert ic.read(reply, candidates) == ic.Reading(ic.PICK, picked)


@pytest.mark.parametrize("reply, candidates", [
    ("Open Book (Book/show_book)", CANDIDATES),       # the head names another command than the parentheses
    ("set properties (Library)", SHARED),             # no candidate in that context
    ("open book (Library/delete_all)", CANDIDATES),   # not a candidate
    ("set properties", SHARED),                        # a shared leaf alone stays unclear
])
def test_a_reply_whose_parts_disagree_or_name_no_candidate_is_unclear(reply, candidates):
    assert ic.read(reply, candidates).kind == ic.UNCLEAR
