"""A command's or a field's name as a person reads it (bd fix-dxhw): ``utils.display_names.display_name``.

Person-facing text names a command or a field by its display name (the leaf, words for underscores and camel humps,
acronyms in capitals, the author's title when there is one, the context only for a leaf two names of the listing share);
the raw name stays where an agent, a model or a client reads it, and where a reply is typed. Code only.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from fastworkflow.intent import intent_clarification as ic
from fastworkflow.parameters import ask
from fastworkflow.review import review_proposals as rp
from fastworkflow.review.review_proposals import Means, SubTask
from fastworkflow.utils import display_names
from fastworkflow.utils.display_names import display_name

JS = Path(__file__).resolve().parent.parent / "fastworkflow" / "run_chatbot" / "static" / "src" / "252-chat-schemas.js"
#: The one rule of "display (raw)", one table for both sides: ``display_names.with_raw`` here, the chat page's
#: ``tmWithRawName`` in ``tests/chatbot_review_form_dom.cjs``.
WITH_RAW = json.loads((Path(__file__).resolve().parent / "fixtures" / "display_with_raw.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name, kwargs, shown", [
    ("Library/member_report", {}, "member report"),
    ("member_uid", {}, "member UID"),
    ("book_ids", {}, "book IDs"),
    ("api_url", {}, "API URL"),
    ("getSKUList", {}, "get SKU list"),
    ("HTMLParser", {}, "HTML parser"),
    ("Record/add-note", {}, "add note"),
    ("library_hours", {}, "library hours"),
    ("address1", {}, "address1"),                  # digits after letters stay with them: the shown name keys to it
    ("line_2", {}, "line 2"),
    ("getSKU2List", {}, "get SKU2 list"),
    ("TodoList/set_properties", {"shared_leaves": {"set_properties"}}, "set properties (TodoList)"),
    ("TodoList/set_properties", {"shared_leaves": {"other"}}, "set properties"),
    ("set_properties", {"shared_leaves": {"set_properties"}}, "set properties"),   # no context to show
    ("member_uid", {"title": "Borrower"}, "Borrower"),
    ("member_uid", {"title": "  "}, "member UID"),
])
def test_display_name(name, kwargs, shown):
    assert display_name(name, **kwargs) == shown


def test_shared_leaves():
    names = ["TodoList/set_properties", "TodoItem/set_properties", "Library/find_member", "TodoList/set_properties"]
    assert display_names.shared_leaves(names) == {"set_properties"}


def test_the_acronym_map_is_the_chat_pages():
    """One map, two languages: the page's ``TM_ACRONYMS`` holds exactly ``display_names.ACRONYMS``."""
    body = re.search(r"var TM_ACRONYMS = \{(.*?)\};", JS.read_text(encoding="utf-8"), re.DOTALL)
    assert body, "TM_ACRONYMS not found"
    pairs = dict(re.findall(r"(\w+):\s*\"([^\"]*)\"", body.group(1)))
    assert pairs == display_names.ACRONYMS


@pytest.mark.parametrize("row", WITH_RAW["rows"], ids=lambda row: f"{row['name']}|{row['shown']}")
def test_the_raw_name_is_left_out_exactly_when_it_is_identical_to_the_shown_text(row):
    assert display_names.with_raw(row["name"], row["shown"]) == row["expected"]
    shown = display_name(row["name"]) if row["shown"] is None else row["shown"]
    assert shown + display_names.raw_suffix(row["name"], shown) == row["expected"]


def test_every_person_facing_display_with_raw_follows_the_one_rule():
    """The review's "runs X" and "Closest:", a blocked step's sentence, the parameter question's task, the which-command
    list and "Did you mean": a raw name identical to the shown text is not repeated, any other is (case counts)."""
    assert rp.means_line(Means(kind="plain", name="list")) == "runs list"
    assert rp.means_line(Means(kind="plain", name="A")) == "runs a (A)"
    assert rp.ad_hoc_line(["list", "Library/list"]).endswith("Closest: list, list (Library/list).")
    item = SubTask(goal="list them", means=Means(kind="plain", name="list"), check_missing=["kind"], check_by="guards",
                   check="missing required argument kind")
    assert rp.blocked_step_sentence(1, item, no_agent=True) == "Step 1, runs list: kind is missing."
    assert ask._task("list") == "list" and ask._task("Library/list") == "list (Library/list)"
    one = ic.command_choice_question("show them", [{"name": "list", "description": ""}], ambiguous=True)
    assert one.startswith("Did you mean the command 'list'? Reply with its name (list)")
    many = ic.command_choice_question("show them", [{"name": "list", "description": ""},
                                                   {"name": "Library/list", "description": ""}])
    assert "1. List (list)\n" in many and "2. List (Library/list)" in many     # "List" is not "list": the raw name stays


def test_the_chat_page_has_the_same_rule():
    """The page's ``tmRawSuffix`` compares the shown text and the raw name exactly, as ``raw_suffix`` does (the DOM test
    runs it over the same table)."""
    text = JS.read_text(encoding="utf-8")
    assert re.search(r'function tmRawSuffix\(name, shown\) \{\s*return String\(shown\) === String\(name\) \? "" : " \(" \+ name \+ "\)";', text)


# ---- the parameter question ------------------------------------------------------------------------------------------

def test_the_parameter_question_names_the_command_and_field_as_a_person_reads_them():
    text = ask._argument_text(SimpleNamespace(name="Library/member_report"), "member_uid")
    assert text == ("I can't run member report (Library/member_report) yet: your request does not say which member UID to use. "
                    "Which member UID should I use?")


def test_the_agents_validation_text_keeps_the_raw_names():
    parts = ask.Parts(missing=["member_uid"])
    text = ask.word(form=ask.FORM_VALIDATION, audience=ask.AGENT, parts=parts, command_name="Library/member_report").text
    assert "member_uid" in text and "member UID" not in text


# ---- the which-command question --------------------------------------------------------------------------------------

CHOICES = [{"name": "Library/open_book", "description": "Open one book by its uid."},
           {"name": "TodoList/set_properties", "description": ""},
           {"name": "TodoItem/set_properties", "description": ""},
           {"name": "library_hours", "description": "When a branch is open."}]


def test_a_person_reads_each_choice_by_its_display_name_with_the_raw_name_beside_it():
    text = ic.command_choice_question("open it", CHOICES)
    assert "1. Open book (Library/open_book): Open one book by its uid." in text
    assert "2. Set properties (TodoList/set_properties)" in text
    assert "4. Library hours (library_hours): When a branch is open." in text


def test_an_agent_reads_the_raw_names():
    text = ic.command_choice_question("open it", CHOICES, ambiguous=True, for_agent=True)
    assert "1. Library/open_book: Open one book by its uid." in text and "Open book" not in text


def test_each_label_a_person_is_shown_reads_back_as_its_command():
    text = ic.command_choice_question("open it", CHOICES)
    names = [choice["name"] for choice in CHOICES]
    for index, name in enumerate(names, 1):
        line = next(line for line in text.splitlines() if line.startswith(f"{index}. "))
        label = line[len(f"{index}. "):].split("): ", 1)[0].rstrip(")") + ")"
        assert ic.read(label, names) == ic.Reading(ic.PICK, name), label


def test_one_candidate_is_confirmed_by_its_display_name_to_a_person_and_its_leaf_to_an_agent():
    one = [{"name": "Record/add_note", "description": ""}]
    person = ic.command_choice_question("note it", one, ambiguous=True)
    assert person.startswith("Did you mean the command 'add note' (Record/add_note)? Reply with its name (add_note)")
    agent = ic.command_choice_question("note it", one, ambiguous=True, for_agent=True)
    assert agent.startswith("Did you mean the command 'add_note'?")


# ---- the review ------------------------------------------------------------------------------------------------------

def test_a_bound_step_runs_its_command_as_a_person_reads_it_with_the_raw_name():
    assert rp.means_line(Means(kind="plain", name="Library/open_book")) == "runs open book (Library/open_book)"
    assert rp.means_line(Means(kind="from_scratch")) == ""


def test_the_closest_commands_are_named_as_a_person_reads_them_with_the_raw_name():
    line = rp.ad_hoc_line(["TodoList/set_properties", "TodoItem/set_properties", "Library/find_member", "hours"])
    assert line.endswith("Closest: set properties (TodoList/set_properties), set properties (TodoItem/set_properties), "
                         "find member (Library/find_member), hours.")


def test_a_blocked_step_names_its_command_and_fields_as_a_person_reads_them():
    item = SubTask(goal="report on her", means=Means(kind="plain", name="Library/member_report"),
                   check_missing=["member_uid"], check_by="guards", check="missing required argument member_uid")
    sentence = rp.blocked_step_sentence(2, item, no_agent=True)
    assert sentence == "Step 2, runs member report (Library/member_report): member UID is missing."
