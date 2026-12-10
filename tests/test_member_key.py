"""A declared choice is one spelling on every path (bd fix-gl1b, the spelling half of fix-hkg2).

``rules.member_key`` is THE key a declared choice (a ``Literal`` member, an ``Enum`` value or name) is compared by: Unicode
NFKC, casefolded, every run of whitespace, underscores, hyphens and Unicode dashes made one space, trimmed. A text whose
key is the key of exactly ONE member is that member, in its declared spelling (``rules.allowed_member``); two members with
one key match nothing. A member is never found INSIDE a longer text ("not first time" is no member). Every comparison of
a value with declared choices reads it: the extraction's type coercion (``Literal`` and ``Enum``), the guards' ``Literal``
check, the reply reader (one open value and the comma parts), the review's choice check of an edit, the vocabulary's
"is a declared choice" test, and the written-in-the-request test that spares a written value the remote "was this value
given" check. No model is called.
"""
from __future__ import annotations

import enum
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.parameters import check, rules
from fastworkflow.parameters import read as pread
from fastworkflow.parameters import workflow_vocabulary as wv

REASONS = ("staff_error", "first_time", "hardship")
LIBRARY = Path(__file__).resolve().parent.parent / "fastworkflow" / "examples" / "library"


@pytest.mark.parametrize("text, key", [
    ("first_time", "first time"),
    ("First Time", "first time"),
    ("  first -  time ", "first time"),
    ("first–time", "first time"),          # en dash
    ("first‑time", "first time"),          # non-breaking hyphen
    ("ＦＩＲＳＴ＿ＴＩＭＥ", "first time"),       # full-width, folded by NFKC
    ("STRASSE", "strasse"),
    ("Straße", "strasse"),                      # casefold, not lower
    ("first__time", "first time"),
    ("firsttime", "firsttime"),
    ("", ""),
])
def test_member_key(text, key):
    assert rules.member_key(text) == key


@pytest.mark.parametrize("text, member", [
    ("first_time", "first_time"),
    ("first time", "first_time"),
    ("First-Time", "first_time"),
    ("FIRST   TIME", "first_time"),
    ("first—time", "first_time"),
    (" hardship ", "hardship"),
    ("firsttime", None),            # a glued word is another word
    ("the first time", None),       # no containment: a member inside a longer text is no member
    ("not first time", None),
    ("first", None),
])
def test_allowed_member_reads_one_key(text, member):
    assert rules.allowed_member(REASONS, text) == member


def test_two_members_with_one_key_match_nothing_but_an_exact_spelling():
    allowed = ("first_time", "first-time", "hardship")
    assert rules.allowed_member(allowed, "first time") is None
    assert rules.allowed_member(allowed, "FIRST TIME") is None
    assert rules.allowed_member(allowed, "first-time") == "first-time"     # the declared spelling itself is no guess


class Reason(enum.Enum):
    STAFF_ERROR = "staff_error"
    FIRST_TIME = "first_time"
    HARDSHIP = "hardship"


@pytest.mark.parametrize("text, member", [
    ("first_time", Reason.FIRST_TIME),
    ("FIRST_TIME", Reason.FIRST_TIME),     # the member's name, as before
    ("first time", Reason.FIRST_TIME),
    ("First-Time", Reason.FIRST_TIME),
    (Reason.HARDSHIP, Reason.HARDSHIP),
    ("firsttime", None),
    ("the first time", None),
])
def test_an_enum_member_is_read_by_the_same_key(text, member):
    assert rules.enum_member(Reason, text) is member


def test_an_enum_whose_members_share_a_key_matches_none_by_it():
    class Clash(enum.Enum):
        A = "a_b"
        B = "a-b"

    assert rules.enum_member(Clash, "a b") is None
    assert rules.enum_member(Clash, "a-b") is Clash.B


class WaiveInput(BaseModel):
    member: str
    reason: Literal["staff_error", "first_time", "hardship"] = "staff_error"


@pytest.mark.parametrize("value, respelled", [("first time", "first_time"), ("First-Time", "first_time")])
def test_the_guard_takes_a_spaced_member_in_its_declared_spelling(value, respelled):
    checked = check.check_extracted(WaiveInput, {"member": "Ann Lee", "reason": value}, f"waive Ann Lee's fine, {value}")
    assert checked.gaps == [] and checked.respelled == {"reason": (value, respelled)}


def test_the_guard_still_refuses_a_text_that_only_contains_a_member():
    checked = check.check_extracted(WaiveInput, {"member": "Ann Lee", "reason": "not first time"}, "waive Ann Lee's fine")
    assert [g.name for g in checked.gaps] == ["reason"]


SLOT = {"reason": pread.Slot(options=REASONS)}


@pytest.mark.parametrize("reply, value", [
    ("first time", "first_time"),
    ("First-Time.", "first_time"),
    ("'first time'", "first_time"),
    ("hardship", "hardship"),
])
def test_a_reply_that_is_a_spaced_member_is_that_member(reply, value):
    read = pread.read(reply, ["reason"], ["reason"], slots=SLOT)
    assert read.kind == pread.VALUES and read.values == {"reason": value}
    assert pread.fits_constrained(reply, ["reason"], SLOT)


def test_comma_parts_fit_by_the_same_key():
    slots = {"reason": pread.Slot(options=REASONS), "kind": pread.Slot(options=("book", "member"))}
    read = pread.read("first time, Member", ["reason", "kind"], ["reason", "kind"], slots=slots)
    assert read.kind == pread.VALUES and read.values == {"reason": "first_time", "kind": "member"}
    assert not pread.fits_constrained("the first time, member", ["reason", "kind"], slots)


def test_the_vocabulary_compares_declared_choices_by_key():
    vocabulary = wv.WorkflowVocabulary(words=frozenset({"reason"}), pronouns=wv.PRONOUNS, source_fingerprint="x",
                                       origin="derived", field_choices={"reason": frozenset(REASONS)})
    assert vocabulary.declares_choice("reason", "first time")
    assert vocabulary.declares_choice("reason", " First-Time ")
    assert not vocabulary.declares_choice("reason", "firsttime")
    assert not vocabulary.declares_choice("note", "first time")


@pytest.mark.parametrize("statement, written", [
    ("waive it, it is her first time here", True),
    ("waive it, it is her first-time fine", True),
    ("waive it, it is her First_Time", True),
    ("waive it, firsttime", False),
    ("waive it", False),
])
def test_a_choice_the_request_writes_with_spaces_counts_as_written(statement, written):
    from fastworkflow.parameters.signatures import _written_in

    info = WaiveInput.model_fields["reason"]
    assert _written_in("first_time", statement, info) is written


def test_an_enum_value_the_request_writes_with_spaces_counts_as_written():
    from fastworkflow.parameters.signatures import _written_in

    class Input(BaseModel):
        reason: Reason = Reason.STAFF_ERROR

    assert _written_in(Reason.FIRST_TIME, "her first time", Input.model_fields["reason"])
    assert not _written_in(Reason.FIRST_TIME, "her firsttime", Input.model_fields["reason"])


def test_a_free_text_value_is_still_matched_as_written():
    """The key is for declared choices only: a free-text value keeps the strict check's rule."""
    from fastworkflow.parameters.signatures import _written_in

    class Input(BaseModel):
        note: str = Field(default="")

    assert not _written_in("first_time", "her first time", Input.model_fields["note"])
    assert _written_in("first time", "her first time", Input.model_fields["note"])


@pytest.fixture
def library_copy(tmp_path):
    folder = tmp_path / "library"
    shutil.copytree(LIBRARY, folder, ignore=shutil.ignore_patterns("___command_info", "__pycache__", "___*"))
    fastworkflow.init({"FASTWORKFLOW_STATE_ROOT": str(tmp_path / "state")})
    fastworkflow.RoutingRegistry.clear_registry()
    fastworkflow.RoutingRegistry.get_definition(str(folder), load_cached=False)
    yield SimpleNamespace(folderpath=str(folder))
    fastworkflow.RoutingRegistry.clear_registry()


@pytest.mark.parametrize("value, refused", [
    ("first time", False),
    ("First-Time", False),
    ("first_time", False),
    ("firsttime", True),
    ("not first time", True),
])
def test_a_review_edit_of_a_choice_is_checked_by_the_same_key(library_copy, value, refused):
    from fastworkflow.review.review_proposals import (
        Means, SubTask, SubTaskInput, SubTaskProposal, refused_choice_message)

    item = SubTask(goal="waive Ann Lee's fine", means=Means(kind="plain", name="Member/waive_fine"),
                   inputs=[SubTaskInput(name="reason", value=value)])
    message = refused_choice_message(library_copy, SubTaskProposal(items=[item]))
    assert (message is not None) is refused
