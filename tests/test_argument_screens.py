"""The free-text screens of a command's arguments, and the wording of the question they produce.

Real components throughout: the tutorial workflow's execution commands (copied to a temporary folder, so the
repo's own ``___command_info`` is never read for writing or touched), one command added to that copy with two free-text inputs
and a declared choice, each read as the one parameter loop reads an execution command
(``command_arguments.stated_input``), the real ``check_arguments`` and ``_validate_arguments``, and the real
``refusal_question``. No planner model is called.
"""
import dataclasses
import shutil
from pathlib import Path

import pytest

import fastworkflow
from fastworkflow.parameters import command_arguments
from fastworkflow.parameters import command_arguments as sc
from tests.helpers_command_files import refusal_question

TUTORIAL = Path(__file__).resolve().parent / "books_workflow"

#: A command with two required free-text inputs (``member``, ``branch``), an optional one (``note``)
#: and a declared choice (``entity_type``). Written into the temporary copy only.
TRANSFER_LOAN = '''
from typing import Literal

import fastworkflow
from pydantic import BaseModel, Field


class Signature:
    """Move one member's loan of a book to a branch."""

    plain_utterances = ["move a member's loan to another branch"]

    class Input(BaseModel):
        member: str = Field(description="the member whose loan moves")
        branch: str = Field(description="the branch the loan moves to")
        entity_type: Literal["identity", "account"] = Field(
            default="identity", description="the kind of record the request names")
        note: str = Field(default="", description="a note on the move")


class ResponseGenerator:
    def __call__(self, workflow, command, input):
        return f"moved the loan of {input.member} to {input.branch}"
'''

AUTHOR_QUESTION = ("I can't run author books (author_books) yet: your request does not say which author to use. "
                   "Which author should I use?")


@pytest.fixture
def workflow(tmp_path):
    """A temporary copy of the tutorial workflow with the ``transfer_loan`` command added."""
    fastworkflow.init({"FASTWORKFLOW_STATE_ROOT": str(tmp_path / "workflow_contexts")})
    fastworkflow.RoutingRegistry.clear_registry()
    copy = tmp_path / "tutorial"
    shutil.copytree(TUTORIAL, copy, ignore=shutil.ignore_patterns("___command_info", "__pycache__", "versions"))
    (copy / "_commands" / "transfer_loan.py").write_text(TRANSFER_LOAN, encoding="utf-8")
    yield str(copy)
    fastworkflow.RoutingRegistry.clear_registry()


def _command_of(folder: str, name: str) -> sc.StatedCommand:
    """The execution command *name* as the parameter loop reads it (its ``Input`` stated as parameters), with the
    path of its file, so the guards read the workflow's vocabulary for it."""
    fastworkflow.RoutingRegistry.get_definition(folder, load_cached=False)
    command = command_arguments.stated_input(folder, name)
    assert command is not None, name
    return dataclasses.replace(command, path=str(Path(folder) / "_commands" / f"{name}.py"))


def _raw(command: sc.StatedCommand, **values) -> dict:
    """The planner's raw values for every param of the skill: the given ones, None for the rest."""
    return {p.name: values.get(p.name) for p in command.params}


def _refused(command: sc.StatedCommand, values: dict, request: str) -> sc.CommandInputError:
    with pytest.raises(sc.CommandInputError) as refused:
        sc.check_arguments(command, _raw(command, **values), request)
    return refused.value


# ---------------------------------------------------------------- a placeholder is never shown back

@pytest.mark.parametrize("value", ["{AUTHOR_PLACEHOLDER}", "<entity_name>"],
                         ids=["braces", "angle"])
def test_a_placeholder_is_refused_and_the_question_asks_plainly(workflow, value):
    command = _command_of(workflow, "author_books")
    refusal = _refused(command, {"author": value}, "Which books did the author write?")

    question = refusal_question(command, refusal)
    assert question == AUTHOR_QUESTION
    assert value not in question


@pytest.mark.parametrize("value", ["unspecified_right", "John Doe", "NAME_1"], ids=["unspecified", "invented", "name-number"])
def test_a_stand_in_value_is_a_value_and_a_marked_one_the_request_does_not_write_is_refused(workflow, value):
    """There is no list of stand-in words (bd fix-ftdl.6.1): such a value is judged as any other, here by the strict
    check of the marked ``author`` field."""
    command = _command_of(workflow, "author_books")
    refusal = _refused(command, {"author": value}, "Which books did the author write?")

    assert str(refusal) == f"author={value!r} is not written in the request"
    assert refusal_question(command, refusal) == (
        f"I can't run author books (author_books) yet: the author {value!r} is not in your request. Which author should I use?")


def test_an_optional_input_given_a_placeholder_takes_its_default(workflow):
    command = _command_of(workflow, "transfer_loan")
    args, notes = sc.check_arguments(command, _raw(command, member="Ann Lee", branch="Main",
                                                   note="<entity_name>"), "Move Ann Lee's loan to the Main branch")

    assert args["note"] == ""
    assert any(note.startswith("note=") and note.endswith(": default") for note in notes)


# ---------------------------------------------------------------- a pronoun

@pytest.mark.parametrize("value", ["that one", "it", "her"])
def test_a_pronoun_with_no_single_subject_is_refused(workflow, value):
    command = _command_of(workflow, "author_books")
    refusal = _refused(command, {"author": value}, "Which books did the author of that one write?")

    assert refusal_question(command, refusal) == (
        "I can't run author books (author_books) yet: your request does not say which author to use "
        f"(author '{value}' is a pronoun the request does not tie to a single subject). "
        "Which author should I use?")


def test_a_pronoun_with_one_subject_takes_that_subject(workflow):
    command = _command_of(workflow, "author_books")
    args, notes = sc.check_arguments(command, _raw(command, author="it"),
                                     "What do you have by Frank Herbert, and how many copies does it have?")

    assert args["author"] == "Frank Herbert"
    assert any("the request's one subject" in note for note in notes)


# ---------------------------------------------------------------- a word of the workflow's vocabulary

@pytest.mark.parametrize("command_name, values, asked_in, required", [
    # the input's own name
    ("author_books", {"author": "author"}, "Which books did the author write?", "author"),
    # a field name of another skill's input
    ("find_books", {"query": "title"}, "Which titles by Asimov?", "query"),
    # a word of a command name ("transfer_loan" gives "loan")
    ("transfer_loan", {"member": "loan", "branch": "Main"}, "Move the loan to the Main branch", "member"),
    # a declared choice of another input ("kind" is Literal book/member on find_record)
    ("transfer_loan", {"member": "Ann Lee", "branch": "account"}, "Move Ann Lee's loan to the account branch",
     "branch"),
    # a kind of record written in the request itself
    ("find_books", {"query": "book"}, "Which book by Asimov?", "query"),
], ids=["own-name", "field-name", "command-word", "declared-choice", "kind-word"])
def test_a_vocabulary_word_is_refused_as_an_unwritten_value(workflow, command_name, values, asked_in, required):
    command = _command_of(workflow, command_name)
    refusal = _refused(command, values, asked_in)

    assert refusal_question(command, refusal) == (
        f"I can't run {command_name.replace('_', ' ')} ({command_name}) yet: your request does not say which {required} to use "
        f"({required} '{values[required]}' is a kind word of this workflow, not a value). "
        f"Which {required} should I use?")


def test_a_vocabulary_word_given_to_an_optional_input_takes_its_default(workflow):
    command = _command_of(workflow, "transfer_loan")
    args, notes = sc.check_arguments(command, _raw(command, member="Ann Lee", branch="Main", note="note"),
                                     "Move Ann Lee's loan to the Main branch")

    assert args["note"] == ""
    assert any(note.startswith("note=") and note.endswith(": default") for note in notes)


# ---------------------------------------------------------------- declared choices and values the request names

def test_a_declared_choice_is_never_refused(workflow):
    command = _command_of(workflow, "transfer_loan")
    for choice in ("identity", "account"):
        args, _ = sc.check_arguments(command, _raw(command, member="Ann Lee", branch="Main", entity_type=choice),
                                     "Move Ann Lee's loan to the Main branch")
        assert args["entity_type"] == choice


def test_a_declared_choice_that_is_also_a_word_is_never_refused(workflow):
    command = _command_of(workflow, "find_record")
    args, _ = sc.check_arguments(command, _raw(command, name="Dune", kind="book"), "Is there a book called Dune?")

    assert args == {"name": "Dune", "kind": "book"}


@pytest.mark.parametrize("command_name, values, asked_in", [
    ("find_books", {"query": "Dune"}, "Which books called Dune?"),
    ("author_books", {"author": "Frank Herbert"}, "What do you have by Frank Herbert?"),
    ("transfer_loan", {"member": "Ann Lee", "branch": "Main"}, "Move Ann Lee's loan to the Main branch"),
], ids=["title", "person", "member-and-branch"])
def test_a_value_the_request_names_in_its_role_passes(workflow, command_name, values, asked_in):
    command = _command_of(workflow, command_name)
    args, _ = sc.check_arguments(command, _raw(command, **values), asked_in)

    assert {name: args[name] for name in values} == values


# ---------------------------------------------------------------- the same value for two inputs

def _marked_transfer_loan(workflow) -> sc.StatedCommand:
    """``transfer_loan`` with ``member`` and ``branch`` marked ``copied_from_command_text``: the one duplicate rule reads
    marked fields only (bd fix-qjne.20)."""
    fastworkflow.RoutingRegistry.clear_registry()
    marked = TRANSFER_LOAN.replace('description="the member whose loan moves")',
                                   'description="the member whose loan moves", '
                                   'json_schema_extra={"copied_from_command_text": True})').replace(
        'description="the branch the loan moves to")',
        'description="the branch the loan moves to", json_schema_extra={"copied_from_command_text": True})')
    (Path(workflow) / "_commands" / "transfer_loan_marked.py").write_text(marked, encoding="utf-8")
    return _command_of(workflow, "transfer_loan_marked")


def test_two_unmarked_inputs_given_one_value_are_not_refused(workflow):
    command = _command_of(workflow, "transfer_loan")
    request = "Ann Lee has a loan"
    args, _ = sc.check_arguments(command, _raw(command, member="Ann Lee", branch="Ann Lee"), request)
    assert sc._validate_arguments(command, args, request, None)["branch"] == "Ann Lee"


def test_the_same_value_for_two_marked_inputs_is_refused_for_the_role_the_request_does_not_write(workflow):
    command = _marked_transfer_loan(workflow)
    request = "Move the loan of member Ann Lee to its new branch"

    refused = _refused(command, {"member": "Ann Lee", "branch": "Ann Lee"}, request)

    assert str(refused) == "branch='Ann Lee' is also the value of member"
    assert refusal_question(command, refused) == (
        "I can't run transfer loan marked (transfer_loan_marked) yet: 'Ann Lee' is the member in your request, not the branch. "
        "Which branch should I use?")
    # written twice, both inputs may hold it
    args, _ = sc.check_arguments(command, _raw(command, member="Ann Lee", branch="Ann Lee"),
                                 "Move the loan of member Ann Lee to branch Ann Lee")
    assert args["member"] == args["branch"] == "Ann Lee"


def test_the_same_value_for_two_marked_inputs_refuses_the_first_when_neither_role_is_written(workflow):
    command = _marked_transfer_loan(workflow)

    refused = _refused(command, {"member": "Ann Lee", "branch": "Ann Lee"}, "Ann Lee has a loan")

    assert str(refused) == "member='Ann Lee' is also the value of branch"
