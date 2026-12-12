"""The execution argument checker on the strictness corpus (fix-48np.3).

The checker is ``argument_checks.check_extracted_values`` and
``ExtractionCheck.apply``, on the ``model_construct`` instance the LLM extractor gives an execution command
(``ParameterExtraction._llm_extract``), then, for a marked field, the one guard of the validation stage
(``check_stated`` through ``option_command``).

Every case of the table goes through it, on the pydantic ``Input`` of an execution command of
``tests/books_workflow`` (or one of the small commands below, written into a temporary copy for a
field shape the tutorial lacks), and its outcome for the field under test is reduced to one verdict: accepted as
given, accepted as another value (respelled, or replaced), refused, or not given. ``EXPECTED`` holds each case's
verdict: the one both checkers agreed on while there were two (or, for a case of the planning-only concepts, the
execution checker's acceptance, which was the documented difference). A changed verdict fails with the case.

Out of scope here, by design: a ``Literal`` choice, which the execution checker leaves to the type check of
``validate_parameters`` (restated in ``_literal_verdict``).

The table: the strictness corpus (``tests/helpers_strictness_corpus.py``, every case of it, each classified in
``CORPUS_FIELDS``), the field-by-field cases of ``tests/test_extraction_argument_checks.py`` adapted to these fields,
and the cases that were written for the checkers' differences. No model is called.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path
from typing import Literal, get_args, get_origin

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.parameters import command_arguments as pc
from fastworkflow.parameters import check as one_guard
from fastworkflow.parameters import argument_checks
from fastworkflow.parameters.signatures import INVALID_INT_VALUE, NOT_FOUND
from tests.helpers_strictness_corpus import ACCOUNTS, CORPUS
from fastworkflow.utils import python_utils


TUTORIAL = Path(__file__).resolve().parent / "books_workflow"

#: An execution command with two required free-text inputs (``member``, ``branch``), an optional one (``note``) and a
#: declared choice (``entity_type``), written into the temporary copy.
TRANSFER_LOAN = '''
from typing import Literal
from pydantic import BaseModel, Field


class Signature:
    """Move one member's loan of a book to a branch."""

    class Input(BaseModel):
        member: str = Field(description="the member whose loan moves")
        branch: str = Field(description="the branch the loan moves to")
        entity_type: Literal["identity", "account"] = Field(
            default="identity", description="the kind of record the request names")
        note: str = Field(default="", description="a note on the move")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "moved"
'''

#: Commands for field shapes the tutorial lacks, written into the temporary copy only. Each takes one shape, so a
#: rule of another field does not decide a case.
DRIFT_COMMANDS = {
    # an int both checkers read (in_request: the planning number check), beside a str holding digits
    "drift_rows": '''
from pydantic import BaseModel, Field


class Signature:
    """List rows of the books, for the drift test."""

    class Input(BaseModel):
        title: str = Field(default="", description="the book's title", json_schema_extra={"copied_from_command_text": True})
        count: int = Field(default=0, description="how many rows", json_schema_extra={"copied_from_command_text": True})


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
''',
    # an int whose default is a real number (the execution checker reads a default as "not given")
    "drift_page": '''
from pydantic import BaseModel, Field


class Signature:
    """Show a page of loans, for the drift test."""

    class Input(BaseModel):
        size: int = Field(default=5, description="rows on the page", json_schema_extra={"copied_from_command_text": True})


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
''',
    # str fields both read against the request: a name, and a code whose description gives an example
    "drift_code": '''
from pydantic import BaseModel, Field


class Signature:
    """Label a member's shelf, for the drift test."""

    class Input(BaseModel):
        name: str = Field(description="a person's name", json_schema_extra={"copied_from_command_text": True})
        code: str = Field(default="", description="a shelf code", examples=["XY-12"],
                          json_schema_extra={"copied_from_command_text": True})


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
''',
    # a value converted on purpose (no option: the extractor's value stands), with an example
    "drift_converted": '''
from pydantic import BaseModel, Field


class Signature:
    """Set a loan's due date, for the drift test."""

    class Input(BaseModel):
        name: str = Field(default="", description="a person's name", json_schema_extra={"copied_from_command_text": True})
        due: str = Field(default="", description="the due date, YYYY-MM-DD", examples=["2024-05-20"])


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
''',
    # a value converted into a declared pattern
    "drift_shelf": '''
from pydantic import BaseModel, Field


class Signature:
    """Move a loan to a shelf, for the drift test."""

    class Input(BaseModel):
        shelf: str = Field(description="the shelf code", examples=["#S1"], pattern=r"^#S[0-9]+$")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
''',
    # a choice: a Literal (the planning enum); its execution twins are ChoiceText's fields
    "drift_choice": '''
from typing import Literal

from pydantic import BaseModel, Field


class Signature:
    """Find a record of one kind, for the drift test."""

    class Input(BaseModel):
        kind: Literal["book", "member", "branch"] = Field(default="book", description="the kind of record")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
''',
    # the subject option
    "drift_subject": '''
from pydantic import BaseModel, Field


class Signature:
    """Show one record's books, for the drift test."""

    class Input(BaseModel):
        name: str = Field(description="the record's name", json_schema_extra={"record_named_in_command_text": True})


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
''',
    # a verify choice (the classifier's verdict is data the planning call is given; no model here)
    "drift_verify": '''
from typing import Literal

from pydantic import BaseModel, Field


class Signature:
    """Find a record of the kind the request means, for the drift test."""

    class Input(BaseModel):
        name: str = Field(default="", description="the name to look for", json_schema_extra={"copied_from_command_text": True})
        kind: Literal["book", "member", "branch"] = Field(default="branch", description="the kind of record",
                                                          json_schema_extra={"classifier_confirms": True})


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
''',
}




class ChoiceText(BaseModel):
    """The execution twin of ``drift_choice.kind``: the same ``Literal`` choice, on an execution command's ``Input``
    (the one spelling of allowed values)."""

    kind_text: Literal["book", "member", "branch"] = Field(default="book", description="the kind of record")


# ---------------------------------------------------------------- verdicts

ACCEPTED = "accepted"
REFUSED = "refused"
NOT_GIVEN = "not given"


def _as(value) -> tuple:
    """Accepted as another value than the one given: respelled ("dune messiah" -> "Dune Messiah"), or
    replaced (4421 -> acct_4421, 20 -> 10)."""
    return ("accepted as", value)


def _shown(verdict) -> str:
    return f"accepted as {verdict[1]!r}" if isinstance(verdict, tuple) else verdict


#: The cases that showed the one documented difference while there were two checkers: planning-only concepts on an
#: UNMARKED field (the vocabulary word screens of check_stated and verify verdicts), which the execution checker does not
#: impose (owner decision 2026-11-06, fix-48np.2). The execution checker accepts each of them.
FORMER_DIFFERENCE = "planning-only"


# ---------------------------------------------------------------- the case table

@dataclass(frozen=True)
class Case:
    id: str
    source: str               # where the case comes from
    command: str              # the command whose Input the checker reads
    request: str
    values: dict              # the extractor's values
    field: str                # the field whose verdicts are compared
    execution_field: str | None = None   # the field's execution twin (a choice declared another way) ...
    execution_model: type | None = None  # ... on this execution Input
    verdicts: dict | None = None         # the classifier's verify verdicts (read by the planning checker only)
    difference: str | None = None        # FORMER_DIFFERENCE: a case of the former documented difference


#: Each strictness corpus case: the field read, and FORMER_DIFFERENCE for a case of the former difference.
#: Every corpus case must be here, so a new one is classified when it is added.
CORPUS_FIELDS: dict[str, tuple[str, str | None]] = {
    "title": ("title", None),
    "title-case": ("title", None),
    "person": ("author", None),
    "two-roles": ("member", None),
    "pronoun-one-subject": ("author", None),                   # "it" is the request's one subject (a marked field)
    "enum": ("kind", None),
    "bools": ("title", None),
    "whole-identifier": ("title", None),                      # 4421 -> acct_4421, by the one guard of a marked field
    "optional-placeholder": ("note", None),
    "braces": ("author", None),
    "angle": ("author", None),
    "name-number": ("author", None),
    "unspecified": ("author", None),
    "invented-example": ("author", None),
    "that-one": ("author", None),                             # a pronoun, no single subject (a marked field)
    "it": ("author", None),
    "own-name": ("author", None),                             # vocabulary words (a marked field)
    "field-name": ("query", None),
    "command-word": ("member", FORMER_DIFFERENCE),
    "declared-choice": ("branch", FORMER_DIFFERENCE),
    "kind-word": ("query", FORMER_DIFFERENCE),
    "invented-subject": ("author", None),
    "not-in-request": ("title", None),
    "deictic": ("title", None),
    "identifier-fragment": ("title", None),
    "role-conflict": ("branch", None),                        # unmarked fields: no duplicate rule on either kind
    "role-conflict-unwritten": ("member", None),
    "not-an-enum-value": ("kind", None),
    "not-given-text": ("title", None),
    "unknown-marker": ("title", None),
    "missing-required": ("author", None),
}

CORPUS_CASES = [Case(case_id, "strictness corpus", name, request, values, field=CORPUS_FIELDS[case_id][0],
                     difference=CORPUS_FIELDS[case_id][1])
                for case_id, name, request, values in CORPUS if case_id in CORPUS_FIELDS]

_EXEC = "extraction argument checks"

#: tests/test_extraction_argument_checks.py, each case on a field the checker reads.
EXECUTION_CASES = [
    Case("invented-name", _EXEC, "drift_code", "find the member Ann Lee", {"name": "Bob Jones"}, "name"),
    Case("near-miss-name", _EXEC, "drift_code", "find the member Ann Lee", {"name": "Ann Leigh"}, "name"),
    Case("request-spelling", _EXEC, "drift_code", "find the member Ann Lee", {"name": "ann lee."}, "name"),
    Case("dash-variant", _EXEC, "drift_code", "find the member Ann Lee–Smith", {"name": "Ann Lee-Smith"}, "name"),
    Case("int-written", _EXEC, "drift_rows", "list the loans of book b1 from row 10", {"count": 10}, "count"),
    Case("int-not-written", _EXEC, "drift_rows", "list the loans of book b1 from row 10", {"count": 20}, "count"),
    Case("absent-int-two-numbers", _EXEC, "drift_rows", "list the loans of book b1 for the 2 or 3 members who asked",
         {"count": None}, "count"),
    Case("absent-int-sentinel", _EXEC, "drift_rows", "list the loans of book b1 for the 2 or 3 members who asked",
         {"count": INVALID_INT_VALUE}, "count"),
    Case("choice-outside", _EXEC, "drift_choice", "cancel it, the price dropped elsewhere",
         {"kind": "price dropped elsewhere"}, "kind", execution_field="kind_text", execution_model=ChoiceText),
    Case("choice-declared-spelling", _EXEC, "drift_choice", "find the member Ann", {"kind": "Member"}, "kind",
         execution_field="kind_text", execution_model=ChoiceText),
    Case("choice-member", _EXEC, "drift_choice", "find the member Ann", {"kind": "member"}, "kind",
         execution_field="kind_text", execution_model=ChoiceText),
    Case("pattern-converted", _EXEC, "drift_shelf", "put Ann Lee's loan on shelf S3", {"shelf": "#S3"}, "shelf"),
    Case("in-request-false-converted", _EXEC, "drift_converted", "add Ann Lee, due next Monday",
         {"due": "2026-11-09"}, "due"),
    Case("exempt-placeholder", _EXEC, "drift_converted", "add Ann Lee, due next Monday", {"due": "{due_date}"}, "due"),
    Case("description-example-copied", _EXEC, "drift_code", "add Ann Lee", {"name": "Ann Lee", "code": "XY-12"},
         "code"),
    Case("description-example-written", _EXEC, "drift_code", "add Ann Lee with code XY-12",
         {"name": "Ann Lee", "code": "XY-12"}, "code"),
    Case("converted-equals-example", _EXEC, "drift_converted", "fly from New York to Seattle on May 20",
         {"due": "2024-05-20"}, "due"),
    Case("pattern-equals-example", _EXEC, "drift_shelf", "put it on the first shelf", {"shelf": "#S1"}, "shelf"),
    Case("punctuation", _EXEC, "drift_code", "find the member Ann", {"name": "..."}, "name"),
    Case("unknown-marker-exec", _EXEC, "drift_code", "find twenty two books", {"name": "<UNKNOWN>"}, "name"),
    Case("escaped-unknown-marker", _EXEC, "drift_converted", "find twenty two books",
         {"due": "&lt;UNKNOWN&gt;"}, "due"),
    Case("number-word", _EXEC, "drift_rows", "show eight rows", {"count": 8}, "count"),
    Case("number-word-not-written", _EXEC, "drift_rows", "show eight rows", {"count": 9}, "count"),
    Case("digits-inside-a-str", _EXEC, "drift_rows", "find Doyle and Sons 1",
         {"title": "Doyle and Sons 1", "count": 7}, "count"),
]

_DIFF = "deliberate difference"

#: The cases written for the differences the two checkers had.
DIFFERENCE_CASES = [
    # int-not-written
    Case("absent-int-one-number", _DIFF, "drift_rows", "list the loans of book b1 from row 10", {"count": None},
         "count"),
    Case("int-not-written-default-written", _DIFF, "drift_page", "show 5 or 8 loans", {"size": 6}, "size"),
    Case("int-agree-no-number", _DIFF, "drift_rows", "list the loans of the book", {"count": 20}, "count"),
    Case("int-agree-two-numbers", _DIFF, "drift_rows", "show 2 or 3 rows", {"count": 7}, "count"),
    # absent-int
    Case("absent-int-zero", _DIFF, "drift_rows", "show 2 or 3 rows", {"count": 0}, "count"),
    Case("absent-int-no-number", _DIFF, "drift_rows", "show the loans", {"count": None}, "count"),
    # exemptions
    Case("unoptioned-str-not-written", _DIFF, "book_details", "who has Foundation on loan", {"title": "Dune Messiah"},
         "title"),
    Case("unoptioned-str-invented", _DIFF, "transfer_loan", "Move Ann Lee's loan to the Main branch",
         {"member": "Ann Lee", "branch": "North"}, "branch"),
    Case("unoptioned-str-written", _DIFF, "book_details", "give me the details of Dune", {"title": "Dune"}, "title"),
    Case("unoptioned-str-placeholder", _DIFF, "book_details", "give me the details of it", {"title": "<title>"},
         "title"),
    # which-values
    Case("int-equal-to-default", _DIFF, "drift_page", "show 2 or 3 loans", {"size": 5}, "size"),
    Case("int-equal-to-default-one-number", _DIFF, "drift_page", "show loans of 3 books", {"size": 5}, "size"),
    # planning-only
    Case("subject-cut-short", _DIFF, "drift_subject", "Show the books of Ann Lee", {"name": "Ann"}, "name"),
    Case("subject-agree", _DIFF, "drift_subject", "Show the books of Ann Lee", {"name": "Ann Lee"}, "name"),
    Case("verify-verdict", _DIFF, "drift_verify", "is there a book named Lee", {"name": "Lee", "kind": "book"},
         "kind", verdicts={"kind": ("member", 0.9)}, difference=FORMER_DIFFERENCE),
    Case("verify-unsure-agree", _DIFF, "drift_verify", "is there a book named Lee", {"name": "Lee", "kind": "book"},
         "kind", verdicts={"kind": ("member", 0.3)}),
    Case("optional-repeats-another", _DIFF, "drift_code", "label the shelf of Ann Lee",
         {"name": "Ann Lee", "code": "Ann Lee"}, "code"),   # the one duplicate rule of marked fields, both kinds
    Case("identifier-whole-agree", _DIFF, "book_by_title", "who has acct_4421", {"title": "acct_4421"}, "title"),
]

CASES = CORPUS_CASES + EXECUTION_CASES + DIFFERENCE_CASES


#: Each case's verdict (the one both checkers agreed on while there were two; for a planning-only case, the execution
#: checker's acceptance).
EXPECTED = {
    'title': ACCEPTED,
    'title-case': _as('Dune Messiah'),
    'person': ACCEPTED,
    'two-roles': ACCEPTED,
    'pronoun-one-subject': _as('Frank Herbert'),
    'enum': ACCEPTED,
    'bools': ACCEPTED,
    'whole-identifier': _as('acct_4421'),
    'optional-placeholder': REFUSED,
    'braces': REFUSED,
    'angle': REFUSED,
    'name-number': REFUSED,
    'unspecified': REFUSED,
    'invented-example': REFUSED,
    'that-one': REFUSED,
    'it': REFUSED,
    'own-name': REFUSED,
    'field-name': REFUSED,
    'command-word': ACCEPTED,
    'declared-choice': ACCEPTED,
    'kind-word': ACCEPTED,
    'invented-subject': REFUSED,
    'not-in-request': REFUSED,
    'deictic': ACCEPTED,
    'identifier-fragment': REFUSED,
    'role-conflict': ACCEPTED,
    'role-conflict-unwritten': ACCEPTED,
    'not-an-enum-value': REFUSED,
    'not-given-text': NOT_GIVEN,
    'unknown-marker': NOT_GIVEN,
    'missing-required': NOT_GIVEN,
    'invented-name': REFUSED,
    'near-miss-name': REFUSED,
    'request-spelling': _as('Ann Lee'),
    'dash-variant': _as('Ann Lee–Smith'),
    'int-written': ACCEPTED,
    'int-not-written': REFUSED,
    'absent-int-two-numbers': NOT_GIVEN,
    'absent-int-sentinel': NOT_GIVEN,
    'choice-outside': REFUSED,
    'choice-declared-spelling': _as('member'),
    'choice-member': ACCEPTED,
    'pattern-converted': ACCEPTED,
    'in-request-false-converted': ACCEPTED,
    'exempt-placeholder': REFUSED,
    'description-example-copied': REFUSED,
    'description-example-written': ACCEPTED,
    'converted-equals-example': ACCEPTED,
    'pattern-equals-example': ACCEPTED,
    'punctuation': REFUSED,
    'unknown-marker-exec': NOT_GIVEN,
    'escaped-unknown-marker': NOT_GIVEN,
    'number-word': ACCEPTED,
    'number-word-not-written': REFUSED,
    'digits-inside-a-str': REFUSED,
    'absent-int-one-number': NOT_GIVEN,
    'int-not-written-default-written': REFUSED,
    'int-agree-no-number': REFUSED,
    'int-agree-two-numbers': REFUSED,
    'absent-int-zero': NOT_GIVEN,
    'absent-int-no-number': NOT_GIVEN,
    'unoptioned-str-not-written': REFUSED,
    'unoptioned-str-invented': ACCEPTED,
    'unoptioned-str-written': ACCEPTED,
    'unoptioned-str-placeholder': REFUSED,
    'int-equal-to-default': NOT_GIVEN,
    'int-equal-to-default-one-number': NOT_GIVEN,
    'subject-cut-short': _as('Ann Lee'),
    'subject-agree': ACCEPTED,
    'verify-verdict': ACCEPTED,
    'verify-unsure-agree': ACCEPTED,
    'optional-repeats-another': _as(''),
    'identifier-whole-agree': ACCEPTED,
}


# ---------------------------------------------------------------- the checker

@pytest.fixture(scope="module")
def commands(tmp_path_factory) -> dict[str, SimpleNamespace]:
    """The tutorial's commands, with ``transfer_loan`` and the drift commands, as ``(name, input_model)``, read from
    a copy (the repo's ``___command_info`` is never read or written)."""
    copy = tmp_path_factory.mktemp("drift") / "tutorial"
    shutil.copytree(TUTORIAL, copy, ignore=shutil.ignore_patterns("___command_info", "__pycache__", "versions"))
    (copy / "_commands" / "transfer_loan.py").write_text(TRANSFER_LOAN, encoding="utf-8")
    for name, text in DRIFT_COMMANDS.items():
        (copy / "_commands" / f"{name}.py").write_text(text, encoding="utf-8")
    loaded = {}
    for name in {case.command for case in CASES}:
        module = python_utils.get_module(str(copy / "_commands" / f"{name}.py"), str(copy))
        loaded[name] = SimpleNamespace(name=name, input_model=module.Signature.Input)
    return loaded


@pytest.fixture(autouse=True)
def _framework(tmp_path):
    fastworkflow.init({"FASTWORKFLOW_STATE_ROOT": str(tmp_path / "workflow_contexts")})
    fastworkflow.RoutingRegistry.clear_registry()
    yield
    fastworkflow.RoutingRegistry.clear_registry()


def _extracted(model: type[BaseModel], values: dict) -> dict:
    """The extractor's answer for every field of *model*: the case's values, else its "not given" answer
    (NOT_FOUND for a required field, the default for an optional one), as the strictness test scripted it."""
    return {name: values.get(name, NOT_FOUND if info.is_required() else info.get_default(call_default_factory=True))
            for name, info in model.model_fields.items()}


def _literal_verdict(annotation, value):
    """The type check ``validate_parameters`` gives a ``Literal`` choice (its closure ``_try_coerce_literal``,
    restated): a member as written, else the one member it matches in any case."""
    members = get_args(annotation)
    if value in members:
        return ACCEPTED
    folded = [m for m in members if isinstance(m, str) and isinstance(value, str) and m.lower() == value.lower()]
    return _as(folded[0]) if len(folded) == 1 else REFUSED


def execution_verdict(command, case: Case):
    """The execution checker on the command's ``Input``, as an execution command's extraction runs it: the check
    stage (``argument_checks.check_extracted_values``, ``ParameterExtraction._llm_extract``) on the extractor's
    ``model_construct`` instance, against the command text, ``apply`` writing its outcome; then, for a MARKED field,
    the one guard the validation stage runs (``check_stated`` through ``option_command``, bd fix-ftdl.6.3)."""
    model = case.execution_model or command.input_model
    name = case.execution_field or case.field
    values = dict(case.values)
    if case.execution_field and case.field in values:
        values[case.execution_field] = values.pop(case.field)
    params = model.model_construct(**_extracted(model, values))
    info = model.model_fields[name]
    given = getattr(params, name)
    check = argument_checks.check_extracted_values(params, case.request)
    check.apply(params)
    if name in check.refused:
        return REFUSED
    if not one_guard.is_given(info, given):
        return NOT_GIVEN
    option = pc.option_command(model, command.name, ACCOUNTS)
    if any(p.name == name for p in option.params):
        raw = {p.name: pc._given_or_none(getattr(params, p.name)) for p in option.params}
        try:
            args, _ = pc.check_arguments(option, raw, case.request)
        except pc.CommandCallError as refusal:
            return REFUSED if str(refusal).startswith(f"{name}=") else f"refused for another reason: {refusal}"
        return ACCEPTED if args[name] == given else _as(args[name])
    if get_origin(info.annotation) is Literal:
        return _literal_verdict(info.annotation, given)
    value = getattr(params, name)
    return ACCEPTED if value == given else _as(value)


@pytest.mark.parametrize("case", [pytest.param(case, id=f"{case.source.split()[0]}:{case.id}") for case in CASES])
def test_the_execution_checker_gives_each_case_its_verdict(commands, case):
    verdict = execution_verdict(commands[case.command], case)
    assert verdict == EXPECTED[case.id], (
        f"case {case.id!r} ({case.source}; {case.command}.{case.field}, request {case.request!r}, values "
        f"{case.values!r}): {_shown(verdict)}, expected {_shown(EXPECTED[case.id])}")


def test_every_case_has_its_expected_verdict():
    assert {case.id for case in CASES} == set(EXPECTED)


def test_every_case_of_the_former_difference_is_accepted(commands):
    """The vocabulary word screens and verify verdicts on an UNMARKED field are not imposed by this checker."""
    cases = [case for case in CASES if case.difference == FORMER_DIFFERENCE]
    assert cases
    assert all(execution_verdict(commands[case.command], case) == ACCEPTED for case in cases)


def test_every_strictness_corpus_case_is_in_the_table():
    """A case added to the strictness corpus is classified here (its field, and whether it is planning-only)."""
    assert {case[0] for case in CORPUS} == set(CORPUS_FIELDS)


def test_the_table_holds_refusals_and_acceptances():
    """The table is not all of one kind: it holds many refusals and many acceptances."""
    verdicts = list(EXPECTED.values())
    assert sum(v == REFUSED for v in verdicts) >= 10
    assert sum(v == ACCEPTED or isinstance(v, tuple) for v in verdicts) >= 10
