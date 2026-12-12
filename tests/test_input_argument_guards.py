"""The argument guards on an execution command's ``Input``.

One guard for both kinds of command was the rule (``check.check_stated``, ``command_arguments.check_arguments``): a
marked ``str`` must be written in the request and takes its spelling, a one-element list is its element, a marked
value given and not written is refused, the duplicate rule, the ``Input``'s validators and their refusals, the
classifier checks (``classifier_confirms``) and their verdicts, a record named in the request
(``record_named_in_command_text``) and identifier widening. These cases now load the ``Input`` from an execution
command file (``command_arguments.stated_input``), the path the gate's value questions and the review's checks
take for an execution step. 
"""
from __future__ import annotations

import re

import pytest

from fastworkflow.core import workflow_checks
from fastworkflow.core.command_routing import RoutingRegistry
from fastworkflow.parameters import command_arguments as sc
from fastworkflow.parameters.command_arguments import CommandCallError

def _write(tmp_path, commands: dict[str, str]) -> str:
    (tmp_path / "_commands").mkdir(parents=True, exist_ok=True)
    for name, text in commands.items():
        (tmp_path / "_commands" / f"{name}.py").write_text(text)
    RoutingRegistry.clear_registry()
    return str(tmp_path)


def _command(tmp_path, text: str = None, name: str = "lookup") -> sc.StatedCommand:
    """The guards' view of execution command *name* written from *text* (``stated_input``)."""
    command = sc.stated_input(_write(tmp_path, {name: LOOKUP if text is None else text}), name)
    assert command is not None
    return command


def _load_error(folder: str, command: str = "bad") -> str:
    """Why *command* does not load: the workflow's load problems name it."""
    problems = workflow_checks.load_problems(folder)
    assert any(line.startswith(f"{command}: ") for line in problems), problems
    return "\n".join(problems)


LOOKUP = '''
from typing import Literal

import fastworkflow
from pydantic import BaseModel, Field, model_validator

FIND = {"group": "find_group", "feed": "find_feed"}
COUNT_WORD = {1: "one", 2: "two"}


def listing(input):
    return "list_members" if input.kind == "group" else f"list_logins of {input.name}"


class Signature:
    """Who is in one named group or feed, or whether one person is. One job per record."""

    class Input(BaseModel):
        name: str = Field(description="the record's name",
                          json_schema_extra={"copied_from_command_text": {"ignore": ["group", "feed"]}})
        kind: Literal["group", "feed"] = Field(description="group, or feed (a source of logins)")
        person: str = Field(default="", description="one named person to check for; empty lists everyone",
                            json_schema_extra={"copied_from_command_text": True})
        include_risk: bool = Field(default=False, description="the request asks how risky it is")
        count: int = Field(default=2, description="how many members to open")
        owner: str = Field(default="", description="the owner to compare the risk with")

        @model_validator(mode="after")
        def owner_only_for_the_risk(self, info):
            if not self.include_risk:   # an owner only for the risk comparison
                self.owner = ""
            return self


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
'''


CHECKED = LOOKUP.replace(
    '''kind: Literal["group", "feed"] = Field(description="group, or feed (a source of logins)")''',
    '''kind: Literal["group", "feed"] = Field(
            description="group, or feed (a source of logins)",
            json_schema_extra={"classifier_confirms": {"meanings": {"group": "a group of people",
                                          "feed": "a feed that logins arrive on"}}})''',
).replace(
    '''include_risk: bool = Field(default=False, description="the request asks how risky it is")''',
    '''include_risk: bool = Field(default=False, description="the request asks how risky it is",
                                    json_schema_extra={"classifier_confirms": True})''',
).replace(
    '''count: int = Field(default=2, description="how many members to open")''',
    '''count: int = Field(default=2, description="how many members to open",
                             json_schema_extra={"copied_from_command_text": True})''',
)


CHECK_FIELD = '''from typing import Literal
from pydantic import BaseModel, Field


class Signature:
    """One."""

    class Input(BaseModel):
        {field}


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
'''


NAMED = '''
from pydantic import BaseModel, Field


class Signature:
    """A person asks for a right."""

    class Input(BaseModel):
        right: str = Field(description="the right's name",
                           json_schema_extra={"record_named_in_command_text": {"ignore": ["right"]}})
        person: str = Field(default="", description="the person asking for it",
                            json_schema_extra={"record_named_in_command_text": True, "classifier_confirms": True})
        note: str = Field(default="", description="free text")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
'''


PAIR = '''
from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, model_validator


class Signature:
    """Weigh two named groups or feeds against each other. One job for the pair."""

    class Input(BaseModel):
        first: str = Field(description="the first record's name")
        second: str = Field(description="the second record's name", json_schema_extra={"copied_from_command_text": True})
        kind: Literal["group", "feed"] = Field(description="group, or feed (a source of logins)")

        @model_validator(mode="after")
        def _two_records(self, info: ValidationInfo):
            if self.first.casefold() == self.second.casefold():
                raise ValueError(f"first and second are both {self.first!r}; second is the other record "
                                 "the request names")
            request = (info.context or {}).get("command_text", "")
            if self.kind != "feed" and " feeds" in request:
                raise ValueError(f"kind={self.kind!r}, but the request says feeds; kind is feed")
            return self


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
'''


PAIR_REQUEST = "Which of Payroll and Billing is riskier?"


def _args(**overrides):
    return {"name": "Payroll", "kind": "group", "person": "", "include_risk": False, "count": 2,
            "owner": "", **overrides}


def _named(tmp_path, identifiers=()):
    from dataclasses import replace
    return replace(_command(tmp_path, NAMED, "ask"), identifiers=identifiers)


def test_a_string_argument_must_be_written_in_the_request_and_takes_its_spelling(tmp_path):
    command = _command(tmp_path)
    request = "Who is in the payroll group? Is Ann Lee one of them?"
    args, notes = sc.check_arguments(
        command, {"name": '"Payroll group"', "kind": "Group", "person": "ann lee", "count": "1"}, request)
    assert args == _args(name="payroll", person="Ann Lee", count=1)
    assert notes == ["name='\"Payroll group\"' -> 'payroll'", "person='ann lee' -> 'Ann Lee'"]


def test_strip_words_remove_a_kind_word_and_its_possessive(tmp_path):
    command = _command(tmp_path)
    args, _ = sc.check_arguments(command, {"name": "Ann Lee's feed", "kind": "feed"}, "Show Ann Lee's logins")
    assert args["name"] == "Ann Lee"
    assert sc.strip_words("Ann Lee's feed", ("feed",)) == "Ann Lee"
    # never down to nothing
    assert sc.strip_words("group", ("group",)) == "group"


def test_a_one_element_list_is_its_element_and_a_longer_list_is_not(tmp_path):
    command = _command(tmp_path)
    args, notes = sc.check_arguments(command, {"name": ["Payroll"], "kind": '["group"]'}, "Who is in Payroll?")
    assert args["name"] == "Payroll" and args["kind"] == "group"
    assert notes == ["name=['Payroll'] -> 'Payroll'"]
    with pytest.raises(sc.CommandInputError, match="not written in the request"):
        sc.check_arguments(command, {"name": '["Payroll", "Billing"]', "kind": "group"}, "Who is in Payroll?")


def test_an_argument_not_in_the_request_fails_the_call_required_or_optional(tmp_path):
    """A marked value given and not written is refused, required or optional (bd fix-ftdl.6.3: one outcome; an
    optional one no longer takes its default silently). One the extractor did not give is not checked."""
    command = _command(tmp_path)
    with pytest.raises(sc.CommandInputError, match="not written in the request"):
        sc.check_arguments(command, {"name": "Billing", "kind": "group"}, "Who is in Payroll?")
    with pytest.raises(sc.CommandInputError, match="person='Bo Diaz' is not written in the request"):
        sc.check_arguments(command, {"name": "Payroll", "kind": "group", "person": "Bo Diaz"}, "Who is in Payroll?")
    assert sc.check_arguments(command, {"name": "Payroll", "kind": "group"}, "Who is in Payroll?")[0]["person"] == ""


def test_an_optional_argument_repeating_another_one_the_request_writes_once_is_refused(tmp_path):
    """The one duplicate rule (bd fix-qjne.20): two marked fields holding one value the request writes once; the
    optional one is left not given WITH a note that says so (not a refusal, and no silent reset to its default)."""
    args, notes = sc.check_arguments(_command(tmp_path), {"name": "Payroll", "kind": "group", "person": "payroll"},
                                     "Who is in Payroll?")
    assert args["name"] == "Payroll" and args["person"] == ""
    assert notes[-1] == "person left empty: 'Payroll' is written once in your request and is the name."


def test_a_dependent_argument_is_reset_by_the_validation_hook(tmp_path):
    command = _command(tmp_path)
    request = "Who is in Payroll, compared with the customer?"
    args, notes = sc.check_arguments(command, {"name": "Payroll", "kind": "group", "owner": "the customer"}, request)
    assert args["owner"] == "the customer"   # the argument check leaves it
    args = sc._validate_arguments(command, args, request, None, notes)
    assert args["owner"] == "" and notes[-1] == "owner='the customer' -> '' (validator)"
    args, _ = sc.check_arguments(command, {"name": "Payroll", "kind": "group", "owner": "the customer",
                                           "include_risk": True}, request)
    assert sc._validate_arguments(command, args, request)["owner"] == "the customer"


def test_booleans_default_false_and_bad_values_fail_the_call(tmp_path):
    command = _command(tmp_path)
    request = "Who is in Payroll?"
    assert sc.check_arguments(command, {"name": "Payroll", "kind": "group"}, request)[0]["include_risk"] is False
    assert sc.check_arguments(command, {"name": "Payroll", "kind": "group", "include_risk": "True"},
                              request)[0]["include_risk"] is True
    for bad in ({"kind": "group"}, {"name": "Payroll", "kind": "team"},
                {"name": "Payroll", "kind": "group", "count": "a few"},
                {"name": "Payroll", "kind": "group", "include_risk": "maybe"}):
        with pytest.raises(CommandCallError):
            sc.check_arguments(command, bad, request)


def test_verify_means_and_in_request_are_read_from_the_input_fields(tmp_path):
    assert CHECKED.count("json_schema_extra") == LOOKUP.count("json_schema_extra") + 3
    command = _command(tmp_path, CHECKED)
    kind, risk, count = command.param("kind"), command.param("include_risk"), command.param("count")
    assert (kind.verify, kind.means) == (True, (("group", "a group of people"), ("feed", "a feed that logins arrive on")))
    assert (risk.verify, risk.means, risk.in_request) == (True, (), False)
    assert (count.verify, count.in_request) == (False, True)
    # the fixture's name and person carry in_request (a str with no option is not checked against the
    # request, design 2.46); its other fields carry none
    assert [p.name for p in _command(tmp_path / "plain").params if p.verify or p.means or p.in_request] == [
        "name", "person"]
    assert sc._check_options(kind) == (("group", "a group of people"), ("feed", "a feed that logins arrive on"))
    assert [v for v, _ in sc._check_options(risk)] == ["true", "false"]


@pytest.mark.parametrize("field, message", [
    ("name: str = Field(json_schema_extra={'classifier_confirms': True})", "option classifier_confirms does not apply to field 'name' of type str"),
    ("flag: bool = Field(default=False, json_schema_extra={'record_named_in_command_text': True})", "option record_named_in_command_text does not apply to field 'flag' of type bool"),
    ("flag: bool = Field(default=False, json_schema_extra={'subject': True})", "subject: True is removed: write \"record_named_in_command_text\": True"),
    ("flag: bool = Field(default=False, json_schema_extra={'verify': 'yes'})", 'verify: "yes" is removed: leave the key out'),
    ("flag: bool = Field(default=False, json_schema_extra={'classifier_confirms': {'meanings': {'true': 'asked'}}})",
     "option classifier_confirms \\(a dict of meanings\\) does not apply to field 'flag' of type bool"),
    ("flag: bool = Field(default=False, json_schema_extra={'means': {'true': 'asked'}})",
     'means: \\{"true": "asked"\\} is removed: write "classifier_confirms": \\{"meanings": \\{"true": "asked"\\}\\}'),
    ("kind: Literal['a', 'b'] = Field(json_schema_extra={'classifier_confirms': {'meanings': {'c': 'x'}}})", "'c' is not a value of it"),
    ("kind: Literal['a', 'b'] = Field(json_schema_extra={'copied_from_command_text': True})",
     "option copied_from_command_text does not apply to field 'kind' of type enum"),
])
def test_a_malformed_check_fails_the_load(tmp_path, field, message):
    assert re.search(message, _load_error(_write(tmp_path, {"bad": CHECK_FIELD.replace("{field}", field)})))


def test_a_sure_check_replaces_the_argument_and_an_unsure_one_does_not(tmp_path):
    command = _command(tmp_path, CHECKED)
    request = "Who is in Payroll?"
    raw = {"name": "Payroll", "kind": "feed", "include_risk": True}
    args, notes = sc.check_arguments(command, raw, request,
                                     {"kind": ("group", 0.9), "include_risk": (False, 0.95)})
    assert (args["kind"], args["include_risk"]) == ("group", False)
    assert notes == ["kind='feed' -> 'group' (check 0.90)", "include_risk=True -> False (check 0.95)"]
    args, notes = sc.check_arguments(command, raw, request, {"kind": ("group", sc.VERIFY_THRESHOLD - 0.01)})
    assert (args["kind"], notes) == ("feed", [])
    # a sure check stands in for a missing or invalid enum; a param without verify is never checked
    assert sc.check_arguments(command, {"name": "Payroll", "kind": "team"}, request,
                              {"kind": ("group", 0.8)})[0]["kind"] == "group"
    assert sc.check_arguments(_command(tmp_path / "plain"), raw, request,
                              {"kind": ("group", 1.0)})[0]["kind"] == "feed"


def test_a_dependent_argument_follows_the_checked_value(tmp_path):
    command = _command(tmp_path, CHECKED)
    raw = {"name": "Payroll", "kind": "group", "include_risk": True, "owner": "the customer"}
    request = "Who is in Payroll, next to the customer?"
    args, notes = sc.check_arguments(command, raw, request, {"include_risk": (False, 0.9)})
    args = sc._validate_arguments(command, args, request, None, notes)
    assert (args["include_risk"], args["owner"]) == (False, "")
    assert notes[-1] == "owner='the customer' -> '' (validator)"


def test_an_in_request_count_must_be_a_number_the_request_writes(tmp_path):
    command = _command(tmp_path, CHECKED)
    raw = {"name": "Payroll 2", "kind": "group", "count": 3}
    # "the first two": 3 is not written; the number inside the name does not count. It is refused, never replaced
    # by the one number the request writes (one rule for every kind of command).
    with pytest.raises(CommandCallError, match=r"count=3 is not a number the request writes \(2\)"):
        sc.check_arguments(command, raw, "Open the first two members of Payroll 2.")
    assert sc.check_arguments(command, raw, "Open 3 members of Payroll 2.")[0]["count"] == 3
    # no number written: the argument (or its default) stands
    assert sc.check_arguments(command, {"name": "Payroll 2", "kind": "group"}, "Open members of Payroll 2.")[0][
        "count"] == 2
    # an int the extractor left out is not given: the default stands even when the request writes other numbers
    assert sc.check_arguments(command, {"name": "Payroll 2", "kind": "group"}, "Open the first five members of Payroll 2.")[
        0]["count"] == 2
    with pytest.raises(CommandCallError, match="not a number the request writes"):
        sc.check_arguments(command, raw, "Open four of the five members of Payroll 2.")


def test_check_verdicts_runs_each_verified_param_and_skips_a_failed_one(tmp_path, monkeypatch):
    command = _command(tmp_path, CHECKED)
    seen = []

    def fake(lm, cmd, p, request):
        seen.append(p.name)
        if p.name == "kind":
            raise RuntimeError("classifier down")
        return True, 0.9

    monkeypatch.setattr("fastworkflow.parameters.command_arguments._check_one", fake)
    assert sc.check_verdicts(object(), command, "Who is in Payroll?") == {"include_risk": (True, 0.9)}
    assert sorted(seen) == ["include_risk", "kind"]
    assert sc.check_verdicts(None, command, "Who is in Payroll?") == {}


def test_subject_is_read_from_the_input_fields(tmp_path):
    command = _named(tmp_path)
    assert [p.subject for p in command.params] == [True, True, False]
    assert command.param("person").verify


def test_a_subject_argument_must_name_a_record_of_the_request(tmp_path):
    command = _named(tmp_path)
    request = "Before I approve anything on the right Payroll_Approver 2: how risky is it?"
    # "I" is written in the request but names no record: the optional argument takes its default
    args, notes = sc.check_arguments(command, {"right": "Payroll_Approver 2", "person": "I"}, request)
    assert args["person"] == "" and "names no record" in notes[0]
    # a required one fails the call (the planner falls back to the template)
    with pytest.raises(CommandCallError, match="names no record"):
        sc.check_arguments(command, {"right": "approve", "person": ""}, request)
    # a name the request writes whole stands; so does a capitalised name the subject finder misses
    assert sc.check_arguments(command, {"right": "Payroll_Approver 2", "person": "Ann Lee"},
                              "Ann Lee asks for the right Payroll_Approver 2.")[0]["person"] == "Ann Lee"
    assert sc.check_arguments(command, {"right": "Billing"}, "Billing: who may approve it?")[0]["right"] == "Billing"
    # a plain str parameter is not checked
    assert sc.check_arguments(command, {"right": "Billing", "note": "approve"},
                              "Billing: may I approve it?")[0]["note"] == "approve"


def test_a_subject_cut_short_becomes_the_whole_name_and_a_part_of_a_compound_is_refused(tmp_path):
    command = _named(tmp_path)
    request = "Audit the right Payroll_Administrator wherever it appears, for Ann Lee."
    args, notes = sc.check_arguments(command, {"right": "Payroll_Admin", "person": "Ann Lee"}, request)
    assert args["right"] == "Payroll_Administrator" and notes == ["right='Payroll_Admin' -> 'Payroll_Administrator'"]
    # a first name only is "Ann Lee" cut short at a space: completed
    args, notes = sc.check_arguments(command, {"right": "Payroll_Administrator", "person": "Ann"}, request)
    assert args["person"] == "Ann Lee"
    # a part cut at "_" may be a record of its own ("Payroll" of "Payroll_Approver"): refused
    with pytest.raises(CommandCallError, match="names no record"):
        sc.check_arguments(command, {"right": "Payroll"}, "Who holds Payroll_Approver?")
    # the tail of a name opening a sentence stands for it ("Treat Ledger" -> "Ledger")
    assert sc.check_arguments(command, {"right": "Ledger"},
                              "Treat Ledger as a right: who holds it?")[0]["right"] == "Ledger"


def test_a_subject_written_in_lower_case_stands_when_it_is_a_whole_name(tmp_path):
    command = _named(tmp_path)
    # a full name in lower case, between common words, stands
    args, notes = sc.check_arguments(command, {"right": "Payroll", "person": "ann lee"}, "is ann lee in Payroll?")
    assert args["person"] == "ann lee" and notes == []
    assert sc.check_arguments(command, {"right": "Billing", "person": "bo diaz"},
                              "may bo diaz have Billing, and who else has it?")[0]["person"] == "bo diaz"
    # a part of a longer lower-case name is refused ("ann lee" of "ann lee smith", "lee smith")
    request = "is ann lee smith in Payroll?"
    for part in ("ann lee", "lee smith"):
        args, notes = sc.check_arguments(command, {"right": "Payroll", "person": part}, request)
        assert args["person"] == "" and "names no record" in notes[0]
    assert sc.check_arguments(command, {"right": "Billing", "person": "ann lee"},
                              "what does ann lee's login hold on Billing?")[0]["person"] == "ann lee"
    # a finite verb or a placing preposition next to it is no part of the name; a part of a longer one still is
    for request in ("does ann lee hold Payroll?", "is ann lee among the holders of Payroll?",
                    "ann lee leaves on friday: who else has Payroll?"):
        assert sc.check_arguments(command, {"right": "Payroll", "person": "ann lee"}, request)[0]["person"] == "ann lee"
    for request, part in (("does ann lee smith hold Payroll?", "ann lee"), ("does ann lee smith hold Payroll?", "lee smith"),
                          ("is ann lee smith among the holders of Payroll?", "ann lee"),
                          ("is ann lee smith among the holders of Payroll?", "lee smith"),
                          ("which rights does mary ann lee hold on Payroll?", "ann lee")):
        args, notes = sc.check_arguments(command, {"right": "Payroll", "person": part}, request)
        assert args["person"] == "" and "names no record" in notes[0], (request, part)
    # a word other than a verb or preposition after it may still continue it ("ann lee violates" is refused)
    args, notes = sc.check_arguments(command, {"right": "Payroll", "person": "ann lee"}, "does ann lee violate Payroll?")
    assert args["person"] == "" and "names no record" in notes[0]
    # one of the command's own enum values right before it, with a clause word after it, is no part of it either
    from dataclasses import replace
    kinded = replace(command, params=command.params + (sc.Param("kind", "enum", ("right", "group"), "right"),))
    assert sc.check_arguments(kinded, {"right": "Payroll", "person": "ann lee"},
                              "list every right ann lee holds besides Payroll")[0]["person"] == "ann lee"
    assert sc.check_arguments(command, {"right": "Payroll", "person": "ann lee"},
                              "list every right ann lee holds besides Payroll")[0]["person"] == ""
    for request, part in (("list every right ann lee smith holds besides Payroll", "lee smith"),
                          ("list every right ann lee smith holds besides Payroll", "ann lee"),
                          ("show the right ann lee smith next to Payroll", "ann lee"),
                          ("show the right ann lee next to Payroll", "ann lee")):
        args, notes = sc.check_arguments(kinded, {"right": "Payroll", "person": part}, request)
        assert args["person"] == "" and "names no record" in notes[0], (request, part)
    # one name of a chain joined by "and" that ends on a company word is a part of that name
    request = "which controls does henderson ramirez and lewis and sons trip on Billing?"
    for part in ("henderson ramirez", "lewis and sons"):
        args, notes = sc.check_arguments(command, {"right": "Billing", "person": part}, request)
        assert args["person"] == "" and "names no record" in notes[0], part
    assert sc.check_arguments(command, {"right": "Billing", "person": "bo diaz"},
                              "may ann lee and bo diaz have Billing?")[0]["person"] == "bo diaz"
    # a single lower-case word reads as a common noun: refused, as are common words
    for person, request in (("roster", "who is on the roster for Payroll?"),
                            ("user", "which user am I acting as on Billing?"),
                            ("ann", "is ann lee in Payroll?"),
                            ("full list", "give me the full list for Billing")):
        args, notes = sc.check_arguments(command, {"right": request.split()[-1].strip("?"), "person": person}, request)
        assert args["person"] == "" and "names no record" in notes[0], person
    with pytest.raises(CommandCallError, match="names no record"):
        sc.check_arguments(command, {"right": "approve"},
                           "Before I approve anything on the right Payroll_Approver 2: how risky is it?")
    # a capitalised name cut short still becomes the whole subject; its sentence-opening tail stands
    assert sc.check_arguments(command, {"right": "Billing", "person": "Ann"},
                              "May Ann Lee have Billing?")[0]["person"] == "Ann Lee"
    assert sc.check_arguments(command, {"right": "Ledger"},
                              "Treat Ledger as a right: who holds it?")[0]["right"] == "Ledger"


def test_an_argument_inside_an_identifier_the_request_writes_becomes_the_whole_identifier(tmp_path):
    import re
    command = _named(tmp_path, (re.compile(r"\bacct_[0-9]+"),))
    request = "Who may hold acct_4421 or acct_9972?"
    args, notes = sc.check_arguments(command, {"right": "4421"}, request)
    assert args["right"] == "acct_4421" and notes == ["right='4421' -> 'acct_4421'"]
    assert sc.check_arguments(command, {"right": "acct_9972"}, request)[0]["right"] == "acct_9972"
    # a part of two identifiers is not one of them: refused
    with pytest.raises(CommandCallError, match="more than one identifier"):
        sc.check_arguments(command, {"right": "acct_"}, request)


def test_a_sure_check_of_a_subject_chooses_among_the_request_subjects_or_none(tmp_path):
    command = _named(tmp_path)
    request = "Ann Lee and Bo Diaz: may Bo Diaz have the right Billing?"
    raw = {"right": "Billing", "person": "Ann Lee"}
    args, notes = sc.check_arguments(command, raw, request, {"person": ("Bo Diaz", 0.9)})
    assert args["person"] == "Bo Diaz" and notes == ["person='Ann Lee' -> 'Bo Diaz' (check 0.90)"]
    assert sc.check_arguments(command, raw, request, {"person": (sc.NO_SUBJECT, 0.9)})[0]["person"] == ""
    assert sc.check_arguments(command, raw, request, {"person": ("Bo Diaz", 0.5)})[0]["person"] == "Ann Lee"
    options = sc._check_options(command.param("person"), ["Ann Lee", "Bo Diaz"])
    assert [v for v, _ in options] == ["Ann Lee", "Bo Diaz", sc.NO_SUBJECT]


def test_a_subject_check_offers_the_tail_of_a_name_opening_a_sentence(tmp_path, monkeypatch):
    import dspy
    command = _named(tmp_path)
    request = "Treat Ledger as a right: who holds it?"
    # the name opening the sentence holds its first word; offered alone, the check could only
    # choose "Treat Ledger" or no record, and a sure "none" refused the planner's "Ledger"
    assert sc._request_subjects(command, request) == ["Treat Ledger"]
    assert sc._check_subjects(command, request) == ["Treat Ledger", "Ledger"]
    assert sc._check_subjects(command, "Before Ann Lee asks. Treat Ledger as a right") == [
        "Treat Ledger", "Ledger", "Ann Lee"]
    # a name inside a sentence is offered as it is
    assert sc._check_subjects(command, "May Bo Diaz hold Ledger?") == ["Bo Diaz", "Ledger"]

    from types import SimpleNamespace
    offered = []
    options = sc._check_options

    def recorded(p, subjects=()):
        offered.extend(v for v, _ in options(p, subjects))
        return options(p, subjects)

    class Predict:
        def __init__(self, signature):
            pass

        def __call__(self, **inputs):
            choice = SimpleNamespace(value="Ledger", probabilities={"Ledger": 0.9}, confidence=0.9)
            return SimpleNamespace(value=choice)
    monkeypatch.setattr("fastworkflow.parameters.command_arguments._check_options", recorded)
    monkeypatch.setattr(dspy, "Predict", Predict)
    assert sc._check_one(object(), command, command.param("right"), request) == ("Ledger", 0.9)
    assert offered == ["Treat Ledger", "Ledger", sc.NO_SUBJECT]
    args, notes = sc.check_arguments(command, {"right": "Ledger"}, request, {"right": ("Ledger", 0.9)})
    assert args["right"] == "Ledger" and notes == []


def test_check_verdicts_skips_a_subject_check_when_the_request_names_nothing(tmp_path, monkeypatch):
    command = _named(tmp_path)
    monkeypatch.setattr("fastworkflow.parameters.command_arguments._check_one", lambda lm, cmd, p, request: ("Ann Lee", 0.9))
    assert sc.check_verdicts(object(), command, "may ann have it?") == {}
    assert sc.check_verdicts(object(), command, "May Ann Lee have Billing?") == {"person": ("Ann Lee", 0.9)}


def test_input_validators_refuse_a_call_with_a_message_that_says_what_to_fix(tmp_path):
    command = _command(tmp_path, PAIR, "pair")
    args, notes = sc.check_arguments(command, {"first": "Payroll", "second": "payroll", "kind": "group"},
                                     PAIR_REQUEST)
    with pytest.raises(sc.CommandInputError, match="^first and second are both 'Payroll'; second is the other record") as refused:
        sc._validate_arguments(command, args, PAIR_REQUEST, None, notes)
    assert "Value error" not in str(refused.value)
    assert refused.value.fields == ()
    # the request reaches the validators through the validation context
    request = "Which of the Payroll and Billing feeds is riskier?"
    args, _ = sc.check_arguments(command, {"first": "Payroll", "second": "Billing", "kind": "group"}, request)
    with pytest.raises(sc.CommandInputError, match="kind='group', but the request says feeds; kind is feed"):
        sc._validate_arguments(command, args, request)
    assert sc._validate_arguments(command, {**args, "kind": "feed"}, request)["kind"] == "feed"


def test_a_hook_refusal_is_an_input_error_and_a_hook_exception_is_not(tmp_path):
    hooked = LOOKUP.replace('                self.owner = ""\n            return self\n', '                self.owner = ""\n'
                            '            if self.count > 5:\n'
                            '                raise fastworkflow.Refused("count is at most 5")\n'
                            '            if self.count < 0:\n'
                            '                raise RuntimeError("bug")\n'
                            '            return self\n', 1)
    assert hooked != LOOKUP
    command = _command(tmp_path, hooked)
    with pytest.raises(sc.CommandInputError, match="count is at most 5"):
        sc._validate_arguments(command, _args(count=9), "Who is in Payroll?")
    with pytest.raises(CommandCallError) as raised:
        sc._validate_arguments(command, _args(count=-1), "Who is in Payroll?")
    assert not isinstance(raised.value, sc.CommandInputError)


#: A command with many optional sections (``tests/test_command_preview.py`` reads it).
WIDE = '''
from pydantic import BaseModel, Field

FLAGS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda_",
         "mu", "nu"]


class Signature:
    """Survey one named shelf, with each optional section the request asks for. One job per shelf."""

    class Input(BaseModel):
        name: str = Field(description="the shelf's name")
        alpha: bool = Field(default=False, description="asks for section alpha")
        beta: bool = Field(default=False, description="asks for section beta")
        gamma: bool = Field(default=False, description="asks for section gamma")
        delta: bool = Field(default=False, description="asks for section delta")
        epsilon: bool = Field(default=False, description="asks for section epsilon")
        zeta: bool = Field(default=False, description="asks for section zeta")
        eta: bool = Field(default=False, description="asks for section eta")
        theta: bool = Field(default=False, description="asks for section theta")
        iota: bool = Field(default=False, description="asks for section iota")
        kappa: bool = Field(default=False, description="asks for section kappa")
        lambda_: bool = Field(default=False, description="asks for section lambda")
        mu: bool = Field(default=False, description="asks for section mu")
        nu: bool = Field(default=False, description="asks for section nu")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
'''
