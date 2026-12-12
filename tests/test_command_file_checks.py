"""Command files (``_commands/<name>.py``) read for the shared argument checks: the parameter screen, the not-given
int marker, a unicode dash, the ``Input``'s validators refusing or correcting a call, list and Literal arguments, and
the retired ``_skills/`` folder.
"""
from __future__ import annotations

import re
import sys

import pytest

from fastworkflow.parameters import command_arguments as sc
from fastworkflow.parameters.command_arguments import CommandCallError
from tests.helpers_command_files import _write, stated_command

#: An execution command, the content of the files the tests below write.
EXAMPLE = '''from typing import Literal

import fastworkflow
from pydantic import BaseModel, Field, model_validator


class Signature:
    """Show one named group or unit and its members. One job per record."""

    class Input(BaseModel):
        name: str = Field(description="the record's name",
                          json_schema_extra={"record_named_in_command_text": {"ignore": ["group", "unit"]}})
        kind: Literal["group", "unit"] = Field(
            description="what the request is about",
            json_schema_extra={"classifier_confirms": {"meanings": {"group": "a group of people",
                                                                    "unit": "an organisation unit"}}})
        person: str = Field(default="", description="one named person to check for; empty for everyone",
                            json_schema_extra={"record_named_in_command_text": True})
        include_risk: bool = Field(default=False, description="the request asks how risky it is",
                                   json_schema_extra={"classifier_confirms": True})
        count: int = Field(default=2, ge=0, le=20, description="how many members to open",
                           json_schema_extra={"copied_from_command_text": True})

        @model_validator(mode="after")
        def risk_for_the_whole_record(self, info):
            if self.include_risk and self.person:
                raise fastworkflow.Refused("the risk is assessed for the whole record, not for one person")
            return self

    plain_utterances = ["who is in the Payroll group", "is Ann Lee in Billing"]


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
'''

CLOSE_OUT = '''
class Signature:
    """Close out a record: note what was done."""


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "closed"
'''

FIELD = '''from typing import Literal, Optional
from pydantic import BaseModel, Field


class Signature:
    """D."""

    class Input(BaseModel):
        {field}


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
'''


def _example(tmp_path, text: str = EXAMPLE) -> sc.StatedCommand:
    return stated_command(_write(tmp_path, {"show_record": text, "close_out": CLOSE_OUT}), "show_record")


def _args(**overrides):
    return {"name": "Payroll", "kind": "group", "person": "", "include_risk": False, "count": 2, **overrides}


# ---------------------------------------------------------------- the retired _skills folder

def test_a_workflow_that_still_has_a_skills_folder_fails_to_load(tmp_path):
    # _skills/ is not read; the load fails with the retired message, not a silent skip.
    from fastworkflow.core.command_directory import CommandDirectory, get_cached_command_directory

    folder = _write(tmp_path, {"close_out": CLOSE_OUT})
    (tmp_path / "_skills").mkdir()
    (tmp_path / "_skills" / "show_record.py").write_text(EXAMPLE)
    # the message says to convert its files into composite execution commands
    expected = re.escape(
        "_skills/ is no longer read: its files were planning commands, which were removed; convert each into a "
        "composite execution command in _commands/ (a class ResponseGenerator that calls the commands it ran with "
        "fastworkflow.call_response_generator), then remove _skills/")
    with pytest.raises(ValueError, match=expected):
        CommandDirectory.load(folder)
    with pytest.raises(ValueError, match=expected):
        get_cached_command_directory(folder)


# ---------------------------------------------------------------- argument screen (shared with commands)

def test_the_command_parameter_screen_applies_to_the_arguments(tmp_path):
    command = _example(tmp_path)
    request = "Who is in Payroll? Open the members."
    # a real value in angle brackets is unwrapped
    args, notes = sc.check_arguments(command, {"name": "<Payroll>", "kind": "group"}, request)
    assert args["name"] == "Payroll" and notes == ["name='<Payroll>' -> 'Payroll'"]
    # a placeholder: an optional argument takes its default, a required one fails the call
    args, notes = sc.check_arguments(command, {"name": "Payroll", "kind": "group", "person": "<person>"}, request)
    assert args["person"] == "" and notes == ["person='<person>' is a placeholder, not a value: default"]
    with pytest.raises(CommandCallError, match="is a placeholder"):
        sc.check_arguments(command, {"name": "desired-name", "kind": "group"}, request)
    # the extractor's "not given" number and a made-up extreme count as not given
    for made_up in (-sys.maxsize, 2**31 - 1):
        assert sc.check_arguments(command, {"name": "Payroll", "kind": "group", "count": made_up},
                                  request)[0]["count"] == 2
    # a declared bound (ge=0) refuses a negative count
    args, notes = sc.check_arguments(command, {"name": "Payroll", "kind": "group", "count": -1}, request)
    assert args["count"] == 2 and "is out of range (must be at least 0)" in notes[0]


def test_a_required_int_holding_the_not_given_marker_is_missing(tmp_path):
    text = FIELD.format(field="count: int")
    command = stated_command(_write(tmp_path, {"take": text}), "take")
    with pytest.raises(CommandCallError, match="missing required argument count"):
        sc.check_arguments(command, {"count": -sys.maxsize}, "take some")


def test_a_unicode_dash_in_the_request_matches_a_plain_one(tmp_path):
    command = _example(tmp_path)
    request = "Who is in Pay‑roll?"
    args, notes = sc.check_arguments(command, {"name": "Pay-roll", "kind": "group"}, request)
    assert args["name"] == "Pay‑roll" and notes == ["name='Pay-roll' -> 'Pay‑roll'"]


# ---------------------------------------------------------------- validate_extracted_parameters

def test_the_input_validator_can_refuse_or_correct_a_call(tmp_path):
    from dataclasses import replace

    from pydantic import model_validator

    command = _example(tmp_path)
    with pytest.raises(CommandCallError, match="the risk is assessed for the whole record"):
        sc._validate_arguments(command, _args(person="Ann Lee", include_risk=True), "x")
    assert sc._validate_arguments(command, _args(), "x") == _args()

    seen = []

    class Correcting(command.input_model):
        @model_validator(mode="after")
        def correcting(self, info):
            seen.append((info.context["workflow"], info.context["command"], info.context["command_text"]))
            self.name = self.name.upper()
            return self

    notes: list[str] = []
    args = sc._validate_arguments(replace(command, input_model=Correcting), _args(), "who is in Payroll", "WF", notes)
    assert args["name"] == "PAYROLL" and seen == [("WF", "show_record", "who is in Payroll")]
    assert notes == ["name='Payroll' -> 'PAYROLL' (validator)"]

    class Raising(command.input_model):
        @model_validator(mode="after")
        def raising(self, info):
            raise RuntimeError("backend down")
    with pytest.raises(CommandCallError, match="raised RuntimeError: backend down"):
        sc._validate_arguments(replace(command, input_model=Raising), _args(), "x")


def test_a_list_argument_and_a_literal_argument_load(tmp_path):
    text = '''"""mixed: a list and a literal."""
from typing import Literal
from pydantic import BaseModel, Field


class Signature:
    """Mixed."""

    class Input(BaseModel):
        tags: list[str] = Field(description="the tags", json_schema_extra={"copied_from_command_text": True})
        kind: Literal["a", "b"] = Field(default="a", description="the kind")
        more: list[str] = Field(default_factory=list, description="more tags")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "done"
'''
    command = stated_command(_write(tmp_path, {"mixed": text}), "mixed")
    assert [(p.name, p.required) for p in command.params] == [("tags", True), ("kind", False), ("more", False)]
