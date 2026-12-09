"""Phase 11 steps 1 and 5: a command ``Input`` takes any type the parameter extractor supports (``list[str]``,
``float``), a ``bool`` may default to true (design 2.22, 11.5), and the check options act on the fields that carry
them. Each case runs the real checks (``command_arguments``) on an execution command's ``Input`` as the shared checks
state it (``tests.helpers_command_files.stated_command``), or the real validation step of an execution command."""
from __future__ import annotations

import re
import sys
from typing import Literal

import pytest
from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

from fastworkflow.parameters import command_arguments as pc
from fastworkflow.parameters.command_arguments import CommandInputError
from fastworkflow.parameters.signatures import InputForParamExtraction
from tests.helpers_command_files import execution_module, load_error, stated_command
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401 - shared fixture

#: An execution command whose Input holds a list of text, a float, a bool that defaults to true and an optional list.
STOCK_LIST = '''"""stock_check: check the copies of several titles, for the test."""
from pydantic import BaseModel, Field


class Signature:
    """Check the copies of several titles."""

    class Input(BaseModel):
        titles: list[str] = Field(description="the titles to check")
        ratio: float = Field(default=0.5, description="the share of the titles to check")
        checked: bool = Field(default=True, description="also report the titles checked")
        tags: list[str] = Field(default_factory=list, description="labels of the titles")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "checked"
'''

ROUTE = "stock_check"


def _module(field: str) -> str:
    """An execution command file whose Input has one field, as *field* writes it."""
    return execution_module(field)


def _reset_loader_caches() -> None:
    """The command stubs this file writes share a folder's caches across tests, so each test starts and ends with
    them cleared."""
    from fastworkflow.parameters.field_sources import resolve_field_sources

    resolve_field_sources.cache_clear()


@pytest.fixture(autouse=True)
def _loader_caches_per_test():
    _reset_loader_caches()
    yield
    _reset_loader_caches()


def _write(tmp_path, files: dict) -> str:
    from tests.helpers_command_files import _write as write_files
    return write_files(tmp_path, files)


def _load_error(folder: str, command: str = "bad") -> str:
    return load_error(folder, command)


def _command(tmp_path, text: str = STOCK_LIST, name: str = ROUTE):
    return stated_command(_write(tmp_path, {name: text}), name)


# ---------------------------------------------------------------- loading (step 1)

def test_a_list_of_text_a_float_and_a_bool_that_defaults_true_are_stated_with_their_types_and_defaults(tmp_path):
    command = _command(tmp_path)

    assert [(p.name, p.type, p.required, p.default) for p in command.params] == [
        ("titles", "list[str]", True, None),
        ("ratio", "float", False, 0.5),
        ("checked", "bool", False, True),
        ("tags", "list[str]", False, ()),
    ]
    assert command.signature_text().splitlines()[0] == (
        "stock_check(titles: list[str], ratio: float = 0.5, checked: bool = true, tags: list[str] = [])")


@pytest.mark.parametrize("field, message", [
    ("counts: list[int] = []", "has type"),
    ("ratio: float = 'x'", "is not a number"),
    ("ratio: float = float('nan')", "is not a number"),
    ("tags: list[str] = ['a', 2]", "default must be a list of text"),
    ("flag: bool = 'yes'", "default must be true or false"),
])
def test_a_field_the_checks_cannot_state_or_a_default_of_the_wrong_kind_is_a_format_error(tmp_path, field, message):
    # The checks' grammar (``Param``): an execution command keeps such a field (the extractor reads it), and the
    # parameter loop leaves it out (``command_arguments.stated_input``); stating it raises.
    folder = _write(tmp_path, {"bad": _module(field)})
    with pytest.raises(pc.CommandFormatError, match=message):
        stated_command(folder, "bad")


def test_the_bool_default_true_is_the_value_an_absent_argument_takes(tmp_path):
    command = _command(tmp_path)
    args, _ = pc.check_arguments(command, {"titles": ["Dune"], "checked": ""}, "check Dune")
    assert args["checked"] is True
    args, _ = pc.check_arguments(command, {"titles": ["Dune"], "checked": False}, "check Dune")
    assert args["checked"] is False


def test_the_cme_signature_of_a_list_and_a_float_field_carries_their_types(tmp_path):
    command = _command(tmp_path)
    signature = InputForParamExtraction.create_signature_from_pydantic_model(command.input_model)
    assert signature.model_fields["titles"].annotation == list[str]
    assert signature.model_fields["ratio"].annotation is float


# ---------------------------------------------------------------- arguments (step 1)

def test_list_float_and_bool_arguments_are_read_from_their_several_spellings(tmp_path):
    command = _command(tmp_path)
    request = "check the copies of Dune and Emma"

    args, _ = pc.check_arguments(command, {"titles": ["Dune", "Emma"], "ratio": 2.5, "checked": ""}, request)
    assert args["titles"] == ["Dune", "Emma"] and args["ratio"] == 2.5 and args["checked"] is True

    args, _ = pc.check_arguments(command, {"titles": '["Dune"]', "ratio": "0.25", "checked": False}, request)
    assert args["titles"] == ["Dune"] and args["ratio"] == 0.25 and args["checked"] is False

    args, _ = pc.check_arguments(command, {"titles": "Dune, Emma", "ratio": ""}, request)
    assert args["titles"] == ["Dune", "Emma"] and args["ratio"] == 0.5


def test_a_list_of_one_text_is_a_list_not_its_element(tmp_path):
    command = _command(tmp_path)
    args, _ = pc.check_arguments(command, {"titles": ["Dune"]}, "check Dune")
    assert args["titles"] == ["Dune"]


def test_a_required_list_with_no_element_and_a_float_that_is_not_a_number_are_refused(tmp_path):
    command = _command(tmp_path)
    with pytest.raises(CommandInputError, match="missing required argument titles"):
        pc.check_arguments(command, {"titles": []}, "check the titles")
    with pytest.raises(CommandInputError, match="ratio='lots' is not a number"):
        pc.check_arguments(command, {"titles": ["Dune"], "ratio": "lots"}, "check Dune")


def test_the_extractors_not_given_float_marker_is_missing_or_the_default(tmp_path):
    command = _command(tmp_path)
    args, _ = pc.check_arguments(command, {"titles": ["Dune"], "ratio": -sys.float_info.max}, "check Dune")
    assert args["ratio"] == 0.5

    weigh = _command(tmp_path / "weigh", _module('weight: float = Field(description="the weight")'),
                     name="weigh")
    with pytest.raises(CommandInputError, match="missing required argument weight"):
        pc.check_arguments(weigh, {"weight": -sys.float_info.max}, "weigh it")


# ---------------------------------------------------------------- check options on any command (step 2)

class GroupInput(BaseModel):
    """An execution command's Input whose fields carry the check options (2.46)."""

    name: str = Field(description="the group's name", json_schema_extra={"copied_from_command_text": True})
    plain: str = Field(default="", description="a free note, with no option")
    count: int = Field(default=2, description="how many members", json_schema_extra={"copied_from_command_text": True})
    titles: list[str] = Field(default_factory=list, description="titles",
                              json_schema_extra={"copied_from_command_text": True})
    ratio: float = Field(default=0.5, description="a share, which takes no option")
    checked: bool = Field(default=False, description="also check the titles",
                          json_schema_extra={"classifier_confirms": True})


class GroupSubjectInput(BaseModel):
    name: str = Field(description="the record's name", json_schema_extra={"record_named_in_command_text": True})


class GroupStripInput(BaseModel):
    name: str = Field(description="the group", json_schema_extra={"copied_from_command_text": {"ignore": ["group"]}})


class ValidatedInput(BaseModel):
    """An Input whose own validator reads the request from its validation context."""

    name: str = Field(description="a name, which the request must write")

    @field_validator("name")
    @classmethod
    def written_in_the_request(cls, value, info: ValidationInfo):
        if value not in str((info.context or {}).get("command_text", "")):
            raise ValueError("not written in the request")
        return value


def _exec(request: str):
    """The validation step of an execution command, for a request (the app workflow is not needed)."""
    return InputForParamExtraction(command=request, input_for_param_extraction_class=None)


def test_an_execution_command_str_with_in_request_refuses_a_value_the_request_does_not_write():
    class Input(GroupInput):
        pass

    is_valid, message, _, fields = _exec("Show the Payroll group").validate_parameters(
        None, "Library/show_group", Input(name="Billing", titles=["Dune"]))
    assert not is_valid
    # the guard names its argument, so it is asked like any refused value (the standard question, the guard's reason in it)
    assert fields == ["name"]
    # a person reads the plan path's words for the refused value (``ask.refused_clause``)
    assert "the name 'Billing' is not in your request" in message and "Which name should I use?" in message


def test_the_same_execution_command_str_without_the_option_accepts_the_value():
    class Input(BaseModel):
        name: str = Field(description="the group's name")

    is_valid, *_ = _exec("Show the Payroll group").validate_parameters(
        None, "Library/show_group", Input(name="Billing"))
    assert is_valid


def test_a_stated_command_str_with_in_request_refuses_and_the_same_str_without_it_accepts(tmp_path):
    with_option = _command(tmp_path / "a", _module('name: str = Field(description="n", json_schema_extra={"copied_from_command_text": True})'),
                           name="weigh")
    # bd fix-qjne.21: a str with no option is not checked against the request; only the marked field is
    plain = _command(tmp_path / "c", _module('name: str = Field(description="n")'), name="weigh")
    with pytest.raises(CommandInputError, match="name='Billing' is not written in the request"):
        pc.check_arguments(with_option, {"name": "Billing"}, "Show the Payroll group")
    args, _ = pc.check_arguments(plain, {"name": "Billing"}, "Show the Payroll group")
    assert args["name"] == "Billing"


def test_subject_strip_and_in_request_on_an_int_act_on_an_execution_command(tmp_path):
    subject = pc.option_command(GroupSubjectInput, "Library/show_group")
    with pytest.raises(CommandInputError, match="is not written in the request"):
        pc.check_arguments(subject, {"name": "Billing"}, "Show the Payroll group")

    strip = pc.option_command(GroupStripInput, "Library/show_group")
    args, _ = pc.check_arguments(strip, {"name": "Payroll group"}, "Show the Payroll group")
    assert args["name"] == "Payroll"

    count = pc.option_command(GroupInput, "Library/show_group")
    with pytest.raises(CommandInputError, match=r"count=5 is not a number the request writes \(3\)"):
        pc.check_arguments(count, {"count": 5, "name": "Payroll"}, "Open 3 members of Payroll")

    # the same through the execution command's validation step
    instance = GroupStripInput(name="Payroll group")
    is_valid, *_ = _exec("Show the Payroll group").validate_parameters(
        None, "Library/show_group", instance)
    assert is_valid and instance.name == "Payroll"


def test_verify_checks_nothing_without_a_classifier_and_takes_the_verdict_with_one_on_either_kind(
        tmp_path, monkeypatch):
    request = "Check the titles Dune of Payroll"
    # no classifier (no JEV_API_KEY): the field's value stands
    monkeypatch.setattr("fastworkflow.agent.workflow_agent._jev_lm", lambda: None)
    instance = GroupInput(name="Payroll", checked=True, titles=["Dune"])
    assert _exec(request).validate_parameters(None, "Library/show_group", instance)[0]
    assert instance.checked is True

    # the classifier's verdict is the seam: check_verdicts is asked for each verify field
    seen = []

    def verdicts(lm, command, text):
        seen.append((command.name, [p.name for p in command.params if p.verify]))
        return {"checked": (False, 0.99)}

    monkeypatch.setattr("fastworkflow.agent.workflow_agent._jev_lm", lambda: object())
    monkeypatch.setattr("fastworkflow.parameters.command_arguments.check_verdicts", verdicts)
    instance = GroupInput(name="Payroll", checked=True, titles=["Dune"])
    assert _exec(request).validate_parameters(None, "Library/show_group", instance)[0]
    assert instance.checked is False
    assert seen == [("Library/show_group", ["checked"])]

    command = _command(tmp_path, _module('checked: bool = Field(default=True, description="check it", '
                                         'json_schema_extra={"classifier_confirms": True})'), name="weigh")
    args, _ = pc.check_arguments(command, {"checked": True}, request, {"checked": (False, 0.99)})
    assert args["checked"] is False


def test_an_input_validator_runs_once_after_the_option_checks_for_an_execution_command():
    calls = []

    class CheckedGroupStripInput(GroupStripInput):
        @model_validator(mode="after")
        def look(self, info):
            calls.append(self.name)
            return self

    instance = CheckedGroupStripInput.model_construct(name="Payroll group")
    is_valid, *_ = InputForParamExtraction(command="Show the Payroll group",
                                           input_for_param_extraction_class=None).validate_parameters(
        None, "Library/show_group", instance)
    assert is_valid and calls == ["Payroll"]          # after the strip and the request's spelling, once

    calls.clear()
    refused = CheckedGroupStripInput.model_construct(name="Billing")
    is_valid, message, *_ = InputForParamExtraction(command="Show the Payroll group",
                                                    input_for_param_extraction_class=None).validate_parameters(
        None, "Library/show_group", refused)
    assert not is_valid and "the name 'Billing' is not in your request" in message
    assert calls == []                                 # a refused value never reaches the validator


HOOKED_WEIGH = '''"""weigh: weigh one group, for the test."""
import fastworkflow
from pydantic import BaseModel, Field, model_validator


class Signature:
    """Weigh one group."""

    class Input(BaseModel):
        name: str = Field(description="the group", json_schema_extra={"copied_from_command_text": {"ignore": ["group"]}})

        @model_validator(mode="after")
        def only_payroll(self, info):
            # the validator sees the value after the option checks (the ignore words are already gone)
            if self.name != "Payroll":
                raise fastworkflow.Refused(f"the validator saw {self.name}", field="name")
            return self


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "weighed"
'''


def test_an_input_validator_runs_once_after_the_option_checks_for_a_stated_command(tmp_path):
    command = _command(tmp_path, HOOKED_WEIGH, name="weigh")
    # the option's ignore words and the request's spelling come first; the validator then sees "Payroll"
    args, _ = pc.check_arguments(command, {"name": "Payroll group"}, "Show the Payroll group")
    assert pc._validate_arguments(command, args, "Show the Payroll group", None)["name"] == "Payroll"
    # a value the option refuses never reaches the hook
    with pytest.raises(CommandInputError, match="name='Billing' is not written in the request"):
        pc.check_arguments(command, {"name": "Billing"}, "Show the Payroll group")


def test_an_input_validator_that_reads_the_request_refuses_on_either_kind():
    refusal = _exec("Show the Payroll group").validate_parameters(
        None, "Library/show_group", ValidatedInput.model_construct(name="Billing"))
    assert not refusal[0] and "not written in the request" in refusal[1]

    option = pc.option_command(ValidatedInput, "Library/show_group")
    with pytest.raises(CommandInputError, match="not written in the request"):
        pc.check_input(option, {"name": "Billing"}, "Show the Payroll group", None)
    pc.check_input(option, {"name": "Payroll"}, "Show the Payroll group", None)


def test_an_option_on_a_type_it_does_not_apply_to_is_a_load_error_naming_the_option_and_the_type(tmp_path):
    class BadFloat(BaseModel):
        ratio: float = Field(description="a share", json_schema_extra={"copied_from_command_text": True})

    with pytest.raises(pc.CommandFormatError,
                       match="option copied_from_command_text does not apply to field 'ratio' of type float"):
        pc.option_params(BadFloat, "app/show")

    class BadVerify(BaseModel):
        name: str = Field(description="a name", json_schema_extra={"classifier_confirms": True})

    with pytest.raises(pc.CommandFormatError,
                       match="option classifier_confirms does not apply to field 'name' of type str"):
        pc.option_params(BadVerify, "app/show")

    class BadMeans(BaseModel):
        kind: str = Field(description="a kind", json_schema_extra={"classifier_confirms": {"meanings": {"a": "x"}}})

    with pytest.raises(pc.CommandFormatError,
                       match="option classifier_confirms \\(a dict of meanings\\) does not apply to field 'kind' of type str"):
        pc.option_params(BadMeans, "app/show")

    class VerifyDictOnEnum(BaseModel):
        kind: Literal["a", "b"] = Field(description="a kind", json_schema_extra={"classifier_confirms": {"meanings": {"a": "x"}}})
    (check,) = pc.option_params(VerifyDictOnEnum, "app/show")
    assert (check.verify, check.means) == (True, (("a", "x"),))   # the dict is the check: no separate verify

    pick = _module('kind: Literal["a", "b"] = Field(description="a kind", json_schema_extra={"means": {"a": "x"}})')
    pick = pick.replace("from pydantic import", "from typing import Literal\nfrom pydantic import", 1)
    error = _load_error(_write(tmp_path, {"pick": pick}), "pick")
    assert 'means: {"a": "x"} is removed: write "classifier_confirms": {"meanings": {"a": "x"}}' in error

    error = _load_error(_write(tmp_path, {"weigh": _module(
        'ratio: float = Field(description="a share", json_schema_extra={"copied_from_command_text": True})')}), "weigh")
    assert "option copied_from_command_text does not apply to field 'ratio' of type float" in error


def test_the_extractor_reads_the_options_sentences_for_both_kinds_and_none_for_a_field_without_options(tmp_path):
    assert pc.option_sentences(GroupInput) == {
        "name": (pc.IN_REQUEST_STR_SENTENCE,),
        "count": (pc.IN_REQUEST_INT_SENTENCE,),
        "titles": (pc.IN_REQUEST_LIST_SENTENCE,),
        "checked": (pc.BOOL_SENTENCE,),   # the bool type's sentence, whether or not the field carries an option
    }
    assert "plain" not in pc.option_sentences(GroupInput) and "ratio" not in pc.option_sentences(GroupInput)

    signature = InputForParamExtraction.create_signature_from_pydantic_model(
        GroupInput, pc.option_sentences(GroupInput))
    desc = {name: signature.fields[name].json_schema_extra["desc"] for name in ("name", "titles", "ratio")}
    assert pc.IN_REQUEST_STR_SENTENCE in desc["name"]
    assert pc.IN_REQUEST_LIST_SENTENCE in desc["titles"]
    assert desc["ratio"].startswith("a share, which takes no option")
    assert "Copy" not in desc["ratio"] and "request writes" not in desc["ratio"]

    command = _command(tmp_path, _module('name: str = Field(description="the name", '
                                         'json_schema_extra={"copied_from_command_text": True})'), name="weigh")
    assert pc.option_sentences(command.input_model) == {"name": (pc.IN_REQUEST_STR_SENTENCE,)}
    plain = _command(tmp_path / "plain", _module('name: str = Field(description="the name")'), name="weigh")
    assert pc.option_sentences(plain.input_model) == {}


def test_an_in_request_list_keeps_the_written_items_and_drops_the_rest_per_element(tmp_path):
    command = _command(tmp_path, _module('titles: list[str] = Field(description="titles", '
                                         'json_schema_extra={"copied_from_command_text": True})'), name="weigh")
    args, notes = pc.check_arguments(command, {"titles": ["Dune", "Hamlet"]}, "check Dune and Emma")
    assert args["titles"] == ["Dune"]
    assert any("'Hamlet' is not written in the request: dropped" in note for note in notes)

    with pytest.raises(CommandInputError, match="titles=.* is not written in the request"):
        pc.check_arguments(command, {"titles": ["Hamlet"]}, "check Dune and Emma")

    option = pc.option_command(type("ListInput", (BaseModel,), {
        "__annotations__": {"titles": list[str]},
        "titles": Field(description="titles", json_schema_extra={"copied_from_command_text": True})}), "x")
    args, _ = pc.check_arguments(option, {"titles": ["Dune", "Hamlet"]}, "check Dune and Emma")
    assert args["titles"] == ["Dune"]


# ---------------------------------------------------------------- the tutorial workflow's fields (step 6)

TUTORIAL_WORKFLOW = str(__import__("pathlib").Path(__file__).resolve().parent / "books_workflow")


def test_the_tutorial_workflows_marked_fields_refuse_an_unwritten_value():
    # book_by_title's title carries in_request (tutorial pages 4 and 12): a title the request does not write is refused.
    # member_loans' member carries copied_from_command_text too (the strict check; an unmarked str is not checked).
    commands = {name: stated_command(TUTORIAL_WORKFLOW, name) for name in ("book_by_title", "member_loans")}

    with pytest.raises(CommandInputError, match="title='Emma' is not written in the request"):
        pc.check_arguments(commands["book_by_title"], {"title": "Emma"}, "Who wrote Dune?")
    args, _ = pc.check_arguments(commands["book_by_title"], {"title": "Dune"}, "Who wrote Dune?")
    assert args["title"] == "Dune"

    with pytest.raises(CommandInputError, match="member='Ann Lee' is not written in the request"):
        pc.check_arguments(commands["member_loans"], {"member": "Ann Lee"}, "What has Raj Patel borrowed?")
    args, _ = pc.check_arguments(commands["member_loans"], {"member": "Raj Patel"}, "What has Raj Patel borrowed?")
    assert args["member"] == "Raj Patel"


# ---------------------------------------------------------------- the two-option form (fix-3rsq.two-options)

def _literal_module(field: str) -> str:
    return _module(field).replace("from pydantic import", "from typing import Literal\nfrom pydantic import", 1)


@pytest.mark.parametrize("field, message", [
    ('name: str = Field(description="n", json_schema_extra={"subject": True})',
     'subject: True is removed: write "record_named_in_command_text": True'),
    ('kind: Literal["a", "b"] = Field(description="k", json_schema_extra={"means": {"a": "x"}})',
     'means: {"a": "x"} is removed: write "classifier_confirms": {"meanings": {"a": "x"}}'),
    ('name: str = Field(description="n", json_schema_extra={"strip": ["group"]})',
     'strip: ["group"] is removed: write "copied_from_command_text": {"ignore": ["group"]}'),
])
def test_a_retired_option_is_a_load_error_naming_the_new_spelling_in_a_command_file(tmp_path, field, message):
    error = _load_error(_write(tmp_path, {"bad": _literal_module(field)}))
    assert message in error


@pytest.mark.parametrize("field, message", [
    ('name: str = Field(description="n", json_schema_extra={"subject": True})',
     'subject: True is removed: write "record_named_in_command_text": True'),
    ('kind: Literal["a", "b"] = Field(description="k", json_schema_extra={"means": {"a": "x"}})',
     'means: {"a": "x"} is removed: write "classifier_confirms": {"meanings": {"a": "x"}}'),
    ('name: str = Field(description="n", json_schema_extra={"strip": ["group"]})',
     'strip: ["group"] is removed: write "copied_from_command_text": {"ignore": ["group"]}'),
])
def test_a_retired_option_is_a_load_error_naming_the_new_spelling_on_an_execution_command(field, message):
    class Input(BaseModel):
        pass

    module = ("from typing import Literal\nfrom pydantic import BaseModel, Field\n\n\n"
              "class Input(BaseModel):\n        " + field + "\n")
    namespace: dict = {}
    exec(compile(module, "<retired>", "exec"), namespace)
    with pytest.raises(pc.CommandFormatError, match=re.escape(message)):
        pc.option_params(namespace["Input"], "app/show")


def test_a_verify_dict_with_a_value_the_enum_lacks_is_a_load_error(tmp_path):
    error = _load_error(_write(tmp_path, {"bad": _literal_module(
        'kind: Literal["a", "b"] = Field(description="k", json_schema_extra={"classifier_confirms": {"meanings": {"c": "x"}}})')}))
    assert "classifier_confirms meanings: 'c' is not a value of it, or not text" in error


def test_a_verify_dict_on_a_non_enum_is_a_load_error_naming_the_type(tmp_path):
    error = _load_error(_write(tmp_path, {"bad": _module(
        'flag: bool = Field(default=False, description="f", json_schema_extra={"classifier_confirms": {"meanings": {"true": "asked"}}})')}))
    assert "option classifier_confirms (a dict of meanings) does not apply to field 'flag' of type bool (it takes an enum)" in error


def test_in_request_subject_on_a_non_str_is_a_load_error_and_on_a_str_is_the_subject_option(tmp_path):
    error = _load_error(_write(tmp_path, {"bad": _module(
        'count: int = Field(default=1, description="c", json_schema_extra={"record_named_in_command_text": True})')}))
    assert 'option record_named_in_command_text does not apply to field \'count\' of type int (it takes a str)' in error

    command = _command(tmp_path / "ok", _module(
        'name: str = Field(description="n", json_schema_extra={"record_named_in_command_text": True})'), name="weigh")
    param = command.param("name")
    assert (param.subject, param.in_request) == (True, True)
    assert pc.extraction_sentences(param) == (pc.SUBJECT_SENTENCE,)


def test_in_request_in_a_command_file_is_a_removed_key(tmp_path):
    error = _load_error(_write(tmp_path, {"bad": _module(
        'name: str = Field(description="n", json_schema_extra={"in_request": "yes"})')}))
    assert 'in_request: "yes" is removed: leave the key out' in error


def test_a_verify_dict_is_the_check_and_its_meanings_are_the_sentences_the_check_reads(tmp_path):
    command = _command(tmp_path, _literal_module(
        'kind: Literal["a", "b"] = Field(description="a kind", json_schema_extra={"classifier_confirms": {"meanings": {"b": "the b one"}}})'
    ), name="weigh")
    param = command.param("kind")
    assert (param.verify, param.means) == (True, (("b", "the b one"),))
    assert pc._check_options(param) == (("a", "a"), ("b", "the b one"))


def test_strip_words_cleans_a_value_from_a_validator_and_from_the_validation_hook(tmp_path):
    class Cleaned(BaseModel):
        name: str = Field(description="the group")

        @field_validator("name")
        @classmethod
        def without_group_words(cls, value):
            return pc.strip_words(value, ("group",))

    # a validator returns the cleaned value to its caller (model_validate)
    assert Cleaned.model_validate({"name": "Payroll group"}).name == "Payroll"
    assert pc.strip_words("Payroll group", ("group",)) == "Payroll"
    assert pc.strip_words("Ann's group", ("group",)) == "Ann"
    # the validator is the step that keeps the cleaned value: _validate_arguments returns the checked fields
    command = _command(tmp_path, HOOKED_WEIGH, name="weigh")
    args, _ = pc.check_arguments(command, {"name": "Payroll group"}, "Show the Payroll group")
    assert pc._validate_arguments(command, args, "Show the Payroll group", None)["name"] == "Payroll"


# ---------------------------------------------------------------- in_request as a dict: ignore (fix-3rsq.two-options)

def test_the_in_request_dict_forms_read_as_subject_and_ignore(tmp_path):
    class Forms(BaseModel):
        plain: str = Field(description="p", json_schema_extra={"copied_from_command_text": {"ignore": ["group"]}})
        named: str = Field(description="n", json_schema_extra={"record_named_in_command_text": True})
        both: str = Field(description="b", json_schema_extra={"record_named_in_command_text": {"ignore": ["unit"]}})

    params = {p.name: p for p in pc.option_params(Forms, "app/show")}
    assert (params["plain"].in_request, params["plain"].subject, params["plain"].ignore) == (True, False, ("group",))
    assert (params["named"].in_request, params["named"].subject, params["named"].ignore) == (True, True, ())
    assert (params["both"].in_request, params["both"].subject, params["both"].ignore) == (True, True, ("unit",))
    # the record-named dict form is the same option as record_named_in_command_text: True
    assert pc.extraction_sentences(params["named"]) == (pc.SUBJECT_SENTENCE,)


@pytest.mark.parametrize("value, message", [
    ('{"sbject": True}', "copied_from_command_text has unknown option 'sbject'"),
    ('{"ignore": "group"}', "copied_from_command_text ignore must be a list of words"),
    ('{"ignore": [1]}', "copied_from_command_text ignore must be a list of words"),
    ('{}', "copied_from_command_text is empty"),
    ('{"subject": "yes"}', "copied_from_command_text has unknown option 'subject'"),
])
def test_a_malformed_in_request_dict_is_a_load_error(tmp_path, value, message):
    error = _load_error(_write(tmp_path, {"bad": _module(
        f'name: str = Field(description="n", json_schema_extra={{"copied_from_command_text": {value}}})')}))
    assert message in error


def test_ignore_on_a_non_str_is_a_load_error_naming_the_option_and_the_type(tmp_path):
    error = _load_error(_write(tmp_path, {"bad": _module(
        'count: int = Field(default=1, description="c", json_schema_extra={"copied_from_command_text": {"ignore": ["x"]}})')}))
    assert "option copied_from_command_text ignore does not apply to field 'count' of type int (it takes a str)" in error

    class BadInt(BaseModel):
        count: int = Field(default=1, description="c", json_schema_extra={"copied_from_command_text": {"ignore": ["x"]}})

    with pytest.raises(pc.CommandFormatError, match="copied_from_command_text ignore does not apply to field 'count'"):
        pc.option_params(BadInt, "app/show")


class IgnoreGroupInput(BaseModel):
    name: str = Field(description="the group", json_schema_extra={"copied_from_command_text": {"ignore": ["group"]}})


def test_ignore_keeps_the_strip_outcomes_of_head_on_the_payroll_group_cases():
    """HEAD (the strip option) against the new form, the value the model writes being "Payroll group":
    a required in_request str, an optional one, and a subject, with the request writing "Show Payroll".
    HEAD gave "Payroll" in all three."""
    request = "Show Payroll"
    required = pc.option_command(IgnoreGroupInput, "Library/show_group")
    args, _ = pc.check_arguments(required, {"name": "Payroll group"}, request)
    assert args["name"] == "Payroll"

    class OptionalIgnore(BaseModel):
        name: str = Field(default="", description="the group",
                          json_schema_extra={"copied_from_command_text": {"ignore": ["group"]}})

    args, _ = pc.check_arguments(pc.option_command(OptionalIgnore, "Library/show_group"),
                                 {"name": "Payroll group"}, request)
    assert args["name"] == "Payroll"

    class SubjectIgnore(BaseModel):
        name: str = Field(description="the group", json_schema_extra={"record_named_in_command_text": {"ignore": ["group"]}})

    args, _ = pc.check_arguments(pc.option_command(SubjectIgnore, "Library/show_group"),
                                 {"name": "Payroll group"}, request)
    assert args["name"] == "Payroll"


# ---------------------------------------------------------------- Input validators write back (design 3.4)

def test_a_field_validator_that_cleans_a_value_changes_the_argument_of_a_stated_command(tmp_path):
    text = ('from pydantic import BaseModel, Field, field_validator\n'
            'from fastworkflow.parameters.command_arguments import strip_words\n\n\n'
            'class Signature:\n    """Weigh one group."""\n\n'
            '    class Input(BaseModel):\n'
            '        name: str = Field(description="the group", json_schema_extra={"copied_from_command_text": True})\n\n'
            '        @field_validator("name")\n'
            '        @classmethod\n'
            '        def without_group(cls, value):\n'
            '            return strip_words(value, ("group",))\n\n\n'
            'class ResponseGenerator:\n    def __call__(self, workflow, command, command_parameters):\n'
            '        return "weighed"\n')
    command = _command(tmp_path, text, name="weigh")
    args, notes = pc.check_arguments(command, {"name": "Payroll"}, "Show the Payroll group")
    assert args["name"] == "Payroll"
    assert pc._validate_arguments(command, {"name": "Payroll group"}, "Show the Payroll group",
                                  notes=notes)["name"] == "Payroll"
    assert pc.check_input(command, {"name": "Payroll group"}, "Show the Payroll group") == {"name": "Payroll"}
    # a value the validator leaves as it is writes nothing back
    assert pc.check_input(command, {"name": "Payroll"}, "Show the Payroll group") == {}


def test_a_field_validator_that_cleans_a_value_changes_the_argument_of_an_execution_command():
    class Cleaned(BaseModel):
        name: str = Field(description="the group", json_schema_extra={"copied_from_command_text": True})

        @field_validator("name")
        @classmethod
        def without_group(cls, value):
            return pc.strip_words(value, ("group",))

    instance = Cleaned(name="Payroll")
    is_valid, *_ = _exec("Show the Payroll group").validate_parameters(None, "Library/show_group", instance)
    assert is_valid and instance.name == "Payroll"

    instance = Cleaned.model_construct(name="Payroll group")
    is_valid, *_ = _exec("Show the Payroll group").validate_parameters(None, "Library/show_group", instance)
    assert is_valid and instance.name == "Payroll"


def test_a_refusing_validator_still_refuses_on_either_kind_and_a_model_validator_writes_back(tmp_path):
    class Rewrites(BaseModel):
        name: str = Field(description="the group", json_schema_extra={"copied_from_command_text": True})

        @model_validator(mode="after")
        def upper_name(self):
            if self.name == "refuse":
                raise ValueError("refused by the validator")
            self.name = self.name.upper()
            return self

    # an execution command: the rewrite is written back, and a refusal refuses
    instance = Rewrites.model_construct(name="Payroll")
    is_valid, *_ = InputForParamExtraction(command="Show the Payroll group",
                                           input_for_param_extraction_class=None).validate_parameters(
        None, "Library/show_group", instance)
    assert is_valid and instance.name == "PAYROLL"
    refused = Rewrites.model_construct(name="refuse")
    is_valid, message, *_ = InputForParamExtraction(command="Show refuse", input_for_param_extraction_class=None
                                                    ).validate_parameters(None, "Library/show_group", refused)
    assert not is_valid and message == "refused by the validator"

    # the shared checks: the same validator writes back into the arguments, and a refusal refuses
    option = pc.option_command(Rewrites, "Library/show_group")
    assert pc.check_input(option, {"name": "Payroll"}, "Show the Payroll group") == {"name": "PAYROLL"}
    with pytest.raises(CommandInputError, match="^"
                                                        "refused by the validator$"):
        pc.check_input(option, {"name": "refuse"}, "Show the Payroll group")


def test_a_pattern_mismatch_lists_the_field_once_and_an_empty_example_is_not_printed():
    class Coded(BaseModel):
        code: str = Field(description="a code", pattern=r"^#S[0-9]+$")
        shelf: str = Field(description="a shelf", pattern=r"^#S[0-9]+$", examples=["#S1"])

    asker = InputForParamExtraction(command="Show #bad and #worse", input_for_param_extraction_class=None)
    diagnostics: dict = {}
    instance = Coded.model_construct(code="#bad", shelf="#worse")
    is_valid, message, suggestions, *_ = asker.validate_parameters(None, "Library/show_code", instance,
                                                                   diagnostics=diagnostics)
    assert not is_valid
    invalid = diagnostics.get("invalid_fields") or []
    assert len(invalid) == len(set(invalid)) == 2, invalid
    # the one pattern refusal (``rules.pattern_refusal``, bd fix-ftdl.6.4) is the question's own words
    assert "code '#bad' does not match the pattern ^#S[0-9]+$;" in message
    assert "shelf '#worse' does not match the pattern ^#S[0-9]+$ (e.g., #S1)" in message
    assert "(e.g., )" not in message and suggestions == {}


# ---------------------------------------------------------------- a value that is the default is not given

class _Count(BaseModel):
    owner: str = Field(description="the owner", json_schema_extra={"copied_from_command_text": True})
    count: int = Field(default=0, description="how many", json_schema_extra={"copied_from_command_text": True})
    note: str = Field(default="", description="a note")


def test_a_marked_int_at_its_default_is_neither_kept_nor_refused_when_another_argument_is_refused():
    """A request that gives no number: the count's default written as text (how a review input holds every value) is
    not a value the strict check refuses, so a later check of the inputs does not ask for it."""
    command = pc.option_command(_Count, "count_line", ())
    request = "write a line for Ann Lee"
    assert pc.argument_gaps(command, {"owner": "Bob", "count": 0, "note": ""}, request).names == ("owner",)
    assert not pc.argument_gaps(command, {"owner": "Ann Lee", "count": "0", "note": ""}, request).names
    assert pc.check_arguments(command, {"owner": "Ann Lee", "count": "0"}, request)[0]["count"] == 0
