"""Composite execution commands: a command calls another command of its workflow
with ``fastworkflow.call_response_generator`` and keeps the session where it found it with
``fastworkflow.preserve_record``; the answer-wording helpers are public from ``fastworkflow``.

A real workflow (``fastworkflow/examples/messaging_app_4``) is copied to ``tmp_path`` and given a few command files of
its own: a probe that shows what it received, siblings carrying ``@writes`` and ``@user_approval_for_execution``, and the
composites that call them. Its own ``set_current_user`` (a validator that corrects a misspelt name to a member of the
room, and a move onto the ``User`` context) is called unchanged. Commands run through the framework's own dispatch
(``CommandExecutor.perform_action``); no model is called.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
import uuid

import pytest

import fastworkflow
from fastworkflow.core.command_routing import ModuleType
from fastworkflow.engine import command_executor
from fastworkflow.engine.command_executor import CommandExecutor
from fastworkflow.parameters.validate import Validated, validate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESSAGING_4 = os.path.join(ROOT, "fastworkflow", "examples", "messaging_app_4")

_HEAD = """\
import json

import fastworkflow
from fastworkflow import UserApproval, call_response_generator, preserve_record
from pydantic import BaseModel, Field, model_validator
from typing import Literal
"""

#: The command files the copy gets, by path under ``_commands``.
FILES = {
    # A sibling that answers with what it received: the outer text, and its Input as the validators left it.
    "ChatRoom/probe.py": _HEAD + '''
class Signature:
    class Input(BaseModel):
        name: str = Field(description="A name")
        note: str = Field(default="no note", description="A note")
        heard: str = Field(default="", description="The command text the validator read")

        @model_validator(mode="after")
        def read_the_text(self, info):
            if self.name.strip().lower() == "nobody":
                raise fastworkflow.Refused("No such person here.", field="name", suggestions=["Ann"])
            self.name = self.name.strip().title()
            self.heard = repr(info.context.get("command_text"))
            return self

    plain_utterances = ["probe a name"]


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return json.dumps({"command": command, **command_parameters.model_dump()})
''',
    "ChatRoom/call_probe.py": _HEAD + '''
from .probe import ResponseGenerator as Probe


class Signature:
    class Input(BaseModel):
        name: str = Field(description="A name")

    plain_utterances = ["probe through a composite"]


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return call_response_generator(Probe(), workflow, command, {"name": command_parameters.name}) \\
            .command_response.response
''',
    "ChatRoom/write_probe.py": _HEAD + '''
class Signature:
    plain_utterances = ["write something"]


@fastworkflow.writes
class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "written"
''',
    "ChatRoom/approval_probe.py": _HEAD + '''
class Signature:
    plain_utterances = ["do something approved"]


@fastworkflow.user_approval_for_execution(UserApproval.REQUIRED_UNTIL_DELEGATED)
class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "approved"
''',
    "ChatRoom/always_probe.py": _HEAD + '''
class Signature:
    plain_utterances = ["do something always approved"]


@fastworkflow.user_approval_for_execution(UserApproval.REQUIRED_ALWAYS)
class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "always"
''',
    "ChatRoom/both_probe.py": _HEAD + '''
class Signature:
    plain_utterances = ["write something approved"]


@fastworkflow.user_approval_for_execution(UserApproval.REQUIRED_ALWAYS)
@fastworkflow.writes
class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "both"
''',
    # Unmarked: calls the @writes sibling, so it runs only inside an outer command that writes.
    "ChatRoom/relay.py": _HEAD + '''
from .write_probe import ResponseGenerator as WriteProbe


class Signature:
    plain_utterances = ["relay a write"]


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "relayed " + call_response_generator(WriteProbe(), workflow, command, None).command_response.response
''',
    # The record a command called after a move runs on.
    "User/whoami.py": _HEAD + '''
class Signature:
    plain_utterances = ["who am i"]


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return workflow.record.name
''',
    # A command of the room: the type of the record it runs on.
    "ChatRoom/where.py": _HEAD + '''
class Signature:
    plain_utterances = ["where am i"]


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return type(workflow.record).__name__
''',
    # Opens Ann, asks a User command and then a command of the enclosing room, and ends where it started.
    "ChatRoom/open_then_ask_both.py": _HEAD + '''
from .set_current_user import ResponseGenerator as SetCurrentUser
from .where import ResponseGenerator as Where
from ..User.whoami import ResponseGenerator as WhoAmI


class Signature:
    plain_utterances = ["open ann and ask both"]


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        with preserve_record(workflow):
            call_response_generator(SetCurrentUser(), workflow, command, {"user_name": "ann"})
            who = call_response_generator(WhoAmI(), workflow, command, None).command_response.response
            where = call_response_generator(Where(), workflow, command, None).command_response.response
        after = call_response_generator(Where(), workflow, command, None).command_response.response
        return "|".join((who, where, after))
''',
    # Opens each user, asks it who it is, and leaves the session in the room.
    "ChatRoom/visit_users.py": _HEAD + '''
from .set_current_user import ResponseGenerator as SetCurrentUser
from ..User.whoami import ResponseGenerator as WhoAmI


class Signature:
    class Input(BaseModel):
        names: str = Field(description="Comma-separated names")

    plain_utterances = ["visit the users"]


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        seen = []
        for name in command_parameters.names.split(","):
            with preserve_record(workflow):
                opened = call_response_generator(SetCurrentUser(), workflow, command, {"user_name": name})
                assert opened.success, opened.command_response.response
                seen.append(call_response_generator(WhoAmI(), workflow, command, None).command_response.response)
        return ",".join(seen)
''',
    # The same visit with no preserve_record: it moves the session and declares no @descends_to.
    "ChatRoom/visit_without_preserve.py": _HEAD + '''
from .set_current_user import ResponseGenerator as SetCurrentUser


class Signature:
    plain_utterances = ["visit ann and stay"]


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        call_response_generator(SetCurrentUser(), workflow, command, {"user_name": "ann"})
        return "visited"
''',
    # Declares the move its sibling makes, and asks the opened user who it is.
    "ChatRoom/open_and_ask.py": _HEAD + '''
from .set_current_user import ResponseGenerator as SetCurrentUser
from ..User.whoami import ResponseGenerator as WhoAmI


class Signature:
    class Input(BaseModel):
        name: str = Field(description="A name")

    plain_utterances = ["open a user and ask"]


@fastworkflow.descends_to("User")
class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        call_response_generator(SetCurrentUser(), workflow, command, {"user_name": command_parameters.name})
        return call_response_generator(WhoAmI(), workflow, command, None).command_response.response
''',
    # A sibling whose fields are marked copied_from_command_text (the strict written-in-the-request guard of an
    # extraction), with a declared pattern and a validator that refuses with suggestions; it answers with what it got
    # and with the validation context's given_by_code.
    "ChatRoom/marked.py": _HEAD + '''
class Signature:
    class Input(BaseModel):
        name: str = Field(description="A name", json_schema_extra={"copied_from_command_text": True})
        code: str = Field(default="AB-1", pattern=r"^[A-Z]{2}-[0-9]+$", description="A code",
                          json_schema_extra={"copied_from_command_text": True})
        by_code: bool = Field(default=False, description="Set by the validator")

        @model_validator(mode="after")
        def known_name(self, info):
            if self.name.lower() == "nobody":
                raise fastworkflow.Refused("No such person here.", field="name", suggestions=["Zed", "Kim"])
            self.name = self.name.title()
            self.by_code = bool(info.context.get("given_by_code"))
            return self

    plain_utterances = ["marked name"]


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return json.dumps({"command": command, **command_parameters.model_dump()})
''',
    # Lists the codes code reads (an earlier sibling's output).
    "ChatRoom/codes.py": _HEAD + '''
class Signature:
    plain_utterances = ["list the codes"]


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "first:zed ray:ZD-7,second:kim lo:KM-9,bad:bad guy:not a code,nobody:nobody:ZD-7"
''',
    # A composite with its own marked field: reads a name and a code from `codes` and passes them to `marked`, neither
    # written in its own command text.
    "ChatRoom/read_then_mark.py": _HEAD + '''
from .codes import ResponseGenerator as Codes
from .marked import ResponseGenerator as Marked


class Signature:
    class Input(BaseModel):
        pick: str = Field(description="Which listed entry to pass on",
                          json_schema_extra={"copied_from_command_text": True})

    plain_utterances = ["read a code and pass it on"]


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        listed = call_response_generator(Codes(), workflow, command, None).command_response.response
        entries = {pick: (name, code) for pick, name, code in (entry.split(":") for entry in listed.split(","))}
        name, code = entries[command_parameters.pick]
        return call_response_generator(Marked(), workflow, command, {"name": name, "code": code}) \\
            .command_response.response
''',
}

#: The outer commands of the guard: one per combination of marks, each calling the sibling its Input names.
_OUTER = _HEAD + '''
from .write_probe import ResponseGenerator as WriteProbe
from .approval_probe import ResponseGenerator as ApprovalProbe
from .both_probe import ResponseGenerator as BothProbe
from .always_probe import ResponseGenerator as AlwaysProbe
from .relay import ResponseGenerator as Relay

SIBLINGS = {{"write_probe": WriteProbe, "approval_probe": ApprovalProbe, "both_probe": BothProbe,
            "always_probe": AlwaysProbe, "relay": Relay}}


class Signature:
    class Input(BaseModel):
        sibling: Literal["write_probe", "approval_probe", "both_probe", "always_probe", "relay"] = Field(description="What to call")

    plain_utterances = ["{name} calls a sibling"]


{marks}class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return call_response_generator(SIBLINGS[command_parameters.sibling](), workflow, command, None) \\
            .command_response.response
'''
for _name, _marks in {
    "plain_outer": "",
    "writes_outer": "@fastworkflow.writes\n",
    "approval_outer": "@fastworkflow.user_approval_for_execution(UserApproval.REQUIRED_UNTIL_DELEGATED)\n",
    # REQUIRED_UNTIL_DELEGATED: a direct action is the user's own call, so the gate lets it run (REQUIRED_ALWAYS would
    # hold it for a yes); the guard reads the presence of the mark, not its level.
    "both_outer": "@fastworkflow.user_approval_for_execution(UserApproval.REQUIRED_UNTIL_DELEGATED)\n@fastworkflow.writes\n",
    # REQUIRED_ALWAYS on a dispatched outer is held by the real approval gate for a yes, so the strict outer is run by a
    # direct call (the outermost command, not gated) in the level test below.
    "always_outer": "@fastworkflow.user_approval_for_execution(UserApproval.REQUIRED_ALWAYS)\n@fastworkflow.writes\n",
}.items():
    FILES[f"ChatRoom/{_name}.py"] = _OUTER.format(name=_name, marks=_marks)


@pytest.fixture
def room(tmp_path):
    """A started copy of messaging_app_4 with the files above and two users, Ann and Bob; the session in the room."""
    folder = tmp_path / "messaging_app_4"
    shutil.copytree(MESSAGING_4, folder, ignore=shutil.ignore_patterns("__pycache__", "___*"))
    for relative, text in FILES.items():
        (folder / "_commands" / relative).write_text(text)
    if fastworkflow.RoutingRegistry is None:
        fastworkflow.init({})
    workflow = fastworkflow.Workflow.create(str(folder), workflow_id_str=f"composite-{uuid.uuid4().hex}")
    started = CommandExecutor.perform_action(workflow, fastworkflow.workflow_startup_action(str(folder)))
    assert started.command_response.success, started.command_response.response
    for name in ("Ann", "Bob"):
        added = _act(workflow, "ChatRoom/add_user", user_name=name, is_premium_user=False)
        assert added.command_response.success, added.command_response.response
    return workflow


def _act(workflow, command_name: str, command: str | None = None, **parameters):
    """Run *command_name* through the framework's dispatch, with *command* as its text (its name by default)."""
    return CommandExecutor.perform_action(workflow, fastworkflow.Action(
        command_name=command_name, command=command_name if command is None else command, parameters=parameters))


def _generator(workflow, command_name: str):
    routing = fastworkflow.RoutingRegistry.get_definition(workflow.folderpath)
    return routing.get_command_class(command_name, ModuleType.RESPONSE_GENERATION_INFERENCE)()


def _probe(output) -> dict:
    assert output.command_response.success, output.command_response.response
    return json.loads(output.command_response.response)


# ------------------------------------------------------------------ values are validated by default

def test_dict_values_are_validated_and_the_called_command_gets_the_validated_input(room):
    seen = _probe(fastworkflow.call_response_generator(_generator(room, "ChatRoom/probe"), room, "probe ann",
                                                       {"name": "  ann  "}))
    assert seen["name"] == "Ann"                    # the validator's rewrite
    assert seen["note"] == "no note"                # a field default the caller did not pass
    assert seen["heard"] == "'probe ann'"           # a value the validator set on a field the caller did not pass
    assert seen["command"] == "probe ann"


def test_a_refusal_of_the_values_raises_refused_with_the_validators_message_field_and_suggestions(room):
    with pytest.raises(fastworkflow.Refused) as refused:
        fastworkflow.call_response_generator(_generator(room, "ChatRoom/probe"), room, "probe", {"name": "nobody"})
    assert str(refused.value) == "No such person here."
    assert refused.value.fields == ("name",)
    assert refused.value.suggestions == {"name": ("Ann",)}


def test_a_missing_required_value_is_a_refusal_naming_its_field(room):
    with pytest.raises(fastworkflow.Refused) as refused:
        fastworkflow.call_response_generator(_generator(room, "ChatRoom/probe"), room, "probe", {})
    assert refused.value.fields == ("name",)


def test_a_key_that_is_no_field_of_the_input_is_a_type_error(room):
    with pytest.raises(TypeError, match="nme is no field of its Input"):
        fastworkflow.call_response_generator(_generator(room, "ChatRoom/probe"), room, "probe", {"nme": "ann"})


def test_the_outer_commands_text_reaches_the_called_commands_validators_and_an_empty_one_stays_empty(room):
    seen = _probe(_act(room, "ChatRoom/call_probe", command="tell me about ann", name=" ann "))
    assert seen["command"] == "tell me about ann"
    assert seen["heard"] == "'tell me about ann'"
    assert seen["name"] == "Ann"

    seen = _probe(_act(room, "ChatRoom/call_probe", command="", name="bob"))
    assert seen["command"] == ""
    assert seen["heard"] == "''"


def test_a_refusal_the_composite_does_not_catch_is_its_own_failed_answer(room):
    output = _act(room, "ChatRoom/call_probe", name="nobody")
    assert output.command_response.success is False
    assert output.command_response.response == "No such person here."


def test_an_input_instance_is_taken_as_it_is(room):
    routing = fastworkflow.RoutingRegistry.get_definition(room.folderpath)
    probe_input = routing.get_command_class("ChatRoom/probe", ModuleType.COMMAND_PARAMETERS_CLASS)
    given = probe_input.model_construct(name="  raw  ")
    seen = _probe(fastworkflow.call_response_generator(_generator(room, "ChatRoom/probe"), room, "probe", given))
    assert seen == {"command": "probe", "name": "  raw  ", "note": "no note", "heard": ""}    # no validator ran


def test_validate_hands_back_the_instance_it_validated_and_compares_as_before(room):
    routing = fastworkflow.RoutingRegistry.get_definition(room.folderpath)
    probe_input = routing.get_command_class("ChatRoom/probe", ModuleType.COMMAND_PARAMETERS_CLASS)
    checked = validate(probe_input, {"name": "ann"}, command_text="x", workflow=room, command_name="ChatRoom/probe")
    assert isinstance(checked.instance, probe_input)
    assert (checked.instance.name, checked.instance.note, checked.instance.heard) == ("Ann", "no note", "'x'")
    assert checked == Validated(values={"name": "Ann"}, written={"name": "Ann"}, refusal=None)
    refused = validate(probe_input, {"name": "nobody"}, command_text="x", workflow=room, command_name="ChatRoom/probe")
    assert refused.refusal is not None and refused.instance is None


# ------------------------------------------------------------------ values code supplies

def test_a_value_code_read_from_an_earlier_command_passes_a_marked_field_of_the_called_command(room):
    # The composite's text writes neither "zed ray" nor "ZD-7": code read them from `codes`. The written-in-the-request
    # guard of a marked field catches a MODEL inventing a value and is not applied to values code supplies; the
    # command text is forwarded unchanged and the validators are told the values are code's.
    seen = _probe(_act(room, "ChatRoom/read_then_mark", command="pass on the first entry", pick="first"))
    assert seen == {"command": "pass on the first entry", "name": "Zed Ray", "code": "ZD-7", "by_code": True}


def test_a_validators_refusal_of_a_code_supplied_value_still_raises_with_its_field_and_suggestions(room):
    with pytest.raises(fastworkflow.Refused) as refused:
        fastworkflow.call_response_generator(_generator(room, "ChatRoom/marked"), room, "anything",
                                             {"name": "nobody", "code": "ZD-7"})
    assert str(refused.value) == "No such person here."
    assert refused.value.fields == ("name",)
    assert refused.value.suggestions == {"name": ("Zed", "Kim")}
    # through a dispatched composite, the refusal is the composite's own failed answer
    output = _act(room, "ChatRoom/read_then_mark", command="pass on nobody", pick="nobody")
    assert output.command_response.success is False
    assert output.command_response.response == "No such person here."


def test_a_code_supplied_value_that_breaks_the_declared_pattern_is_still_refused(room):
    with pytest.raises(fastworkflow.Refused) as refused:
        fastworkflow.call_response_generator(_generator(room, "ChatRoom/marked"), room, "anything",
                                             {"name": "zed", "code": "not a code"})
    assert refused.value.fields == ("code",)
    output = _act(room, "ChatRoom/read_then_mark", command="pass on bad", pick="bad")
    assert output.command_response.success is False


def test_values_from_a_model_or_a_person_are_not_marked_given_by_code(room):
    routing = fastworkflow.RoutingRegistry.get_definition(room.folderpath)
    marked_input = routing.get_command_class("ChatRoom/marked", ModuleType.COMMAND_PARAMETERS_CLASS)
    checked = validate(marked_input, {"name": "zed"}, command_text="zed", workflow=room, command_name="ChatRoom/marked")
    assert checked.instance.by_code is False
    checked = validate(marked_input, {"name": "zed"}, command_text="", workflow=room, command_name="ChatRoom/marked",
                       given_by_code=True)
    assert checked.instance.by_code is True


def test_the_outer_commands_own_marked_field_is_still_strictly_checked_at_its_dispatch(room):
    """The composite's own values are checked at its dispatch (``validate_parameters``, whose guard ``check_stated``
    reaches a marked field through ``option_command``): a marked value its command text does not write is refused there,
    before any sibling is called; the exemption is for the values code passes on, never for the outer command's."""
    with pytest.raises(ValueError, match="the pick 'second' is not in your request"):
        _act(room, "ChatRoom/read_then_mark", command="pass on the first entry", pick="second")
    seen = _probe(_act(room, "ChatRoom/read_then_mark", command="pass on the second entry", pick="second"))
    assert (seen["name"], seen["code"]) == ("Kim Lo", "KM-9")


# ------------------------------------------------------------------ the per-mark guard

@pytest.mark.parametrize("outer, sibling, missing", [
    ("plain_outer", "write_probe", "@writes"),
    ("plain_outer", "approval_probe", "@user_approval_for_execution"),
    ("plain_outer", "both_probe", "@writes and @user_approval_for_execution"),
    ("writes_outer", "approval_probe", "@user_approval_for_execution"),
    ("writes_outer", "both_probe", "@user_approval_for_execution"),
    ("approval_outer", "write_probe", "@writes"),
])
def test_an_outer_command_without_a_mark_cannot_call_a_command_that_has_it(room, outer, sibling, missing):
    with pytest.raises(RuntimeError) as error:
        _act(room, f"ChatRoom/{outer}", sibling=sibling)
    message = str(error.value)
    assert message.startswith(f"ChatRoom/{outer} calls ChatRoom/{sibling}, which is marked {missing}, but "
                              f"ChatRoom/{outer} is not")
    if missing == "@writes":
        assert "@user_approval_for_execution" not in message      # each mark is checked on its own


@pytest.mark.parametrize("outer, sibling, answer", [
    ("writes_outer", "write_probe", "written"),
    ("approval_outer", "approval_probe", "approved"),
    ("both_outer", "approval_probe", "approved"),
    ("both_outer", "write_probe", "written"),
])
def test_an_outer_command_with_the_marks_calls_the_marked_command(room, outer, sibling, answer):
    output = _act(room, f"ChatRoom/{outer}", sibling=sibling)
    assert output.command_response.success, output.command_response.response
    assert output.command_response.response == answer


@pytest.mark.parametrize("outer, sibling, outcome", [
    # (outer level, sibling level): an equal or stricter outer passes, a weaker one is refused
    ("approval_outer", "approval_probe", "approved"),      # UNTIL_DELEGATED -> UNTIL_DELEGATED
    ("approval_outer", "always_probe", None),              # UNTIL_DELEGATED -> ALWAYS: weaker
    ("both_outer", "always_probe", None),                  # UNTIL_DELEGATED (+writes) -> ALWAYS: weaker
    ("always_outer", "always_probe", "always"),            # ALWAYS -> ALWAYS
    ("always_outer", "approval_probe", "approved"),        # ALWAYS -> UNTIL_DELEGATED: stricter
    ("always_outer", "both_probe", "both"),                # ALWAYS (+writes) -> ALWAYS (+writes)
])
def test_the_approval_guard_compares_the_level(room, outer, sibling, outcome):
    generator = _generator(room, f"ChatRoom/{outer}")
    if outcome is not None:
        output = fastworkflow.call_response_generator(generator, room, "", {"sibling": sibling})
        assert output.command_response.response == outcome
        return
    with pytest.raises(RuntimeError) as error:
        _act(room, f"ChatRoom/{outer}", sibling=sibling)
    assert str(error.value).startswith(
        f"ChatRoom/{outer} calls ChatRoom/{sibling}, which is marked "
        "@user_approval_for_execution(UserApproval.REQUIRED_ALWAYS), but "
        f"ChatRoom/{outer} is marked @user_approval_for_execution(UserApproval.REQUIRED_UNTIL_DELEGATED), a weaker level")


def test_nested_calls_are_checked_against_the_outermost_command(room):
    # writes_outer -> relay (no mark) -> write_probe (@writes): the outermost command writes
    output = _act(room, "ChatRoom/writes_outer", sibling="relay")
    assert output.command_response.response == "relayed written"
    # plain_outer -> relay -> write_probe: the outermost command does not, and the error names it
    with pytest.raises(RuntimeError, match=r"^ChatRoom/plain_outer calls ChatRoom/write_probe, which is marked @writes"):
        _act(room, "ChatRoom/plain_outer", sibling="relay")


def test_a_direct_call_with_no_dispatched_command_running_is_the_outermost_command(room):
    # Nothing is running: the call is not checked (as the framework's own dispatch would run it) ...
    assert fastworkflow.call_response_generator(
        _generator(room, "ChatRoom/write_probe"), room, "", None).command_response.response == "written"
    assert fastworkflow.call_response_generator(
        _generator(room, "ChatRoom/both_outer"), room, "", {"sibling": "approval_probe"}).command_response.response \
        == "approved"
    # ... and the calls nested in it are checked against its marks
    with pytest.raises(RuntimeError, match=r"^ChatRoom/relay calls ChatRoom/write_probe, which is marked @writes"):
        fastworkflow.call_response_generator(_generator(room, "ChatRoom/relay"), room, "", None)
    with pytest.raises(RuntimeError, match=r"^ChatRoom/plain_outer calls ChatRoom/approval_probe"):
        fastworkflow.call_response_generator(_generator(room, "ChatRoom/plain_outer"), room, "",
                                             {"sibling": "approval_probe"})


class _InnerOnStandIn:
    """A command that reads the record it runs on."""

    def __call__(self, workflow, command, command_parameters=None):
        return f"inner on {workflow.record}"


class _OuterOnStandIn:
    """A command that calls another command by its generator, as a composite does."""

    def __call__(self, workflow, command, command_parameters=None):
        inner = fastworkflow.call_response_generator(_InnerOnStandIn(), workflow, command, None,
                                                     command_name="Thing/inner")
        return f"outer ({inner.command_response.response})"


def test_a_direct_call_on_a_stand_in_workflow_keeps_the_callers_record_for_its_nested_calls():
    """A direct call (nothing dispatched) on a bare stand-in workflow, as an application's own unit tests make one: the
    nested call keeps the record the caller bound and never looks up which record owns the command (the stand-in has
    no folder to look it up in); inside a dispatched command an owner that cannot be resolved keeps the binding too."""
    from types import SimpleNamespace

    from fastworkflow.engine.command_executor import _dispatch_response_generator

    stand_in = SimpleNamespace(record="the opened thing")
    output = fastworkflow.call_response_generator(_OuterOnStandIn(), stand_in, "outer", None, command_name="Thing/outer")
    assert output.command_response.success, output.command_response.response
    assert output.command_response.response == "outer (inner on the opened thing)"

    dispatched = _dispatch_response_generator(_OuterOnStandIn(), stand_in, "outer", None, command_name="Thing/outer")
    assert dispatched.command_response.success, dispatched.command_response.response
    assert dispatched.command_response.response == "outer (inner on the opened thing)"


# ------------------------------------------------------------------ moves and preserve_record

def test_a_command_called_after_a_move_runs_on_the_record_moved_to_and_preserve_record_puts_the_session_back(room):
    chatroom = room.root
    output = _act(room, "ChatRoom/visit_users", names="ann,bob")
    assert output.command_response.success, output.command_response.response
    assert output.command_response.response == "Ann,Bob"       # each whoami ran on the user opened just before
    assert room._current_command_context is chatroom             # and the composite's own move check saw no move


def test_a_sibling_of_an_enclosing_context_runs_on_the_enclosing_record_after_a_move(room):
    chatroom = room.root
    output = _act(room, "ChatRoom/open_then_ask_both")
    assert output.command_response.success, output.command_response.response
    # whoami ran on the opened user; where (a room command) on the room, though the session stood on Ann; and after
    # preserve_record, on the room again
    assert output.command_response.response == "Ann|ChatRoom|ChatRoom"
    assert room._current_command_context is chatroom


def test_a_composite_that_moves_without_preserve_record_or_a_declaration_fails_and_is_put_back(room):
    chatroom = room.root
    output = _act(room, "ChatRoom/visit_without_preserve")
    assert output.command_response.success is False
    assert output.command_response.response.startswith(
        "visit_without_preserve moved the workflow onto a User record but declares no @descends_to")
    assert room._current_command_context is chatroom


def test_a_composite_that_declares_its_siblings_move_stays_on_the_record_and_its_values_were_validated(room):
    output = _act(room, "ChatRoom/open_and_ask", name="bob")      # set_current_user's own validator spells it Bob
    assert output.command_response.success, output.command_response.response
    assert output.command_response.response == "Bob"
    assert type(room._current_command_context).__name__ == "User"
    assert room._current_command_context.name == "Bob"


def test_preserve_record_restores_the_position_on_a_normal_exit_and_on_an_exception(room):
    chatroom = room.root
    ann = next(user for user in chatroom.users if user.name == "Ann")
    assignments = room._record_assignments
    with fastworkflow.preserve_record(room):
        room.record = ann
        assert room._current_command_context is ann
    assert room._current_command_context is chatroom
    assert room._record_assignments == assignments

    with pytest.raises(ValueError, match="boom"):
        with fastworkflow.preserve_record(room):
            room.record = ann
            raise ValueError("boom")
    assert room._current_command_context is chatroom
    assert room._record_assignments == assignments


# ------------------------------------------------------------------ the public names

def test_the_public_names_are_the_helpers():
    from fastworkflow.utils import answer_text

    assert fastworkflow.call_response_generator is command_executor.call_response_generator
    assert fastworkflow.preserve_record is command_executor.preserve_record
    assert fastworkflow.count is answer_text.count
    assert fastworkflow.count_and_names_read is answer_text.count_and_names_read
    assert fastworkflow.bulleted_answer is answer_text.bulleted_answer
    assert fastworkflow.count(1, "book") == "1 book"
    assert fastworkflow.count(2, "person", "people") == "2 people"
    shelf = {"titles": ["Dune", "Emma", "Ivanhoe", "Kim"]}
    assert fastworkflow.bulleted_answer("Books: Dune, Emma, Ivanhoe, Kim.", shelf) == (
        "Books:\n- Dune\n- Emma\n- Ivanhoe\n- Kim")


def test_the_declaration_and_option_names_and_the_answer_helpers_import():
    code = textwrap.dedent("""
        import fastworkflow
        from fastworkflow import (FieldOptions, UiOptions, descends_to, writes, user_approval_for_execution,
                                  UserApproval, Refused, count, count_and_names_read, bulleted_answer)
        from fastworkflow.utils.answer_text import count as utils_count
        print("ok")
    """)
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"
