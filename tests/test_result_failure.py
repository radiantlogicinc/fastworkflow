"""The one result rule ``command_executor.command_response_of`` applies to what a command returns (bd fix-qjne.12).

A command that declares ``Signature.Output`` returns that Output, exactly (directly or in a ``CommandResponse``); a
``str`` is the answer only when no Output is declared; a ``CommandResponse`` with ``success=False`` is a call error (a
refusal is ``raise fastworkflow.Refused(message)``).
"""
from __future__ import annotations

import pytest
from pydantic import BaseModel, Field

import fastworkflow


class Declared(BaseModel):
    """The Output a command declares when a case needs one."""

    found: bool = Field(description="whether a book matched")


class Other(BaseModel):
    """An Output of another class than the one declared."""

    found: bool = False


class _Sub(Declared):
    extra: int = 0


def test_one_rule_for_what_a_command_returns():
    from fastworkflow.engine.command_executor import command_response_of

    declared = Declared(found=True)
    # the Output, directly or in a CommandResponse: accepted, the response text is the Output as JSON by default
    assert command_response_of(declared, command_name="x", output_model=Declared).output is declared
    kept = fastworkflow.CommandResponse(response="yes", output=declared)
    assert command_response_of(kept, command_name="x", output_model=Declared) is kept
    # a str is the answer only when no Output is declared
    assert command_response_of("text", command_name="x", output_model=None).response == "text"
    for bad in ("text", fastworkflow.CommandResponse(response="t"), Other(found=True), None):
        with pytest.raises(TypeError):
            command_response_of(bad, command_name="x", output_model=Declared)
    # no declared Output: a model instance is no short form
    with pytest.raises(TypeError, match="declares no Signature.Output"):
        command_response_of(declared, command_name="x", output_model=None)


@pytest.mark.parametrize("hand_over", [
    lambda: _Sub(found=True, extra=1),
    lambda: fastworkflow.CommandResponse(response="r", output=_Sub(found=True, extra=1)),
], ids=["direct", "in-a-response"])
def test_a_subclass_of_the_declared_output_is_refused_the_same_way_direct_or_in_a_response(hand_over):
    from fastworkflow.engine.command_executor import frame_command_result

    with pytest.raises(TypeError, match="declares an Output but returned"):
        frame_command_result(hand_over(), command_name="x", output_model=Declared)


def test_a_success_false_response_is_refused_for_a_call():
    from fastworkflow.engine.command_executor import command_response_of

    with pytest.raises(TypeError, match="success=False"):
        command_response_of(fastworkflow.CommandResponse(response="r", success=False), command_name="x",
                            output_model=None)
