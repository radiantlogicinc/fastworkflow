"""A step code wrote for a bound part (``by_code``) whose value fails a field's own constraint is refused by name, with
no model call (bd fix-n5mw).

``WorkflowExecutionContext._run_plain_means`` dispatches a reviewed part bound to an execution command as ONE code-run
step (``engine.bound_command_step``): the line ``<command> k=v ...`` with the values the gate settled. AGENTS.md: such a
step runs no second fill and no model judges its values. Before this fix a value that failed its field's own check
(``Field(pattern=...)``, a bound, a length, a ``Literal``, a type) made ``fill.from_key_values`` give up (``None``), and
the CME's agent branch then sent the code-written line to the parameter-extraction model.

The rule now: with code-written text, ``from_key_values`` keeps a value its field refuses as it was written
(``model_construct``, nothing checked) and the ONE validation step refuses it by name
(``InputForParamExtraction.validate_parameters``: the type and ``Literal`` check, ``rules.pattern_refusal``, and the
validators' driver for the ``Field`` bounds and field validators). And with ``by_code`` in the context the extraction
model is never called (``ParameterExtraction._extract_impl``): a code-written line no form reads ends the dispatch as a
failed output, and the agent takes the part over as for any failed code dispatch.

Real components: the tutorial workflow copy of the pipeline table (``tests/parameter_pipeline_corpus.py``) with one
command of constrained fields written into it, the real CME parameter stage and validators; the library example's copy
with its real gate, review, agent and tools for the turn-level reproduction. No model is called: the extractor's entry
point fails the test if it is reached.
"""
from __future__ import annotations

import pytest

from fastworkflow.core.turn import TurnStatus
from fastworkflow.parameters import fill
from tests import parameter_pipeline_corpus as corpus
from tests.scripted_head import scripted_head  # noqa: F401 - the local head's answer for the requests below
from tests.test_approval_binding import (  # noqa: F401 - the real agent on a library copy, and the guards
    _finish, no_live_model, no_model_call_for_parameters, todo, annotated_library)
from tests.helpers_round1_gate import FIND, FIND_ANSWER, _ran, _split_into, gated, no_draft_extraction  # noqa: F401
from tests.test_bound_step_failed_agent_ran import OPEN_MEMBER, _bound_after_the_gate, _binding
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow", "no_planner_key")

CONSTRAINED = '''
"""constrained: an execution command whose fields carry their own checks."""
from typing import Literal

import fastworkflow
from pydantic import BaseModel, Field, field_validator


class Signature:
    """Record one constrained entry."""

    class Input(BaseModel):
        uid: str = Field(description="the uid", pattern=r"^m[0-9]+$")
        count: int = Field(default=1, description="how many", gt=0, lt=10)
        kind: Literal["loan", "hold"] = Field(default="loan", description="the kind")
        code: str = Field(default="ab", description="a short code", max_length=4)
        flag: bool = Field(default=False, description="a flag")
        word: str = Field(default="ok", description="a checked word")

        @field_validator("word")
        @classmethod
        def not_bad(cls, value):
            if value == "bad":
                raise ValueError("the word bad is not allowed")
            return value

    class Output(BaseModel):
        done: bool = Field(description="whether it was done")

    plain_utterances = ["record a constrained entry"]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str, input: Signature.Input) -> Signature.Output:
        return Signature.Output(done=True)
'''


@pytest.fixture(scope="module")
def environment(tmp_path_factory):
    with corpus.Environment(tmp_path_factory.mktemp("bound_constraints")) as env:
        from pathlib import Path

        (Path(env.folder) / "_commands" / "constrained.py").write_text(CONSTRAINED, encoding="utf-8")
        yield env


@pytest.fixture
def model_refused(monkeypatch):
    """Any call of the parameter-extraction model fails the test (a guard, not a stub)."""
    from fastworkflow.parameters.signatures import InputForParamExtraction

    called = []

    def _refuse(self, *args, **kwargs):
        called.append(self.command)
        raise AssertionError(f"the parameter-extraction model was called for {self.command!r}")

    monkeypatch.setattr(InputForParamExtraction, "extract_parameters", _refuse)
    return called


def _dispatch(environment, text: str, mode: str = "agent_code") -> dict:
    case = {"id": "n5mw", "site": "impl", "command": "constrained", "text": text, "mode": mode, "answers": []}
    return corpus.run_case(environment, case)


#: One value per kind of field constraint, each failing it, the rest of the fields valid: (text, field).
FAILING = [
    ("constrained uid=x9", "uid"),                       # Field(pattern=...)
    ("constrained uid=m1 count=abc", "count"),           # a wrong type (text for an int)
    ("constrained uid=m1 count=0", "count"),             # gt
    ("constrained uid=m1 count=12", "count"),            # lt
    ("constrained uid=m1 kind=borrow", "kind"),          # a Literal non-member
    ("constrained uid=m1 code=abcdef", "code"),          # max_length
    ("constrained uid=m1 flag=maybe", "flag"),           # a wrong type (text for a bool)
    ("constrained uid=m1 word=bad", "word"),             # a field validator
]


@pytest.mark.parametrize("text,field", FAILING, ids=[f for _, f in FAILING])
def test_a_code_written_value_failing_its_fields_check_is_refused_by_name_with_no_model_call(
        environment, model_refused, text, field):
    out = _dispatch(environment, text)
    assert "exception" not in out, out.get("exception")
    assert model_refused == [] and out["model_calls"] == 0
    output = out["output"]
    assert output["valid"] is False
    assert out["diagnostics"]["invalid_fields"] == [field], out["diagnostics"]
    assert out["diagnostics"].get("deterministic_form") == "key_value"
    assert field in output["error_msg"]


def test_valid_code_written_values_bind_as_before(environment, model_refused):
    out = _dispatch(environment, "constrained uid=m7 count=3 kind=hold code=xy flag=true word=fine")
    assert model_refused == [] and out["model_calls"] == 0
    assert out["output"]["valid"] is True
    assert out["output"]["params"] == {"uid": "m7", "count": 3, "kind": "hold", "code": "xy", "flag": True,
                                       "word": "fine"}


def test_from_key_values_keeps_a_refused_value_unchecked_only_for_code_written_text():
    from pydantic import BaseModel, Field

    class Probe(BaseModel):
        uid: str = Field(pattern=r"^m[0-9]+$")
        count: int = Field(default=1, gt=0)

    assert fill.from_key_values("probe uid=x9", Probe, "probe") is None
    assert fill.from_key_values("probe uid=m1 count=abc", Probe, "probe") is None
    kept = fill.from_key_values("probe uid=x9", Probe, "probe", code_written=True)
    assert kept is not None and kept.uid == "x9" and kept.count == 1
    raw = fill.from_key_values("probe uid=m1 count=abc", Probe, "probe", code_written=True)
    assert raw is not None and raw.uid == "m1" and raw.count == "abc"
    assert fill.from_key_values("probe uid=m1 count=2", Probe, "probe", code_written=True).count == 2


def test_a_code_written_line_no_form_reads_ends_the_dispatch_with_no_model_call(environment, model_refused):
    """The invariant: with ``by_code`` the extraction model is never called. A line none of the code forms reads is a
    failed output with no pending question, not a model's guess."""
    out = _dispatch(environment, "constrained please record the entry for m1")
    assert model_refused == [] and out["model_calls"] == 0
    assert out["output"]["valid"] is False
    assert out["output"]["error_msg"].startswith("constrained was not run: its values could not be read")
    assert "parameter_loop" not in out["cme_context"]


def test_a_bare_code_written_command_names_its_missing_required_value_with_no_model_call(environment, model_refused):
    out = _dispatch(environment, "constrained")
    assert model_refused == [] and out["model_calls"] == 0
    assert out["output"]["valid"] is False
    assert out["diagnostics"]["missing_fields"] == ["uid"]


def test_the_agents_own_typed_call_with_a_bad_pattern_still_goes_to_the_model(environment, model_refused):
    """Not code's dispatch (no ``by_code``): the agent's own ``name=value`` call with a value its field refuses is read
    by the extraction model, as before."""
    out = _dispatch(environment, "constrained uid=x9", mode="agent")
    assert "exception" in out and [text.strip() for text in model_refused] == ["uid=x9"]


def test_the_slash_path_with_a_bad_pattern_still_goes_to_the_model(environment, model_refused):
    out = _dispatch(environment, "constrained uid=x9", mode="slash")
    assert "exception" in out and [text.strip() for text in model_refused] == ["uid=x9"]


# ----------------------------------------------------------------------------------------------------------------------
# The reproduction: a reviewed part bound to open_member with member_uid=x9 (its Field pattern is ^m[0-9]+$)
# ----------------------------------------------------------------------------------------------------------------------


def test_a_bound_part_whose_value_fails_its_pattern_is_refused_with_no_model_call(gated, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=OPEN_MEMBER, inputs={"member_uid": "x9"})
    # The finish check holds the agent to the plan's step (open_member, whose dispatch was refused), so it sends the
    # agent back before it lets it finish (as in test_bound_step_failed_agent_ran).
    gated.script.steps = _finish() * 3
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED, out.answer
    # The CME's parameter stage refused the value by name before the command ran (its output is the CME's own,
    # ``wildcard``); nothing ran open_member.
    refusals = [o for o in _ran(out) if "PARAMETER EXTRACTION ERROR" in o.command_response.response]
    assert len(refusals) == 1 and refusals[0].command_response.success is False
    assert "member_uid 'x9' does not match the pattern" in refusals[0].command_response.response
    assert not [o for o in _ran(out) if o.command_name == OPEN_MEMBER]
    binding = _binding(gated)
    assert binding["shown"] == {"member_uid": "x9"}
    # refused before the command ran: no value ran, so there is no ``failed`` (a fact of a run, bd fix-noiw)
    assert binding["match"] is False and binding["ran"] is None and "failed" not in binding, binding
    # The agent did not run open_member either (the finish check's sends back ended with no run of it): the deviation
    # says so, and no ``agent_ran`` is recorded. When the agent does run it, the text is "the agent ran it instead"
    # (test_bound_step_failed_agent_ran).
    assert binding["deviation"] == "code did not run it (step 1 failed), and the agent did not run it either", binding
    assert "agent_ran" not in binding


# ----------------------------------------------------------------------------------------------------------------------
# bd fix-ptmn: the finish check after code's dispatch of the bound step was refused
# ----------------------------------------------------------------------------------------------------------------------


def _finish_notes(gated) -> list[str]:
    trajectory = gated.ctx._workflow_tool_agent.trajectory
    return [str(value) for key, value in trajectory.items()
            if key.startswith("observation_") and str(value).startswith("Finish check")]


def test_the_agents_corrected_run_meets_the_refused_bound_step_and_the_first_finish_ends_the_run(
        gated, monkeypatch, scripted_head):
    """Code's dispatch of open_member member_uid=x9 was refused (its pattern); the agent ran open_member with m1. The
    step is met: the agent's first finish is not sent back (the script holds exactly one finish: a second ask for a
    step fails the test)."""
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=OPEN_MEMBER, inputs={"member_uid": "x9"})
    gated.script.steps = [("execute_workflow_query", {"command": "open_member member_uid=m1"}), *_finish()]
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert [o.command_response.success for o in _ran(out) if o.command_name == OPEN_MEMBER] == [True]
    assert _finish_notes(gated) == []
    assert _binding(gated)["agent_ran"] == {"member_uid": "m1"}


@pytest.mark.parametrize("agent_steps", [
    [],                                                                                   # the agent finishes at once
    [("execute_workflow_query", {"command": 'find_member query="Ann Lee"'})],            # another command ran
    [("execute_workflow_query", {"command": "open_member member_uid=m999"})],            # the command ran and failed
], ids=["no_run", "another_command", "failed_run"])
def test_a_refused_bound_step_with_no_successful_run_is_reported_as_refused_not_run_again(
        gated, monkeypatch, scripted_head, agent_steps):
    """Nothing met the step: the first finish is sent back once, with what code's dispatch answered, and the note never
    says "run it now" for the refused value; the second finish ends the run (one review per run)."""
    scripted_head(FIND_ANSWER)
    _split_into(monkeypatch, [FIND])
    _bound_after_the_gate(gated, monkeypatch, means=OPEN_MEMBER, inputs={"member_uid": "x9"})
    gated.script.steps = [*agent_steps, *_finish() * 2]
    out = gated.ctx.process_turn(FIND)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert not [o for o in _ran(out) if o.command_name == OPEN_MEMBER and o.command_response.success]
    (note,) = _finish_notes(gated)
    assert "- Step 1 (open_member) could not be run with the shown values: " in note, note
    assert "member_uid 'x9' does not match the pattern" in note, note
    assert "run it now" not in note and "report that step as not done and why" in note
    assert gated.script.steps == []                         # both finishes were asked for: one sent back, one ended it
