"""What a wrong lone bind does on a host surface with an agent model, pinned as it is today (bd fix-xa80).

A host surface (REST, MCP) with an agent model can answer a question but gets no review (``resolution.will_review``).
When the request's only candidate is a command that does not fit it, ``resolution._bind_only_candidate`` binds it anyway
and the gate asks the client for that command's missing value. These tests record what each reply then does to the
part. They pin CURRENT behaviour, not a design decision:

- the question is the wrong command's value question (``question_kind`` ``parameter``, its ``title``), ending with
  ``resolution.NOT_THE_COMMAND_LINE`` (bd fix-xa80: the part was bound as the only candidate, nobody chose it), on the
  first ask and when it is asked again, and saved in the waiting record;
- ``cancel`` drops the part: nothing runs, the agent included;
- ``none`` is a reply with no progress: it is asked once more, and a second one hands the part, still bound, to the
  agent with the request as written;
- any other free text is taken whole as the one open value, so the wrong command runs with it (two "unreadable"
  replies cannot happen while one free-text value is open);
- ``you misunderstood`` unbinds the part and asks which command is meant, every command available here being the
  choices; there ``none`` hands the part to the agent as an ad hoc part, and ``cancel`` drops it.

The library copy, the scripted agent, extractor and remote model are those of tests/test_lone_candidate_open_values.py
(no local model: the remote model's one candidate, below its accept bar, is the whole decision).
"""
from __future__ import annotations

import pytest

import json

from fastworkflow._workflows.plan_metadata_extraction import resolution
from fastworkflow.core.turn import TurnStatus
from fastworkflow.review.approval_binding import Surface
from tests.test_lone_candidate_open_values import _artifacts, _lone
from tests.test_approval_binding import annotated_library, no_live_model, todo  # noqa: F401 - the fixtures
from tests.helpers_round1_gate import JOKE, _marker, _split_into, gated  # noqa: F401
from tests.test_reviewed_subtask_inputs import BOOK_BY_TITLE, NO_TITLE, STEPS, _calls, _planner, scripted  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = [pytest.mark.usefixtures("initialized_fastworkflow")]

HOST = Surface(kind="host", verified=True, uid="user-1")
CANCELLED = "Nothing was run: every part of the request was cancelled."
NO_VALUE = "That did not give a value I could use."


def _ask_the_wrong_value(gated, monkeypatch, scripted):
    """JOKE, whose only candidate (book_by_title) does not fit it, sent from a host surface: the gate binds it and asks
    for its title. The agent's steps are scripted (each run of it takes one ``finish``)."""
    scripted(NO_TITLE, *[NO_TITLE] * 8)
    _planner(gated)
    _lone(monkeypatch, {JOKE})
    _split_into(monkeypatch, [JOKE])
    gated.script.steps = list(STEPS)
    return gated.ctx.process_turn(JOKE, approval_surface=HOST)


def _reply(gated, text):
    return gated.ctx.process_turn(text, approval_surface=HOST)


def _agent_steps(gated) -> int:
    return len(STEPS) - len(gated.script.steps)


def _last_run_part(gated) -> dict:
    return dict([span for span in gated.sink.spans if span.name == "fw.run.part"][-1].attributes)


def test_a_wrong_lone_bind_on_a_host_surface_asks_the_client_for_the_wrong_commands_value(
        gated, monkeypatch, scripted):
    asked = _ask_the_wrong_value(gated, monkeypatch, scripted)

    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    artifacts = _artifacts(asked)
    assert artifacts.get("question_kind") == "parameter"
    assert artifacts["parameter_request"]["command"] == BOOK_BY_TITLE
    assert artifacts["parameter_request"]["missing"] == ["title"]
    assert gated.ctx._waiting.kind == "parameters"
    assert gated.store.active() is None and gated.ctx._plan_resolution.reviewed is False
    assert [(i.means.kind, i.means.name) for i in gated.ctx._turn_subtask_plan.items] == [("plain", BOOK_BY_TITLE)]
    assert _agent_steps(gated) == 0
    # the line that says how to reject the command, on the text and on the saved question
    assert asked.answer.endswith("\n" + resolution.NOT_THE_COMMAND_LINE), asked.answer
    assert gated.ctx._waiting.question.endswith(resolution.NOT_THE_COMMAND_LINE)
    assert gated.ctx._plan_resolution.parts[0][resolution.LONE_BOUND] is True
    restored = resolution.PlanResolution.from_state(json.loads(json.dumps(gated.ctx._plan_resolution.to_state())))
    assert restored.parts[0][resolution.LONE_BOUND] is True


def test_cancel_at_the_wrong_commands_value_question_drops_the_part_and_the_agent_is_not_given_it(
        gated, monkeypatch, scripted):
    _ask_the_wrong_value(gated, monkeypatch, scripted)

    out = _reply(gated, "cancel")

    assert out.status is TurnStatus.COMPLETED and out.answer == CANCELLED, out.answer
    assert _calls(out, BOOK_BY_TITLE) == [] and _agent_steps(gated) == 0
    assert gated.ctx._waiting is None
    part = _last_run_part(gated)
    assert (part["outcome"], part["command"]) == ("not_run", BOOK_BY_TITLE)
    assert part["reason"].startswith("dropped_at_resolve: it was declined")
    assert _marker(gated) == "not_reviewed"


def test_none_at_the_wrong_commands_value_question_is_asked_again_then_the_bound_part_goes_to_the_agent(
        gated, monkeypatch, scripted):
    _ask_the_wrong_value(gated, monkeypatch, scripted)

    again = _reply(gated, "none")
    assert again.status is TurnStatus.AWAITING_USER and again.answer.startswith(NO_VALUE), again.answer
    assert _artifacts(again)["parameter_request"]["missing"] == ["title"] and _agent_steps(gated) == 0
    assert again.answer.count(resolution.NOT_THE_COMMAND_LINE) == 1, again.answer

    out = _reply(gated, "none")

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert _calls(out, BOOK_BY_TITLE) == []                     # code never ran the wrong command
    assert _agent_steps(gated) == 1                              # the agent ran the part (one scripted finish)
    part = _last_run_part(gated)
    assert (part["command"], part["answered_by"]) == (BOOK_BY_TITLE, "agent")
    assert part["agent_input"] == JOKE                           # the request as written


def test_a_free_text_reply_to_the_wrong_commands_value_question_is_taken_as_the_value_and_the_wrong_command_runs(
        gated, monkeypatch, scripted):
    _ask_the_wrong_value(gated, monkeypatch, scripted)

    out = _reply(gated, "hmm I am not sure")

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert [p.title for p in _calls(out, BOOK_BY_TITLE)] == ["hmm I am not sure"]
    assert out.answer.startswith("No book matches hmm I am not sure."), out.answer
    assert _agent_steps(gated) == 0
    assert _last_run_part(gated)["answered_by"] == "code"


def test_you_misunderstood_unbinds_the_wrong_command_and_asks_which_command_then_none_gives_it_to_the_agent(
        gated, monkeypatch, scripted):
    _ask_the_wrong_value(gated, monkeypatch, scripted)

    which = _reply(gated, "you misunderstood")

    assert which.status is TurnStatus.AWAITING_USER, which.answer
    assert _artifacts(which).get("question_kind") == "command_choice"
    assert gated.ctx._waiting.kind == "intent"
    assert [(i.means.kind, i.means.name) for i in gated.ctx._turn_subtask_plan.items] == [("from_scratch", "")]

    out = _reply(gated, "none")

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert _calls(out, BOOK_BY_TITLE) == [] and _agent_steps(gated) == 1
    part = _last_run_part(gated)
    assert (part["command"], part["answered_by"], part["agent_input"]) == (None, "agent", JOKE)
    # the which-command question is on the resolve stage, in the span's words (bd fix-xmir): the part, the command it
    # was bound to (none: the user answered "none"), and the choices that were not picked
    resolve = [span for span in gated.sink.spans if span.name == "fw.resolve"][-1]
    questions = resolve.attributes["command_questions"]
    assert questions and all(set(each) == {"part", "command", "alternatives"} for each in questions), questions
    assert (questions[-1]["part"], questions[-1]["command"]) == (1, None), questions


def test_you_misunderstood_then_cancel_drops_the_part(gated, monkeypatch, scripted):
    _ask_the_wrong_value(gated, monkeypatch, scripted)
    _reply(gated, "you misunderstood")

    out = _reply(gated, "cancel")

    assert out.status is TurnStatus.COMPLETED and out.answer == CANCELLED, out.answer
    assert _calls(out, BOOK_BY_TITLE) == [] and _agent_steps(gated) == 0
    part = _last_run_part(gated)
    assert (part["command"], part["outcome"]) == (None, "not_run")
    assert part["reason"] == "dropped_at_resolve: it was declined when asked which command should run it"


def test_you_misunderstood_then_picking_the_command_asks_its_value_without_the_line(gated, monkeypatch, scripted):
    """Once the person picks the command at the which-command question it is chosen, no longer the only candidate
    nobody chose: its value question carries no line."""
    _ask_the_wrong_value(gated, monkeypatch, scripted)
    _reply(gated, "you misunderstood")

    asked = _reply(gated, BOOK_BY_TITLE)

    assert _artifacts(asked).get("question_kind") == "parameter", asked.answer
    assert resolution.NOT_THE_COMMAND_LINE not in asked.answer
    assert resolution.LONE_BOUND not in gated.ctx._plan_resolution.parts[0]


def test_a_command_the_remote_model_is_sure_of_asks_its_value_without_the_line(gated, monkeypatch, scripted):
    """The line is for the lone-candidate bind only: a part the remote model matched outright is asked as before."""
    scripted(NO_TITLE, *[NO_TITLE] * 4)
    _planner(gated)
    _lone(monkeypatch, set())                     # every text: book_by_title at 0.95, above the accept bar
    _split_into(monkeypatch, ["who wrote it and how many copies do we have"])
    gated.script.steps = list(STEPS)

    asked = gated.ctx.process_turn("who wrote it and how many copies do we have", approval_surface=HOST)

    assert _artifacts(asked).get("question_kind") == "parameter", asked.answer
    assert _artifacts(asked)["parameter_request"]["command"] == BOOK_BY_TITLE
    assert resolution.NOT_THE_COMMAND_LINE not in asked.answer
