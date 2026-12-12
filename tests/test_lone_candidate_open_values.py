"""A lone candidate is bound even when a required value is open; the review shows the value open.

An ambiguity with exactly one candidate (not a weak one) is bound as drafted, and the turn's one review is its
confirmation (``resolution._bind_only_candidate``). When the draft leaves a required value missing, the bound step shows
that value open in the review and blocks the accept until it is given, in both modes; no which-command question is
asked. On a turn that will not be reviewed (a host surface such as REST or MCP with an agent model) the value is asked
at the gate instead. A candidate whose values are present, or whose drafted value is refused, is bound too; a turn nobody
can answer leaves the part as it was. (bd fix-frl9 tried leaving such a candidate ad hoc or asking which command; it was
reverted because the agent then never ran the right command on a benchmark task that passed with the bind.)

Integration tests on the annotated library copy (``gated``: the real agent with scripted steps, the real review, the
real extractor with a scripted model; ``no_agent``: no agent model), the remote decision model scripted and no local
model, so its one answer is the whole decision.
"""
from __future__ import annotations

import json

import pytest

from fastworkflow.core import waiting
from fastworkflow.core.turn import TurnStatus
from fastworkflow.review import review_proposals
from fastworkflow._workflows.plan_metadata_extraction import resolution
from tests.conftest import no_local_model, script_matcher
from tests.test_approval_binding import annotated_library, no_live_model, todo  # noqa: F401 - the fixtures
from tests.helpers_round1_gate import EMMA, JOKE, _open_review, _split_into, gated  # noqa: F401
from tests.test_reviewed_subtask_inputs import (  # noqa: F401 - the fixtures and helpers of the drafted review
    BOOK_BY_TITLE, EMMA_ANSWER, MEMBER_REPORT, NO_TITLE, STEPS, _calls, _planner, _subtask, drafting, scripted)
from tests.helpers_parameter_loop import _offline, no_agent  # noqa: F401 - no model call or network; the no-agent context
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = [pytest.mark.usefixtures("initialized_fastworkflow")]

#: A request no command fits for sure: the remote model's one candidate is below its accept bar.
LONE = {BOOK_BY_TITLE: 0.45, "none": 0.0}
#: A member name one letter off a library member's: member_report's validator refuses it, offering the close name.
MISSPELT = "tell Ann Leee a joke about cats"


def _artifacts(out) -> dict:
    return out.command_outputs[-1].command_response.artifacts


def _lone(monkeypatch, texts, scores=LONE):
    """Only the remote model decides (no local model); each of *texts* gets *scores*, any other text the book command
    outright."""
    no_local_model(monkeypatch)
    script_matcher(monkeypatch, lambda text: scores if text in texts else {BOOK_BY_TITLE: 0.95, "none": 0.0})


# ---- with an agent model ----------------------------------------------------------------------------------------------

def test_a_lone_candidate_missing_a_required_value_is_bound_and_the_review_shows_it_open(gated, monkeypatch, scripted):
    scripted(NO_TITLE, NO_TITLE)
    _planner(gated)
    _lone(monkeypatch, {JOKE})
    _split_into(monkeypatch, [JOKE])

    out = gated.ctx.process_turn(JOKE)

    # no which-command question: the one candidate is bound, the review is its confirmation
    assert out.status is TurnStatus.AWAITING_USER, out.answer
    assert _artifacts(out).get("question_kind") != "command_choice", out.answer
    record = _open_review(gated)
    item = _subtask(record, 1)
    assert (item.means.kind, item.means.name) == ("plain", BOOK_BY_TITLE)
    assert item.check_missing == ["title"] and review_proposals.blocks(item, no_agent=False)

    # the open value blocks the accept: a yes runs nothing
    refused = gated.ctx.process_turn("yes")
    assert "Not run yet" in refused.answer, refused.answer
    assert _calls(refused, BOOK_BY_TITLE) == []


def test_a_lone_candidate_in_a_split_turn_is_bound_beside_a_bound_part(gated, monkeypatch, scripted):
    scripted(EMMA_ANSWER, NO_TITLE)
    _planner(gated)
    _lone(monkeypatch, {JOKE})
    _split_into(monkeypatch, [EMMA, JOKE])

    out = gated.ctx.process_turn(f"{EMMA} and {JOKE}")

    assert out.status is TurnStatus.AWAITING_USER and _artifacts(out).get("question_kind") != "command_choice"
    record = _open_review(gated)
    first, second = _subtask(record, 1), _subtask(record, 2)
    assert (first.means.kind, first.means.name) == ("plain", BOOK_BY_TITLE)
    assert (second.means.kind, second.means.name) == ("plain", BOOK_BY_TITLE)
    assert second.check_missing == ["title"] and review_proposals.blocks(second, no_agent=False)


def test_a_lone_candidate_with_its_values_present_is_bound_as_before(gated, monkeypatch, scripted):
    scripted(EMMA_ANSWER)
    _planner(gated)
    _lone(monkeypatch, {EMMA})
    _split_into(monkeypatch, [EMMA])

    out = gated.ctx.process_turn(EMMA)

    assert out.status is TurnStatus.AWAITING_USER and _artifacts(out).get("question_kind") != "command_choice"
    item = _subtask(_open_review(gated), 1)
    assert (item.means.kind, item.means.name) == ("plain", BOOK_BY_TITLE)
    assert [(each.name, each.value) for each in item.inputs] == [("title", "Emma")]


def test_a_lone_candidate_whose_drafted_value_is_refused_is_bound_as_before(gated, monkeypatch, scripted):
    """A refused value is not a missing one: the bind is kept and the review shows the refusal, as before."""
    scripted({"reasoning": "the member", "member": "Ann Leee", "loans": False, "notes": False})
    _planner(gated)
    _lone(monkeypatch, {MISSPELT}, {MEMBER_REPORT: 0.45, "none": 0.0})
    _split_into(monkeypatch, [MISSPELT])

    out = gated.ctx.process_turn(MISSPELT)

    assert out.status is TurnStatus.AWAITING_USER, out.answer
    item = _subtask(_open_review(gated), 1)
    assert (item.means.kind, item.means.name) == ("plain", MEMBER_REPORT)
    assert item.check_refused == ["member"] and item.check_missing == []


def test_an_unattended_turn_with_a_lone_candidate_missing_a_value_is_unchanged(gated, monkeypatch, scripted):
    """Nobody can answer: the part stays as it was (not bound, not drafted for the candidate, nothing asked)."""
    lm = scripted(NO_TITLE)
    _planner(gated)
    _lone(monkeypatch, {JOKE})
    _split_into(monkeypatch, [JOKE])
    gated.script.steps = list(STEPS)

    out = gated.ctx.process_turn(JOKE, unattended=True)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert [r for r in gated.store.records if r.command == "review_subtasks"] == []
    assert gated.ctx._turn_subtask_plan.items[0].means.kind == review_proposals.MEANS_FROM_SCRATCH
    assert lm.prompts == [] and _calls(out, BOOK_BY_TITLE) == []


def test_on_a_host_surface_a_lone_candidate_missing_a_value_is_bound_and_its_value_asked(
        gated, monkeypatch, scripted):
    """A host surface (REST, MCP) with an agent model can answer a question but gets no review: the candidate is bound
    and the gate's value question asks the missing title."""
    from fastworkflow.review.approval_binding import Surface

    host = Surface(kind="host", verified=True, uid="user-1")
    scripted(NO_TITLE, *[{"reasoning": "the reply", "title": "Emma"}] * 4)
    _planner(gated)
    _lone(monkeypatch, {JOKE})
    _split_into(monkeypatch, [JOKE])

    asked = gated.ctx.process_turn(JOKE, approval_surface=host)

    artifacts = _artifacts(asked)
    assert artifacts.get("question_kind") == "parameter", asked.answer
    assert artifacts["parameter_request"]["missing"] == ["title"]
    assert gated.store.active() is None and gated.ctx._plan_resolution.reviewed is False
    assert gated.ctx._turn_subtask_plan.items[0].means.name == BOOK_BY_TITLE

    gated.script.steps = list(STEPS)
    out = gated.ctx.process_turn("title: Emma", approval_surface=host)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert [r for r in gated.store.records if r.command == "review_subtasks"] == []
    assert [p.title for p in _calls(out, BOOK_BY_TITLE)] == ["Emma"]


# ---- the resolution step itself ---------------------------------------------------------------------------------------

def _lone_part(text: str) -> dict:
    return {"text": text, "outcome": resolution.AMBIGUOUS, "ambiguous": [BOOK_BY_TITLE], "hint": "",
            "command_scores": {BOOK_BY_TITLE: 0.45, "Library/author_books": 0.1}, "state": resolution.PART_OPEN,
            "chosen": False, "decided_by": resolution.BY_QUESTION, "evidence": {},
            "closest": ["Library/author_books", BOOK_BY_TITLE], "weak_only": False, "intent_done": False}


def test_the_step_binds_the_one_candidate_and_asks_nothing(gated, scripted):
    scripted(NO_TITLE)
    record = resolution.PlanResolution(parts=[_lone_part(JOKE)])
    plan = review_proposals.SubTaskProposal(items=[review_proposals.SubTask(goal=JOKE)])
    turn = resolution.Turn(workflow=gated.wf, no_agent=False, can_ask=True, port=waiting.Holder(), can_review=True)

    plan, question = resolution.step(record, plan, turn)

    assert question is None and turn.port.get() is None
    assert (plan.items[0].means.kind, plan.items[0].means.name) == ("plain", BOOK_BY_TITLE)
    part = record.parts[0]
    # bound, but nobody chose it, so the review is still shown
    assert part["outcome"] == resolution.MATCH and part["chosen"] is False
    restored = resolution.PlanResolution.from_state(json.loads(json.dumps(record.to_state())))
    assert restored == record


# ---- with no agent model ----------------------------------------------------------------------------------------------

def test_with_no_agent_model_a_lone_candidate_missing_a_value_is_bound_and_reviewed(no_agent, monkeypatch):
    from tests.helpers_parameter_loop import HOST, _as_a_new_process, _reply

    no_local_model(monkeypatch)
    no_agent.matched = script_matcher(monkeypatch, lambda text: LONE)
    no_agent.parts = ["tell me a joke"]

    asked = no_agent.ctx.process_turn("tell me a joke", approval_surface=HOST)

    # no which-command question: bound, and the review shows the missing title open and blocking
    artifacts = _artifacts(asked)
    assert artifacts.get("question_kind") == "review", asked.answer
    (item,) = artifacts["review"]["items"]
    assert item["command"] == BOOK_BY_TITLE and item["blocking"] is True
    assert {field["name"]: field["state"] for field in item["fields"]}["title"] == "missing"

    # the review survives a save and a restore; a yes is refused while the title is open, the title then runs it
    blob = json.loads(json.dumps(no_agent.ctx.serialize_state(channel_id="lone-restore")))
    _as_a_new_process(no_agent.ctx, blob)
    refused = _reply(no_agent, "yes")
    assert _artifacts(refused).get("question_kind") == "review" and "Not run yet" in refused.answer, refused.answer
    done = _reply(no_agent, "change 1: title=Emma")
    assert done.status is TurnStatus.COMPLETED, done.answer
