"""Values in the review (bd fix-tlny.5): on a turn that will be reviewed, no value question is asked before the review.

The parts' which-command questions come first; then ``resolution.will_review`` (the test ``_after_resolution`` decides
with) says whether the turn is reviewed. Reviewed: the review is the next thing the turn says and shows each bound step's
open values (each open part's item is ``review_proposals.rechecked``), which keep it from being accepted (bd fix-tlny.4).
Not reviewed (one part the user picked or that names a command, a pinned plan, nobody to review): the values are asked
as before, after every which-command question. A joined item over the split's cap runs its leaves; a leaf whose values
are open is handed to the agent, since nobody reviewed it and nothing asks.

Real components on the annotated library copy with no agent model (``tests/test_parameter_loop.py``'s ``no_agent``
context: the planner's split, the remote decision model and the shared extractor's model scripted, every other model call
or network connection refused). The host-surface turn with an agent model and the "you misunderstood" turn with one are
in tests/test_reviewed_subtask_inputs.py, whose fixtures script an agent model's drafts.
"""
from __future__ import annotations

import pytest

from fastworkflow.agent.split_merge import JoinedSubtask
from fastworkflow.core import waiting
from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine.workflow_execution_context import NOT_RUN_ARTIFACT
from fastworkflow.observability import tracing
from fastworkflow.review import review_proposals
from fastworkflow._workflows.plan_metadata_extraction import resolution
from fastworkflow.review import review_engine
from tests import span_tree
from tests.conftest import script_matcher
from tests.test_approval_binding import annotated_library, todo  # noqa: F401
from tests.test_parameter_loop import (  # noqa: F401 - the no-agent context and its helpers
    ABOUT_DUNE, ABOUT_EMMA, A_NOTE, BOOK_PLAN, DUNE_RAN, EMMA_RAN, HOST, MEMBER, NOTE, NOTE_PLAN, NOTE_RAN,
    _lookups, _offline, _reply, _request, _single_note_part, no_agent)
from tests.test_round1_gate import gated  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

OPEN_MEMBER = "Library/open_member"
WHO_WROTE_IT = "who wrote that book and how many copies do we have"
OPEN_A_MEMBER = "open a member's record"
JOKE = "tell me a joke"


def _artifacts(out) -> dict:
    return out.command_outputs[-1].command_response.artifacts


def _kind(out) -> str:
    artifacts = _artifacts(out)
    return artifacts.get("question_kind") or ("review" if "review" in artifacts else "")


def _fields(out, step: int) -> dict[str, str]:
    item = _artifacts(out)["review"]["items"][step - 1]
    return {field["name"]: field["state"] for field in item["fields"]}


def _matched(monkeypatch, answers: dict):
    """The remote decision model's answer for each part text (None for one it has no answer for)."""
    return script_matcher(monkeypatch, lambda text: answers.get(text))


# ---- 1, 2: a reviewed turn's review comes first ------------------------------------------------------------------------

def test_two_bound_parts_with_missing_values_open_the_review_first(no_agent, monkeypatch):
    _matched(monkeypatch, {A_NOTE: {NOTE_PLAN: 0.9, "none": 0.0}, WHO_WROTE_IT: {BOOK_PLAN: 0.9, "none": 0.0}})
    no_agent.parts = [A_NOTE, WHO_WROTE_IT]

    out = no_agent.ctx.process_turn(f"{A_NOTE}; {WHO_WROTE_IT}", approval_surface=HOST)

    assert out.status is TurnStatus.AWAITING_USER and _kind(out) == "review", out.answer
    assert no_agent.ctx._waiting.kind == waiting.KIND_REVIEW and no_agent.ctx._plan_resolution is None
    assert _fields(out, 1) == {"member": "missing", "text": "missing"} and _fields(out, 2) == {"title": "missing"}
    assert [item["blocking"] for item in _artifacts(out)["review"]["items"]] == [True, True]
    assert "Sub-tasks:" in out.answer and _lookups(no_agent) == []


def test_a_lone_candidate_with_a_missing_value_is_reviewed_first(no_agent, monkeypatch):
    """One candidate is bound as drafted and the turn's review confirms it (nobody chose it), so its values are shown in
    the review, not asked first."""
    _matched(monkeypatch, {A_NOTE: {NOTE_PLAN: 0.45, "none": 0.0}})
    no_agent.parts = [A_NOTE]

    out = no_agent.ctx.process_turn(A_NOTE, approval_surface=HOST)

    assert _kind(out) == "review", out.answer
    assert _fields(out, 1) == {"member": "missing", "text": "missing"}
    done = _reply(no_agent, f"change 1: member={MEMBER}; change 1: text={NOTE}")
    assert _kind(done) == "review" and not _artifacts(done)["review"]["items"][0]["blocking"]
    assert _reply(no_agent, "yes").status is TurnStatus.COMPLETED and _lookups(no_agent) == [NOTE_RAN]


def test_with_no_agent_model_an_execution_steps_missing_value_is_shown_in_the_review_and_blocks(no_agent, monkeypatch):
    _matched(monkeypatch, {ABOUT_EMMA: {BOOK_PLAN: 0.9, "none": 0.0}, OPEN_A_MEMBER: {OPEN_MEMBER: 0.9, "none": 0.0}})
    no_agent.parts = [ABOUT_EMMA, OPEN_A_MEMBER]

    out = no_agent.ctx.process_turn(f"{ABOUT_EMMA}; {OPEN_A_MEMBER}", approval_surface=HOST)

    assert _kind(out) == "review", out.answer
    item = _artifacts(out)["review"]["items"][1]
    assert item["command"] == OPEN_MEMBER and item["blocking"] is True
    assert _fields(out, 2)["member_uid"] == "missing"
    refused = _reply(no_agent, "yes")
    assert _kind(refused) == "review" and f"Step 2 (runs {OPEN_MEMBER}): member_uid is missing." in refused.answer
    assert _lookups(no_agent) == []


def test_the_spans_record_two_steps_with_open_values_in_the_review_and_a_refused_accept(no_agent, monkeypatch):
    """bd fix-tlny.9: ``fw.resolve`` counts the bound steps the review shows with an open value and no value question;
    each ``fw.resolve.part`` says its values are in the review; the refused accept is a ``fw.review.reply`` with reason
    ``values missing``, read as refused."""
    _matched(monkeypatch, {A_NOTE: {NOTE_PLAN: 0.9, "none": 0.0}, WHO_WROTE_IT: {BOOK_PLAN: 0.9, "none": 0.0}})
    no_agent.parts = [A_NOTE, WHO_WROTE_IT]
    out = no_agent.ctx.process_turn(f"{A_NOTE}; {WHO_WROTE_IT}", approval_surface=HOST)
    assert _kind(out) == "review", out.answer

    (stage,) = span_tree.named(no_agent.sink, tracing.SPAN_RESOLVE)
    assert stage.attributes["values_in_review"] == 2 and stage.attributes["values_asked"] == 0
    assert stage.attributes["asked"] == 0
    parts = {span.attributes["part"]: span.attributes for span in span_tree.named(no_agent.sink,
                                                                                    tracing.SPAN_RESOLVE_PART)}
    assert {number: facts["values"] for number, facts in parts.items()} == {1: "in_review", 2: "in_review"}

    refused = _reply(no_agent, "yes")
    assert _kind(refused) == "review" and _lookups(no_agent) == []
    reply = span_tree.named(no_agent.sink, tracing.SPAN_REVIEW_REPLY)[-1]
    assert reply.attributes["reason"] == review_engine.VALUES_MISSING_REASON
    assert reply.attributes["read_as"] == "refused"


def test_an_unreviewed_single_part_records_its_value_question_on_the_spans(no_agent):
    """bd fix-tlny.9: the gate's fast-path part is not reviewed and its values are asked before the run: ``fw.resolve``
    counts that question in ``values_asked`` (``asked`` counts which-command questions only) and the part's
    ``fw.resolve.part`` says ``asked``."""
    _single_note_part(no_agent)
    done = _reply(no_agent, f"member: {MEMBER}\ntext: {NOTE}")
    assert done.status is TurnStatus.COMPLETED, done.answer

    (stage,) = span_tree.named(no_agent.sink, tracing.SPAN_RESOLVE)
    assert stage.attributes["values_asked"] == 1 and stage.attributes["values_in_review"] == 0
    assert stage.attributes["asked"] == 0
    (part,) = span_tree.named(no_agent.sink, tracing.SPAN_RESOLVE_PART)
    assert part.attributes["values"] == "asked" and part.attributes["fast_path"] is True
    assert not span_tree.named(no_agent.sink, tracing.SPAN_REVIEW)


# ---- 3, 5: a turn that is not reviewed asks its values, after every which-command question ------------------------------

def test_a_part_picked_after_another_was_cancelled_is_asked_its_values_and_not_reviewed(no_agent, monkeypatch):
    """Two parts, each an ambiguity. Part 1 is cancelled at its which-command question, part 2 picked: the one part left
    was chosen, so the turn is not reviewed, and its values are asked after the which-command questions."""
    _matched(monkeypatch, {JOKE: {OPEN_MEMBER: 0.45, BOOK_PLAN: 0.4, "none": 0.0},
                           A_NOTE: {NOTE_PLAN: 0.45, BOOK_PLAN: 0.4, "none": 0.0}})
    no_agent.parts = [JOKE, A_NOTE]

    first = no_agent.ctx.process_turn(f"{JOKE}; {A_NOTE}", approval_surface=HOST)
    assert _kind(first) == "plan_choice" and _artifacts(first)["plan_choice"]["sub_task"] == 1
    second = _reply(no_agent, "cancel")
    assert _kind(second) == "plan_choice" and _artifacts(second)["plan_choice"]["sub_task"] == 2
    asked = _reply(no_agent, "note_member")

    assert _kind(asked) == "planning_parameter" and _request(asked)["missing"] == ["member", "text"], asked.answer
    record = no_agent.ctx._plan_resolution
    assert record.reviewed is False and record.values_asked == 1
    done = _reply(no_agent, f"member: {MEMBER}\ntext: {NOTE}")
    assert done.status is TurnStatus.COMPLETED, done.answer
    assert no_agent.ctx._turn_subtask_review == "fast_path" and _lookups(no_agent) == [NOTE_RAN]


def test_a_pinned_plan_is_decided_not_reviewed_up_front_and_asks_its_values(no_agent):
    asked = no_agent.ctx.process_turn(A_NOTE, use_plan=NOTE_PLAN, approval_surface=HOST)

    assert _kind(asked) == "planning_parameter" and _request(asked)["confirm"] is True
    record = no_agent.ctx._plan_resolution
    assert record.reviewed is False and record.values_asked == 1
    done = _reply(no_agent, f"member: {MEMBER}\ntext: {NOTE}")
    assert done.status is TurnStatus.COMPLETED and no_agent.ctx._turn_subtask_review == "not_reviewed"


# ---- the decision ------------------------------------------------------------------------------------------------------

def _two_parts(no_agent, *, chosen=False, dropped=False, pinned=None):
    plan = review_proposals.SubTaskProposal(items=[
        review_proposals.SubTask(goal=A_NOTE, means=review_proposals.Means(kind="planning", name=NOTE_PLAN)),
        review_proposals.SubTask(goal=JOKE)])
    parts = [{"text": A_NOTE, "state": "open", "chosen": chosen},
             {"text": JOKE, "state": "dropped" if dropped else "open", "chosen": False}]
    return resolution.PlanResolution(parts=parts, pinned=pinned), plan


@pytest.mark.parametrize("case, no_agent_model, can_review, expected", [
    ("two parts", False, True, True),
    ("two parts", True, True, True),
    ("nobody to review", False, False, False),
    ("pinned", False, True, False),
    ("one part left, chosen", False, True, False),
    ("one part left, not chosen", False, True, True),
])
def test_will_review_is_the_test_the_turn_decides_with(no_agent, case, no_agent_model, can_review, expected):
    record, plan = _two_parts(no_agent, chosen="chosen" in case and "not" not in case, dropped="left" in case,
                              pinned=NOTE_PLAN if case == "pinned" else None)
    turn = resolution.Turn(workflow=no_agent.wf, no_agent=no_agent_model, can_ask=True, port=waiting.Holder(),
                           can_review=can_review)
    assert resolution.will_review(record, plan, turn) is expected


def test_with_no_agent_model_a_turn_of_ad_hoc_parts_is_not_reviewed(no_agent):
    record = resolution.PlanResolution(parts=[{"text": JOKE, "state": "open", "chosen": False}])
    plan = review_proposals.SubTaskProposal(items=[review_proposals.SubTask(goal=JOKE)])
    for no_agent_model, expected in ((True, False), (False, True)):
        turn = resolution.Turn(workflow=no_agent.wf, no_agent=no_agent_model, can_ask=True, port=waiting.Holder(),
                               can_review=True)
        assert resolution.will_review(record, plan, turn) is expected


def test_a_reviewed_resolution_puts_no_question_and_checks_each_open_step(no_agent):
    """``step`` on a turn that will be reviewed: no question, every part resolved, and the open step carries the facts
    the review reads (``rechecked``)."""
    plan = review_proposals.SubTaskProposal(items=[
        review_proposals.SubTask(goal=A_NOTE, means=review_proposals.Means(kind="planning", name=NOTE_PLAN),
                                 drafted_means=NOTE_PLAN),
        review_proposals.SubTask(goal=JOKE)])
    record = resolution.PlanResolution(parts=[
        {"text": A_NOTE, "outcome": "match", "ambiguous": [], "planning_scores": {}, "state": "open", "chosen": False},
        {"text": JOKE, "outcome": "none", "ambiguous": [], "planning_scores": {}, "state": "open", "chosen": False}])
    turn = resolution.Turn(workflow=no_agent.wf, no_agent=False, can_ask=True, port=waiting.Holder(), can_review=True)

    plan, question = resolution.step(record, plan, turn)

    assert question is None and turn.port.get() is None
    assert record.reviewed is True and record.values_asked == 0
    assert [part["state"] for part in record.parts] == ["resolved", "resolved"]
    assert plan.items[0].check_missing == ["member", "text"]
    assert review_proposals.blocks(plan.items[0], no_agent=False)


# ---- joined parts over the cap: a leaf with open values goes to the agent ------------------------------------------------

def _joined(no_agent, monkeypatch):
    """A joined item of two parts: the Emma part (its title is in its text) and the note part (no member, no text). The
    joined item itself is matched to book_by_title (its title, Emma, is in its text), so nothing about it is open."""
    joined = JoinedSubtask(f"{ABOUT_EMMA}. {A_NOTE}", (ABOUT_EMMA, A_NOTE))
    _matched(monkeypatch, {ABOUT_EMMA: {BOOK_PLAN: 0.9, "none": 0.0}, A_NOTE: {NOTE_PLAN: 0.9, "none": 0.0},
                           ABOUT_DUNE: {BOOK_PLAN: 0.9, "none": 0.0}, str(joined): {BOOK_PLAN: 0.9, "none": 0.0}})
    return joined


@pytest.mark.parametrize("no_agent_model", [True, False])
def test_a_joined_items_leaf_with_open_values_is_handed_to_the_agent(no_agent, monkeypatch, no_agent_model):
    joined = _joined(no_agent, monkeypatch)
    draft = review_proposals.draft_round1_proposal(no_agent.wf, [joined, ABOUT_DUNE])
    assert draft.items[0].parts

    goals, plan = review_proposals.expand_joined_parts(
        no_agent.wf, [item.goal for item in draft.items], draft, no_agent=no_agent_model)

    assert goals == [ABOUT_EMMA, A_NOTE, ABOUT_DUNE]
    emma, note, dune = plan.items
    assert (emma.means.kind, emma.means.name, emma.handed_from) == ("planning", BOOK_PLAN, "")
    assert (note.means.kind, note.handed_from, note.inputs) == ("from_scratch", f"planning:{NOTE_PLAN}", [])
    assert (dune.means.kind, dune.means.name) == ("planning", BOOK_PLAN)
    # without the run's mode nothing is handed (the expansion as it was)
    _, unchanged = review_proposals.expand_joined_parts(no_agent.wf, [item.goal for item in draft.items], draft)
    assert unchanged.items[1].means.name == NOTE_PLAN


def test_an_accepted_joined_item_runs_its_complete_leaf_and_asks_nothing_about_the_open_one(no_agent, monkeypatch):
    joined = _joined(no_agent, monkeypatch)
    no_agent.parts = [joined, ABOUT_DUNE]
    out = no_agent.ctx.process_turn(f"{joined}; {ABOUT_DUNE}", approval_surface=HOST)
    assert _kind(out) == "review", out.answer

    done = _reply(no_agent, "yes")

    # No question: the Emma leaf and the Dune part ran; the note leaf went to the agent (with no agent model it is not
    # run here and comes back as a not-run entry).
    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _lookups(no_agent) == [EMMA_RAN, DUNE_RAN]
    assert [entry for entry in _artifacts(done).get(NOT_RUN_ARTIFACT, []) if entry.get("request") == A_NOTE]
    assert no_agent.ctx._turn_subtask_plan.items[1].handed_from == f"planning:{NOTE_PLAN}"


def test_a_joined_items_leaf_handed_to_the_agent_is_recorded_on_its_run_part(no_agent, monkeypatch):
    """bd fix-tlny.9 (review addendum): the leaf a joined item hands to the agent for its open values is counted on its
    ``fw.run.part`` (``handed_from``); the leaves that ran their command carry none."""
    joined = _joined(no_agent, monkeypatch)
    no_agent.parts = [joined, ABOUT_DUNE]
    out = no_agent.ctx.process_turn(f"{joined}; {ABOUT_DUNE}", approval_surface=HOST)
    assert _kind(out) == "review", out.answer

    done = _reply(no_agent, "yes")

    assert done.status is TurnStatus.COMPLETED, done.answer
    ran = {span.attributes["part"]: span.attributes for span in span_tree.named(no_agent.sink, tracing.SPAN_RUN_PART)}
    assert {number: facts["handed_from"] for number, facts in ran.items()} == {
        1: None, 2: f"planning:{NOTE_PLAN}", 3: None}, ran
    (review,) = span_tree.named(no_agent.sink, tracing.SPAN_REVIEW)
    assert review.attributes["handed_to_agent"] == 0 and review.attributes["as_written"] is False
