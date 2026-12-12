"""The review's editable starting plan for each step that goes to the agent (bd fix-5puk: the review, and the run).

A step the agent works out (no command matched, handed to the agent, or the request kept whole) gets the planner's text
plan when the review opens or after an edit that changed it, shown under the step; ``starting plan N: <steps>`` (alias
``change N: starting_plan=<steps>``) replaces it, read in code before every other reader. Part 1 is the predicate and
the reply forms on hand-built proposals, part 2 the plans' bookkeeping, part 3 whole reviews in agent mode, part 4
no-agent mode, part 5 the run: the plan the review showed is the run's plan, with no planner call (owner decision D1),
the finish check reads it (D3), and no-agent mode returns it as the suggested plan (D2).

Real components, no mocks. The seams scripted are the neighbouring review tests': the planner's boundary
(``workflow_agent.build_query_with_next_steps``, recorded here), the remote decision model's answer and the plan head's
recorded answers (a reply that reached the head unrecorded would fail loudly). Where a test asserts the ``fw.plan``
spans, the real planner runs on a scripted ``DummyLM``.
"""
from __future__ import annotations

import json
import logging

import pytest

from dspy.utils import DummyLM

from fastworkflow.agent import workflow_agent
from fastworkflow.agent.workflow_agent import next_steps_query
from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine.workflow_execution_context import closest_hint_text
from fastworkflow.observability import tracing
from fastworkflow.review import review_engine as re_
from fastworkflow.review.review_engine import Change, ProposalReplyPolicy, Verdict, apply_edits, prompt_for, reply_forms
from fastworkflow.review.review_proposals import (
    PLAN_AFTER_STEP_LINE, STARTING_PLAN_LINE, STARTING_PLAN_YOURS_LINE, SUGGESTED_PLAN_LINE, Means, SubTask,
    SubTaskInput, SubTaskProposal, _fingerprint, normalised_plan, starting_plan_key, starting_plan_offered,
    starting_plan_refusal, with_starting_plans)

from tests import span_tree
from tests.conftest import script_matcher
from tests.test_approval_binding import annotated_library, no_live_model, todo  # noqa: F401
from tests.test_step_command_ambiguity import BY_TITLE, _items  # noqa: F401
from tests.test_plan_reply_policy import _open_review_two_step, _wire_plan  # noqa: F401
from tests.helpers_round1_gate import EMMA, JOKE, gated, no_draft_extraction, remote_decides_emma_and_joke  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

# The steps are bound to the library's execution commands.
pytestmark = [pytest.mark.usefixtures("initialized_fastworkflow")]

#: The real planner entry point, kept before the agent context's fixture stubs it.
_REAL_PLANNER = workflow_agent.build_query_with_next_steps

PLAN = "1. Find a joke about cats.\n2. Tell it to Ann."
OTHER_PLAN = "1. Find two jokes.\n2. Tell both."


def _never_read(text, proposal):
    raise AssertionError(f"a model reader was asked about {text!r}")


def _plan() -> SubTaskProposal:
    """Step 1 bound, step 2 ad hoc from the start, step 3 ad hoc and reading step 1's output."""
    return SubTaskProposal(items=[
        SubTask(goal="who wrote Emma", means=Means(kind="plain", name=BY_TITLE)),
        SubTask(goal="tell a joke", closest=["Library/find_member"]),
        SubTask(goal="tell the author a joke", inputs=[SubTaskInput(name="author", from_subtask=1)]),
    ])


# ----------------------------------------------------------------------
# Part 1: when a starting plan is offered, and the reply forms
# ----------------------------------------------------------------------


def test_offered_on_a_step_that_goes_to_the_agent_and_not_on_bound_linked_or_joined_ones():
    bound, ad_hoc, linked = _plan().items
    assert [starting_plan_offered(item) for item in (bound, ad_hoc, linked)] == [False, True, False]
    assert starting_plan_offered(SubTask(goal="g", handed_from=f"plain:{BY_TITLE}"))
    assert starting_plan_offered(SubTask(goal="the whole request", as_written=True))
    assert starting_plan_refusal(1, bound) == (f'Step 1 runs {BY_TITLE}, so it has no starting plan. '
                                               'Reply "agent 1" first.')
    assert starting_plan_refusal(3, linked) == ("Step 3 has no starting plan yet: its starting plan is made when it "
                                                "runs, after step 1.")
    joined = SubTask(goal="a and b", parts=["a", "b"])
    joined = joined.model_copy(update={"parts_fingerprint": _fingerprint(joined)})
    assert not starting_plan_offered(joined) and "joins several requests" in starting_plan_refusal(2, joined)
    # a joined item the review changed runs as the one job it reads: it is offered one
    assert starting_plan_offered(joined.model_copy(update={"goal": "a, then b"}))


@pytest.mark.parametrize("reply, plan", [
    ("starting plan 2: find a joke; tell it", "1. find a joke\n2. tell it"),
    ("starting plan 2: 1. find a joke 2. tell it", "1. find a joke\n2. tell it"),
    ("starting plan 2: 1) find a joke 2) tell it", "1) find a joke\n2) tell it"),
    ("starting plan 2:\n1. find a joke\n2. tell it; then stop", "1. find a joke\n2. tell it; then stop"),
    ("starting plan 2: find a joke", "1. find a joke"),
    ("Starting Plan 2 : find a joke", "1. find a joke"),
    ("change 2: starting_plan=find a joke; tell it", "1. find a joke\n2. tell it"),
    ("yes, starting plan 2: find a joke", "1. find a joke"),
])
def test_the_forms_are_read_in_code_and_normalised_one_line_per_step(reply, plan):
    decision = ProposalReplyPolicy(_never_read).decide(_plan(), reply)
    assert decision.verdict is Verdict.EDIT and decision.edits[-1].field == "starting_plan"
    assert apply_edits(_plan(), list(decision.edits)).items[1].user_plan == plan


@pytest.mark.parametrize("plan_text", [
    "say yes to the user", "drop 1 of the jokes; tell the rest", "use the agent for step 1", "don't split",
    "step 1: use the agent", "no", "agent 1", "change 1: goal=x",
])
def test_plan_text_that_reads_like_another_form_stays_plan_text(plan_text):
    decision = ProposalReplyPolicy(_never_read).decide(_plan(), f"starting plan 2: {plan_text}")
    assert decision.verdict is Verdict.EDIT
    assert decision.edits == (Change(index=2, field="starting_plan", value=plan_text),)


def test_a_later_form_at_a_line_start_or_after_a_semicolon_starts_another_form():
    plan = SubTaskProposal(items=[SubTask(goal="one"), SubTask(goal="two")])
    decision = ProposalReplyPolicy(_never_read).decide(plan, "starting plan 1: a; b\nstarting plan 2: c; starting plan 1x")
    assert decision.verdict is Verdict.EDIT
    assert decision.edits == (Change(index=1, field="starting_plan", value="a; b"),
                              Change(index=2, field="starting_plan", value="c; starting plan 1x"))


def test_a_hand_over_and_the_plan_of_that_step_in_one_reply():
    decision = ProposalReplyPolicy(_never_read).decide(_plan(), "agent 1; starting plan 1: look the title up")
    assert decision.edits == (Change(index=1, field="means", value="from_scratch"),
                              Change(index=1, field="starting_plan", value="look the title up"))
    edited = apply_edits(_plan(), list(decision.edits))
    assert edited.items[0].handed_from == f"plain:{BY_TITLE}" and edited.items[0].user_plan == "1. look the title up"


def test_the_typed_edits_before_the_first_form_are_read_and_an_unreadable_one_refuses_the_reply():
    decision = ProposalReplyPolicy(_never_read).decide(_plan(), "change 2: goal=tell two jokes; starting plan 2: go")
    assert decision.edits == (Change(index=2, field="goal", value="tell two jokes"),
                              Change(index=2, field="starting_plan", value="go"))
    refused = ProposalReplyPolicy(_never_read).decide(_plan(), "please do this; starting plan 2: go")
    assert refused.verdict is Verdict.REFUSE and "please do this" in refused.message


@pytest.mark.parametrize("reply, message", [
    ("starting plan 1: look it up", f'Step 1 runs {BY_TITLE}, so it has no starting plan. Reply "agent 1" first.'),
    ("starting plan 3: tell it", "Step 3 has no starting plan yet: its starting plan is made when it runs, after step 1."),
    ("starting plan 2:", 'The starting plan for step 2 is empty. Give its steps, or reply "starting plan 2: reset" to '
                         "restore the planner's."),
    ("starting plan 2: ;", 'The starting plan for step 2 is empty. Give its steps, or reply "starting plan 2: reset" to '
                           "restore the planner's."),
    ("starting plan 9: x", "There are only 3 steps."),
    ("drop 2; starting plan 2: x", "Item 2 is named by more than one edit."),
])
def test_the_refusals(reply, message):
    decision = ProposalReplyPolicy(_never_read).decide(_plan(), reply)
    assert decision.verdict is Verdict.REFUSE and decision.message == message


def test_reset_drops_the_users_plan_and_a_plan_is_no_value_of_a_handed_step():
    handed = apply_edits(_plan(), [Change(index=1, field="means", value="from_scratch")])
    mine = apply_edits(handed, [Change(index=1, field="starting_plan", value="look it up")])
    assert mine.items[0].user_plan == "1. look it up"
    assert apply_edits(mine, [Change(index=1, field="starting_plan", value="reset")]).items[0].user_plan == ""


# ----------------------------------------------------------------------
# Part 2: the plans' bookkeeping (``with_starting_plans``)
# ----------------------------------------------------------------------


class _Planner:
    """The review's planner hook, counted: the plan it makes names the goal it planned."""

    def __init__(self):
        self.goals: list[str] = []

    def __call__(self, item):
        self.goals.append(item.goal)
        return f"1. plan for {item.goal}"


def test_only_offered_steps_whose_key_changed_are_planned():
    make = _Planner()
    planned = with_starting_plans(_plan(), make)
    assert make.goals == ["tell a joke"]
    assert planned.items[1].planner_plan == "1. plan for tell a joke"
    assert planned.items[1].plan_key == starting_plan_key(planned.items[1])
    assert with_starting_plans(planned, make) is planned and make.goals == ["tell a joke"]


def test_a_goal_edit_in_a_later_reply_drops_the_users_plan_and_plans_again():
    make = _Planner()
    planned = with_starting_plans(_plan(), make)
    mine = with_starting_plans(apply_edits(planned, [Change(index=2, field="starting_plan", value="my way")]), make)
    assert mine.items[1].user_plan == "1. my way" and make.goals == ["tell a joke"]       # the key did not move
    later = with_starting_plans(apply_edits(mine, [Change(index=2, field="goal", value="tell two jokes")]), make)
    assert later.items[1].user_plan == "" and later.items[1].planner_plan == "1. plan for tell two jokes"
    for field, value in (("outcome", "Ann laughs"), ("inputs", "topic=cats")):
        again = with_starting_plans(apply_edits(later, [Change(index=2, field=field, value=value)]), make)
        assert again.items[1].plan_key != later.items[1].plan_key
    assert make.goals == ["tell a joke", "tell two jokes", "tell two jokes", "tell two jokes"]


def test_a_goal_and_a_plan_in_the_same_reply_keep_the_users_plan():
    make = _Planner()
    planned = with_starting_plans(_plan(), make)
    both = apply_edits(planned, [Change(index=2, field="goal", value="tell two jokes"),
                                 Change(index=2, field="starting_plan", value="my way")])
    after = with_starting_plans(both, make)
    assert after.items[1].user_plan == "1. my way" and after.items[1].plan_key == starting_plan_key(after.items[1])
    assert after.items[1].planner_plan == "1. plan for tell two jokes"         # what a reset restores, made for the goal


def test_binding_a_command_again_clears_the_plan_and_handing_over_plans_without_a_template():
    make = _Planner()
    planned = with_starting_plans(_plan(), make)
    bound = apply_edits(planned, [Change(index=2, field="means", value=f"plain:{BY_TITLE}")])
    assert (bound.items[1].planner_plan, bound.items[1].user_plan, bound.items[1].plan_key) == ("", "", "")
    assert not {"planner_plan", "user_plan", "plan_key"} & set(bound.items[1].model_dump())
    handed = with_starting_plans(apply_edits(planned, [Change(index=1, field="means", value="from_scratch")]), make)
    # step 1 handed over is planned; step 3's link to it is cleared (it has no output to take), so step 3 now reads no
    # earlier step and is offered a plan too
    assert make.goals == ["tell a joke", "who wrote Emma", "tell the author a joke"] and handed.items[0].planner_plan
    assert handed.items[2].inputs == [] and handed.items[2].planner_plan


def test_a_review_with_no_ad_hoc_step_keeps_its_binding_and_fingerprint():
    bound = SubTaskProposal(items=[SubTask(goal="who wrote Emma", means=Means(kind="plain", name=BY_TITLE))])
    before = bound.binding()

    def never(item):
        raise AssertionError("a bound step was planned")

    assert with_starting_plans(bound, never) is bound
    assert bound.binding() == before and re_.fingerprint(bound.binding()) == re_.fingerprint(before)
    assert not {"planner_plan", "user_plan", "plan_key"} & set(before["items"][0])
    # a plan is part of the binding of the step it is made for, so of the fingerprint
    planned = with_starting_plans(_plan(), _Planner())
    assert planned.binding()["items"][1]["planner_plan"] == "1. plan for tell a joke"
    assert planned.fingerprint() != _plan().fingerprint()


def test_the_review_shows_the_plan_in_full_and_who_wrote_it():
    planned = with_starting_plans(_plan(), lambda item: PLAN)
    text = prompt_for(planned)
    assert ("2. tell a joke\n   No command matched; the agent will work this out. Closest: find member (Library/find_member).\n   "
            + STARTING_PLAN_LINE.format(index=2) + "\n      1. Find a joke about cats.\n      2. Tell it to Ann.") in text
    assert ("3. tell the author a joke (author: from sub-task 1)\n   No command matched; the agent will work this out."
            "\n   " + PLAN_AFTER_STEP_LINE.format(step=1)) in text
    assert reply_forms(text, planned)[-1] == re_.STARTING_PLAN_FORM
    mine = apply_edits(planned, [Change(index=2, field="starting_plan", value="my way")])
    assert STARTING_PLAN_YOURS_LINE.format(index=2) + "\n      1. my way" in prompt_for(mine)
    # no plan, no line; and no reply form
    empty = with_starting_plans(_plan(), lambda item: "")
    assert "Starting plan" not in prompt_for(empty)
    assert "starting_plan" not in {form["kind"] for form in reply_forms(prompt_for(empty), empty)}
    # no agent model: the plan is a suggestion that is not run here
    assert SUGGESTED_PLAN_LINE + "\n      1. Find a joke about cats." in prompt_for(planned, no_agent=True)
    assert PLAN_AFTER_STEP_LINE.format(step=1) not in prompt_for(planned, no_agent=True)


def test_the_payload_of_a_step_that_reads_an_earlier_step_carries_only_the_reviews_line_as_note():
    """Stage 4 (the chat card): a step that goes to the agent and reads an earlier step's output shows the review's line
    about it with no box, so the payload carries that line as ``note`` and nothing to edit; with no agent model the text
    shows no such line, and the payload carries none."""
    from fastworkflow.engine.prompt_payloads import _starting_plan_data

    bound, ad_hoc, linked = with_starting_plans(_plan(), lambda item: PLAN).items
    assert _starting_plan_data(linked, no_agent=False) == {
        "text": "", "by": "", "editable": False, "note": PLAN_AFTER_STEP_LINE.format(step=1)}
    assert _starting_plan_data(linked, no_agent=True) == {}
    assert _starting_plan_data(bound, no_agent=False) == {}
    assert _starting_plan_data(ad_hoc, no_agent=False)["text"] == PLAN
    # an offered step the planner made no plan for shows nothing
    assert _starting_plan_data(with_starting_plans(_plan(), lambda item: "").items[1], no_agent=False) == {}


def test_normalising():
    assert normalised_plan("  a ;  ; b; ") == "1. a\n2. b"
    assert normalised_plan("- a\n- b") == "- a\n- b"
    assert normalised_plan("find 2. editions") == "1. find 2. editions"
    assert normalised_plan(" ") == ""


# ----------------------------------------------------------------------
# Part 3: whole reviews, agent mode
# ----------------------------------------------------------------------


@pytest.fixture
def review_planner(monkeypatch):
    """The planner's boundary, recorded: the review's plans (``plan_trigger="review"``) are ``PLAN`` for the joke, and a
    goal about two jokes gets ``OTHER_PLAN``; a plan the run asks for is empty. A re-plan records the agent's inputs it
    plans from (``planner_view``)."""
    calls = _Calls()

    def fake(user_query, session, with_agent_inputs_and_trajectory=False, planner_lm=None, **kwargs):
        call = {"query": user_query, "replan": bool(with_agent_inputs_and_trajectory), **kwargs}
        calls.append(call)
        if with_agent_inputs_and_trajectory:
            call["agent_inputs"] = dict(session.workflow_tool_agent.planner_view()[0])
            return user_query
        plan = ""
        if kwargs.get("plan_trigger") == "review":
            plan = OTHER_PLAN if "two jokes" in user_query else PLAN if "joke" in user_query else "1. Look it up."
        session._initial_plan_text = plan
        return user_query

    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps", fake)
    return calls


class _Calls(list):
    """The planner calls recorded, in order."""

    def review(self) -> list[dict]:
        """The review's own plans (``plan_trigger="review"``)."""
        return [call for call in self if call.get("plan_trigger") == "review"]

    def run(self) -> list[dict]:
        """The runs' first plans: not the review's, not a re-plan."""
        return [call for call in self if call.get("plan_trigger") != "review" and not call["replan"]]

    def replans(self) -> list[dict]:
        return [call for call in self if call["replan"]]


def _review_items(out) -> list[dict]:
    return out.command_outputs[-1].command_response.artifacts["review"]["items"]


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_the_review_opens_with_the_plan_of_its_ad_hoc_step_and_the_payload_carries_it(gated, monkeypatch,
                                                                                      review_planner):
    record = _open_review_two_step(gated, monkeypatch)
    (call,) = review_planner.review()
    assert call["query"] == JOKE and call["planner_user_query"] == JOKE
    first, second = _items(record)
    assert first.planner_plan == "" and second.planner_plan == PLAN and second.plan_key == starting_plan_key(second)
    assert STARTING_PLAN_LINE.format(index=2) + "\n      1. Find a joke about cats." in record.rendering
    # the wire: the raw fields leave the item, which carries starting_plan
    out = gated.ctx.process_turn("starting plan 2: find a joke; tell it")
    items = _review_items(out)
    assert "starting_plan" not in items[0]
    assert items[1]["starting_plan"] == {"text": "1. find a joke\n2. tell it", "by": "you", "editable": True,
                                         "note": "the agent starts here and revises it as it goes"}
    assert not {"planner_plan", "user_plan", "plan_key"} & (set(items[0]) | set(items[1]))
    forms = out.command_outputs[-1].command_response.artifacts["review"]["reply_forms"]
    assert forms[-1] == re_.STARTING_PLAN_FORM
    assert len(review_planner.review()) == 1                 # the key did not move: no new plan


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
@pytest.mark.parametrize("wiring", ["session reader", "plan metadata extraction workflow"])
def test_a_goal_edit_plans_again_and_drops_the_users_plan(wiring, gated, monkeypatch, review_planner):
    record = _open_review_two_step(gated, monkeypatch)
    if wiring == "session reader":
        gated.store.plan_cme = None
        gated.store.plan_workflow = None
    gated.ctx.process_turn("starting plan 2: say yes; drop 1\nuse the agent for step 1")
    assert _items(record)[1].user_plan == "1. say yes; drop 1\n2. use the agent for step 1"
    assert len(_items(record)) == 2 and _items(record)[0].means.name == BY_TITLE
    gated.ctx.process_turn("change 2: goal=tell Ann two jokes about cats")
    second = _items(record)[1]
    assert second.user_plan == "" and second.planner_plan == OTHER_PLAN
    assert [call["query"] for call in review_planner.review()] == [JOKE, "tell Ann two jokes about cats"]


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_a_handed_over_step_is_planned_without_a_template_and_binding_it_again_clears_the_plan(gated, monkeypatch,
                                                                                             review_planner):
    record = _open_review_two_step(gated, monkeypatch)
    gated.ctx.process_turn("agent 1")
    first = _items(record)[0]
    assert first.handed_from == f"plain:{BY_TITLE}" and first.planner_plan == "1. Look it up."
    call = review_planner.review()[-1]
    # the planner is given no plan template and no planning scores
    assert call["query"] == EMMA and call.get("plan_template") is None and call.get("planning_probabilities") is None
    out = gated.ctx.process_turn("starting plan 1: look the title up")
    assert _items(record)[0].user_plan == "1. look the title up"
    assert STARTING_PLAN_YOURS_LINE.format(index=1) in out.answer
    gated.ctx.process_turn(f"step 1: use {BY_TITLE}")
    first = _items(record)[0]
    assert first.means == Means(kind="plain", name=BY_TITLE)
    assert (first.planner_plan, first.user_plan, first.plan_key) == ("", "", "")
    assert len(review_planner.review()) == 2


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_a_failed_planner_call_opens_the_review_with_no_plan(gated, monkeypatch, caplog):
    def failing(user_query, session, **kwargs):
        if kwargs.get("plan_trigger") == "review":
            raise RuntimeError("the planner is down")
        session._initial_plan_text = ""
        return user_query

    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps", failing)
    with caplog.at_level(logging.WARNING):
        record = _open_review_two_step(gated, monkeypatch)
    assert record.state == re_.AWAITING and _items(record)[1].planner_plan == ""
    assert "Starting plan" not in record.rendering
    assert any("starting plan of" in message and "the planner is down" in message for message in caplog.messages)


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_the_stub_planner_makes_no_plan_and_the_review_shows_no_line(gated, monkeypatch):
    """The gated fixture's planner stub sets no plan text: every review test on it keeps its text."""
    record = _open_review_two_step(gated, monkeypatch)
    assert _items(record)[1].planner_plan == "" and "Starting plan" not in record.rendering
    assert "starting_plan" not in {form["kind"] for form in reply_forms(record.rendering, proposal_of_record(record))}


def proposal_of_record(record):
    return re_.proposal_of(record)


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_the_plans_survive_a_save_and_restore_mid_review(gated, monkeypatch, review_planner):
    _open_review_two_step(gated, monkeypatch)
    gated.ctx.process_turn("starting plan 2: my way")
    ctx = gated.ctx
    blob = json.loads(json.dumps(ctx.serialize_state(channel_id="starting-plan"), default=str))
    ctx.apply_serialized_state(blob)
    _wire_plan(gated)
    record = re_.store_for(gated.wf).active()
    second = re_.proposal_of(record).items[1]
    assert (second.planner_plan, second.user_plan) == (PLAN, "1. my way")
    # an edit of the other step does not plan this one again
    out = ctx.process_turn("change 1: goal=who wrote Emma, please")
    assert re_.proposal_of(record).items[1].user_plan == "1. my way" and len(review_planner.review()) == 1
    assert "1. my way" in out.answer


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_dont_split_makes_no_review_time_plan(gated, monkeypatch, review_planner):
    record = _open_review_two_step(gated, monkeypatch)
    opened = len(review_planner.review())
    gated.script.steps = [("finish", {})]
    out = gated.ctx.process_turn("don't split")
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert record.state == re_.CONFIRMED
    (item,) = re_.proposal_of(record).items
    assert item.as_written and (item.planner_plan, item.user_plan, item.plan_key) == ("", "", "")
    assert len(review_planner.review()) == opened


# ----------------------------------------------------------------------
# Part 4: no agent model
# ----------------------------------------------------------------------


def _to_the_review(gated, out, sub_task, surface=None):
    """Every part is resolved before the review: EMMA's command lacks its title, which may be asked for first; the ad
    hoc part *sub_task* is asked which command should run it when no agent model is set (its choices are
    the execution commands), and ``none`` keeps it ad hoc, so the review of the turn opens."""
    from tests.test_no_agent_review import HOST

    artifacts = out.command_outputs[-1].command_response.artifacts
    if artifacts.get("question_kind") == "parameter":
        assert artifacts["parameter_request"]["missing"] == ["title"]
        out = gated.ctx.process_turn("title: Emma", approval_surface=surface or HOST)
        artifacts = out.command_outputs[-1].command_response.artifacts
    if artifacts.get("question_kind") == "command_choice":
        assert artifacts["command_choice"]["sub_task"] == sub_task, artifacts
        out = gated.ctx.process_turn("none", approval_surface=surface or HOST)
        artifacts = out.command_outputs[-1].command_response.artifacts
    assert artifacts.get("question_kind") == "review", artifacts
    items = artifacts["review"]["items"]
    assert items[sub_task - 1]["means"]["kind"] == "from_scratch", items
    return out


@pytest.mark.usefixtures("no_agent_model", "no_planner_key")
def test_with_no_agent_model_one_plan_per_ad_hoc_step_is_shown_and_plan_preview_equals_it(gated, monkeypatch,
                                                                                         review_planner):
    from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext
    from tests.test_no_agent_review import HOST
    from tests.helpers_round1_gate import _split_into

    def never(self):
        raise AssertionError("the agent LM was built in no-agent mode")

    monkeypatch.setattr(WorkflowExecutionContext, "_agent_dspy_context", never)
    script_matcher(monkeypatch, {EMMA: {"Library/book_by_title": 0.9, "none": 0.0}})
    _split_into(monkeypatch, [EMMA, JOKE])
    out = _to_the_review(gated, gated.ctx.process_turn(f"{EMMA} and {JOKE}", approval_surface=HOST), 2)
    assert out.status is TurnStatus.AWAITING_USER
    assert [call["query"] for call in review_planner.review()] == [JOKE]
    items = _review_items(out)
    assert items[1]["starting_plan"]["text"] == PLAN == items[1]["plan_preview"]
    assert items[1]["starting_plan"]["note"] == "not run here" and "plan_preview" not in items[0]
    assert SUGGESTED_PLAN_LINE + "\n      1. Find a joke about cats." in out.answer


@pytest.mark.usefixtures("no_agent_model", "no_planner_key")
def test_with_no_agent_model_the_not_run_entry_suggests_the_plan_the_review_showed(gated, monkeypatch, review_planner):
    """D2: the step is not run here, and its ``suggested_plan`` is the plan the review showed (``plan_preview``), the
    user's when they edited it, with one planner call for the step, made for the review."""
    from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext
    from tests.test_no_agent_review import HOST, NOT_RUN_ARTIFACT, _reply, _token
    from tests.helpers_round1_gate import _split_into

    def never(self):
        raise AssertionError("the agent LM was built in no-agent mode")

    monkeypatch.setattr(WorkflowExecutionContext, "_agent_dspy_context", never)
    script_matcher(monkeypatch, {EMMA: {"Library/book_by_title": 0.9, "none": 0.0}})
    _split_into(monkeypatch, [EMMA, JOKE])
    _to_the_review(gated, gated.ctx.process_turn(f"{EMMA} and {JOKE}", approval_surface=HOST), 2)
    token = _token(gated)
    shown = _review_items(_reply(gated, "drop 1", token))
    assert shown[0]["plan_preview"] == PLAN

    out = _reply(gated, "yes", token)

    assert out.status is TurnStatus.COMPLETED, out.answer
    (stop,) = out.command_outputs[-1].command_response.artifacts[NOT_RUN_ARTIFACT]
    assert stop["means"] == "from_scratch" and stop["suggested_plan"] == PLAN
    assert [call["query"] for call in review_planner] == [JOKE]          # the review's call; none at the run

    # The user's plan, edited in the review, is the one returned.
    _split_into(monkeypatch, [EMMA, JOKE])
    _to_the_review(gated, gated.ctx.process_turn(f"{EMMA} and {JOKE}", approval_surface=HOST), 2)
    token = _token(gated)
    _reply(gated, "drop 1", token)
    shown = _review_items(_reply(gated, "starting plan 1: ask Ann; tell the joke", token))
    assert shown[0]["plan_preview"] == "1. ask Ann\n2. tell the joke" == shown[0]["starting_plan"]["text"]

    out = _reply(gated, "yes", token)

    (stop,) = out.command_outputs[-1].command_response.artifacts[NOT_RUN_ARTIFACT]
    assert stop["suggested_plan"] == "1. ask Ann\n2. tell the joke"
    assert [call["query"] for call in review_planner] == [JOKE, JOKE]


# ----------------------------------------------------------------------
# Part 5: the run uses the plan the review showed (D1, D3)
# ----------------------------------------------------------------------


def _agent_runs(env, monkeypatch) -> list[tuple[str, str]]:
    """Each agent run of the turn's steps: the text it is given (``_call_agent_with_retry``'s ``trace_input``) and the
    run's initial plan as the finish check reads it (``_initial_plan_text``), recorded (the review frame's own run, which
    ends the review, is left out)."""
    seen: list[tuple[str, str]] = []
    real = env.ctx._call_agent_with_retry

    def recording(call, *args, **kwargs):
        text = kwargs.get("trace_input")
        if isinstance(text, str) and text.startswith(JOKE):
            seen.append((text, env.ctx._initial_plan_text))
        return real(call, *args, **kwargs)

    monkeypatch.setattr(env.ctx, "_call_agent_with_retry", recording)
    return seen


def _joke_alone(gated, monkeypatch):
    """The two-step review with step 1 dropped: JOKE, ad hoc, is the one step, with the review's plan."""
    record = _open_review_two_step(gated, monkeypatch)
    gated.ctx.process_turn("drop 1")
    (item,) = _items(record)
    assert item.goal == JOKE and item.means == Means()
    return record


def _run_plan_span(env, since: int):
    """The run's one ``fw.plan`` span (no review plan was made since *since*), under its run part."""
    (plan,) = [span for span in env.sink.spans[since:] if span.name == tracing.SPAN_PLAN]
    assert span_tree.path_of(plan, env.sink) == [tracing.SPAN_TURN, tracing.SPAN_RUN, tracing.SPAN_RUN_PART,
                                                 tracing.SPAN_PLAN]
    return plan


def _steps_carry(env, plan) -> None:
    (part,) = [span for span in span_tree.named(env.sink, tracing.SPAN_RUN_PART)
               if span.trace_id == plan.trace_id]
    steps = span_tree.children_of(part, env.sink, tracing.SPAN_STEP)
    assert steps and all(step.attributes["plan_span_id"] == plan.span_id for step in steps)


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_on_accept_an_unedited_plan_runs_as_shown_with_no_planner_call(gated, monkeypatch, review_planner):
    record = _joke_alone(gated, monkeypatch)
    (item,) = _items(record)
    assert item.planner_plan == PLAN and item.user_plan == ""
    runs = _agent_runs(gated, monkeypatch)
    since = len(gated.sink.spans)
    gated.script.steps = [("finish", {})]

    out = gated.ctx.process_turn("yes")

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert gated.script.steps == []
    assert review_planner.run() == []                     # the run made no planner call
    hint = closest_hint_text(item.closest)
    expected = next_steps_query(JOKE, PLAN)
    assert runs == [(f"{expected}\n\n{hint}" if hint else expected, PLAN)]
    assert expected == f"{JOKE}\n\nExecute these next steps:\n1. Find a joke about cats. 2. Tell it to Ann."
    plan = _run_plan_span(gated, since)
    assert plan.attributes["trigger"] == "initial" and plan.attributes["plan_source"] == "review"
    assert plan.attributes["plan"] == PLAN and plan.attributes["model"] is None
    _steps_carry(gated, plan)


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_an_edited_plan_runs_as_the_users_and_the_finish_check_holds_the_agent_to_it(gated, monkeypatch,
                                                                                      review_planner):
    """D3: the finish check reads the user's plan, so the agent that would finish without the command the plan names is
    reminded of it once, then runs it."""
    from fastworkflow.observation_offloading import finish_check

    record = _joke_alone(gated, monkeypatch)
    gated.ctx.process_turn("starting plan 1: show the branches with list_branches")
    (item,) = _items(record)
    users = "1. show the branches with list_branches"
    assert item.user_plan == users
    notes: list = []
    real_review = finish_check.review_finish

    def spy(**kwargs):
        note = real_review(**kwargs)
        notes.append(note)
        return note

    monkeypatch.setattr(finish_check, "review_finish", spy)
    runs = _agent_runs(gated, monkeypatch)
    since = len(gated.sink.spans)
    gated.script.steps = [("finish", {}),                                          # refused: list_branches has not run
                          ("execute_workflow_query", {"command": "list_branches"}),
                          ("finish", {})]

    out = gated.ctx.process_turn("yes")

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert gated.script.steps == []
    assert review_planner.run() == []
    assert runs[0][0].startswith(next_steps_query(JOKE, users)) and runs[0][1] == users
    assert any(note and "Step 1 (list_branches) was not run: run it now." in note for note in notes), notes
    assert any(output.command_name == "Library/list_branches" for output in out.command_outputs)
    plan = _run_plan_span(gated, since)
    assert plan.attributes["plan_source"] == "user" and plan.attributes["plan"] == users
    _steps_carry(gated, plan)


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_a_step_the_review_showed_no_plan_for_is_planned_at_the_run(gated, monkeypatch):
    calls: list = []

    def planner(user_query, session, with_agent_inputs_and_trajectory=False, planner_lm=None, **kwargs):
        calls.append((kwargs.get("plan_trigger"), user_query))
        if kwargs.get("plan_trigger") == "review":
            raise RuntimeError("the planner is down")
        session._initial_plan_text = ""
        return user_query

    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps", planner)
    record = _joke_alone(gated, monkeypatch)
    assert _items(record)[0].planner_plan == ""
    gated.script.steps = [("finish", {})]

    out = gated.ctx.process_turn("yes")

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert calls == [("review", JOKE), (None, JOKE)]


@pytest.mark.usefixtures("recorded_review_router", "no_live_model", "no_planner_key")
def test_a_replan_after_an_ask_user_reply_still_calls_the_planner_and_sees_the_shown_plan(gated, monkeypatch,
                                                                                          review_planner):
    _joke_alone(gated, monkeypatch)
    gated.script.steps = [("ask_user", {"clarification_request": "Which cat?"})]
    asked = gated.ctx.process_turn("yes")
    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    assert review_planner.run() == []
    gated.script.steps = [("finish", {})]

    out = gated.ctx.process_turn("the tabby one")

    assert out.status is TurnStatus.COMPLETED, out.answer
    (replan,) = review_planner.replans()
    assert replan["trace_trigger"] == "ask_user_response" and replan["query"] == "the tabby one"
    assert replan["agent_inputs"]["user_query"].startswith(next_steps_query(JOKE, PLAN))
    assert review_planner.run() == []


@pytest.mark.usefixtures("recorded_review_router", "no_live_model", "remote_decides_emma_and_joke")
def test_the_real_planner_plans_once_in_the_review_and_a_distillation_capture_holds_the_plan_that_ran(gated,
                                                                                                    monkeypatch):
    """The real planner on a scripted model: one planner call, the review's (under ``fw.review``); the run's ``fw.plan``
    records the user's plan with no model; and a distillation capture on the session holds only the plan the agent was
    given (the user's), not the review's preview."""
    from tests.helpers_round1_gate import _split_into

    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps", _REAL_PLANNER)
    lm = DummyLM([{"reasoning": "", "next_steps": "1. tell a joke"}] * 4)
    gated.ctx._current_planner_lm = lm
    gated.ctx._planning_steps_capture = []
    _split_into(monkeypatch, [JOKE])
    assert gated.ctx.process_turn(JOKE).status is TurnStatus.AWAITING_USER       # the review of an ad hoc part
    record = re_.store_for(gated.wf).active()
    assert re_.proposal_of(record).items[0].planner_plan == "1. tell a joke"
    assert gated.ctx._planning_steps_capture == []                              # the review's plan is not captured
    gated.ctx.process_turn("starting plan 1: tell Ann the joke")
    gated.script.steps = [("finish", {})]
    since = len(gated.sink.spans)

    out = gated.ctx.process_turn("yes")

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert len(lm.history) == 1
    (review_plan,) = [span for span in gated.sink.spans[:since] if span.name == tracing.SPAN_PLAN]
    assert review_plan.attributes["trigger"] == "review"
    assert span_tree.path_of(review_plan, gated.sink) == [tracing.SPAN_TURN, tracing.SPAN_REVIEW, tracing.SPAN_PLAN]
    plan = _run_plan_span(gated, since)
    assert plan.attributes["plan_source"] == "user" and plan.attributes["plan"] == "1. tell Ann the joke"
    assert plan.kind == tracing.KIND_INTERNAL                   # no model call (span contract 65)
    _steps_carry(gated, plan)
    from tests.test_turn_stage_spans import _the_readers_see_one_plan
    _the_readers_see_one_plan(gated.sink, plan.span_id, "1. tell Ann the joke")
    (captured,) = gated.ctx._planning_steps_capture
    assert captured.user_query == JOKE and captured.generated_plan == "1. tell Ann the joke".split()
