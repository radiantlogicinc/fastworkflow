"""A reviewed step handed to the agent (bd fix-tlny.3): the reply forms, read in code, the step cleared, kept with the
agent, its links, what the review says, and the step map of a reply that drops one step and adds another (fix-2uu3).

Real components, no mocks. The seams scripted are the neighbouring review tests' (the remote decision model's answer,
the planner's LM, the plan head's recorded answers: a reply the head was never recorded on fails loudly, so a form that
reached the head would fail here). Part 1 is the policy on a hand-built proposal, part 2 the edit's effect, part 3 the
links and the step map, part 4 what the review says, part 5 whole reviews in both reader wirings. The drafting-on side
(``revised`` with the shared extractor) is in tests/test_step_command_redraft.py.
"""
from __future__ import annotations

import pytest

import fastworkflow
from fastworkflow.intent import intent_loop
from fastworkflow.review import review_engine as re_
from fastworkflow.review import review_plan_switch
from fastworkflow.review.review_engine import (
    Add, Change, Drop, Merge, ProposalReplyPolicy, Split, Verdict, apply_edits, prompt_for, reply_forms)
from fastworkflow.review.review_proposals import (
    MAY_CHANGE_DATA_BADGE, NOT_RUN_HERE_SUFFIX, Means, SubTask, SubTaskInput, SubTaskProposal, handed_to_agent,
    open_values, rechecked)

from tests.test_approval_binding import annotated_library, no_live_model, todo  # noqa: F401
from tests.test_plan_reply_policy import (  # noqa: F401
    _enter_drop_item_slot, _open_review_two_step, _wire_plan, planner, script_param_extraction)
from tests.test_step_command_ambiguity import BY_TITLE, _items  # noqa: F401
from tests.helpers_round1_gate import EMMA, JOKE, gated, no_draft_extraction  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

# The steps are bound to the library's execution commands.
pytestmark = [pytest.mark.usefixtures("initialized_fastworkflow")]

AUTHOR = "Library/author_books"
HANDED = f"plain:{BY_TITLE}"


def _never_read(text, proposal):
    raise AssertionError(f"a model reader was asked about {text!r}")


def _plan() -> SubTaskProposal:
    """Step 1 bound with an input and a check, step 2 bound, step 3 ad hoc from the start."""
    return SubTaskProposal(items=[
        SubTask(goal="who wrote Emma", means=Means(kind="plain", name=BY_TITLE),
                inputs=[SubTaskInput(name="title", value="Emma", drafted=True)], check="missing required argument x",
                check_missing=["x"], check_by="guards", check_notes={"y": "note"}, refused_values={"z": "q"},
                drafted_means=BY_TITLE, closest=["Library/a"], outcome="the author is known", read_only=True),
        SubTask(goal="books by that author", means=Means(kind="plain", name=AUTHOR),
                inputs=[SubTaskInput(name="author", from_subtask=1)]),
        SubTask(goal="tell a joke"),
    ])


# ----------------------------------------------------------------------
# Part 1: every form is read in code, before any cue, head or model
# ----------------------------------------------------------------------

FORMS_OF_STEP_1 = [
    "agent 1", "agent: 1", "agent step 1", "Agent 1.", "let the agent do step 1", "have the agent handle 1",
    "let the agent work out step 1", "have the agent take 1", "hand step 1 to the agent", "give step 1 to the agent",
    "send 1 to the agent", "step 1: use the agent", "use the agent for step 1", "switch step 1 to the agent",
    "step 1: use from scratch", "change 1: means=from_scratch", "change 1: means=agent", "change 1: means=none",
    # a leading accept or decline word followed by a whole form is the form, never an accept or a decline
    "yes, agent 1", "go ahead with agent 1", "ok agent 1", "no, agent 1", "yes, step 1: use the agent",
]


@pytest.mark.parametrize("reply", FORMS_OF_STEP_1)
def test_every_form_hands_the_step_over_with_no_model_call(reply):
    decision = ProposalReplyPolicy(_never_read).decide(_plan(), reply)
    assert decision.verdict is Verdict.EDIT
    assert decision.edits == (Change(index=1, field="means", value="from_scratch"),)


@pytest.mark.parametrize("reply", ["agent 1 and 2", "agent 1, 2", "agent 1-2", "agent steps 1 to 2",
                                   "give steps 1 and 2 to the agent", "agent 1; agent 2"])
def test_a_list_or_range_hands_each_step_over(reply):
    decision = ProposalReplyPolicy(_never_read).decide(_plan(), reply)
    assert decision.edits == (Change(index=1, field="means", value="from_scratch"),
                              Change(index=2, field="means", value="from_scratch"))


def test_a_form_combines_with_other_typed_edits():
    decision = ProposalReplyPolicy(_never_read).decide(_plan(), "agent 1; drop 3; change 2: goal=list them")
    assert decision.verdict is Verdict.EDIT
    assert decision.edits == (Change(index=1, field="means", value="from_scratch"), Drop(index=3),
                              Change(index=2, field="goal", value="list them"))


@pytest.mark.parametrize("reply", ["agent 4", "agent 0", "let the agent do step 9", "step 7: use the agent"])
def test_a_step_that_does_not_exist_is_refused(reply):
    decision = ProposalReplyPolicy(_never_read).decide(_plan(), reply)
    assert decision.verdict in (Verdict.REFUSE, Verdict.REPROMPT)
    assert decision.edits == ()


@pytest.mark.parametrize("reply", ["yes", "go ahead", "no", "looks good"])
def test_an_accept_or_decline_is_untouched(reply):
    # step 1's facts cleared: _plan()'s step 1 lacks a value, which refuses an accept since bd fix-tlny.4
    plan = _plan()
    plan.items[0] = plan.items[0].model_copy(update={"check": "", "check_missing": [], "check_by": ""})
    assert ProposalReplyPolicy(_never_read).decide(plan, reply).verdict in (Verdict.CONFIRM, Verdict.DECLINE)


def test_a_command_of_the_workflow_named_agent_or_none_wins(monkeypatch):
    """``means=agent`` and ``step N: use the agent`` name a real command first (addendum 4); ``from_scratch`` and
    ``agent N`` always hand over."""
    from fastworkflow.review import review_proposals

    commands = {"Library/agent": "plain", "Library/none": "plain", BY_TITLE: "plain", AUTHOR: "plain"}
    monkeypatch.setattr(review_plan_switch, "known_plan_names", lambda workflow: commands)
    token = review_proposals._folder_var.set("library")
    try:
        policy = ProposalReplyPolicy(_never_read, app_workflow=review_proposals._FolderOnly("library"))
        assert policy.decide(_plan(), "change 1: means=agent").edits == (
            Change(index=1, field="means", value="plain:Library/agent"),)
        assert policy.decide(_plan(), "change 1: means=none").edits == (
            Change(index=1, field="means", value="plain:Library/none"),)
        assert policy.decide(_plan(), "step 1: use agent").edits == (
            Change(index=1, field="means", value="plain:Library/agent"),)
        for reply in ("agent 1", "change 1: means=from_scratch"):
            assert policy.decide(_plan(), reply).edits == (Change(index=1, field="means", value="from_scratch"),)
    finally:
        review_proposals._folder_var.reset(token)


# ----------------------------------------------------------------------
# Part 2: the edit's effect
# ----------------------------------------------------------------------


def test_handing_over_clears_what_the_command_brought_and_keeps_the_step():
    handed = handed_to_agent(_plan().items[0])
    assert handed.means == Means() and handed.handed_from == HANDED
    assert handed.inputs == [] and handed.check == "" and handed.check_missing == [] and handed.check_by == ""
    assert handed.check_notes == {} and handed.refused_values == {} and handed.drafted_means == "" and handed.closest == []
    assert handed.goal == "who wrote Emma" and handed.outcome == "the author is known" and handed.read_only is True
    dumped = handed.model_dump()
    assert dumped["handed_from"] == HANDED and "as_written" not in dumped


def test_the_new_hidden_fields_are_absent_from_the_dump_when_empty():
    dumped = _plan().items[0].model_dump()
    assert "handed_from" not in dumped and "as_written" not in dumped
    assert SubTask(goal="g", as_written=True).model_dump()["as_written"] is True


def test_a_step_that_is_already_ad_hoc_changes_nothing():
    plan = _plan()
    edited = apply_edits(plan, [Change(index=3, field="means", value="from_scratch")])
    assert edited.items[2].model_dump() == plan.items[2].model_dump() and edited.items[2].handed_from == ""


def test_binding_a_command_again_clears_the_hand_over():
    handed = apply_edits(_plan(), [Change(index=1, field="means", value="from_scratch")])
    back = apply_edits(handed, [Change(index=1, field="means", value=HANDED)])
    assert back.items[0].means == Means(kind="plain", name=BY_TITLE) and back.items[0].handed_from == ""
    assert "handed_from" not in back.items[0].model_dump()


def test_a_hand_over_and_a_value_of_the_same_step_in_one_reply_is_refused():
    for reply in ("agent 1; change 1: title=Dune", "agent 1; change 1: inputs=title=Dune"):
        decision = ProposalReplyPolicy(_never_read).decide(_plan(), reply)
        assert decision.verdict is Verdict.REFUSE
        assert decision.message == ("Step 1 is handed to the agent, so it takes no values. "
                                    "Send the values or the hand-off, not both.")


def test_a_hand_over_with_a_goal_or_outcome_edit_is_allowed():
    decision = ProposalReplyPolicy(_never_read).decide(_plan(), "agent 1; change 1: goal=who wrote Dune")
    edited = apply_edits(_plan(), list(decision.edits))
    assert edited.items[0].goal == "who wrote Dune" and edited.items[0].handed_from == HANDED


def test_a_value_for_a_step_handed_over_before_is_refused_until_its_command_is_back():
    handed = apply_edits(_plan(), [Change(index=1, field="means", value="from_scratch")])
    decision = ProposalReplyPolicy(_never_read).decide(handed, "change 1: inputs=title=Dune")
    assert decision.verdict is Verdict.REFUSE
    assert decision.message == (f'Step 1 is handed to the agent, so it takes no values. '
                                f'Reply "step 1: use {BY_TITLE}" first.')
    # naming the command again in the same reply takes the value
    edited = apply_edits(handed, [Change(index=1, field="means", value=HANDED),
                                  Change(index=1, field="inputs", value="title=Dune")])
    assert edited.items[0].handed_from == "" and [each.value for each in edited.items[0].inputs] == ["Dune"]


def test_a_step_that_was_ad_hoc_from_the_start_still_takes_values():
    edited = apply_edits(_plan(), [Change(index=3, field="inputs", value="topic=cats")])
    assert [(each.name, each.value) for each in edited.items[2].inputs] == [("topic", "cats")]


# ----------------------------------------------------------------------
# Part 3: links and the step map (addendum 2, fix-2uu3)
# ----------------------------------------------------------------------


def _four() -> SubTaskProposal:
    """Steps 2, 3 and 4 each read an earlier step's output."""
    return SubTaskProposal(items=[
        SubTask(goal="one", means=Means(kind="plain", name="A")),
        SubTask(goal="two", means=Means(kind="plain", name="B"), inputs=[SubTaskInput(name="a", from_subtask=1)]),
        SubTask(goal="three", means=Means(kind="plain", name="C"), inputs=[SubTaskInput(name="b", from_subtask=2)]),
        SubTask(goal="four", means=Means(kind="plain", name="D"),
                inputs=[SubTaskInput(name="c", from_subtask=3), SubTaskInput(name="a", from_subtask=1),
                        SubTaskInput(name="v", value="x")]),
    ])


def _links(proposal) -> list[dict]:
    return [{each.name: each.from_subtask for each in item.inputs if each.from_subtask is not None}
            for item in proposal.items]


def test_a_link_to_a_dropped_step_is_cleared_and_later_links_are_renumbered():
    assert _links(apply_edits(_four(), [Drop(index=2)])) == [{}, {}, {"c": 2, "a": 1}]


def test_a_link_to_a_step_merged_away_is_cleared_and_one_to_the_merged_step_kept():
    # the merged step keeps step 1's fields; step 3's link to step 2 (merged away) is cleared, step 4's are renumbered
    assert _links(apply_edits(_four(), [Merge(indexes=[1, 2])])) == [{}, {}, {"c": 2, "a": 1}]


def test_a_link_to_a_split_step_is_cleared_and_later_links_are_renumbered():
    edited = apply_edits(_four(), [Split(index=2, parts=[{"goal": "two a"}, {"goal": "two b"}])])
    assert _links(edited) == [{}, {}, {}, {}, {"c": 4, "a": 1}]


def test_an_added_step_renumbers_the_links_after_it():
    edited = apply_edits(_four(), [Add(after=0, values={"goal": "zero"})])
    assert _links(edited) == [{}, {}, {"a": 2}, {"b": 3}, {"c": 4, "a": 2}]


def test_a_link_to_a_step_handed_over_is_cleared():
    edited = apply_edits(_four(), [Change(index=1, field="means", value="from_scratch")])
    assert _links(edited) == [{}, {}, {"b": 2}, {"c": 3}]
    assert [each.value for each in edited.items[3].inputs if each.value] == ["x"]     # the values a step holds stay


def test_a_link_the_user_adds_to_a_step_handed_over_before_stays():
    handed = apply_edits(_four(), [Change(index=1, field="means", value="from_scratch")])
    edited = apply_edits(handed, [Change(index=2, field="inputs", value="a=from sub-task 1")])
    assert _links(edited)[1] == {"a": 1}


def test_each_item_knows_the_step_it_came_from_and_an_added_one_none():
    plan = _four()
    edited = apply_edits(plan, [Drop(index=2), Add(after=4, values={"goal": "five"})])
    assert [item._before_item for item in edited.items] == [plan.items[0], plan.items[2], plan.items[3], None]
    assert all(item._paired for item in edited.items)


def test_a_cleared_link_is_rechecked_and_shows_the_value_as_missing(gated):
    """Drafting off (this module): the reply's steps are re-checked against the items they came from, so the step
    whose link was cleared now reports the value missing, which the review asks for."""
    plan = SubTaskProposal(items=[
        SubTask(goal=EMMA, means=Means(kind="plain", name=BY_TITLE)),
        SubTask(goal="list the books by that author", means=Means(kind="plain", name=AUTHOR),
                inputs=[SubTaskInput(name="author", from_subtask=1)]),
    ])
    plan = plan.model_copy(update={"items": [plan.items[0], rechecked(gated.wf, plan.items[1])]})
    assert plan.items[1].check_missing == []
    host = type("Host", (), {"_app_workflow": gated.wf, "_current_planner_lm": None})()
    edited = apply_edits(plan, [Change(index=1, field="means", value="from_scratch")]).revised(host, plan)
    assert edited.items[1].inputs == [] and edited.items[1].check_missing == ["author"]
    assert open_values(edited.items[1], no_agent=True).missing == ("author",)


def test_with_drafting_off_an_item_is_rechecked_against_the_item_it_came_from_not_its_position(gated):
    """fix-2uu3, drafting off: a reply that drops one step and adds another leaves the step that moved up as it was
    (it is compared with itself, not with the dropped step at its old position)."""
    second = rechecked(gated.wf, SubTask(goal="list the books by Jane Austen", means=Means(kind="plain", name=AUTHOR),
                                         inputs=[SubTaskInput(name="author", value="Jane Austen")]))
    plan = SubTaskProposal(items=[SubTask(goal=EMMA, means=Means(kind="plain", name=BY_TITLE)), second])
    host = type("Host", (), {"_app_workflow": gated.wf, "_current_planner_lm": None})()
    edited = apply_edits(plan, [Drop(index=1), Add(after=2, values={"goal": JOKE})]).revised(host, plan)
    assert edited.items[0].model_dump() == second.model_dump()
    assert edited.items[1].goal == JOKE and edited.items[1].means == Means() and edited.items[1].inputs == []


# ----------------------------------------------------------------------
# Part 4: what the review says
# ----------------------------------------------------------------------


def test_the_handed_step_says_so_and_how_to_put_the_command_back():
    handed = apply_edits(_plan(), [Change(index=1, field="means", value="from_scratch")])
    text = handed.user_rendering()
    assert (f"1. who wrote Emma - look up only\n   You handed this step to the agent instead of {BY_TITLE}; it will work this out. "
            f'Reply "step 1: use {BY_TITLE}" to put the command back.') in text
    assert "No command matched" not in text.split("\n2.")[0]


def test_in_no_agent_mode_a_handed_step_reads_as_any_ad_hoc_step():
    handed = apply_edits(_plan(), [Change(index=1, field="means", value="from_scratch")])
    text = handed.user_rendering(no_agent=True)
    assert f"1. who wrote Emma{NOT_RUN_HERE_SUFFIX}\n2." in text and "You handed" not in text


def test_the_general_line_is_shown_only_when_a_step_is_bound_in_both_prompts():
    plan = _plan()
    for no_agent, line in ((False, re_.TO_AGENT_LINE), (True, re_.TO_AGENT_LINE_NO_AGENT)):
        shown = prompt_for(plan, no_agent=no_agent)
        assert f"\n{line}\n{re_.SUB_TASK_PROMPT_HINT}" in shown
        error = re_._structured_error_prompt(plan, None, "Bad reply.", no_agent=no_agent)
        assert f"\n{line}\n{re_.SUB_TASK_STRUCTURED_PROMPT_HINT}" in error
    none_bound = apply_edits(plan, [Change(index=1, field="means", value="from_scratch"),
                                    Change(index=2, field="means", value="from_scratch")])
    assert re_.TO_AGENT_LINE not in prompt_for(none_bound)
    assert re_.TO_AGENT_LINE not in re_._structured_error_prompt(none_bound, None, "Bad reply.")
    assert "to_agent" not in {form["kind"] for form in reply_forms(prompt_for(none_bound), none_bound)}


def test_the_reply_forms_offer_the_hand_over_from_the_proposals_state():
    plan = _plan()
    forms = reply_forms(prompt_for(plan, structured=True), plan, structured=True)
    assert forms[-1] == {"kind": "to_agent", "pattern": "agent N", "per_item": True, "separator": ";"}
    assert [form["kind"] for form in forms[:-1]] == ["accept", "decline", "edit", "edit", "add", "drop"]
    assert re_.SUB_TASK_STRUCTURED_PROMPT_HINT.startswith("Reply accept to confirm")       # the hint text is unchanged


@pytest.mark.parametrize("mode, badge", [("enforce", ""), ("shadow", MAY_CHANGE_DATA_BADGE)])
def test_a_handed_step_that_ran_a_write_is_badged_as_any_ad_hoc_step(mode, badge, monkeypatch):
    """Under the enforcing gate the agent's writes inside the step are asked at call time: no badge, and a turn whose
    only write was that step needs no explicit yes; with the gate shadowing, the step may change data."""
    monkeypatch.setenv(re_.ENV_SWITCH, mode)
    monkeypatch.setitem(fastworkflow._env_vars, "LLM_AGENT", "test/agent-model")
    monkeypatch.setattr("fastworkflow.core.command_writes.write_commands", lambda path: frozenset({BY_TITLE}))
    assert apply_edits(_plan(), [Change(index=1, field="means", value="from_scratch")]).items[0].read_only is True
    plan = _plan()
    plan = plan.model_copy(update={"items": [plan.items[0].model_copy(update={"read_only": False}), plan.items[1]]})
    assert plan.changes_data("library") is True
    handed = apply_edits(plan, [Change(index=1, field="means", value="from_scratch")])
    assert handed.badges("library") == [badge, ""]
    assert handed.changes_data("library") is (mode == "shadow")


# ----------------------------------------------------------------------
# Part 5: whole reviews, in both reader wirings (the head never hears a form)
# ----------------------------------------------------------------------


@pytest.fixture(params=["session reader", "plan metadata extraction workflow"])
def wiring(request):
    return request.param


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
@pytest.mark.parametrize("reply", FORMS_OF_STEP_1)
def test_a_form_in_a_review_hands_the_step_over_with_no_head_or_model_call(reply, wiring, gated, planner, monkeypatch):
    record = _open_review_two_step(gated, monkeypatch)
    if wiring == "session reader":
        gated.store.plan_cme = None
        gated.store.plan_workflow = None
    lm = planner(gated, {"edits": []})
    out = gated.ctx.process_turn(reply)
    first, second = _items(record)
    assert record.state == re_.REVISED and first.means == Means() and first.handed_from == HANDED
    assert first.goal == EMMA and second.goal == JOKE and len(lm.history) == 0
    assert f"You handed this step to the agent instead of {BY_TITLE}" in out.answer


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_a_hand_over_ends_the_heads_slot_question_and_is_decided_in_code(gated, planner, monkeypatch):
    record = _open_review_two_step(gated, monkeypatch)
    _enter_drop_item_slot(gated)
    lm = planner(gated, {"edits": []})
    gated.ctx.process_turn("agent 1")
    assert intent_loop.waiting_for(gated.ctx._plan_cme.context) is None
    assert _items(record)[0].handed_from == HANDED and len(lm.history) == 0


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_a_later_goal_edit_keeps_the_step_with_the_agent_and_its_command_comes_back_by_name(gated, planner, monkeypatch):
    record = _open_review_two_step(gated, monkeypatch)
    lm = planner(gated, {"edits": []})
    gated.ctx.process_turn("agent 1")
    gated.ctx.process_turn(f"change 1: goal={EMMA} please")
    assert _items(record)[0].means == Means() and _items(record)[0].handed_from == HANDED
    refused = gated.ctx.process_turn("change 1: title=Emma")
    assert "is handed to the agent, so it takes no values" in refused.answer
    assert _items(record)[0].handed_from == HANDED
    gated.ctx.process_turn(f"step 1: use {BY_TITLE}")
    first = _items(record)[0]
    assert first.means == Means(kind="plain", name=BY_TITLE) and first.handed_from == ""
    assert len(lm.history) == 0
