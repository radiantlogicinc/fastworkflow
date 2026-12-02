"""Don't split (bd fix-tlny.6): one reply to a review that came from a split sends the user's request, as written, to the
agent as a single step.

Real components, no mocks. Part 1 is the policy on a hand-built proposal (each form read in code, the refusals, the
edit's effect, what the review says); part 2 whole reviews on the annotated library copy (the ``gated`` context of the
gate's tests: the real gate, review, agent and tools; only the split, the remote decision model's answer, the planner's
LM and the agent's steps are scripted, as in tests/test_handed_step_run.py). The plan head's recorded answers are in
place, so a form that reached the head would fail loudly. The no-agent half is in tests/test_no_agent_review.py.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import fastworkflow
from fastworkflow.agent import workflow_agent
from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine.workflow_execution_context import TURN_PARTS_ARTIFACT
from fastworkflow.intent import intent_learning as learning
from fastworkflow.observability import tracing
from fastworkflow.review import review_engine as re_
from fastworkflow.review import review_proposals
from fastworkflow.review.review_engine import (
    AsWritten, Change, ProposalReplyPolicy, Verdict, apply_edits, prompt_for, proposal_of, reply_forms)
from fastworkflow.review.review_proposals import (
    AS_WRITTEN_LINE, MAY_CHANGE_DATA_BADGE, Means, SubTask, SubTaskInput, SubTaskProposal)

from tests import span_tree
from tests.test_approval_binding import annotated_library, no_live_model, todo  # noqa: F401
from tests.test_plan_reply_policy import _open_review_two_step, _wire_plan, planner  # noqa: F401
from tests.test_round1_gate import EMMA, JOKE, gated  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

BY_TITLE = "Library/book_by_title"
REQUEST = f"{EMMA} and {JOKE}"
#: The real planner entry point, kept before the agent context's fixture stubs it (``_make_agent_ctx``).
_REAL_PLANNER = workflow_agent.build_query_with_next_steps
PLAN = "1. Answer the request directly."


def _never_read(text, proposal):
    raise AssertionError(f"a model reader was asked about {text!r}")


def _split(request: str = REQUEST) -> SubTaskProposal:
    """A review from a split: step 1 bound (look-up only), step 2 ad hoc."""
    return SubTaskProposal(request=request, items=[
        SubTask(goal=EMMA, means=Means(kind="planning", name=BY_TITLE),
                inputs=[SubTaskInput(name="title", value="Emma")], read_only=True),
        SubTask(goal=JOKE),
    ])


# ----------------------------------------------------------------------
# Part 1: the reply, read in code
# ----------------------------------------------------------------------

FORMS = [
    "don't split", "Do not split", "dont split it", "do not split it", "don't split my request", "do not split my request",
    "run it as written", "run my request as written", "send it as written", "send my request as written",
    "as written", "keep it whole", "don't break it up", "do not break it up", "Don't split.", "please don't split",
    "don’t split, thanks",
    # a leading accept or decline word followed by a whole form is the form (addendum 3)
    "no, don't split", "yes, don't split", "ok keep it whole", "no dont split",
]


@pytest.mark.parametrize("reply", FORMS)
def test_every_form_is_read_in_code_with_no_model_call(reply):
    decision = ProposalReplyPolicy(_never_read).decide(_split(), reply)
    # no workflow folder: nothing writes, so the one-step proposal needs no explicit yes and runs at once (D3)
    assert decision.verdict is Verdict.CONFIRM and decision.reason == re_.AS_WRITTEN_REASON
    assert decision.edits == (AsWritten(),)


def test_a_review_that_did_not_come_from_a_split_refuses_it():
    plan = _split(request="")
    decision = ProposalReplyPolicy(_never_read).decide(plan, "don't split")
    assert decision.verdict is Verdict.REFUSE and decision.message == re_.AS_WRITTEN_NOT_SPLIT


@pytest.mark.parametrize("reply", ["don't split; drop 2", "agent 1; don't split", "don't split\nchange 2: goal=x"])
def test_combined_with_another_edit_it_is_refused(reply):
    decision = ProposalReplyPolicy(_never_read).decide(_split(), reply)
    assert decision.verdict is Verdict.REFUSE and decision.message == re_.AS_WRITTEN_COMBINED


def test_the_edit_makes_one_step_the_request_verbatim():
    request = "  who wrote Emma, and tell Ann a joke!  "
    edited = apply_edits(_split(request), [AsWritten()])
    (item,) = edited.items
    assert item.goal == request and item.as_written is True and item.means == Means()
    assert item.inputs == [] and item.check == "" and item.closest == [] and item.handed_from == ""
    assert edited.request == request
    assert review_proposals.is_kept_whole(edited) and not review_proposals.offers_unsplit(edited)


def test_read_only_is_kept_only_when_every_step_was_look_up_only():
    assert apply_edits(_split(), [AsWritten()]).items[0].read_only is False      # step 1 alone was
    plan = _split()
    plan.items[1] = plan.items[1].model_copy(update={"read_only": True})
    assert apply_edits(plan, [AsWritten()]).items[0].read_only is True


def test_naming_a_command_for_the_kept_whole_step_binds_it():
    kept = apply_edits(_split(), [AsWritten()])
    decision = ProposalReplyPolicy(_never_read).decide(kept, f"change 1: means=planning:{BY_TITLE}")
    assert decision.verdict is Verdict.EDIT
    bound = apply_edits(kept, list(decision.edits))
    assert bound.items[0].means == Means(kind="planning", name=BY_TITLE) and bound.items[0].as_written is False
    assert review_proposals.offers_unsplit(bound)            # no longer the kept-whole step: offered again


def test_the_request_is_in_the_binding_only_when_set_and_survives_edits():
    assert "request" not in _split(request="").binding() and "request" not in _split(request="").model_dump()
    binding = _split().binding()
    assert binding["request"] == REQUEST
    record = SimpleNamespace(command="review_subtasks", binding=binding)     # what ``proposal_of`` reads
    assert proposal_of(record).request == REQUEST
    assert apply_edits(_split(), [Change(index=2, field="goal", value="tell a pun")]).request == REQUEST


# ----------------------------------------------------------------------
# Part 1b: what the review says
# ----------------------------------------------------------------------


def test_a_split_review_shows_the_request_and_the_form_above_the_steps():
    text = prompt_for(_split())
    assert text.startswith(f'Your request: "{REQUEST}"\n{re_.UNSPLIT_LINE}\nSub-tasks:\n1. {EMMA}')
    no_agent = prompt_for(_split(), no_agent=True)
    assert no_agent.startswith(f'Your request: "{REQUEST}"\n{re_.UNSPLIT_LINE_NO_AGENT}\nSub-tasks:')
    error = re_._structured_error_prompt(_split(), None, "Bad reply.")
    assert error.startswith(f'Bad reply.\nYour request: "{REQUEST}"\n{re_.UNSPLIT_LINE}\nCurrent steps:\n1. {EMMA}')


def test_a_request_that_itself_holds_sub_tasks_colon_is_shown_as_written():
    request = "Sub-tasks: who wrote Emma, then tell a joke"
    error = re_._structured_error_prompt(_split(request), None, "Bad reply.")
    assert f'Your request: "{request}"\n' in error and "\nCurrent steps:\n1." in error
    assert prompt_for(_split(request)).startswith(f'Your request: "{request}"\n{re_.UNSPLIT_LINE}\nSub-tasks:\n1.')


def test_the_lines_and_the_form_are_not_offered_when_not_split_or_already_kept_whole():
    for plan in (_split(request=""), apply_edits(_split(), [AsWritten()])):
        assert "Your request:" not in prompt_for(plan) and re_.UNSPLIT_LINE not in prompt_for(plan)
        assert "unsplit" not in {form["kind"] for form in reply_forms(prompt_for(plan), plan)}


def test_the_reply_forms_offer_unsplit_from_the_proposals_state():
    plan = _split()
    forms = reply_forms(prompt_for(plan, structured=True), plan, structured=True)
    assert forms[-2:] == [re_.TO_AGENT_FORM | {"separator": ";"}, {"kind": "unsplit", "reply": "don't split",
                                                                   "per_item": False}]


def test_the_kept_whole_steps_line_says_what_it_is():
    kept = apply_edits(_split(), [AsWritten()])
    assert f"1. {REQUEST}\n   {AS_WRITTEN_LINE}" in kept.user_rendering()
    assert "No command matched" not in kept.user_rendering()


@pytest.mark.parametrize("mode, verdict", [("enforce", Verdict.CONFIRM), ("shadow", Verdict.EDIT)])
def test_it_runs_at_once_unless_the_one_step_proposal_needs_the_explicit_yes(mode, verdict, monkeypatch):
    """D3, judged on the EDITED one-step proposal (addendum 1): under the enforcing gate the agent's writes are asked at
    call time, so it runs at once even though the split proposal had a write; with the gate shadowing and a write in the
    workflow, the one step may change data and is shown again for the yes."""
    monkeypatch.setenv(re_.ENV_SWITCH, mode)
    monkeypatch.setitem(fastworkflow._env_vars, "LLM_AGENT", "test/agent-model")
    monkeypatch.setattr("fastworkflow.core.command_writes.write_commands", lambda path: frozenset({BY_TITLE}))
    plan = _split()
    plan.items[0] = plan.items[0].model_copy(update={"read_only": False})
    assert plan.changes_data("library")
    policy = ProposalReplyPolicy(_never_read, app_workflow=review_proposals._FolderOnly("library"))
    decision = policy.decide(plan, "don't split")
    assert decision.verdict is verdict and decision.edits == (AsWritten(),)


# ----------------------------------------------------------------------
# Part 2: whole reviews (the engine after the accept)
# ----------------------------------------------------------------------


@pytest.fixture
def plans(monkeypatch):
    """The planner's real ``build_query_with_next_steps``, its calls recorded, and no typed planning call."""
    calls: list[dict] = []

    def recording(user_query, session, **kwargs):
        calls.append({"query": user_query, **kwargs})
        return _REAL_PLANNER(user_query, session, **kwargs)

    def typed_call(planning_command, *args, **kwargs):
        raise AssertionError("a typed planning call was made")

    monkeypatch.setattr(workflow_agent, "build_query_with_next_steps", recording)
    monkeypatch.setattr(workflow_agent, "typed_planning_call", typed_call)
    return calls


@pytest.fixture(autouse=True)
def no_draft_extraction(monkeypatch):
    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "off")


def _run_parts(env, since: int) -> list:
    return [span for span in span_tree.spans(env.sink)[since:] if span.name == tracing.SPAN_RUN_PART]


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
@pytest.mark.parametrize("wiring", ["session reader", "plan metadata extraction workflow"])
def test_under_the_enforcing_gate_it_runs_at_once_as_one_unsplit_part(wiring, gated, monkeypatch, planner, plans):
    record = _open_review_two_step(gated, monkeypatch)
    if wiring == "session reader":
        gated.store.plan_cme = None
        gated.store.plan_workflow = None
    assert proposal_of(record).request == REQUEST
    assert f'Your request: "{REQUEST}"' in record.rendering and re_.UNSPLIT_LINE in record.rendering
    planner(gated, *[{"reasoning": "r", "next_steps": PLAN}] * 4)
    gated.script.steps = [("finish", {})]
    since = len(span_tree.spans(gated.sink))

    out = gated.ctx.process_turn("don't split")

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert record.state == re_.CONFIRMED and gated.script.steps == []
    # the record holds what ran, its rendering included (the confirmation's audit row describes it)
    (item,) = proposal_of(record).items
    assert item.goal == REQUEST and item.as_written is True and item.means == Means()
    assert AS_WRITTEN_LINE in record.rendering and "Your request:" not in record.rendering
    # one run part, no headings, no parts artifact, nothing matched for it, no learning row
    # the plans: the review's starting plan of the split's ad hoc step (bd fix-5puk, ``plan_trigger="review"``) was made
    # when the review opened, before "don't split"; the request kept whole has none shown, so its run plans it
    initial = [call for call in plans if not call.get("with_agent_inputs_and_trajectory")]
    assert [(call.get("plan_trigger"), call["query"]) for call in initial] == [("review", JOKE), (None, REQUEST)]
    assert initial[1].get("planning_command") is None and initial[1].get("plan_template") is None
    assert "### " not in out.answer
    assert all(TURN_PARTS_ARTIFACT not in output.command_response.artifacts for output in out.command_outputs)
    assert not any(output.command_name == BY_TITLE for output in out.command_outputs)
    parts = _run_parts(gated, since)
    assert [span.attributes["part"] for span in parts] == [1], [span.attributes for span in parts]
    assert learning.rows(gated.wf.folderpath) == []


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_dont_split_is_recorded_as_written_with_the_explicit_yes_of_the_one_step_proposal(gated, monkeypatch, planner,
                                                                                          plans):
    """bd fix-tlny.9: the reply span's reason is ``as written`` and its ``explicit_yes_required`` is that of the one-step
    proposal the verdict was judged on (D3): under the enforcing gate the split proposal, whose bound step writes,
    needed the explicit yes, the request kept whole does not, and runs at once. ``fw.review`` records ``as_written``."""
    monkeypatch.setattr("fastworkflow.core.command_writes.write_commands", lambda path: frozenset({BY_TITLE}))
    record = _open_review_two_step(gated, monkeypatch)
    assert proposal_of(record).changes_data(gated.wf.folderpath)       # the split proposal needs the yes
    planner(gated, *[{"reasoning": "r", "next_steps": PLAN}] * 4)
    gated.script.steps = [("finish", {})]

    out = gated.ctx.process_turn("don't split")

    assert out.status is TurnStatus.COMPLETED, out.answer
    reply = span_tree.named(gated.sink, tracing.SPAN_REVIEW_REPLY)[-1]
    assert reply.attributes["reason"] == re_.AS_WRITTEN_REASON and reply.attributes["read_as"] == "accept"
    assert reply.attributes["explicit_yes_required"] is False
    (review,) = span_tree.named(gated.sink, tracing.SPAN_REVIEW)
    assert review.attributes["as_written"] is True and review.attributes["handed_to_agent"] == 0
    (part,) = _run_parts(gated, 0)
    assert part.attributes["handed_from"] is None


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_a_turn_resumed_over_several_segments_keeps_the_first_message(gated, monkeypatch, planner, plans):
    record = _open_review_two_step(gated, monkeypatch)
    planner(gated, *[{"reasoning": "r", "next_steps": PLAN}] * 4)
    revised = gated.ctx.process_turn("change 2: goal=tell Ann a pun")
    assert revised.status is TurnStatus.AWAITING_USER and record.state == re_.REVISED
    assert proposal_of(record).request == REQUEST
    gated.script.steps = [("finish", {})]
    out = gated.ctx.process_turn("no, don't split")
    assert out.status is TurnStatus.COMPLETED, out.answer
    assert [item.goal for item in proposal_of(record).items] == [REQUEST]


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_with_the_gate_shadowing_and_a_write_the_one_step_review_is_shown_for_the_yes(gated, monkeypatch, planner,
                                                                                    plans):
    monkeypatch.setenv(re_.ENV_SWITCH, "shadow")
    monkeypatch.setenv("LLM_AGENT", "scripted/agent")      # the badge is for a session with an agent model
    monkeypatch.setattr("fastworkflow.core.command_writes.write_commands",
                        lambda path: frozenset({"Library/add_note"}))
    record = _open_review_two_step(gated, monkeypatch)
    planner(gated, *[{"reasoning": "r", "next_steps": PLAN}] * 4)

    shown = gated.ctx.process_turn("don't split")

    assert shown.status is TurnStatus.AWAITING_USER, shown.answer
    assert record.state == re_.REVISED
    (item,) = proposal_of(record).items
    assert item.goal == REQUEST and item.as_written is True
    assert proposal_of(record).badges(gated.wf.folderpath) == [MAY_CHANGE_DATA_BADGE]
    assert re_.MAY_CHANGE_DATA_SENTENCE in shown.answer and AS_WRITTEN_LINE in shown.answer
    assert "Your request:" not in shown.answer
    again = gated.ctx.process_turn("sounds good")
    assert again.status is TurnStatus.AWAITING_USER and re_.MAY_CHANGE_DATA_SENTENCE in again.answer
    gated.script.steps = [("finish", {})]
    done = gated.ctx.process_turn("yes")
    assert done.status is TurnStatus.COMPLETED, done.answer
    assert record.state == re_.CONFIRMED and gated.script.steps == []


@pytest.mark.usefixtures("recorded_review_router", "no_live_model")
def test_naming_a_command_after_dont_split_binds_the_step(gated, monkeypatch, planner):
    monkeypatch.setenv(re_.ENV_SWITCH, "shadow")
    monkeypatch.setenv("LLM_AGENT", "scripted/agent")
    monkeypatch.setattr("fastworkflow.core.command_writes.write_commands",
                        lambda path: frozenset({"Library/add_note"}))
    record = _open_review_two_step(gated, monkeypatch)
    lm = planner(gated, {"edits": []})
    gated.ctx.process_turn("don't split")
    out = gated.ctx.process_turn(f"step 1: use {BY_TITLE}")
    assert out.status is TurnStatus.AWAITING_USER, out.answer
    (item,) = proposal_of(record).items
    assert item.means == Means(kind="planning", name=BY_TITLE) and item.as_written is False
    assert item.goal == REQUEST and len(lm.history) == 0
