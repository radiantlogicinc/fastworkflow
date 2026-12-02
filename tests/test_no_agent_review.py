"""The sub-task review in no-agent mode (fix-rn9p, piece P7).

On a host surface (REST, MCP) the review after split and merge is skipped today, since no one can answer it. With no
agent model the host's client is the agent that drives the work, so the review opens and the client sees it: each ad hoc
item (means ``from_scratch``) is marked as not run here and carries the planner's text plan; on acceptance the
runnable items run and the ad hoc item comes back as a stop. An unattended turn stays unreviewed, and with an agent
model nothing changes (tests/test_round1_gate.py).

Driven as tests/test_round1_gate.py is: the real agent context on the annotated library copy with its trained heads and
the real review; the planner's text plan is the one scripted seam.
"""
from __future__ import annotations

import pytest

from fastworkflow.review import approval_binding
from fastworkflow.review.approval_binding import Surface
from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine.workflow_execution_context import NOT_RUN_ARTIFACT
from tests.test_approval_binding import (  # noqa: F401 - the real agent on the annotated library copy, and the guards
    _finish, annotated_library, no_live_model, no_model_call_for_parameters, todo)
from tests.test_round1_gate import EMMA, FIND, FIND_ANSWER, JOKE, _marker, _open_review, _split_into, gated  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401
from tests.conftest import script_matcher
from tests.scripted_head import NOTHING_FITS, scripted_head  # noqa: F401 - the local head's answer, scripted

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

PLAN_TEXT = "1. Find a joke about cats.\n2. Tell it to Ann."
HOST = Surface(kind="host", verified=True, uid="user-1")


@pytest.fixture(autouse=True)
def no_draft_extraction(monkeypatch):
    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "off")


@pytest.fixture(autouse=True)
def _no_agent(initialized_fastworkflow, no_agent_model, no_planner_key, gated, monkeypatch):
    """No agent model: its LM is never built, and the planner's text plan is scripted."""
    from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext

    def never(self):
        raise AssertionError("the agent LM was built in no-agent mode")

    monkeypatch.setattr(WorkflowExecutionContext, "_agent_dspy_context", never)

    def plan(user_query, session, with_agent_inputs_and_trajectory=False, planner_lm=None, planning_command=None,
             **kwargs):
        session._initial_plan_text = PLAN_TEXT if "joke" in user_query else ""
        session._phased_planning_command_call = None
        return user_query

    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps", plan)


@pytest.fixture(autouse=True)
def _jev_is_confident_about_emma(monkeypatch):
    """The remote decision model, scripted (no key, no model): EMMA is matched to book_by_title confidently, and any
    other text gets no answer (the local model's answer stands). The local model alone is only unsure about EMMA,
    which no-agent mode does not run."""
    script_matcher(monkeypatch, {EMMA: {"Library/book_by_title": 0.9, "none": 0.0}})


def _reply(gated, message, token):
    """A reply from the host, with the approval token the host was given once when the review opened."""
    return gated.ctx.process_turn(message, approval_surface=HOST, approval_token=token)


def _token(gated):
    delivery = approval_binding.take_delivery(gated.wf)
    assert delivery is not None
    return delivery["token"]


def _artifacts(out):
    return out.command_outputs[-1].command_response.artifacts


def _asks_which_plan(out, sub_task):
    """An attended turn asks which planning command is meant for an ad hoc part (fix-yu3l.5), BEFORE the review since
    bd fix-o1lg S4/S5 (tests/test_plan_choice_question.py). The tests here answer ``none`` and read the stop as before."""
    assert out.status is TurnStatus.AWAITING_USER, out.answer
    artifacts = _artifacts(out)
    assert artifacts["question_kind"] == "plan_choice" and artifacts["plan_choice"]["sub_task"] == sub_task, artifacts


def _none_then_review(gated, out, sub_task, surface=None):
    """Every part is resolved before the review: EMMA's plan lacks its title, which is asked for first; then the ad hoc
    part *sub_task* is asked about, ``none`` keeps it ad hoc, and the review of the turn opens."""
    if _artifacts(out).get("question_kind") == "planning_parameter":
        assert _artifacts(out)["parameter_request"]["missing"] == ["title"]
        out = gated.ctx.process_turn("title: Emma", approval_surface=surface or HOST)
    _asks_which_plan(out, sub_task)
    return gated.ctx.process_turn("none", approval_surface=surface or HOST)


def test_a_host_surface_turn_opens_the_review_with_a_plan_preview_on_the_ad_hoc_item(gated, monkeypatch):
    _split_into(monkeypatch, [EMMA, JOKE])
    out = _none_then_review(gated, gated.ctx.process_turn(f"{EMMA} and {JOKE}", approval_surface=HOST), 2)

    # The review opened on a host surface, where it is skipped with an agent model.
    assert out.status is TurnStatus.AWAITING_USER
    record = _open_review(gated)
    assert record.state == "awaiting"
    assert _marker(gated) == "open"
    artifacts = _artifacts(out)
    assert artifacts["question_kind"] == "review"
    items = artifacts["review"]["items"]
    assert [item["goal"] for item in items] == [EMMA, JOKE]
    assert items[0]["means"]["kind"] == "planning" and items[0]["not_run_here"] is False
    assert "plan_preview" not in items[0]
    assert items[1]["not_run_here"] is (items[1]["means"]["kind"] == "from_scratch")

    # An edit makes the second item ad hoc: it is marked, and carries the planner's text plan.
    revised = _reply(gated, "change 2: means=from_scratch", _token(gated))
    assert revised.status is TurnStatus.AWAITING_USER
    items = _artifacts(revised)["review"]["items"]
    assert items[0]["not_run_here"] is False and "plan_preview" not in items[0]
    assert items[1]["means"]["kind"] == "from_scratch" and items[1]["not_run_here"] is True
    assert items[1]["plan_preview"] == PLAN_TEXT


def test_accepting_runs_the_runnable_item_and_returns_the_ad_hoc_item_as_a_stop(gated, monkeypatch):
    _split_into(monkeypatch, [EMMA, JOKE])
    _none_then_review(gated, gated.ctx.process_turn(f"{EMMA} and {JOKE}", approval_surface=HOST), 2)
    token = _token(gated)
    _reply(gated, "change 2: means=from_scratch", token)
    gated.script.steps = []

    # Nothing is asked once the review is accepted (bd fix-o1lg S4/S5): the ad hoc part was asked about before it.
    # The title given leaves no step blocked and nothing here changes data, so that reply is the accept (bd fix-bu7d).
    out = _reply(gated, "change 1: inputs=title=Emma", token)

    assert out.status is TurnStatus.COMPLETED
    assert _marker(gated) == "reviewed"
    # The runnable item ran by code (book_by_title, a planning command): its output is on the turn.
    assert any(o.command_name == "Library/book_by_title" for o in out.command_outputs), (
        [o.command_name for o in out.command_outputs], out.answer, _artifacts(out).get(NOT_RUN_ARTIFACT))
    stops = _artifacts(out)[NOT_RUN_ARTIFACT]
    assert len(stops) == 1, [(s["sub_task"], s["command"], s["means"]) for s in stops]
    (stop,) = stops
    assert stop["sub_task"] == 2 and stop["command"] is None and stop["means"] == "from_scratch"
    assert stop["suggested_plan"] == PLAN_TEXT
    assert gated.script.steps == []


def test_a_step_handed_to_the_agent_comes_back_not_run_naming_the_command_it_was(gated, monkeypatch):
    """bd fix-tlny.3: a step the user handed to the agent in the review is not run here (no agent model): it comes back
    as an ad hoc part does, with its request and the plans available here, and its reason names the command it was."""
    _split_into(monkeypatch, [EMMA, JOKE])
    _none_then_review(gated, gated.ctx.process_turn(f"{EMMA} and {JOKE}", approval_surface=HOST), 2)
    token = _token(gated)
    _reply(gated, "agent 1", token)
    gated.script.steps = []

    out = _reply(gated, "accept", token)

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert not any(o.command_name == "Library/book_by_title" for o in out.command_outputs)
    first, second = _artifacts(out)[NOT_RUN_ARTIFACT]
    assert (first["sub_task"], first["command"], first["means"]) == (1, None, "from_scratch")
    assert first["reason"] == ("it was handed to the agent in the review (it was Library/book_by_title), and no agent "
                               "model is set to run it here (LLM_AGENT)")
    assert first["request"] == EMMA and first["available_plans"]
    assert "Library/book_by_title" in {plan["name"] for plan in first["available_plans"]}
    assert second["sub_task"] == 2 and second["suggested_plan"] == PLAN_TEXT
    assert "it was handed to the agent" not in second["reason"]


def test_dont_split_returns_the_request_kept_whole_as_one_not_run_entry(gated, monkeypatch):
    """bd fix-tlny.6, offered in no-agent mode (D1): the ad hoc part 2 was cancelled at its which-command question, so the
    review shows part 1 alone; "don't split" needs no explicit yes here (no agent model), so it runs at once: the whole
    request comes back as ONE not-run entry with the kept-whole reason and a plan for it, and the part dropped at
    resolve is neither a second entry nor a part of the run."""
    from fastworkflow.observability import tracing
    from fastworkflow.review import review_engine
    from fastworkflow.review.review_engine import proposal_of
    from tests import span_tree

    request = f"{EMMA} and {JOKE}"
    _split_into(monkeypatch, [EMMA, JOKE])
    out = gated.ctx.process_turn(request, approval_surface=HOST)
    if _artifacts(out).get("question_kind") == "planning_parameter":
        out = gated.ctx.process_turn("title: Emma", approval_surface=HOST)
    _asks_which_plan(out, 2)
    shown = gated.ctx.process_turn("cancel", approval_surface=HOST)
    assert shown.status is TurnStatus.AWAITING_USER, shown.answer
    record = _open_review(gated)
    assert [item.goal for item in proposal_of(record).items] == [EMMA]
    assert f'Your request: "{request}"\n{review_engine.UNSPLIT_LINE_NO_AGENT}' in shown.answer
    since = len(span_tree.spans(gated.sink))
    gated.script.steps = []

    out = _reply(gated, "don't split", _token(gated))

    assert out.status is TurnStatus.COMPLETED, out.answer
    assert not any(o.command_name == "Library/book_by_title" for o in out.command_outputs)
    (entry,) = _artifacts(out)[NOT_RUN_ARTIFACT]
    assert entry["request"] == request and entry["command"] is None and entry["means"] == "from_scratch"
    assert entry["reason"] == ("it was kept whole in the review, and no agent model is set to run it here (LLM_AGENT)")
    assert entry["suggested_plan"] == PLAN_TEXT and entry["available_plans"]
    parts = [span for span in span_tree.spans(gated.sink)[since:] if span.name == tracing.SPAN_RUN_PART]
    assert [span.attributes["part"] for span in parts] == [1], [span.attributes for span in parts]
    assert "dropped_at_resolve" not in str(parts[0].attributes.get("reason") or "")


def test_an_unattended_turn_stays_unreviewed_in_no_agent_mode(gated, monkeypatch):
    _split_into(monkeypatch, [EMMA, JOKE])
    out = gated.ctx.process_turn(f"{EMMA} and {JOKE}", unattended=True, approval_surface=HOST)

    assert out.status is TurnStatus.COMPLETED
    assert [r for r in gated.store.records if r.command == "review_subtasks"] == []
    assert _marker(gated) == "not_reviewed"
    assert any(stop["sub_task"] == 2 for stop in _artifacts(out)[NOT_RUN_ARTIFACT])


UNVERIFIED_HOST = Surface(kind="host", verified=False, uid=None)
MARS = "plan a trip to Mars"                  # the head, scripted: nothing fits (tests/scripted_head.py, bd fix-s6q8)
HAIKU = "write me a haiku about the weather in Paris"
HOURS = "library_hours"   # the caller names the command (an exact name), which needs no input


def _reviews(gated):
    return [r for r in gated.store.records if r.command == "review_subtasks"]


def test_an_unverified_host_identity_opens_no_review_and_the_runnable_part_runs(gated, monkeypatch):
    # D1: the host approval path takes a reply only from a verified end user, so a review opened for an unverified one
    # could never be accepted. No review is opened; the runnable part runs and the ad hoc part comes back as a stop.
    _split_into(monkeypatch, [HOURS, JOKE])
    asked = gated.ctx.process_turn(f"{HOURS} and {JOKE}", approval_surface=UNVERIFIED_HOST)
    # The ad hoc part asks which plan is meant (a question, not a review: it needs no verified identity).
    _asks_which_plan(asked, 2)
    assert _reviews(gated) == []
    out = gated.ctx.process_turn("none", approval_surface=UNVERIFIED_HOST)

    assert out.status is TurnStatus.COMPLETED
    assert _reviews(gated) == [] and _marker(gated) == "not_reviewed"
    assert any(o.command_name == "library_hours" for o in out.command_outputs)
    (stop,) = _artifacts(out)[NOT_RUN_ARTIFACT]
    assert stop["sub_task"] == 2 and stop["command"] is None and stop["suggested_plan"] == PLAN_TEXT


def test_a_verified_host_identity_opens_the_review_and_yes_with_the_token_accepts_it(gated, monkeypatch):
    _split_into(monkeypatch, [HOURS, JOKE])
    out = _none_then_review(gated, gated.ctx.process_turn(f"{HOURS} and {JOKE}", approval_surface=HOST), 2)
    assert out.status is TurnStatus.AWAITING_USER and _marker(gated) == "open"

    token = _token(gated)
    accepted = _reply(gated, "yes", token)

    assert accepted.status is TurnStatus.COMPLETED and _marker(gated) == "reviewed"
    assert any(o.command_name == "library_hours" for o in accepted.command_outputs)
    assert [s["sub_task"] for s in _artifacts(accepted)[NOT_RUN_ARTIFACT]] == [2]


@pytest.mark.parametrize("surface", [HOST, UNVERIFIED_HOST])
def test_a_turn_where_nothing_would_run_never_opens_a_review(gated, monkeypatch, surface, scripted_head):
    # MARS: no command fits, whatever a locally trained head ranks (one ranked open_book first, well under any bar).
    scripted_head({MARS: NOTHING_FITS})
    _split_into(monkeypatch, [JOKE, MARS])
    asked = gated.ctx.process_turn(f"{JOKE} and {MARS}", approval_surface=surface)
    # No review; each ad hoc part asks which plan is meant when the turn reaches it.
    _asks_which_plan(asked, 1)
    assert _reviews(gated) == []
    asked = gated.ctx.process_turn("none", approval_surface=surface)
    _asks_which_plan(asked, 2)
    out = gated.ctx.process_turn("none", approval_surface=surface)

    assert out.status is TurnStatus.COMPLETED
    assert _reviews(gated) == [] and _marker(gated) == "not_reviewed"
    assert [s["sub_task"] for s in _artifacts(out)[NOT_RUN_ARTIFACT]] == [1, 2]
    assert not any(o.command_name.startswith("Library/") for o in out.command_outputs)


# ---------------------------------------------------------------- a lone weak candidate is asked, not bound (fix-v9wp)

#: What a trained library head answered for MARS in the Library context (bd fix-v9wp): not confident, the core commands
#: (no plan choices) first, then open_book alone at 0.162, under the 0.2 floor of a candidate.
MARS_HEAD = {MARS: {"IntentDetection/go_up": 0.211, "IntentDetection/what_can_i_do": 0.163, "Library/open_book": 0.162}}


def test_a_lone_candidate_under_the_floor_is_asked_about_not_bound(gated, monkeypatch, scripted_head):
    scripted_head(MARS_HEAD)
    _split_into(monkeypatch, [MARS])
    asked = gated.ctx.process_turn(MARS, approval_surface=HOST)

    # The which-plan question, open_book listed first as the closest choice; no value of it asked, no review.
    artifacts = _artifacts(asked)
    assert asked.status is TurnStatus.AWAITING_USER
    assert artifacts.get("question_kind") == "plan_choice", artifacts
    assert "parameter_request" not in artifacts and _reviews(gated) == []
    choices = artifacts["plan_choice"]["choices"]
    assert choices[0]["name"] == "Library/open_book" and choices[0]["closest"]
    assert "book_uid" not in asked.answer

    # The question still works: picking open_book binds it, and only then is its value asked for.
    picked = gated.ctx.process_turn("open_book", approval_surface=HOST)
    after = _artifacts(picked)
    assert after.get("question_kind") == "planning_parameter", after
    assert "book_uid" in str(after["parameter_request"])


def test_a_lone_candidate_at_or_above_the_floor_is_bound_as_before(gated, monkeypatch, scripted_head):
    scripted_head({MARS: {"IntentDetection/go_up": 0.4, "Library/open_book": 0.35}})
    _split_into(monkeypatch, [MARS])
    asked = gated.ctx.process_turn(MARS, approval_surface=HOST)

    # Bound with no which-command question; the turn is reviewed (nobody chose the candidate), so its missing value is
    # shown open in the review, not asked first (bd fix-tlny.5).
    artifacts = _artifacts(asked)
    assert artifacts.get("question_kind") == "review", artifacts
    (item,) = artifacts["review"]["items"]
    assert item["command"] == "Library/open_book" and item["blocking"] is True
    assert {field["name"]: field["state"] for field in item["fields"]}["book_uid"] == "missing"


def test_an_unattended_turn_with_a_lone_weak_candidate_runs_nothing(gated, monkeypatch, scripted_head):
    scripted_head(MARS_HEAD)
    _split_into(monkeypatch, [MARS])
    out = gated.ctx.process_turn(MARS, approval_surface=UNVERIFIED_HOST, unattended=True)

    assert out.status is TurnStatus.COMPLETED
    assert not any(o.command_name.startswith("Library/") for o in out.command_outputs)
    (stop,) = _artifacts(out)[NOT_RUN_ARTIFACT]
    assert stop["command"] is None and stop["means"] == "from_scratch"


# ---------------------------------------------------------------- D2: a part runs bound only on a confident match


def _draft(gated, sub_task):
    from fastworkflow.review import review_proposals

    return review_proposals.draft_round1_proposal(gated.wf, [sub_task]).items[0]


def test_an_unconfident_match_is_not_run_here_with_the_planners_suggestion(gated, monkeypatch):
    # The end-to-end run bound this poem request to a find-by-title command: the local model only ranks it among its
    # candidates and the remote model gives no answer, so the draft (which binds only a match) leaves it ad hoc.
    assert _draft(gated, HAIKU).means.kind == "from_scratch"

    # Unattended: what is not run is the subject (an attended turn asks which plan is meant first).
    _split_into(monkeypatch, [HAIKU, JOKE])
    out = gated.ctx.process_turn(f"{HAIKU} and {JOKE}", approval_surface=UNVERIFIED_HOST, unattended=True)

    assert out.status is TurnStatus.COMPLETED
    assert not any(o.command_name.startswith(("Record/", "Library/")) for o in out.command_outputs)
    stops = _artifacts(out)[NOT_RUN_ARTIFACT]
    assert [(s["sub_task"], s["command"], s["means"]) for s in stops] == [(1, None, "from_scratch"),
                                                                          (2, None, "from_scratch")]
    assert stops[1]["suggested_plan"] == PLAN_TEXT


def test_a_confident_match_runs_bound(gated, monkeypatch, scripted_head):
    # The remote model's confident pick (scripted by the fixture above) and the local model's confident label both bind.
    scripted_head(FIND_ANSWER)
    assert _draft(gated, EMMA).means.name == "Library/book_by_title"
    head = _draft(gated, FIND)
    assert (head.means.kind, head.means.name) == ("plain", "Library/find_member")


def test_a_write_command_never_runs_from_an_unconfident_match(gated):
    from fastworkflow.review import review_proposals
    from fastworkflow.core.command_writes import write_commands

    assert "Record/add_note" in write_commands(gated.wf.folderpath)
    reminder = "draft a reminder email to each member with an overdue loan"
    # A best-ranked draft bound a note-writing planning command to it (the end-to-end defect); the draft binds only a
    # match, so it is ad hoc.
    assert _draft(gated, reminder).means == review_proposals.Means()


def test_a_part_that_ran_bound_names_its_command_in_the_answer(gated, monkeypatch):
    # Unattended: the answer of the part that ran is the subject (an attended turn asks about the ad hoc part first).
    _split_into(monkeypatch, [HOURS, JOKE])
    out = gated.ctx.process_turn(f"{HOURS} and {JOKE}", approval_surface=UNVERIFIED_HOST, unattended=True)

    assert "(Ran library_hours.)" in out.answer




# ---------------------------------------------------------------- D3: the deterministic path says why it did not plan

UNROUTABLE = "calculate 17 times 23 and then convert the result to Roman numerals"
#: The head's answer for UNROUTABLE, scripted (tests/scripted_head.py, bd fix-s6q8): unsure between two counting
#: commands, so the reply offers candidates. A locally trained head may read it as a bare value instead.
UNROUTABLE_CANDIDATES = {UNROUTABLE: {"Library/count_books": 0.35, "Library/count_overdue": 0.30}}


def _deterministic_fallback(gated):
    gated.ctx._run_as_agent = False     # the CLI's fallback: no agent model, so the session answers deterministically
    gated.wf.context.pop("run_as_agent", None)


def test_an_unroutable_request_that_offers_candidates_is_answered_as_in_deterministic_mode(gated, scripted_head):
    # D3 (narrowed): the reply lists candidate commands, so the user just picks one: no "not planned" note.
    from fastworkflow.core import no_agent_mode

    scripted_head(UNROUTABLE_CANDIDATES)
    _deterministic_fallback(gated)
    out = gated.ctx.process_turn(UNROUTABLE)

    asked = _artifacts(out)
    assert asked.get("question_kind") == "plan_choice" and asked["plan_choice"]["choices"], out.answer
    assert out.answer.startswith("Ambiguous intent error"), out.answer
    assert no_agent_mode.NOT_PLANNED_NOTE not in out.answer and "no agent model" not in out.answer, out.answer


def test_the_note_is_added_when_a_reply_offers_no_candidate_command(gated):
    from fastworkflow.core import no_agent_mode
    from fastworkflow.engine.command_executor import _no_agent_note

    class Route:
        handled = routed = False
        command_name = parameter_request = plan_choice = None

    _deterministic_fallback(gated)
    cme = gated.ctx._cme_workflow
    assert _no_agent_note(Route(), cme) == f"\n{no_agent_mode.NOT_PLANNED_NOTE}"
    with_candidates = Route()
    with_candidates.plan_choice = {"choices": [{"name": "Library/find_book"}, {"name": "Library/open_book"}]}
    assert _no_agent_note(with_candidates, cme) == ""
    empty = Route()
    empty.plan_choice = None
    assert _no_agent_note(empty, cme) == f"\n{no_agent_mode.NOT_PLANNED_NOTE}"


def test_the_same_request_is_answered_as_before_when_an_agent_model_is_set(gated):
    gated.ctx._run_as_agent = False
    gated.wf.context.pop("run_as_agent", None)
    gated.ctx._cme_workflow.context.pop("no_agent_mode")   # bound only when no agent model is specified
    out = gated.ctx.process_turn(UNROUTABLE)

    assert "agent model" not in out.answer, out.answer
    assert out.answer



# ---------------------------------------------------------------- D2: a confident local planning label decides alone

SUMMARY = "run the library summary"      # heads: one confident label, the planning command Library/overdue_summary


@pytest.mark.parametrize("distribution", [{"none": 0.95}, {"none": 0.3}, None],
                         ids=["remote_none_confident", "remote_none_unsure", "remote_silent"])
def test_a_confident_local_planning_label_is_checked_by_the_remote_model_and_never_runs_unreviewed(
        gated, monkeypatch, distribution):
    """Rewritten for bd fix-o1lg.2 (it pinned the opposite: a confident local planning label decided alone, on the fast
    path). A local model's planning pick is checked by the remote model; when that does not confirm it (none, unsure,
    or no answer) the part is asked about before anything runs, never run unreviewed."""
    asked = script_matcher(monkeypatch, {} if distribution is None else {SUMMARY: distribution})
    out = gated.ctx.process_turn(SUMMARY, approval_surface=UNVERIFIED_HOST)
    assert _marker(gated) != "fast_path" and SUMMARY in asked
    assert out.status is TurnStatus.AWAITING_USER and _artifacts(out)["question_kind"] == "plan_choice"
    assert "Library/overdue_summary" in [each["name"] for each in _artifacts(out)["plan_choice"]["choices"]]


def test_a_confident_local_plain_command_is_bound_whatever_the_remote_model_would_say(gated, monkeypatch,
                                                                                      scripted_head):
    scripted_head(FIND_ANSWER)
    asked = script_matcher(monkeypatch, {FIND: {"none": 0.95}})
    means = _draft(gated, FIND).means
    assert (means.kind, means.name) == ("plain", "Library/find_member") and asked == []


# ---------------------------------------------------------------- the rendered review text marks an item that will not run

SUFFIX = " - not run here (no agent model); a suggested plan is returned"


def _lines(text):
    return [line for line in text.splitlines() if line[:2] in ("1.", "2.", "3.")]


def test_the_review_text_marks_an_ad_hoc_item_on_first_render_and_after_an_edit(gated, monkeypatch):
    _split_into(monkeypatch, [EMMA, JOKE])
    out = _none_then_review(gated, gated.ctx.process_turn(f"{EMMA} and {JOKE}", approval_surface=HOST), 2)
    record = _open_review(gated)
    first = _lines(record.rendering)
    assert not first[0].endswith(SUFFIX) and first[1].endswith(SUFFIX), first
    assert out.answer.count(SUFFIX) == 1
    token = _token(gated)

    # An edit that leaves item 2 ad hoc and one that makes item 1 ad hoc: the marker follows the means, in the
    # re-render, and the hash is that of the text shown.
    edited = _reply(gated, "change 2: outcome=a short joke", token)
    assert edited.status is TurnStatus.AWAITING_USER, edited.answer
    assert _lines(record.rendering)[1].endswith(SUFFIX)
    from fastworkflow.review.review_engine import rendering_hash
    assert record.rendering_hash == rendering_hash(record.rendering)
    revised = _reply(gated, "change 1: means=from_scratch", token)
    assert revised.status is TurnStatus.AWAITING_USER
    assert all(line.endswith(SUFFIX) for line in _lines(record.rendering)), record.rendering

    # The reply reader is unaffected: an edit that drops the marked item still parses, and accept still runs.
    dropped = _reply(gated, "drop 2", token)
    assert dropped.status is TurnStatus.AWAITING_USER, dropped.answer
    assert SUFFIX not in "\n".join(_lines(record.rendering)[1:])
    # The one item left is ad hoc: accepting reaches it, and it ends as not run (nothing is asked after the review).
    done = _reply(gated, "accept", token)
    assert done.status is TurnStatus.COMPLETED and _artifacts(done)[NOT_RUN_ARTIFACT][0]["command"] is None


def test_with_an_agent_model_the_review_text_is_what_it_always_was(gated):
    from fastworkflow.review import review_engine, review_proposals

    proposal = review_proposals.SubTaskProposal(items=[review_proposals.SubTask(goal=EMMA),
                                                       review_proposals.SubTask(goal=JOKE)])
    assert any(item.means.kind == "from_scratch" for item in proposal.items)
    plain = review_engine.prompt_for(proposal, gated.wf)
    assert SUFFIX not in plain and plain == review_engine.prompt_for(proposal, gated.wf, no_agent=False)
    marked = review_engine.prompt_for(proposal, gated.wf, no_agent=True)
    # With an agent model each ad hoc item also says the agent works it out (bd fix-i438.8); with none it is not run here.
    ad_hoc = "\n   " + review_proposals.ad_hoc_line([])
    assert plain.count(ad_hoc) == 2 and ad_hoc not in marked
    assert marked.replace(SUFFIX, "") == plain.replace(ad_hoc, "") and SUFFIX in marked
