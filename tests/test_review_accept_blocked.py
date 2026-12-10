"""No accept of the review while a bound step has an open value (bd fix-tlny.4).

A step whose command stays checked never runs with a missing or refused value: an accept (a yes, an accept cue, an
accept that leads a reply with no edit in it, the review head's confirm) is refused with reason ``values missing`` and a
message that names each blocked step and how to give its values or hand it to the agent (``agent N``). One predicate
(``review_proposals.blocks``, on top of ``open_values``) decides it for the accept and the review text; what it leaves
alone matters as much (a step never drafted for its command, an execution step's value the agent finds, an ad hoc or
handed step). The accept reads facts worked out again from the items' inputs (``rechecked``, no model call).

Real components, no mocks. Part 1 is the policy on hand-built proposals (no workflow: the stored facts are read). Part 2
is the policy with the library copy (fresh facts, and the scenario of bd fix-nqm2 with drafting on, the extractor
scripted). A whole review (the reply's text, the span, the cap) is in tests/test_review_write_needs_yes.py.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from fastworkflow.utils.display_names import display_name

from fastworkflow.review.review_engine import (
    ProposalReplyPolicy, Verdict, VALUES_MISSING_REASON, apply_edits)
from fastworkflow.review.review_proposals import (
    BLOCKED_STEP_SUFFIX, CANNOT_RUN_HEAD, Means, SubTask, SubTaskInput, SubTaskProposal, blocks, handed_to_agent)
from fastworkflow.review import review_proposals

from tests.test_approval_binding import annotated_library  # noqa: F401
from tests.test_drafted_subtask_inputs import EMMA, _framework, library, scripted  # noqa: F401
from tests.conftest import no_local_model, script_matcher

# The steps are bound to the library's execution commands; an execution step's missing required value blocks with
# an agent model too

BY_TITLE = "Library/book_by_title"
AUTHOR = "Library/author_books"
FIND = "Library/find_member"


def _never_read(text, proposal):
    raise AssertionError(f"a model reader was asked about {text!r}")


def _missing_title(**update) -> SubTask:
    """An execution step drafted for book_by_title whose title is missing (it blocks)."""
    return SubTask(goal="who wrote Emma", means=Means(kind="plain", name=BY_TITLE),
                   check="missing required argument title", check_missing=["title"], check_by="guards",
                   drafted_means=BY_TITLE).model_copy(update=update)


def _fine() -> SubTask:
    return SubTask(goal="books by Austen", means=Means(kind="plain", name=AUTHOR), drafted_means=AUTHOR,
                   inputs=[SubTaskInput(name="author", value="Austen")])


def _plan(*items: SubTask) -> SubTaskProposal:
    return SubTaskProposal(items=list(items) or [_missing_title(), _fine(), SubTask(goal="tell a joke")])


# ----------------------------------------------------------------------
# Part 1: the policy and the predicate, on the stored facts
# ----------------------------------------------------------------------


@pytest.mark.parametrize("reply", ["yes", "Yes.", "accept", "ok", "go ahead", "looks good", "lgtm", "sounds good"])
def test_every_accept_is_refused_while_a_step_blocks(reply):
    decision = ProposalReplyPolicy(_never_read).decide(_plan(), reply)
    assert decision.verdict is Verdict.REFUSE and decision.reason == VALUES_MISSING_REASON
    assert decision.edits == ()
    assert decision.message == "\n".join([
        CANNOT_RUN_HEAD,
        f"Step 1, {_runs(BY_TITLE)}: title is missing.",
        'For each step, give the values (for example "change 1: title=...") or reply "agent N" to have the agent work '
        'that step out instead. Then reply yes if the review is shown again.'])


def test_an_accept_leading_a_reply_with_no_edit_is_refused_too():
    decision = ProposalReplyPolicy(lambda text, proposal: []).decide(_plan(), "yes, but only list them")
    assert decision.verdict is Verdict.REFUSE and decision.reason == VALUES_MISSING_REASON


def test_the_same_accept_runs_once_nothing_blocks():
    for reply in ("yes", "go ahead", "looks good"):
        assert ProposalReplyPolicy(_never_read).decide(_plan(_fine(), SubTask(goal="tell a joke")), reply).verdict \
            is Verdict.CONFIRM


def test_an_edit_or_a_decline_is_not_refused():
    policy = ProposalReplyPolicy(_never_read)
    # the value given leaves no step blocked, so the reply runs (bd fix-bu7d: CONFIRM carrying the edit) ...
    given = policy.decide(_plan(), "change 1: inputs=title=Emma")
    assert given.verdict is Verdict.CONFIRM and [edit.value for edit in given.edits] == ["title=Emma"]
    # ... and is shown back as before while another step still blocks
    assert policy.decide(_plan(_missing_title(), _missing_title()), "change 1: inputs=title=Emma").verdict \
        is Verdict.EDIT
    assert policy.decide(_plan(), "agent 1").verdict is Verdict.EDIT
    assert policy.decide(_plan(), "no").verdict is Verdict.DECLINE


def test_each_reason_has_its_own_wording():
    two_missing = SubTask(goal="tell Ann", means=Means(kind="plain", name="Library/member_report"),
                          check="missing required argument member, text", check_missing=["member", "text"],
                          check_screened={"member": "'it' is a pronoun, not a value"}, check_by="guards",
                          drafted_means="Library/member_report")
    screened = _missing_title(check_screened={"title": "'it' is a pronoun, not a value"})
    refused_by_guard = _missing_title(check="title='Dune' is not written in the request", check_missing=[],
                                      check_refused=["title"], check_reasons={"title": "is not written in the request"},
                                      inputs=[SubTaskInput(name="title", value="Dune", drafted=True)])
    refused_by_validator = SubTask(goal="find Ann", means=Means(kind="plain", name=FIND), drafted_means=FIND,
                                   check="no member is called Ann", check_refused=["query"],
                                   check_reasons={"query": "no member is called Ann"}, check_by="validators")
    no_field = SubTask(goal="find Ann", means=Means(kind="plain", name=FIND), drafted_means=FIND,
                       check="give a name or an id, not both", check_by="validators",
                       refused_without_field="give a name or an id, not both")
    # no agent model: a guard's refusal of an execution step's value is the user's too (with one it is the agent's)
    message = ProposalReplyPolicy(_never_read, no_agent=True).decide(
        _plan(two_missing, screened, refused_by_guard, refused_by_validator, no_field), "yes").message
    assert message.splitlines()[1:-1] == [
        "Step 1, runs member report (Library/member_report): member and text are missing (the member 'it' is a pronoun, not a value).",
        f"Step 2, {_runs(BY_TITLE)}: title is missing ('it' is a pronoun, not a value).",
        f"Step 3, {_runs(BY_TITLE)}: title is not written in the request.",
        f"Step 4, {_runs(FIND)}: query is refused: no member is called Ann.",
        f'Step 5, {_runs(FIND)}: it cannot run as shown: give a name or an id, not both; choose another command '
        f'("step 5: use <command>") or hand it to the agent ("agent 5").']
    assert 'for example "change 1: member=..."' in message.splitlines()[-1]


@pytest.mark.parametrize("item", [
    # never drafted for its command (drafting off, a failed draft): the run drafts it
    _missing_title(drafted_means=""),
    _missing_title(drafted_means="Library/other"),
    # an execution step's missing value that another command's output fills (``from_command_output``), or a
    # guard-refused value, with an agent model: the agent finds it
    SubTask(goal="open a member", means=Means(kind="plain", name="Library/open_member"),
            drafted_means="Library/open_member", check="missing required argument member_uid",
            check_missing=["member_uid"], check_by="guards", check_output_filled=["member_uid"]),
    SubTask(goal="find Ann", means=Means(kind="plain", name=FIND), drafted_means=FIND, check="query='<q>' refused",
            check_refused=["query"], check_reasons={"query": "is a placeholder"}, check_by="guards"),
    # a value an earlier part produces
    _missing_title(inputs=[SubTaskInput(name="title", from_subtask=1)]),
    # an ad hoc step, and a step handed to the agent
    SubTask(goal="tell a joke"),
    handed_to_agent(_missing_title()),
], ids=["not_drafted", "drafted_for_another", "exec_missing", "exec_guard_refused", "from_earlier", "ad_hoc",
        "handed"])
def test_what_does_not_block(item):
    assert not blocks(item, no_agent=False)
    assert ProposalReplyPolicy(_never_read).decide(_plan(_fine(), item), "yes").verdict is Verdict.CONFIRM


ADD_NOTE = "Record/add_note"


def _note_missing_text(**update) -> SubTask:
    """An execution step drafted for add_note whose required ``text`` (no default, no ``from_command_output``) is
    missing."""
    return SubTask(goal="add a note to Dune", means=Means(kind="plain", name=ADD_NOTE), drafted_means=ADD_NOTE,
                   check="missing required argument text", check_missing=["text"],
                   check_by="guards").model_copy(update=update)


def test_an_execution_steps_missing_value_that_no_output_fills_blocks_with_an_agent_model():
    """A missing required field with no default and no ``from_command_output`` on a bound execution
    step is the user's to give in agent mode too, so it blocks the accept and is named in the message; the same step's
    ``from_command_output`` field stays the agent's."""
    item = _note_missing_text()
    assert blocks(item, no_agent=False) and blocks(item, no_agent=True)
    facts = review_proposals.open_values(item, no_agent=False)
    assert facts.missing == ("text",) and facts.invalid == ()
    decision = ProposalReplyPolicy(_never_read).decide(_plan(item), "yes")
    assert decision.verdict is Verdict.REFUSE and decision.reason == VALUES_MISSING_REASON
    assert f"Step 1, {_runs(ADD_NOTE)}: text is missing." in decision.message.splitlines()
    # a field another command's output fills is not opened beside it
    both = _note_missing_text(check_missing=["record_uid", "text"], check_output_filled=["record_uid"])
    assert review_proposals.open_values(both, no_agent=False).missing == ("text",)
    assert review_proposals.open_values(both, no_agent=True).missing == ("record_uid", "text")
    # a guard's refusal beside the missing value stays the agent's: only the missing value is opened
    guarded = _note_missing_text(check_refused=["kind"], check_reasons={"kind": "is not written in the request"})
    assert review_proposals.open_values(guarded, no_agent=False).invalid == ()
    # never drafted for its command: the run drafts it, as before
    assert not blocks(_note_missing_text(drafted_means=""), no_agent=False)


def test_the_check_text_cannot_unblock_a_step():
    """The hidden facts are read, never ``check``: a step whose check line was emptied still blocks."""
    assert blocks(_missing_title(check=""), no_agent=False)
    assert ProposalReplyPolicy(_never_read).decide(_plan(_missing_title(check="")), "yes").verdict is Verdict.REFUSE


def test_no_agent_mode_blocks_what_the_gate_asks_and_words_the_way_out_by_its_effect():
    not_drafted = _missing_title(drafted_means="")
    exec_missing = SubTask(goal="open a member", means=Means(kind="plain", name="Library/open_member"),
                           check="missing required argument member_uid", check_missing=["member_uid"],
                           check_by="guards")
    assert blocks(not_drafted, no_agent=True) and blocks(exec_missing, no_agent=True)
    assert not blocks(not_drafted, no_agent=False) and not blocks(exec_missing, no_agent=False)
    message = ProposalReplyPolicy(_never_read, no_agent=True).decide(_plan(not_drafted, exec_missing), "yes").message
    assert message.splitlines() == [
        CANNOT_RUN_HEAD,
        f"Step 1, {_runs(BY_TITLE)}: title is missing.",
        "Step 2, runs open member (Library/open_member): member UID is missing.",
        'For each step, give the values (for example "change 1: title=...") or reply "agent N" to leave that step '
        'unrun and get a suggested plan for it (no agent model is set here). Then reply yes if the review is shown '
        'again.']


def test_a_blocked_steps_line_says_how_to_hand_it_over_and_only_a_blocked_one():
    text = _plan(_missing_title(), _missing_title(drafted_means="")).user_rendering()
    lines = text.splitlines()
    assert lines[3].endswith('to give it. ' + BLOCKED_STEP_SUFFIX.format(index=1))
    # not drafted for its command with an agent model: no check line and no hand-over line (the run drafts it)
    assert lines[4:] == ["2. who wrote Emma", "   runs book by title (Library/book_by_title)"]
    no_agent = _plan(_missing_title()).user_rendering(no_agent=True).splitlines()
    assert no_agent[3].endswith('Or reply "agent 1" to leave this step unrun with a suggested plan.')


def test_a_refusal_that_names_no_field_gets_a_line_when_it_blocks():
    """An execution step with an agent model shows no check line of its own for a refusal that names no field: when it
    blocks, its line says so, with the way out."""
    no_field = SubTask(goal="find Ann", means=Means(kind="plain", name=FIND), drafted_means=FIND,
                       check="give a name or an id, not both", check_by="validators",
                       refused_without_field="give a name or an id, not both")
    lines = _plan(no_field).user_rendering().splitlines()
    assert lines[3] == ("   Cannot run as shown: give a name or an id, not both. "
                        + BLOCKED_STEP_SUFFIX.format(index=1))


def test_a_switch_clause_with_an_accept_in_the_same_reply_applies_the_switch():
    """The rest of a reply beside a switch clause is read without the accept's checks (``_decide``): ``step 2: use the
    agent; yes`` hands step 2 over while step 1 blocks, instead of losing the switch to the refused accept."""
    for reply in ("step 2: use the agent; yes", "yes, step 2: use the agent"):
        decision = ProposalReplyPolicy(_never_read).decide(_plan(), reply)
        assert decision.verdict is Verdict.EDIT, (reply, decision)
        edited = apply_edits(_plan(), list(decision.edits))
        assert edited.items[1].handed_from == f"plain:{AUTHOR}"


def test_cannot_run_lists_the_blocked_steps():
    assert _plan().cannot_run(no_agent=False) == [1]
    assert _plan(_fine(), _missing_title(), _missing_title(drafted_means="")).cannot_run(no_agent=True) == [2, 3]
    assert _plan(_fine()).cannot_run_message(no_agent=False) == ""


# ----------------------------------------------------------------------
# Part 2: fresh facts, and bd fix-nqm2 (the library copy, drafting on)
# ----------------------------------------------------------------------


@pytest.fixture
def no_heads(monkeypatch):
    no_local_model(monkeypatch)


def _host(library):
    return SimpleNamespace(_app_workflow=library, _current_planner_lm=None)


def test_the_accept_reads_facts_worked_out_again(library):
    """A review saved with a refusal the inputs no longer earn (a typed title the goal does not write) is accepted: the
    accept rechecks each item; read from the stored facts alone the same review is refused."""
    stale = _missing_title(check="title='Persuasion' is not written in the request", check_missing=[],
                           check_refused=["title"], check_reasons={"title": "is not written in the request"},
                           inputs=[SubTaskInput(name="title", value="Persuasion")])
    # with no agent model, so the stored guard refusal blocks (with one, a guard's refusal of an execution step's value
    # is the agent's and blocks nothing)
    assert ProposalReplyPolicy(_never_read, no_agent=True).decide(_plan(stale), "yes").verdict is Verdict.REFUSE
    assert ProposalReplyPolicy(_never_read, app_workflow=library, no_agent=True).decide(_plan(stale), "yes").verdict \
        is Verdict.CONFIRM


ADDED = "show every book by this author"


def test_a_step_added_in_the_review_that_lacks_a_required_value_cannot_be_accepted(library, scripted, no_heads,
                                                                                  monkeypatch):
    """bd fix-nqm2: a reply adds a step whose goal binds a command and gives no value for its required argument. With
    drafting on the added step is drafted for its command, its missing author blocks the accept, and the message names
    it; giving the value lets the accept through."""
    script_matcher(monkeypatch, {EMMA: {BY_TITLE: 0.95, "none": 0.0}, ADDED: {AUTHOR: 0.95, "none": 0.0}})
    scripted({"reasoning": "the title", "title": "Emma"}, {"reasoning": "no author", "author": "NOT_FOUND"},
             {"reasoning": "still none", "author": "NOT_FOUND"})
    draft = review_proposals.draft_round1_proposal(library, [EMMA])
    policy = ProposalReplyPolicy(_never_read, app_workflow=library)
    edits = policy.decide(draft, f"add after 1: goal={ADDED}").edits
    added = apply_edits(draft, list(edits)).revised(_host(library), draft)
    assert added.items[1].means == Means(kind="plain", name=AUTHOR)
    assert added.items[1].drafted_means == AUTHOR and added.items[1].check_missing == ["author"]

    decision = policy.decide(added, "yes")

    assert decision.verdict is Verdict.REFUSE and decision.reason == VALUES_MISSING_REASON
    assert f"Step 2, {_runs(AUTHOR)}: author is missing." in decision.message.splitlines()
    given = apply_edits(added, list(policy.decide(added, "change 2: author=Austen").edits)).revised(
        _host(library), added)
    assert policy.decide(given, "yes").verdict is Verdict.CONFIRM


def _runs(name: str) -> str:
    """How the review names the command a step runs (bd fix-dxhw: display name, raw name beside it)."""
    return f"runs {display_name(name)} ({name})"
