"""The offered name alone is the reply, and a reply that gives the open values runs (bd fix-bu7d, step 3).

When a review has exactly ONE refused value whose validator offers values (``fastworkflow.Refused(suggestions=...)``,
``review_proposals.offered_value``), a reply that is exactly one of the offered names is read in code as
``change N: inputs=<field>=<name>`` (``review_engine.bare_name_edit``), after every other reply form code reads and
before the review head and any model. A reply that only gives values (that form, or typed ``change N: <field>=...``
edits) on a review that could not be accepted, after which no step blocks, runs in the same reply when the turn needs no
explicit yes (CONFIRM carrying the edits, the mechanism "don't split" uses); a turn that changes data is shown once more
for the yes.

Real components, no mocks. Part 1 is the reader on hand-built proposals (the stored facts are read, no workflow). Part 2
is the policy with the library copy (fresh facts; a planning step drafted by the scripted extractor) and with an
execution command whose validator offers a name. Whole reviews and turns are in tests/test_review_offered_value_turns.py.
"""
from __future__ import annotations

from pathlib import Path

import pytest

import fastworkflow
from fastworkflow.review import review_engine, review_proposals
from fastworkflow.review.review_engine import (
    Change, Drop, ProposalReplyPolicy, Verdict, VALUES_MISSING_REASON, apply_edits, bare_name_edit, reply_forms)
from fastworkflow.review.review_proposals import Means, SubTask, SubTaskInput, SubTaskProposal, offered_value

from tests.test_approval_binding import annotated_library  # noqa: F401
from tests.test_drafted_subtask_inputs import (  # noqa: F401
    RJA, RJA_REFUSAL, _LEND_COPY, _PlannerLM, _framework, _workflow, library, scripted, singular_workflow)

REPORT = "Library/member_report"
BY_TITLE = "Library/book_by_title"
TAKES_RAJ = Change(index=1, field="inputs", value="member='Raj Patel'")


def _never_read(text, proposal):
    raise AssertionError(f"a model reader was asked about {text!r}")


def _refused(*names: str, **update) -> SubTask:
    """A planning step whose drafted member its validator refused, offering *names* (the facts ``rechecked`` stores)."""
    return SubTask(goal=RJA, means=Means(kind="planning", name=REPORT), drafted_means=REPORT, check=RJA_REFUSAL,
                   check_refused=["member"], check_reasons={"member": RJA_REFUSAL}, check_by="validators",
                   check_suggestions={"member": list(names or ("Raj Patel",))},
                   refused_values={"member": "rja patel"}).model_copy(update=update)


def _fine() -> SubTask:
    return SubTask(goal="who wrote Emma", means=Means(kind="planning", name=BY_TITLE), drafted_means=BY_TITLE,
                   inputs=[SubTaskInput(name="title", value="Emma")])


def _plan(*items: SubTask) -> SubTaskProposal:
    return SubTaskProposal(items=list(items) or [_refused()])


# ----------------------------------------------------------------------
# Part 1: the reader, on the stored facts
# ----------------------------------------------------------------------


@pytest.mark.parametrize("reply", ["Raj Patel", "raj patel", "  RAJ   PATEL ", "'Raj Patel'", '"raj patel"',
                                   "Raj Patel.", "raj patel!", '"Raj Patel".', "'raj patel.'"])
def test_a_reply_that_is_exactly_the_offered_name_is_that_edit_in_the_offers_spelling(reply):
    decision = ProposalReplyPolicy(_never_read).decide(_plan(), reply)
    assert decision.edits == (TAKES_RAJ,) and decision.reason == "typed edits"
    edited = apply_edits(_plan(), list(decision.edits)).items[0]
    assert [(each.name, each.value) for each in edited.inputs] == [("member", "Raj Patel")]
    assert edited.refused_values == {}                    # the refused drafted value never comes back


@pytest.mark.parametrize("reply", ["Raj", "Raj Patel please", "use Raj Patel", "Raj Patel, thanks", "1", "the first"])
def test_anything_but_the_whole_name_is_not_read_as_it(reply):
    """Not a piece of the reply, not a fragment of the name, and not the listed number: a bare ``1`` in a review could
    as well mean step 1, so numbers are left out. Such a reply goes to the reader as before."""
    asked: list[str] = []

    def reader(text, proposal):
        asked.append(text)
        return []

    assert bare_name_edit(_plan(), reply) is None
    assert ProposalReplyPolicy(reader).decide(_plan(), reply).verdict is Verdict.REPROMPT and asked == [reply]


def test_the_step_and_field_are_the_one_refused_value_wherever_it_is():
    plan = _plan(_fine(), SubTask(goal="tell a joke"), _refused())
    assert offered_value(plan.items, no_agent=False) == (3, "member", ("Raj Patel",))
    assert bare_name_edit(plan, "raj patel") == Change(index=3, field="inputs", value="member='Raj Patel'")


def test_with_two_refused_values_that_offer_names_a_bare_name_is_not_read():
    """It could not say which value it is for: nothing is guessed, and the typed ``change N: field=...`` is the way."""
    plan = _plan(_refused(), _refused("Raj Patel", "Ann Lee"))
    assert offered_value(plan.items, no_agent=False) is None and bare_name_edit(plan, "Raj Patel") is None
    assert ProposalReplyPolicy(lambda text, proposal: []).decide(plan, "Raj Patel").verdict is Verdict.REPROMPT
    lines = plan.user_rendering().splitlines()
    assert 'Reply "change 1: member=\'Raj Patel\'" to use it, or "change 1: member=..." to give another.' in lines[3]
    assert 'Reply "Raj Patel"' not in plan.user_rendering()
    assert [form["kind"] for form in reply_forms("", plan)].count(review_engine.OFFERED_VALUE_KIND) == 0
    typed = ProposalReplyPolicy(_never_read).decide(plan, "change 2: inputs=member='Ann Lee'")
    assert typed.edits == (Change(index=2, field="inputs", value="member='Ann Lee'"),)


def test_several_offered_names_are_each_a_reply_and_two_alike_are_not_told_apart():
    plan = _plan(_refused("Raj Patel", "Raja Patil"))
    line = plan.user_rendering().splitlines()[3]
    assert f'Cannot run as shown: {RJA_REFUSAL}. Reply "Raj Patel" or "Raja Patil" to use one, ' \
           'or "change 1: member=..." to give another.' in line
    assert bare_name_edit(plan, "raja patil") == Change(index=1, field="inputs", value="member='Raja Patil'")
    assert [(form["reply"], form["item"], form["field"]) for form in reply_forms("", plan)
            if form["kind"] == review_engine.OFFERED_VALUE_KIND] == [("Raj Patel", 1, "member"),
                                                                    ("Raja Patil", 1, "member")]
    alike = _plan(_refused("Raj Patel", "raj patel"))
    assert bare_name_edit(alike, "Raj Patel") is None


def test_an_offered_name_another_reply_form_reads_stays_that_form():
    """Precedence: the bare name is read only when no other form code reads takes the reply. A validator that offers
    ``yes``, ``no``, ``cancel`` or ``drop 2`` gets the accept (refused here: the step still blocks), the decline or the
    typed edit, and the review does not offer those names as a bare reply; the one it can read is offered."""
    plan = _plan(_refused("yes", "no", "cancel", "drop 2", "agent 1", "looks good", "Ann Lee"), _fine())
    policy = ProposalReplyPolicy(_never_read)
    accepted = policy.decide(plan, "yes")
    assert accepted.verdict is Verdict.REFUSE and accepted.reason == VALUES_MISSING_REASON
    assert policy.decide(plan, "looks good").reason == VALUES_MISSING_REASON
    assert policy.decide(plan, "no").verdict is Verdict.DECLINE
    assert policy.decide(plan, "cancel").verdict is Verdict.DECLINE
    assert policy.decide(plan, "drop 2").edits == (Drop(index=2),)
    assert policy.decide(plan, "agent 1").edits == (Change(index=1, field="means", value="from_scratch"),)
    assert offered_value(plan.items, no_agent=False) == (1, "member", ("Ann Lee",))
    assert policy.decide(plan, "ann lee").edits == (Change(index=1, field="inputs", value="member='Ann Lee'"),)
    assert 'Reply "Ann Lee" to use one, or "change 1: member=..." to give another.' in plan.user_rendering()
    # typed, each of them is still a value the user can give
    assert policy.decide(plan, "change 1: inputs=member=yes").edits == (
        Change(index=1, field="inputs", value="member=yes"),)


def test_the_line_and_the_reply_forms_say_the_short_reply():
    plan = _plan()
    assert plan.user_rendering().splitlines()[3].strip().startswith(
        f'Cannot run as shown: {RJA_REFUSAL}. Reply "Raj Patel" or "change 1: member=\'Raj Patel\'" to use it, '
        'or "change 1: member=..." to give another.')
    forms = reply_forms("", plan)
    assert {"kind": "offered_value", "reply": "Raj Patel", "item": 1, "field": "member", "per_item": False} in forms
    assert [form["kind"] for form in forms][-2:] == ["to_agent", "offered_value"]
    # a review with no refused value that offers names lists no such form
    assert all(form["kind"] != "offered_value" for form in reply_forms("", _plan(_fine())))


def test_a_name_is_read_only_as_the_whole_reply_never_as_the_rest_beside_another_form():
    plan = _plan(_refused(), _fine())
    decision = ProposalReplyPolicy(lambda text, proposal: []).decide(plan, "agent 2; Raj Patel")
    assert decision.verdict is Verdict.REPROMPT and decision.edits == ()


# ----------------------------------------------------------------------
# Part 2: fresh facts, on the library copy (a planning step) and an execution command
# ----------------------------------------------------------------------


@pytest.fixture
def drafted(library, scripted):
    """The step of "tell me about rja patel", drafted for member_report by the scripted extractor (bd fix-bu7d)."""
    scripted({"reasoning": "r", "member": "rja patel", "loans": False, "notes": False},
             {"reasoning": "r", "member": "NOT_FOUND", "loans": False, "notes": False})
    planner = _PlannerLM([{"reasoning": "typed fill", "member": "rja patel", "steps_before": [], "steps_after": []}])
    item = SubTask(goal=RJA, means=Means(kind="planning", name=REPORT))
    return review_proposals.drafted_item(library, item, RJA, [], planner_lm=planner)


def _edited(library, plan: SubTaskProposal, decision) -> SubTaskProposal:
    edited = apply_edits(plan, list(decision.edits))
    return edited.model_copy(update={"items": [review_proposals.rechecked(library, item) for item in edited.items]})


@pytest.mark.parametrize("no_agent", [False, True])
@pytest.mark.parametrize("reply", ["Raj Patel", "raj patel.", "change 1: member='Raj Patel'",
                                   "change 1: inputs=member='Raj Patel'",
                                   # as the chat card composes a filled value (``tmComposeReviewEdits``): no quotes
                                   "change 1: inputs=member=Raj Patel"])
def test_giving_the_open_value_of_a_read_only_turn_runs_in_the_same_reply(library, drafted, reply, no_agent):
    plan = _plan(drafted)
    policy = ProposalReplyPolicy(_never_read, app_workflow=library, no_agent=no_agent)
    assert policy.decide(plan, "yes").reason == VALUES_MISSING_REASON           # it could not be accepted as shown

    decision = policy.decide(plan, reply)

    assert decision.verdict is Verdict.CONFIRM and decision.reason == "typed edits"
    assert len(decision.edits) == 1 and decision.edits[0].field == "inputs"
    given = _edited(library, plan, decision).items[0]
    assert [(each.name, each.value) for each in given.inputs] == [("member", "Raj Patel")]
    assert given.check == "" and given.refused_values == {} and not review_proposals.blocks(given, no_agent=no_agent)


def test_a_turn_that_changes_data_is_shown_once_more_for_the_explicit_yes(library, drafted, monkeypatch):
    monkeypatch.setattr("fastworkflow.core.command_writes.write_commands", lambda path: frozenset({REPORT}))
    plan = _plan(drafted)
    policy = ProposalReplyPolicy(_never_read, app_workflow=library)
    for reply in ("Raj Patel", "change 1: member='Raj Patel'"):
        decision = policy.decide(plan, reply)
        assert decision.verdict is Verdict.EDIT and decision.edits[0].field == "inputs"
    given = _edited(library, plan, decision)
    again = policy.decide(given, "go ahead")
    assert again.verdict is Verdict.REPROMPT and again.message == review_engine.CHANGES_DATA_NEEDS_YES
    assert policy.decide(given, "yes").verdict is Verdict.CONFIRM


def test_a_value_that_leaves_a_step_blocked_is_shown_back(library, drafted):
    policy = ProposalReplyPolicy(_never_read, app_workflow=library)
    # another misspelling: the validator refuses it again
    assert policy.decide(_plan(drafted), "change 1: member=Raj Patle").verdict is Verdict.EDIT
    # the same refused value again: an edit that changes nothing gives nothing
    assert policy.decide(_plan(drafted), "change 1: member=rja patel").verdict is Verdict.EDIT
    # the value given, while another step still lacks one
    other = SubTask(goal="who wrote that book", means=Means(kind="planning", name=BY_TITLE), drafted_means=BY_TITLE)
    assert policy.decide(_plan(drafted, other), "Raj Patel").verdict is Verdict.EDIT
    # ... and both given in one reply run
    both = policy.decide(_plan(drafted, other), "change 1: member='Raj Patel'; change 2: title=Emma")
    assert both.verdict is Verdict.CONFIRM and len(both.edits) == 2


def test_in_a_review_of_several_steps_the_one_value_given_runs_them_all(library, drafted):
    plan = _plan(_fine(), drafted, SubTask(goal="tell a joke"))
    decision = ProposalReplyPolicy(_never_read, app_workflow=library).decide(plan, "Raj Patel")
    assert decision.verdict is Verdict.CONFIRM
    assert decision.edits == (Change(index=2, field="inputs", value="member='Raj Patel'"),)


def test_only_a_reply_that_gives_values_and_nothing_else_runs(library, drafted):
    """A goal, a drop, a hand-over or a starting plan beside the value is shown back as before; so is a value edit of a
    review that could already be accepted (the user chose to change it rather than say yes)."""
    policy = ProposalReplyPolicy(_never_read, app_workflow=library)
    plan = _plan(drafted, _fine())
    for reply in ("change 1: member='Raj Patel'; drop 2", "change 1: member='Raj Patel'; change 2: goal=who wrote Emma?",
                  "change 1: member='Raj Patel'; agent 2", "agent 1"):
        assert policy.decide(plan, reply).verdict is Verdict.EDIT, reply
    accepted = _edited(library, _plan(drafted), policy.decide(_plan(drafted), "Raj Patel"))
    assert policy.decide(accepted, "change 1: member='Raj Patel'").verdict is Verdict.EDIT
    assert policy.decide(accepted, "change 1: member='Ann Lee'").verdict is Verdict.EDIT
    assert bare_name_edit(accepted, "Raj Patel") is None            # nothing is refused any more: a name is no form


@pytest.fixture
def lend_offers(singular_workflow):
    """An execution command whose validator refuses a borrower and offers the closest name as data."""
    source = _LEND_COPY.replace('(did you mean Ann?)", field="borrower")',
                                '(did you mean Ann?)", field="borrower", suggestions=["Ann"])')
    assert source != _LEND_COPY
    (Path(singular_workflow.folderpath) / "_commands" / "lend_copy.py").write_text(source, encoding="utf-8")
    fastworkflow.RoutingRegistry.clear_registry()
    return _workflow(singular_workflow.folderpath)


@pytest.mark.parametrize("no_agent", [False, True])
def test_an_execution_step_takes_the_offered_name_the_same_way(lend_offers, scripted, no_agent):
    """One rule for both kinds of step: the same draft, line, form and reply for an execution command."""
    goal, refusal = "lend b1 to Zed", "no borrower is called Zed (did you mean Ann?)"
    scripted({"reasoning": "r", "book_uid": "b1", "borrower": "Zed"},
             {"reasoning": "r", "book_uid": "b1", "borrower": "NOT_FOUND"})
    item = review_proposals.drafted_item(
        lend_offers, SubTask(goal=goal, means=Means(kind="plain", name="lend_copy")), goal, [])
    assert item.refused_values == {"borrower": "Zed"} and item.check_suggestions == {"borrower": ["Ann"]}
    plan = _plan(item)
    assert plan.user_rendering(no_agent=no_agent).splitlines()[3].strip().startswith(
        f'Cannot run as shown: {refusal}. Reply "Ann" or "change 1: borrower=Ann" to use it, '
        'or "change 1: borrower=..." to give another.')
    assert {"kind": "offered_value", "reply": "Ann", "item": 1, "field": "borrower", "per_item": False} in \
        reply_forms("", plan, no_agent=no_agent)
    policy = ProposalReplyPolicy(_never_read, app_workflow=lend_offers, no_agent=no_agent)

    for reply in ("ann", "change 1: borrower=Ann"):
        decision = policy.decide(plan, reply)
        assert decision.verdict is Verdict.CONFIRM, reply
        assert decision.edits == (Change(index=1, field="inputs", value="borrower=Ann"),)
    given = _edited(lend_offers, plan, decision).items[0]
    assert {each.name: each.value for each in given.inputs} == {"book_uid": "b1", "borrower": "Ann"}
    assert given.check == "" and given.refused_values == {}
