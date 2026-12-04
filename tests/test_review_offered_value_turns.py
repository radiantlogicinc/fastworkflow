"""Whole reviews and turns of "tell me about rja patel" (bd fix-bu7d, step 3).

The validator of ``Library/member_report`` refuses the misspelt name and offers ``Raj Patel``. In the turn's review the
offered name alone is the reply, and giving the open value runs the turn in that reply when it needs no explicit yes; a
turn that changes data shows the review once more. The same name is the reply to the gate's value question (a turn that
is not reviewed) and to the "/" path's parameter question, whose ``parameter_request`` carries the offered names as
``suggestions``. The reader and the policy on their own are in tests/test_review_offered_value.py.

Real components on the annotated library copy. Part 1 replies to a review opened with an agent model set and the plan
metadata extraction workflow wired (the review head is the recorded one, and is never asked: these forms are read in
code first). Part 2 runs whole turns with no agent model (``tests/test_parameter_loop.py``'s ``no_agent`` context: the
split, the remote decision model and the extractor scripted, every other model call or network connection refused).
"""
from __future__ import annotations

import pytest

from fastworkflow.core.turn import TurnStatus
from fastworkflow.observability import tracing
from fastworkflow.parameters import read
from fastworkflow.review import approval_binding as ab
from fastworkflow.review import review_engine as re_
from fastworkflow.review import review_proposals
from fastworkflow.review.review_engine import CONFIRMED, proposal_of, reply_to_proposal
from fastworkflow.review.review_proposals import Means, SubTask
from tests.conftest import script_matcher
from tests.scripted_extractor import ScriptedExtractor
from tests.test_approval_binding import annotated_library, no_live_model, todo  # noqa: F401
from tests.test_parameter_loop import ABOUT_EMMA, BOOK_PLAN, EMMA_RAN, HOST, _lookups, _offline, _reply, no_agent  # noqa: F401
from tests.test_plan_reply_policy import _open_review_two_step
from tests.test_round1_gate import gated  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

RJA = "tell me about rja patel"
REPORT = "Library/member_report"
REFUSAL = "no member matches 'rja patel' (did you mean Raj Patel?)"
RAJ_RAN = ("find_member", "Raj Patel")
#: What a parameter question's data says of the refused name: the refused text and why (``parameter_request.refused``).
REFUSED_RJA = {"member": {"value": "rja patel", "why": REFUSAL}}
FIND = "Library/find_record"
IS_RAJ = "is there a patron named Raj"
LINE = (f'Cannot run as shown: {REFUSAL}. Reply "Raj Patel" or "change 1: member=\'Raj Patel\'" to use it, '
        'or "change 1: member=..." to give another.')


# ----------------------------------------------------------------------
# Part 1: replies to an open review (an agent model, the review head wired)
# ----------------------------------------------------------------------


@pytest.fixture
def review(gated, monkeypatch, recorded_review_router, no_live_model):  # noqa: F811
    """An open two-step review whose step 1 is "tell me about rja patel" as its draft left it (the drafted name held as
    refused); step 2 is ad hoc. ``writes(names)`` says which commands change data."""
    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "off")       # the turn that opens the review drafts nothing
    monkeypatch.setattr("fastworkflow.core.command_writes.write_commands", lambda path: frozenset())
    record = _open_review_two_step(gated, monkeypatch)
    step = review_proposals.rechecked(gated.wf, SubTask(
        goal=RJA, means=Means(kind="planning", name=REPORT), drafted_means=REPORT,
        refused_values={"member": "rja patel"}))
    assert step.check == REFUSAL and step.check_suggestions == {"member": ["Raj Patel"]}
    record.binding["items"][0] = step.model_dump()
    gated.record = record
    gated.writes = lambda *names: monkeypatch.setattr(
        "fastworkflow.core.command_writes.write_commands", lambda path: frozenset(names))
    return gated


def _reply_spans(env) -> list[dict]:
    return [dict(span.attributes) for span in env.sink.spans if span.name == tracing.SPAN_REVIEW_REPLY]


@pytest.mark.parametrize("reply", ["Raj Patel", "raj patel.", "change 1: member='Raj Patel'"])
def test_on_a_read_only_turn_the_value_given_confirms_the_review_in_that_reply(review, reply):
    record = review.record
    refused = ab.resolve_reply(review.ctx, review.wf, "yes")
    assert not refused.done and LINE.split(". Reply")[0][len("Cannot run as shown: "):] in refused.text

    done = ab.resolve_reply(review.ctx, review.wf, reply)

    assert done.done and record.state == CONFIRMED
    accepted = proposal_of(record).items[0]
    assert [(each.name, each.value) for each in accepted.inputs] == [("member", "Raj Patel")]
    assert accepted.refused_values == {} and accepted.check == ""       # the record holds what runs
    assert record.revision == 1 and "member: Raj Patel" in record.rendering
    last = _reply_spans(review)[-1]
    assert (last["read_as"], last["by"], last["reason"], last["explicit_yes_required"]) == (
        "accept", "code", "typed edits", False)
    revisions = [span for span in review.sink.spans if span.name == tracing.SPAN_REVIEW_REVISION]
    assert len(revisions) == 1 and revisions[0].attributes["rechecked"] is True


def test_on_a_turn_that_changes_data_the_review_is_shown_once_more_for_the_yes(review):
    review.writes(REPORT)
    record = review.record

    shown = ab.resolve_reply(review.ctx, review.wf, "Raj Patel")

    assert not shown.done and record.state != CONFIRMED and record.revision == 1
    assert "1. tell me about rja patel (member: Raj Patel) - changes data" in shown.text
    assert "Cannot run" not in shown.text and re_.CHANGES_DATA_SENTENCE in shown.text
    last = _reply_spans(review)[-1]
    assert (last["read_as"], last["by"], last["reason"], last["explicit_yes_required"]) == (
        "edit", "code", "typed edits", True)
    again = ab.resolve_reply(review.ctx, review.wf, "go ahead")
    assert not again.done and re_.CHANGES_DATA_SENTENCE in again.text       # the explicit-yes rule is intact
    assert ab.resolve_reply(review.ctx, review.wf, "yes").done and record.state == CONFIRMED


def test_a_value_that_is_refused_again_shows_the_review_with_its_new_refusal(review):
    shown = ab.resolve_reply(review.ctx, review.wf, "change 1: member=Raj Patle")
    assert not shown.done and review.record.state != CONFIRMED
    assert "no member matches 'Raj Patle' (did you mean Raj Patel?)" in shown.text
    assert 'Reply "Raj Patel" or "change 1: member=\'Raj Patel\'" to use it' in shown.text
    assert ab.resolve_reply(review.ctx, review.wf, "RAJ PATEL").done and review.record.state == CONFIRMED


def test_on_the_cap_turn_the_value_given_still_runs_and_anything_unresolved_expires(review):
    """The cap of unresolved replies is unchanged: a reply that gives the value and runs is resolved, on the cap turn
    too; a value that is refused again there expires the review unrun, as any unresolved reply does."""
    done = reply_to_proposal(review.ctx, review.store, review.record, "Raj Patel", cap_turn=True)
    assert done.done and review.record.state == CONFIRMED and done.proposal is not None


def test_on_the_cap_turn_a_value_refused_again_expires_the_review(review):
    ended = reply_to_proposal(review.ctx, review.store, review.record, "change 1: member=Raj Patle", cap_turn=True)
    assert ended.done and ended.proposal is None and review.record.state == re_.EXPIRED


# ----------------------------------------------------------------------
# Part 2: whole turns, no agent model
# ----------------------------------------------------------------------


class _WritesRja(ScriptedExtractor):
    """The shared extractor's model: the member is the misspelt name the request writes; Emma is a title."""

    def forward(self, prompt=None, messages=None, **kwargs):
        text = "\n".join(str(m.get("content", "")) for m in (messages or [])) or str(prompt)
        self.answers = iter([{"reasoning": "scripted", "member": "rja patel", "loans": False, "notes": False,
                              "title": "Emma" if ABOUT_EMMA in text else "NOT_FOUND"}])
        return super().forward(prompt=prompt, messages=messages, **kwargs)


@pytest.fixture
def rja(no_agent, monkeypatch):  # noqa: F811
    from fastworkflow.parameters import signatures

    lm = _WritesRja([])
    original = signatures.dspy_utils.get_lm
    monkeypatch.setattr(signatures.dspy_utils, "get_lm",
                        lambda name, *a, **k: lm if name == "LLM_PARAM_EXTRACTION" else original(name, *a, **k))
    script_matcher(monkeypatch, lambda text: {(BOOK_PLAN if text == ABOUT_EMMA else REPORT): 0.45, "none": 0.0})
    no_agent.parts = [RJA]
    return no_agent


def _artifacts(out) -> dict:
    return out.command_outputs[-1].command_response.artifacts


def _learned(env) -> list[dict]:
    from fastworkflow.intent import intent_learning

    return intent_learning.rows(env.ctx._app_workflow.folderpath)


def test_the_review_offers_the_name_and_the_name_alone_runs_the_turn(rja):
    out = rja.ctx.process_turn(RJA, approval_surface=HOST)

    assert out.status is TurnStatus.AWAITING_USER and "review" in _artifacts(out), out.answer
    assert out.answer.splitlines() == [
        "Sub-tasks:",
        "1. tell me about rja patel",
        "   uses Library/member_report",
        f'   {LINE} Or reply "agent 1" to leave this step unrun with a suggested plan.',
        'To leave a step unrun and get a suggested plan for it instead of running its command, reply "agent N" '
        '(no agent model is set here).',
        "Reply yes to run this, or tell me what to change (put single or double quotes around multi-word names, "
        "e.g. 'Henderson Ramirez and Lewis and Sons').",
    ]
    payload = _artifacts(out)["review"]
    assert payload["reply_forms"][-1] == {
        "kind": "offered_value", "reply": "Raj Patel", "item": 1, "field": "member", "per_item": False}
    member = next(row for row in payload["items"][0]["fields"] if row["name"] == "member")
    assert (member["state"], member["value"], member["suggestions"]) == ("refused", "rja patel", ["Raj Patel"])
    assert payload["items"][0]["blocking"] is True and _lookups(rja) == [] and _learned(rja) == []

    done = _reply(rja, "raj patel")

    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _lookups(rja) == [RAJ_RAN] and "Raj Patel has 2 books on loan." in done.answer
    # the accepted review teaches as a yes does
    (row,) = _learned(rja)
    assert (row["how"], row["command"], row["confirmed"], row["text"]) == ("review_accept", REPORT, 1, RJA)
    stages = [span for span in rja.sink.spans if span.name == tracing.SPAN_REVIEW]
    assert stages[-1].attributes["outcome"] == "reviewed"


def test_in_a_review_of_two_steps_the_one_value_given_runs_both(rja):
    rja.parts = [ABOUT_EMMA, RJA]
    out = rja.ctx.process_turn(f"{ABOUT_EMMA}; {RJA}", approval_surface=HOST)
    payload = _artifacts(out)["review"]
    assert [item["blocking"] for item in payload["items"]] == [False, True]
    assert payload["reply_forms"][-1]["item"] == 2 and 'Reply "Raj Patel" or "change 2: member=' in out.answer

    done = _reply(rja, "Raj Patel")

    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _lookups(rja) == [EMMA_RAN, RAJ_RAN]
    assert sorted((row["text"], row["how"]) for row in _learned(rja)) == [
        (RJA, "review_accept"), (ABOUT_EMMA, "review_accept")]


def test_the_typed_value_runs_the_turn_too_and_a_yes_before_it_is_refused(rja):
    rja.ctx.process_turn(RJA, approval_surface=HOST)
    refused = _reply(rja, "yes")
    assert refused.status is TurnStatus.AWAITING_USER and "member is refused" in refused.answer
    done = _reply(rja, "change 1: member='Raj Patel'")
    assert done.status is TurnStatus.COMPLETED and _lookups(rja) == [RAJ_RAN]


# ---- the gate's value question (a turn that is not reviewed) and the "/" path's parameter question ----------------


def _request(out) -> dict:
    artifacts = _artifacts(out)
    assert artifacts.get("question_kind") == "planning_parameter", artifacts
    return artifacts["parameter_request"]


def test_the_gates_value_question_takes_the_offered_name_in_its_own_spelling(rja):
    """A part that names its command is not reviewed: its refused value is asked at the gate, the question's data
    carries the offered names, and the one open value takes the whole reply, in the offer's spelling."""
    rja.parts = [f"{REPORT} rja patel"]
    out = rja.ctx.process_turn(f"{REPORT} rja patel", approval_surface=HOST)

    assert out.status is TurnStatus.AWAITING_USER
    assert out.answer == (f"I can't run Library/member report yet: {REFUSAL}. Which member should I use? "
                          "Only your answer is read; anything else in the reply is ignored.")
    assert _request(out) == {"command": REPORT, "missing": [], "invalid": ["member"], "values": {},
                             "suggestions": {"member": ["Raj Patel"]}, "refused": REFUSED_RJA}

    done = _reply(rja, "raj patel")

    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _lookups(rja) == [RAJ_RAN]


def test_the_slash_paths_question_carries_the_offered_names_and_takes_the_name(rja):
    """The "/" path's question keeps its text (the validator's message already says the name) and carries the offered
    names as data; the one open value takes the whole reply."""
    out = rja.ctx.process_turn("/member_report rja patel", approval_surface=HOST)

    assert f"I can't run member report yet: {REFUSAL}. Which member should I use?" in out.answer
    assert "Did you mean one of these" not in out.answer            # the data adds nothing to the text
    assert _request(out) == {"command": REPORT, "missing": [], "invalid": ["member"],
                             "values": {"loans": False, "notes": False}, "suggestions": {"member": ["Raj Patel"]},
                             "refused": REFUSED_RJA}

    done = rja.ctx.process_turn("Raj Patel", approval_surface=HOST)

    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _lookups(rja) == [RAJ_RAN] and "Raj Patel has 2 books on loan." in done.answer


# ---- the one reply reader ------------------------------------------------------------------------------------------


def test_the_reader_takes_an_offered_value_of_the_one_open_field_in_the_offers_spelling():
    slots = read.with_offered(None, {"member": ["Raj Patel"], "other": []})
    assert set(slots) == {"member"} and slots["member"].offered == ("Raj Patel",) and slots["member"].required
    for reply in ("raj patel", "Raj Patel.", "'RAJ PATEL'", "  raj   patel "):
        assert read.read(reply, ["member"], ["member"], slots=slots).values == {"member": "Raj Patel"}
        assert read.fits_constrained(reply, ["member"], slots)      # the answer asked for: no remote read of it
    # any other reply is the value as written, and is still read by the remote model where one is
    assert read.read("Ann Lee", ["member"], ["member"], slots=slots).values == {"member": "Ann Lee"}
    assert not read.fits_constrained("hold on", ["member"], slots)
    # the offer constrains nothing, and with several values open nothing changes
    both = read.read("raj patel, yes", ["member", "loans"], ["member", "loans"], slots=slots)
    assert both.values == {"member": "raj patel", "loans": "yes"}
    assert not read.fits_constrained("raj patel, yes", ["member", "loans"], slots)
    assert read.with_offered({"loans": read.Slot(boolean=True)}, None) == {"loans": read.Slot(boolean=True)}


# ---- at the terminal (``fastworkflow run_cli``) --------------------------------------------------------------------


def _typed_at_the_cli_prompt(session, line: str) -> list:
    """What ``fastworkflow run_cli`` prints for *line* typed at its prompt: the worker's step for one message
    (``ChatSession._run_workflow_loop``: the engine's ``_execute_message``, then ``_deliver_if_unsent``), and the
    command outputs the terminal then takes off the session's output queue and prints (their response text)."""
    import queue

    session._gate.begin_turn()
    try:
        session._deliver_if_unsent(session._core._execute_message(line))
    finally:
        session._gate.turn_finished()
    printed = []
    while True:
        try:
            printed.append(session.command_output_queue.get_nowait())
        except queue.Empty:
            return printed


def test_at_the_cli_prompt_the_review_shows_the_offer_and_typing_the_name_runs_the_turn(rja, monkeypatch):
    """bd fix-bu7d, the terminal: the CLI prints the review's text, which shows the refused value's reason and the
    offered name as the reply to send, and the name typed at the prompt is that value; the turn then runs."""
    from tests.test_resolve_before_review import _on_the_command_line

    session = _on_the_command_line(rja.ctx)
    monkeypatch.setattr(rja.ctx, "_keep_alive", True)          # as ``run_cli`` starts its workflow (keep_alive=True)

    (shown,) = _typed_at_the_cli_prompt(session, RJA)

    text = shown.command_response.response
    assert f"   {LINE}" in text and "1. tell me about rja patel" in text, text
    assert _lookups(rja) == []                                 # nothing ran: the review is out

    printed = _typed_at_the_cli_prompt(session, "Raj Patel")

    assert _lookups(rja) == [RAJ_RAN]
    assert any("Raj Patel has 2 books on loan." in (each.command_response.response or "") for each in printed), [
        each.command_response.response for each in printed]
    assert rja.ctx._waiting is None


def test_a_pinned_plans_parameter_question_carries_the_offered_names_and_takes_the_name(rja):
    """``use_plan`` pins the command, so the turn has no review: the plan's parameter question is asked. A validator's
    refusal of the drafted name is shown there with the offered names as data, and the name alone is the reply."""
    out = rja.ctx.process_turn(RJA, use_plan=REPORT, approval_surface=HOST)

    assert out.status is TurnStatus.AWAITING_USER, out.answer
    request = _request(out)                                   # question_kind planning_parameter
    assert "review" not in _artifacts(out)
    assert request["command"] == REPORT and request["confirm"] is True
    assert request["invalid"] == ["member"] and request["missing"] == []
    assert request["suggestions"] == {"member": ["Raj Patel"]}
    # the text says why, and the refused row carries the refused text and the reason as a review field row does
    assert f"- member (required): not usable: {REFUSAL}\n" in out.answer and _lookups(rja) == []
    rows = {row["name"]: row for row in request["parameters"]}
    assert rows["member"] == {"name": "member", "required": True, "value": "rja patel", "state": "invalid",
                              "description": "the member's name", "why": REFUSAL}
    assert all("why" not in row for name, row in rows.items() if name != "member")
    assert "member" not in request["values"]                  # a refused value is never among the values

    done = _reply(rja, "raj patel")

    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _lookups(rja) == [RAJ_RAN] and "Raj Patel has 2 books on loan." in done.answer


# ---- the refused text and the reason on every parameter question, first ask and asked again (bd fix-bu7d) ----------


def test_a_pinned_plans_question_asked_again_still_says_what_was_refused_and_why(rja):
    """A reply that leaves the refused value as it was (a yes while it is open) is asked once more, and the refusal
    stands: the reason, the refused text and the offered names are as the first question gave them, never "missing"."""
    first = _request(rja.ctx.process_turn(RJA, use_plan=REPORT, approval_surface=HOST))

    again = _reply(rja, "yes")

    assert again.status is TurnStatus.AWAITING_USER and again.answer.startswith("That did not give a value I could use.")
    assert f"- member (required): not usable: {REFUSAL}\n" in again.answer
    assert _request(again) == first and _lookups(rja) == []
    row = next(row for row in _request(again)["parameters"] if row["name"] == "member")
    assert (row["state"], row["value"], row["why"]) == ("invalid", "rja patel", REFUSAL)
    assert _request(again)["suggestions"] == {"member": ["Raj Patel"]}
    # the question's record is JSON-safe with what it remembers of the refusal (it is saved with the session)
    import json

    loop = json.loads(json.dumps(rja.ctx._waiting.payload["loop"]))
    assert loop["refused"] == REFUSED_RJA and loop["reason"] == REFUSAL
    assert loop["request"]["suggestions"] == {"member": ["Raj Patel"]}

    done = _reply(rja, "raj patel")

    assert done.status is TurnStatus.COMPLETED and _lookups(rja) == [RAJ_RAN]


def test_the_gates_question_asked_again_drops_a_refusal_the_reply_replaced(rja):
    """The gate's question says what was refused and why as data. A reply that gives another value replaces the
    refused one: the question asked again is about the new value (here a pronoun, which reads as not given), and the
    old refusal, its text and its offered names are gone."""
    rja.parts = [f"{REPORT} rja patel"]
    out = rja.ctx.process_turn(f"{REPORT} rja patel", approval_surface=HOST)
    assert _request(out)["refused"] == REFUSED_RJA

    again = _reply(rja, "him")

    assert again.status is TurnStatus.AWAITING_USER, again.answer
    assert _request(again) == {"command": REPORT, "missing": ["member"], "invalid": [], "values": {}}
    assert "rja patel" not in again.answer and "'him' is a pronoun" in again.answer

    done = _reply(rja, "Raj Patel")

    assert done.status is TurnStatus.COMPLETED and _lookups(rja) == [RAJ_RAN]


def test_a_value_question_keeps_a_refusal_standing_when_the_reply_is_about_another_value(rja):
    """The loop of the gate's question (``parameter_clarification``), on the real command: a reply that names only
    another value leaves the refused one as it was, so the question asked again still has it refused with its reason,
    refused text and offered names (the guards alone would call it missing); naming it replaces it."""
    from fastworkflow.parameters import parameter_clarification as loops
    from fastworkflow.planning import planning_commands

    command = planning_commands.planning_command(rja.ctx._app_workflow.folderpath, REPORT)
    gaps = loops.Extraction(values={"loans": "False"}, invalid=(("member", REFUSAL),), reason=REFUSAL,
                            suggestions={"member": ("Raj Patel",)}, refused={"member": "rja patel"})
    loop, asked = loops.open_loop(command, gaps, request_text=RJA)
    assert asked.request == {"command": REPORT, "missing": [], "invalid": ["member"], "values": {"loans": "False"},
                             "suggestions": {"member": ["Raj Patel"]}, "refused": REFUSED_RJA}
    loop = loops.ParameterLoop.from_state(loop.to_state())          # as a saved session restores it

    again = loops.advance(loop, "loans: true", command)

    assert again.kind == loops.ASK_AGAIN and REFUSAL in again.question
    assert again.request == {"command": REPORT, "missing": [], "invalid": ["member"], "values": {"loans": "True"},
                             "suggestions": {"member": ["Raj Patel"]}, "refused": REFUSED_RJA}

    done = loops.advance(loop, "member: Raj Patel", command)

    assert done.kind == loops.COMPLETE and loop.refused == {} and loop.values["member"] == "Raj Patel"


def test_the_slash_paths_question_asked_again_says_what_the_new_refusal_refused(rja):
    """On the "/" path a reply that is refused again is asked again about the value it gave: ``refused`` follows."""
    rja.ctx.process_turn("/member_report rja patel", approval_surface=HOST)

    again = rja.ctx.process_turn("rjaa patel", approval_surface=HOST)

    why = "no member matches 'rjaa patel' (did you mean Raj Patel?)"
    assert _request(again) == {"command": REPORT, "missing": [], "invalid": ["member"],
                               "values": {"loans": False, "notes": False}, "suggestions": {"member": ["Raj Patel"]},
                               "refused": {"member": {"value": "rjaa patel", "why": why}}}

    done = rja.ctx.process_turn("Raj Patel", approval_surface=HOST)

    assert done.status is TurnStatus.COMPLETED and _lookups(rja) == [RAJ_RAN]
    assert "parameter_request" not in _artifacts(done)


class _FindsRaj(ScriptedExtractor):
    """The shared extractor's model for ``Library/find_record``: the name the request writes, and a member."""

    def forward(self, prompt=None, messages=None, **kwargs):
        self.answers = iter([{"reasoning": "scripted", "name": "Raj", "kind": "member"}])
        return super().forward(prompt=prompt, messages=messages, **kwargs)


@pytest.fixture
def finds_raj(no_agent, monkeypatch):  # noqa: F811
    from fastworkflow.parameters import signatures

    lm = _FindsRaj([])
    original = signatures.dspy_utils.get_lm
    monkeypatch.setattr(signatures.dspy_utils, "get_lm",
                        lambda name, *a, **k: lm if name == "LLM_PARAM_EXTRACTION" else original(name, *a, **k))
    no_agent.parts = [IS_RAJ]
    return no_agent


def _kind_refused(env):
    """A pinned ``find_record`` whose OPTIONAL ``kind`` the user set to a value outside its choices: the question
    asked again, with the guard's refusal of it."""
    first = env.ctx.process_turn(IS_RAJ, use_plan=FIND, approval_surface=HOST)
    assert _request(first)["values"] == {"name": "Raj", "kind": "member"}
    return _reply(env, "kind: film")


def test_a_guards_refusal_on_a_pinned_plans_question_is_worded_for_a_person(finds_raj):
    """A value a GUARD refused (here a value outside the declared choices) gives its reason in a person's words, the
    words the gate's question uses (``ask.refused_clause``), in the text and in the row; never the guard's fragment."""
    again = _kind_refused(finds_raj)

    assert again.status is TurnStatus.AWAITING_USER
    assert "- kind (optional): not usable: the kind must be one of: book, member\n" in again.answer
    assert "is not one of" not in again.answer
    request = _request(again)
    row = next(row for row in request["parameters"] if row["name"] == "kind")
    assert row == {"name": "kind", "required": False, "value": "film", "state": "invalid",
                   "description": "whether to look for a book or a member",
                   "why": "the kind must be one of: book, member"}
    assert request["invalid"] == ["kind"] and request["values"] == {"name": "Raj"}


def test_an_optional_refused_value_left_as_it_was_is_asked_once_more_and_then_not_run(finds_raj):
    """An OPTIONAL refused value the reply leaves alone: a yes does not run with it (nor without it); the question
    comes back once, and a second such reply ends the part as not run, with the refusal in its own words (never a
    "missing required argument": the value was given and refused)."""
    _kind_refused(finds_raj)

    again = _reply(finds_raj, "yes")

    assert again.status is TurnStatus.AWAITING_USER and again.answer.startswith("That did not give a value I could use.")
    assert _request(again)["invalid"] == ["kind"]
    stopped = _reply(finds_raj, "yes")
    assert stopped.status is TurnStatus.COMPLETED and _lookups(finds_raj) == []
    (stop,) = _artifacts(stopped)["fw_not_run"]
    assert stop["command"] == FIND
    assert stop["reason"] == ("it cannot run as planned (kind is not one of book, member), and no usable reply was given")


def test_an_optional_refused_value_cleared_with_none_runs_with_the_default(finds_raj):
    """``<field>: none`` clears an optional refused value, and the plan then runs at once with the field's default
    (``kind`` = book: ``find_book`` runs), with no further confirmation: what the server does today."""
    _kind_refused(finds_raj)

    done = _reply(finds_raj, "kind: none")

    assert done.status is TurnStatus.COMPLETED, done.answer
    assert finds_raj.ctx._turn_subtask_bindings[-1]["ran"] == {"name": "Raj", "kind": "book"}      # its default
