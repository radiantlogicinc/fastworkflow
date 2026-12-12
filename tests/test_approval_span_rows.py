"""The ``fw.approval`` rows of the approval gate (span contract 74).

bd fix-pde4: an agent's write of a command with NO approval mark, asked at call time (``unconfirmed_write``), is asked as
a ``REQUIRED_ALWAYS`` command is (no ``always``, asked every time), but its rows record the command's real mark (none,
``""``) and the reason ``unconfirmed write``; a command that carries the mark keeps ``required_always`` and the reason
``required always`` (bd fix-xmir: the marks' words, no longer the removed ``mandatory``).

bd fix-pbsr: the gate's "already ran" answer (``MSG_ALREADY_RAN``) writes one row, outcome ``already_ran``, like the
gate's other outcomes that keep no record, and still adds no record to the store and no action-log record.

Real library copy (``Record/add_note`` carries ``@writes``; its approval mark is set per test), the real agent with a
scripted model, no model call (the fixtures of the approval tests).
"""
from __future__ import annotations

import pytest

from fastworkflow.core.approval_annotations import REQUIRED_ALWAYS
from fastworkflow.core.turn import TurnStatus
from fastworkflow.review import approval_binding as ab
from tests.test_approval_binding import (  # noqa: F401 - the real agent on a library copy, and the guards
    NOTE_ANN, _ask, _finish, _yes_until_done, grant_root, no_live_model, no_model_call_for_parameters, todo)
from tests.test_writes_are_reviewed import (  # noqa: F401 - the library copy with add_note's mark per test
    NOTE, RUN_NOTE, WRITE, _approvals, _added, _to_ad_hoc_review, annotated_library, book)
from tests.helpers_round1_gate import gated  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow", "no_planner_key")


def _rows(env, command: str = WRITE) -> list[dict]:
    return [span.attributes for span in env.sink.spans
            if span.name == "fw.approval" and span.attributes.get("approval_command") == command]


def _outcome(rows: list[dict], outcome: str) -> list[dict]:
    return [row for row in rows if row.get("approval_outcome") == outcome]


def test_an_unconfirmed_write_is_asked_as_before_and_its_rows_record_no_mark_and_say_why(book, monkeypatch,
                                                                                         recorded_review_router):
    _to_ad_hoc_review(book, monkeypatch)
    book.script.steps = [RUN_NOTE[0]]
    asked = book.ctx.process_turn("yes")                     # accept the review: the agent calls add_note
    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    # The gate's behaviour is unchanged: the card asks every time, and the record asks as REQUIRED_ALWAYS.
    (record,) = _approvals(book)
    assert record.annotation == REQUIRED_ALWAYS and record.unconfirmed_write
    assert asked.answer.startswith(f"The agent wants to run {WRITE} with ")
    assert "You are asked every time." in asked.answer
    again = book.ctx.process_turn("always")                  # no "always" for it, as before
    assert again.status is TurnStatus.AWAITING_USER and ab.MSG_REPLY_EVERY_TIME in again.answer
    assert _added(book) == []

    (asked_row,) = _outcome(_rows(book), "asked")
    assert asked_row["approval_annotation"] == ""            # its real mark: none
    assert asked_row["approval_reason"] == ab.REASON_UNCONFIRMED_WRITE

    book.script.steps = [RUN_NOTE[0], RUN_NOTE[1]]           # the agent calls it again after the yes, then finishes
    done = book.ctx.process_turn("yes")
    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _added(book) == [NOTE]
    rows = _rows(book)
    assert {row["approval_annotation"] for row in rows} == {""}
    assert [(r.state, r.outcome) for r in _approvals(book)] == [("executed", "success")]   # no record added

    (repeat,) = _outcome(rows, ab.OUTCOME_ALREADY_RAN)
    assert repeat["approval_state_before"] == "" and repeat["approval_state_after"] == ab.OUTCOME_ALREADY_RAN
    assert repeat["approval_reason"] == ab.REASON_ALREADY_RAN
    assert repeat["approval_fingerprint"] == record.fingerprint
    assert repeat["approval_record_id"] not in {r.id for r in book.store.records}


@pytest.mark.parametrize("annotated_library", ["REQUIRED_ALWAYS"], indirect=True)
def test_a_marked_command_keeps_its_mark_and_each_repeat_writes_one_already_ran_row(todo):
    out = _ask(todo, "add_note <text>Ann</text>", steps=[NOTE_ANN, NOTE_ANN, *_finish()])
    assert out.status is TurnStatus.AWAITING_USER, out.answer
    asked, done = _yes_until_done(todo)
    assert asked == 1 and done.status is TurnStatus.COMPLETED

    rows = _rows(todo)
    (asked_row,) = _outcome(rows, "asked")
    assert (asked_row["approval_annotation"], asked_row["approval_reason"]) == (REQUIRED_ALWAYS, ab.REASON_REQUIRED_ALWAYS)
    assert ab.REASON_REQUIRED_ALWAYS == "required always"
    repeats = _outcome(rows, ab.OUTCOME_ALREADY_RAN)
    assert len(repeats) == 2                                  # one row per repeat
    assert all(row["approval_annotation"] == REQUIRED_ALWAYS for row in repeats)
    assert {row["approval_fingerprint"] for row in repeats} == {asked_row["approval_fingerprint"]}
    # No lasting state: one record (the approved run), and the repeats are no action-log record.
    assert [(r.state, r.outcome) for r in todo.store.records if r.command == WRITE] == [("executed", "success")]
    assert [a.get("command_name") for a in todo.ctx.action_log if "command_name" in a] == [WRITE]


def test_a_write_the_gate_let_run_and_the_agent_calls_again_writes_an_already_ran_row(todo):
    """add_note with no mark, outside a reviewed part: it runs with no question, and the same call again in the turn is
    answered "already ran", with one row that records no mark."""
    out = _ask(todo, "add_note <text>Ann</text>", steps=[NOTE_ANN, *_finish()])
    assert out.status is TurnStatus.COMPLETED, out.answer
    rows = _rows(todo)
    assert _outcome(rows, "asked") == []
    (repeat,) = _outcome(rows, ab.OUTCOME_ALREADY_RAN)
    assert repeat["approval_annotation"] == "" and repeat["approval_reason"] == ab.REASON_ALREADY_RAN
    assert [r for r in todo.store.records if r.command == WRITE] == []
