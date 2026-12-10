"""A classifier check does not choose again, in the same turn, what a refused call of the command ran with (bd fix-9a84).

Seen on a benchmark: the remote check of a ``classifier_confirms`` choice field set a member the command refuses for
that record; the agent's retries left the field out, the check set the same member again each time, and the turn
ended after many refused calls. The rule (``fastworkflow.parameters.withheld_checks``): within one logical turn, the
check's choice is withheld when the command refused that field's value by name, or refused a call (naming no field)
whose values the check's choices would reproduce exactly. A value the caller writes is never withheld.

The real agent loop on a copy of the library example, with the model's steps and the remote check scripted (the
check's one model call, ``command_arguments._check_one``, as ``test_bound_execution_settled_values`` scripts it). The
copy's ``search_notes`` refuses to search the book notes, in its run (``Refused`` with no field) or naming the field.
"""
from __future__ import annotations

import json
import os
import shutil

import pytest

from fastworkflow.agent import workflow_agent
from fastworkflow.core.turn import TurnStatus
from fastworkflow.observability import tracing
from fastworkflow.parameters import command_arguments
from tests.helpers_round1_gate import _ran
from tests.test_approval_binding import LIBRARY, _COPY_IGNORE, _finish, todo  # noqa: F401 - the agent on a copy
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

SEARCH_NOTES = "Library/search_notes"
REFUSAL = "search_notes does not search the book notes"

#: The copy's search_notes refuses ``where=books`` while it runs (no field named, or naming ``where``).
_REFUSE_IN_RUN = '''        library: Library = workflow.record
        if input.where == "books":
            raise fastworkflow.Refused("{refusal}"{field})
'''


def _refusing_library(tmp_path, field: str):
    folder = tmp_path / "library_refusing"
    shutil.copytree(LIBRARY, folder, ignore=_COPY_IGNORE, symlinks=True)
    os.symlink(LIBRARY / "___command_info" / "versions", folder / "___command_info" / "versions")
    path = folder / "_commands" / "Library" / "search_notes.py"
    text = path.read_text()
    line = "        library: Library = workflow.record\n"
    assert text.count(line) == 1
    path.write_text(text.replace(line, _REFUSE_IN_RUN.format(
        refusal=REFUSAL, field=f', field="{field}"' if field else "")))
    return folder


@pytest.fixture
def refused_field() -> str:
    """The field search_notes' refusal names (a test parametrizes it); none by default."""
    return ""


@pytest.fixture
def annotated_library(tmp_path, refused_field):
    """The library copy the ``todo`` agent runs on, with search_notes refusing the book notes."""
    return _refusing_library(tmp_path, refused_field)


@pytest.fixture
def check(monkeypatch):
    """The remote check of ``where``, scripted: it answers each call with the next of ``check.answers`` (the last one
    again when they run out), sure (0.99). ``check.asked`` counts the checks."""
    state = type("Check", (), {"answers": ["books"], "asked": 0})()

    def check_one(lm, command, p, request):
        assert p.name == "where"
        answer = state.answers[min(state.asked, len(state.answers) - 1)]
        state.asked += 1
        return answer, 0.99

    monkeypatch.setattr(workflow_agent, "_jev_lm", lambda: object())
    monkeypatch.setattr(command_arguments, "_check_one", check_one)
    return state


def _turn(todo, *calls, steps=None):
    todo.wf.record = todo.library
    todo.script.steps = [*(("execute_workflow_query", {"command": call}) for call in calls), *(steps or _finish())]
    return todo.ctx.process_turn("search the notes for reminders")


def _runs(out):
    return [o for o in _ran(out) if o.command_name == SEARCH_NOTES]


def _withheld(todo):
    """The ``fields_check_withheld`` of each ``fw.parameters`` span of search_notes, in order (None: not written)."""
    return [span.attributes.get("fields_check_withheld") for span in todo.sink.named(tracing.SPAN_PARAMETERS)
            if span.attributes.get("command_name") in (SEARCH_NOTES, "search_notes")]


# ----------------------------------------------------------------------
# The rule
# ----------------------------------------------------------------------


def test_a_retry_with_the_field_left_out_runs_with_its_default_and_is_not_reset(todo, check):
    out = _turn(todo, "search_notes words=reminders", "search_notes reminders")

    assert out.status is TurnStatus.COMPLETED
    first, second = _runs(out)
    assert (first.success, first.command_parameters.where) == (False, "books")
    assert REFUSAL in first.command_response.response
    # The check chose books again; the turn refused that call, so its choice is withheld and the default runs.
    assert check.asked == 2
    assert (second.success, second.command_parameters.where) == (True, "both")
    assert [w for w in _withheld(todo) if w] == [{"where": "books"}]


def test_another_value_the_check_chooses_is_still_set(todo, check):
    check.answers = ["books", "members"]
    out = _turn(todo, "search_notes words=reminders", "search_notes reminders")

    first, second = _runs(out)
    assert first.success is False
    assert (second.success, second.command_parameters.where) == (True, "members")
    assert not any(_withheld(todo))


def test_a_value_the_caller_writes_is_not_withheld(todo, check):
    out = _turn(todo, "search_notes words=reminders", "search_notes words=reminders where=books")

    first, second = _runs(out)
    # The caller wrote the refused value itself: the check agrees and changes nothing, and the command refuses it again.
    assert first.success is False
    assert (second.success, second.command_parameters.where) == (False, "books")
    assert not any(_withheld(todo))


def test_a_refused_call_naming_no_field_withholds_only_an_exact_repeat(todo, check):
    out = _turn(todo, "search_notes words=reminders", "search_notes words=renewed")

    # Other words: not the call the command refused, so the check's choice stands (and is refused again).
    first, second = _runs(out)
    assert (first.success, second.success) == (False, False)
    assert second.command_parameters.where == "books"
    assert not any(_withheld(todo))


@pytest.mark.parametrize("refused_field", ["where"])
def test_a_refusal_naming_the_field_withholds_that_value_whatever_the_other_values(todo, check):
    out = _turn(todo, "search_notes words=reminders", "search_notes words=renewed")

    first, second = _runs(out)
    assert (first.success, first.command_response.artifacts.get("refused_fields")) == (False, ["where"])
    assert (second.success, second.command_parameters.where) == (True, "both")
    assert [w for w in _withheld(todo) if w] == [{"where": "books"}]


def test_a_new_turn_starts_clean(todo, check):
    _turn(todo, "search_notes words=reminders")
    out = _turn(todo, "search_notes words=reminders")

    (again,) = _runs(out)
    assert (again.success, again.command_parameters.where) == (False, "books")
    assert not any(_withheld(todo))


def test_the_memory_survives_a_question_in_the_turn_and_is_saved_with_the_session(todo, check):
    asked = _turn(todo, "search_notes words=reminders",
                  steps=[("ask_user", {"clarification_request": "Which notes?"})])
    assert asked.status is TurnStatus.AWAITING_USER
    saved = json.loads(json.dumps(todo.ctx.serialize_state(channel_id="withheld-checks")))
    (entry,) = saved["refused_check_calls"]
    assert entry["command"].endswith("search_notes") and json.loads(entry["values"]["where"]) == "books"

    todo.script.steps = [("execute_workflow_query", {"command": "search_notes reminders"}), *_finish()]
    out = todo.ctx.process_turn("any notes")

    assert out.status is TurnStatus.COMPLETED
    (retry,) = [o for o in _runs(out) if o.success]
    assert retry.command_parameters.where == "both"
    assert [w for w in _withheld(todo) if w] == [{"where": "books"}]
