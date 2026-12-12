"""The review reader's value picks (bd fix-odrk).

Code lists the value edits a free-text review reply can mean (declared choice members it writes, quoted and bare spans
for text inputs, clears); the remote decision model picks among them one at a time; a pick at or above the bar
overrides the reader's edit of the same step and input, and the reader's other edits stand. Without a key, on a failed
call, with no candidate or below the bar, the reader's reading stands as it is.

Integration: a temporary copy of ``books_workflow`` with one execution command added, the real review engine and
reader; the planner's model is scripted (``DummyLM``) and so is the remote model's one call (``dspy.Predict`` of the
pick's signature answers with the probabilities the test gives; every other signature runs as it is).
"""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from dspy.utils import DummyLM

import fastworkflow
from fastworkflow.agent import workflow_agent
from fastworkflow.intent import remote_outage
from fastworkflow.review import review_engine as re_
from fastworkflow.review import review_proposals as rp
from fastworkflow.review import review_value_picks as vp
from fastworkflow.review.review_engine import open_review, proposal_of, reply_to_proposal
from fastworkflow.review.review_proposals import Means, SubTask, SubTaskInput, SubTaskProposal

TUTORIAL = Path(__file__).resolve().parent / "books_workflow"

#: An execution command whose two choice inputs share a member (``member``) and with a free-text input.
SHOW = '''
from typing import Literal

from pydantic import BaseModel, Field


class Signature:
    """Show one record and, optionally, one record connected to it."""

    class Input(BaseModel):
        name: str = Field(description="the record's name exactly as the request writes it")
        kind: Literal["book", "member", "branch"] = Field(
            description="book (a title on the shelves); member (a person who borrows); branch (a library building)")
        connected: Literal["none", "member", "branch"] = Field(
            default="none", description="one connected record to open: none; member (its borrower); branch")
        note: str = Field(default="", description="a free note to keep with the request")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return f"the record {command_parameters.name}"
'''

GOAL = "show the record Ann Lee"


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    folder = tmp_path / "picks_wf"
    shutil.copytree(TUTORIAL, folder, ignore=shutil.ignore_patterns("___command_info", "__pycache__", "versions"))
    (folder / "_commands" / "show_record.py").write_text(SHOW, encoding="utf-8")
    fastworkflow.init({"FASTWORKFLOW_STATE_ROOT": str(tmp_path / "state")})
    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "off")
    monkeypatch.delenv(vp.VALUE_PICKS_SETTING, raising=False)       # the stage is on in this file
    fastworkflow.RoutingRegistry.clear_registry()
    fastworkflow.RoutingRegistry.get_definition(str(folder), load_cached=False)
    yield fastworkflow.Workflow.create(str(folder), workflow_id_str=f"picks_{uuid.uuid4().hex[:8]}")
    fastworkflow.RoutingRegistry.clear_registry()


class _Reader(DummyLM):
    """The edit model, scripted: one ``{"edits": [...]}`` answer per call, in order."""

    def __init__(self, *answers: list):
        super().__init__([{"edits": edits} for edits in answers])


class ScriptedPicks:
    """The remote model's answers to the pick's signature: one ``{label: probability}`` (or an exception) per call.
    ``calls`` holds each call's options as ``{label: description}`` and its inputs."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls: list[tuple[dict, dict]] = []

    def install(self, monkeypatch):
        real = vp.dspy.Predict
        monkeypatch.setattr(workflow_agent, "_jev_lm", lambda: DummyLM([]))

        def predict(signature, *args, **kwargs):
            if getattr(signature, "__name__", "") != "ChooseValueEdit":
                return real(signature, *args, **kwargs)

            def answer(**inputs):
                import json

                options = json.loads(signature.output_fields["edit"].annotation._criteria_json)
                self.calls.append((options, inputs))
                scores = self.answers.pop(0) if self.answers else {vp.NONE_OF_THESE: 1.0}
                if callable(scores):
                    scores = scores()
                if isinstance(scores, Exception):
                    raise scores
                value = max(scores, key=scores.get)
                return SimpleNamespace(edit=SimpleNamespace(value=value, probabilities=dict(scores),
                                                            confidence=scores[value]))

            return answer

        monkeypatch.setattr(vp.dspy, "Predict", predict)
        return self


@pytest.fixture
def picks(monkeypatch):
    return lambda *answers: ScriptedPicks(*answers).install(monkeypatch)


def _step(goal: str = GOAL, **inputs: str) -> SubTask:
    return SubTask(goal=goal, means=Means(kind="plain", name="show_record"),
                   inputs=[SubTaskInput(name=name, value=value) for name, value in inputs.items()])


def _review(workflow, *steps: SubTask, reader: _Reader):
    host = SimpleNamespace(_app_workflow=workflow, _current_planner_lm=None)
    store = re_.ReviewStore()
    record = open_review(host, store, SubTaskProposal(items=list(steps)), surface=store.surface)
    store.edit_reader = rp.model_edit_reader(planner_lm=reader)
    return host, store, record


def _inputs(record, number: int = 1) -> dict:
    return {each.name: each.value for each in proposal_of(record).items[number - 1].inputs}


def _labels(scripted: ScriptedPicks, call: int = 0) -> list[str]:
    return [label for label in scripted.calls[call][0] if label != vp.NONE_OF_THESE]


# ---- what code lists -------------------------------------------------------------------------------------------------

def test_the_candidates_are_the_members_and_names_the_reply_writes(workflow):
    with rp.workflow_scope(workflow.folderpath):
        listed = vp.candidates(SubTaskProposal(items=[_step(name="Ann Lee", kind="book")]),
                               "Ann Lee is a member, not a book.")
    assert [each.label for each in listed] == ["step 1: kind=member", "step 1: connected=member",
                                               "step 1: note=Ann Lee"]


def test_a_plural_names_its_member_only_when_no_member_is_that_plural(workflow):
    with rp.workflow_scope(workflow.folderpath):
        listed = vp.candidates(SubTaskProposal(items=[_step(name="Ann Lee", kind="book")]), "I want members here")
    assert "step 1: kind=member" in [each.label for each in listed]


def test_only_the_steps_the_reply_names_are_listed(workflow):
    proposal = SubTaskProposal(items=[_step(name="Dune", kind="book"), _step(name="Ann Lee", kind="book")])
    with rp.workflow_scope(workflow.folderpath):
        listed = vp.candidates(proposal, "In step 2, Ann Lee is a member.")
    assert {each.step for each in listed} == {2}


def test_at_most_the_cap_is_listed(workflow):
    steps = [_step(goal=f"show record {n}", name=f"R{n}", kind="book") for n in range(1, 8)]
    with rp.workflow_scope(workflow.folderpath):
        listed = vp.candidates(SubTaskProposal(items=steps), "They are all members, not books.")
    assert len(listed) == vp.MAX_CANDIDATES


def test_a_value_outside_the_choices_is_never_a_candidate(workflow):
    with rp.workflow_scope(workflow.folderpath):
        listed = vp.candidates(SubTaskProposal(items=[_step(name="Ann Lee", kind="book")]),
                               "Ann Lee is a borrower, a patron really.")
    assert not [each for each in listed if each.field in ("kind", "connected")]


# ---- the picks in a review -------------------------------------------------------------------------------------------

def test_a_confident_pick_of_one_choice_is_applied_when_the_reader_reads_nothing(workflow, picks):
    scripted = picks({"step 1: kind=member": 0.97}, {vp.NONE_OF_THESE: 0.95})
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=_Reader([]))
    reply_to_proposal(host, store, record, "Ann Lee is a member, not a book.")
    assert _inputs(record) == {"name": "Ann Lee", "kind": "member"}
    assert len(scripted.calls) == 2


def test_two_inputs_that_share_a_member_are_told_apart_by_the_pick(workflow, picks):
    picks({"step 1: kind=member": 0.95, "step 1: connected=member": 0.04}, {vp.NONE_OF_THESE: 0.9})
    reader = _Reader([{"op": "change", "index": 1, "field": "connected", "value": "member"}])
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=reader)
    reply_to_proposal(host, store, record, "Ann Lee is a member, not a book.")
    assert _inputs(record) == {"name": "Ann Lee", "kind": "member"}


def test_a_pick_below_the_bar_leaves_the_readers_edit(workflow, picks):
    picks({"step 1: kind=member": 0.6, "step 1: connected=member": 0.4})
    reader = _Reader([{"op": "change", "index": 1, "field": "connected", "value": "member"}])
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=reader)
    reply_to_proposal(host, store, record, "Ann Lee is a member, not a book.")
    assert _inputs(record) == {"name": "Ann Lee", "kind": "book", "connected": "member"}


def test_none_of_these_leaves_the_readers_edit(workflow, picks):
    scripted = picks({vp.NONE_OF_THESE: 0.99})
    reader = _Reader([{"op": "change", "index": 1, "field": "connected", "value": "member"}])
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=reader)
    reply_to_proposal(host, store, record, "Ann Lee is a member, not a book.")
    assert _inputs(record) == {"name": "Ann Lee", "kind": "book", "connected": "member"}
    assert len(scripted.calls) == 1


def test_a_pick_wins_over_the_readers_edit_of_the_same_input_and_its_other_edits_stand(workflow, picks):
    picks({"step 1: kind=member": 0.96})
    reader = _Reader([{"op": "change", "index": 1, "field": "inputs", "value": "kind=branch, note=urgent"}])
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=reader)
    reply_to_proposal(host, store, record, "Ann Lee is a member, not a book or a branch. Note: urgent")
    assert _inputs(record) == {"name": "Ann Lee", "kind": "member", "note": "urgent"}


def test_without_the_key_no_remote_call_is_made_and_the_reader_stands(workflow, monkeypatch, no_planner_key):
    called = []
    real = vp.dspy.Predict
    monkeypatch.setattr(vp.dspy, "Predict", lambda signature, *a, **k: (
        called.append(signature) if getattr(signature, "__name__", "") == "ChooseValueEdit" else None)
        or real(signature, *a, **k))
    reader = _Reader([{"op": "change", "index": 1, "field": "connected", "value": "member"}])
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=reader)
    reply_to_proposal(host, store, record, "Ann Lee is a member, not a book.")
    assert not called
    assert _inputs(record)["connected"] == "member"


def test_the_calls_for_one_reply_stop_at_the_limit(workflow, picks):
    steps = [_step(goal=f"show record {n}", name=f"R{n}", kind="book") for n in range(1, 6)]
    answers = [{f"step {n}: kind=member": 0.95} for n in range(1, 6)]
    scripted = picks(*answers)
    host, store, record = _review(workflow, *steps, reader=_Reader([]))
    reply_to_proposal(host, store, record, "They are all members, not books.")
    assert len(scripted.calls) == vp.MAX_CALLS
    assert [_inputs(record, n)["kind"] for n in range(1, 6)] == ["member"] * vp.MAX_CALLS + ["book"]


def test_a_picked_option_drops_its_inputs_other_candidates_from_the_next_call(workflow, picks):
    scripted = picks({"step 1: kind=member": 0.95}, {vp.NONE_OF_THESE: 0.95})
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=_Reader([]))
    reply_to_proposal(host, store, record, "Ann Lee is a member, not a book or a branch.")
    assert "step 1: kind=branch" in _labels(scripted, 0)
    assert not [label for label in _labels(scripted, 1) if label.startswith("step 1: kind=")
                or label == "step 1: connected=member"]


def test_a_reply_a_code_form_reads_makes_no_remote_call(workflow, picks):
    scripted = picks({"step 1: kind=member": 0.99})
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=_Reader([]))
    reply_to_proposal(host, store, record, "change 1: kind=member")
    assert not scripted.calls
    assert _inputs(record)["kind"] == "member"


def test_a_failed_remote_call_leaves_the_reader_and_is_reported(workflow, picks, caplog):
    picks(ConnectionError("remote down"))
    before = remote_outage._state["total"]
    reader = _Reader([{"op": "change", "index": 1, "field": "connected", "value": "member"}])
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=reader)
    reply_to_proposal(host, store, record, "Ann Lee is a member, not a book.")
    assert _inputs(record)["connected"] == "member" and _inputs(record)["kind"] == "book"
    assert remote_outage._state["total"] == before + 1


def test_with_the_setting_off_no_remote_call_is_made(workflow, picks, monkeypatch):
    monkeypatch.setenv(vp.VALUE_PICKS_SETTING, "off")
    scripted = picks({"step 1: kind=member": 0.99})
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=_Reader([]))
    reply_to_proposal(host, store, record, "Ann Lee is a member, not a book.")
    assert not scripted.calls


# ---- the background thread -------------------------------------------------------------------------------------------

def _listed(workflow):
    proposal = SubTaskProposal(items=[_step(name="Ann Lee", kind="book")])
    with rp.workflow_scope(workflow.folderpath):
        return proposal, vp.candidates(proposal, "Ann Lee is a member or a branch, not a book.")


def test_the_thread_runs_under_the_callers_trace_host_and_the_remote_role(workflow, picks):
    from fastworkflow.observability import tracing

    seen = {}
    scripted = picks({vp.NONE_OF_THESE: 0.99})
    real = vp.dspy.Predict

    def spying(signature, *args, **kwargs):
        call = real(signature, *args, **kwargs)
        if getattr(signature, "__name__", "") != "ChooseValueEdit":
            return call

        def answer(**inputs):
            seen.update(host=tracing.current_host(), role=tracing._role.get(), thread=threading.current_thread())
            return call(**inputs)
        return answer

    import threading
    import unittest.mock

    host = SimpleNamespace(name="the caller's trace host")
    proposal, listed = _listed(workflow)
    with unittest.mock.patch.object(vp.dspy, "Predict", spying), tracing.host_scope(host), \
            rp.workflow_scope(workflow.folderpath):
        waiting = vp.start(proposal, "Ann Lee is a member or a branch, not a book.", {})
        assert waiting() == []
    assert len(scripted.calls) == 1
    assert seen["host"] is host and seen["role"] == "JEV" and seen["thread"] is not threading.main_thread()


def test_an_abandoned_reply_makes_no_further_call_and_leaves_no_thread(workflow, picks):
    import threading

    started, holder = threading.Event(), {}

    def first_answer():
        started.set()
        holder["stop"].wait(5)                      # the reader raised meanwhile: the reply is abandoned
        return {"step 1: kind=member": 0.95}

    scripted = picks(first_answer, {"step 1: connected=branch": 0.95})
    proposal, _ = _listed(workflow)
    with rp.workflow_scope(workflow.folderpath):
        waiting = vp.start(proposal, "Ann Lee is a member or a branch, not a book.", {})
    holder["stop"] = waiting._stop
    assert started.wait(5)
    waiting.abandon()
    assert waiting._future.done()
    assert len(scripted.calls) == 1


def test_a_thread_that_does_not_end_in_time_leaves_the_reader(workflow, picks, monkeypatch):
    import time

    from fastworkflow.utils import dspy_utils

    scripted = picks({"step 1: kind=member": 0.99})
    real_install = vp.dspy.Predict

    def slow(signature, *args, **kwargs):
        call = real_install(signature, *args, **kwargs)

        def answer(**inputs):
            time.sleep(0.5)
            return call(**inputs)
        return answer if getattr(signature, "__name__", "") == "ChooseValueEdit" else call

    monkeypatch.setattr(vp.dspy, "Predict", slow)
    monkeypatch.setattr(dspy_utils, "role_limits", lambda role: (0.05, 0))
    facts: dict = {}
    proposal, _ = _listed(workflow)
    with rp.workflow_scope(workflow.folderpath):
        waiting = vp.start(proposal, "Ann Lee is a member, not a book.", facts)
    assert waiting() == [] and facts["timed_out"] is True
    waiting._future.result(timeout=5)                # it ends on its own and makes no further call
    assert len(scripted.calls) == 1


# ---- the structural rule (bd fix-sw9q) -------------------------------------------------------------------------------
# When the reader's own reading changes nothing, the first pick is applied when it ranks ahead of "none of these",
# whatever its probability; every later pick still needs the bar.

def _review_edit_spans(monkeypatch) -> list[dict]:
    """``fw.review.edit`` attributes, told apart by their keys (the span object's shape is the tracer's own)."""
    from fastworkflow.observability import tracing

    ended: list[dict] = []
    real = tracing.end_span

    def end_span(host, span, *args, **kwargs):
        attributes = kwargs.get("attributes") or {}
        if "value_picks_applied" in attributes:
            ended.append(dict(attributes))
        return real(host, span, *args, **kwargs)

    monkeypatch.setattr(tracing, "end_span", end_span)
    return ended


def test_the_first_pick_below_the_bar_is_applied_when_the_reader_reads_nothing(workflow, picks, monkeypatch):
    spans = _review_edit_spans(monkeypatch)
    scripted = picks({"step 1: kind=member": 0.55, vp.NONE_OF_THESE: 0.3}, {vp.NONE_OF_THESE: 0.9})
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=_Reader([]))
    reply_to_proposal(host, store, record, "Ann Lee is a member, not a book.")
    assert _inputs(record) == {"name": "Ann Lee", "kind": "member"}
    assert len(scripted.calls) == 2                       # the rule's continuation asked once more
    assert scripted.calls[1][1]["already"] == "- step 1: kind=member"
    assert spans[-1]["value_picks_applied"] == ["step 1: kind=member"]
    assert spans[-1]["value_picks_structural"] == ["step 1: kind=member"]


def test_the_first_pick_below_the_bar_is_applied_when_the_readers_edits_change_nothing(workflow, picks):
    picks({"step 1: kind=member": 0.4, vp.NONE_OF_THESE: 0.35})
    reader = _Reader([{"op": "change", "index": 1, "field": "inputs", "value": "kind=book"}])   # already so
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=reader)
    reply_to_proposal(host, store, record, "Ann Lee is a member, not a book.")
    assert _inputs(record) == {"name": "Ann Lee", "kind": "member"}


def test_the_first_pick_below_the_bar_is_not_applied_when_the_readers_reading_changes_something(
        workflow, picks, monkeypatch):
    spans = _review_edit_spans(monkeypatch)
    scripted = picks({"step 1: kind=member": 0.6, vp.NONE_OF_THESE: 0.3})
    reader = _Reader([{"op": "change", "index": 1, "field": "inputs", "value": "note=urgent"}])
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=reader)
    reply_to_proposal(host, store, record, "Ann Lee is a member, not a book. Note: urgent")
    assert _inputs(record) == {"name": "Ann Lee", "kind": "book", "note": "urgent"}
    assert len(scripted.calls) == 1
    assert spans[-1]["value_picks_applied"] == [] and spans[-1]["value_picks_structural"] == []


def test_a_later_pick_below_the_bar_is_not_applied_under_the_rule(workflow, picks, monkeypatch):
    spans = _review_edit_spans(monkeypatch)
    picks({"step 1: kind=member": 0.5, vp.NONE_OF_THESE: 0.2}, {"step 1: connected=branch": 0.8, vp.NONE_OF_THESE: 0.2})
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=_Reader([]))
    reply_to_proposal(host, store, record, "Ann Lee is a member or a branch, not a book.")
    assert _inputs(record) == {"name": "Ann Lee", "kind": "member"}
    assert spans[-1]["value_picks_structural"] == ["step 1: kind=member"]


def test_a_later_pick_at_the_bar_is_applied_under_the_rule(workflow, picks, monkeypatch):
    spans = _review_edit_spans(monkeypatch)
    picks({"step 1: kind=member": 0.5, vp.NONE_OF_THESE: 0.2}, {"step 1: connected=branch": 0.93},
          {vp.NONE_OF_THESE: 0.9})
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=_Reader([]))
    reply_to_proposal(host, store, record, "Ann Lee is a member or a branch, not a book.")
    assert _inputs(record) == {"name": "Ann Lee", "kind": "member", "connected": "branch"}
    assert spans[-1]["value_picks_structural"] == ["step 1: kind=member", "step 1: connected=branch"]


def test_a_first_answer_of_none_of_these_applies_nothing(workflow, picks, monkeypatch):
    spans = _review_edit_spans(monkeypatch)
    scripted = picks({vp.NONE_OF_THESE: 0.5, "step 1: kind=member": 0.45})
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=_Reader([]))
    reply_to_proposal(host, store, record, "Ann Lee is a member, not a book.")
    assert _inputs(record) == {"name": "Ann Lee", "kind": "book"}
    assert len(scripted.calls) == 1
    assert spans[-1]["value_picks_structural"] == []


def test_a_pick_never_adds_an_input_from_a_quoted_phrase_of_the_reply(workflow, picks):
    # A confident pick (the committed path) and a pick under the rule: neither gains an input from the quote.
    for first in (0.97, 0.5):
        picks({"step 1: kind=member": first, vp.NONE_OF_THESE: 0.02}, {vp.NONE_OF_THESE: 0.95})
        host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=_Reader([]))
        reply_to_proposal(host, store, record, "Ann Lee is a member, not a book. My question was 'Who is Ann Lee?'")
        assert _inputs(record) == {"name": "Ann Lee", "kind": "member"}, first


def test_with_the_setting_off_the_rule_applies_nothing(workflow, picks, monkeypatch):
    monkeypatch.setenv(vp.VALUE_PICKS_SETTING, "off")
    scripted = picks({"step 1: kind=member": 0.5, vp.NONE_OF_THESE: 0.2})
    host, store, record = _review(workflow, _step(name="Ann Lee", kind="book"), reader=_Reader([]))
    reply_to_proposal(host, store, record, "Ann Lee is a member, not a book.")
    assert not scripted.calls
    assert _inputs(record) == {"name": "Ann Lee", "kind": "book"}


# ---- a reading that re-states a drafted value (bd fix-okmg) ----------------------------------------------------------
# A piece of the reader's edit that sets an input to the value it already holds, a value the reply does not write, is
# left out: the input keeps its mark (a drafted value stays drafted), so a reading of only such pieces changes nothing
# (the first-pick rule runs, and with no pick the reply is asked again, never an unchanged card read back). A value the
# reply writes is the user's: the mark flips and the value counts as written (``checked_text``).

#: An execution command that writes, with the same inputs as ``show_record``.
TAG = SHOW.replace('"""Show one record and, optionally, one record connected to it."""',
                   '"""Tag one record."""').replace(
    "class ResponseGenerator:", "import fastworkflow\n\n\n@fastworkflow.writes\nclass ResponseGenerator:")


def _drafted_step(means: str = "show_record", **inputs: str) -> SubTask:
    return SubTask(goal=GOAL, means=Means(kind="plain", name=means), drafted_means=means,
                   inputs=[SubTaskInput(name=name, value=value, drafted=True) for name, value in inputs.items()])


def _marks(record, number: int = 1) -> dict:
    return {each.name: each.drafted for each in proposal_of(record).items[number - 1].inputs}


RESTATED_NAME = [{"op": "change", "index": 1, "field": "inputs", "value": "name=Ann Lee"}]


def test_a_read_piece_that_restates_an_unwritten_drafted_value_is_left_out():
    proposal = SubTaskProposal(items=[_drafted_step(name="Ann Lee", kind="book")])
    edits = [rp.ProposedEdit(op="change", index=1, field="inputs", value="name=Ann Lee, kind=member")]
    assert rp._proposed_edits_to_engine(proposal, edits, reply_text="It is a member.") == [
        re_.Change(index=1, field="inputs", value="kind=member")]
    alone = [rp.ProposedEdit(op="change", index=1, field="inputs", value="name=Ann Lee")]
    assert rp._proposed_edits_to_engine(proposal, alone, reply_text="It is a member.") == []
    # the reply writes it: the piece stands, so the value becomes the user's
    assert rp._proposed_edits_to_engine(proposal, alone, reply_text="The name is Ann Lee.") == [
        re_.Change(index=1, field="inputs", value="name=Ann Lee")]


def test_a_restated_drafted_value_lets_the_first_pick_apply(workflow, picks, monkeypatch):
    spans = _review_edit_spans(monkeypatch)
    picks({"step 1: kind=member": 0.55, vp.NONE_OF_THESE: 0.3}, {vp.NONE_OF_THESE: 0.9})
    host, store, record = _review(workflow, _drafted_step(name="Ann Lee", kind="book"),
                                  reader=_Reader(RESTATED_NAME))
    reply_to_proposal(host, store, record, "It is a member, not a book.")
    assert _inputs(record) == {"name": "Ann Lee", "kind": "member"}
    assert _marks(record) == {"name": True, "kind": False}         # the name stays drafted; the pick is the user's
    assert spans[-1]["value_picks_structural"] == ["step 1: kind=member"]
    assert spans[-1]["edits_read"] == 1


def test_a_reading_that_only_restates_a_drafted_value_is_asked_again(workflow, picks):
    picks({vp.NONE_OF_THESE: 0.9})
    host, store, record = _review(workflow, _drafted_step(name="Ann Lee", kind="book"),
                                  reader=_Reader(RESTATED_NAME))
    review = reply_to_proposal(host, store, record, "It is the one I meant.")
    assert "I read your reply as these edits" not in (review.text or "")
    assert re_.SUB_TASK_UNREADABLE_REPLY in (review.text or "")
    assert _inputs(record) == {"name": "Ann Lee", "kind": "book"} and _marks(record) == {"name": True, "kind": True}


def test_a_restated_value_the_reply_writes_becomes_the_users(workflow, picks):
    picks({vp.NONE_OF_THESE: 0.9}, {vp.NONE_OF_THESE: 0.9})
    host, store, record = _review(workflow, _drafted_step(name="Ann Lee", kind="book"),
                                  reader=_Reader(RESTATED_NAME))
    review = reply_to_proposal(host, store, record, "Keep the name Ann Lee.")
    assert review.text.startswith("I read your reply as these edits")
    assert _marks(record) == {"name": False, "kind": True}
    assert rp.checked_text(proposal_of(record).items[0]) == f"{GOAL}\nname: Ann Lee"


def test_a_refused_drafted_value_the_reply_restates_becomes_the_users(workflow, picks):
    picks({vp.NONE_OF_THESE: 0.9}, {vp.NONE_OF_THESE: 0.9})
    step = _drafted_step(kind="book").model_copy(update={
        "refused_values": {"name": "Zed"}, "check_refused": ["name"],
        "check": "name='Zed' is not written in the request"})
    host, store, record = _review(workflow, step,
                                  reader=_Reader([{"op": "change", "index": 1, "field": "inputs", "value": "name=Zed"}]))
    reply_to_proposal(host, store, record, "The name really is Zed.")
    item = proposal_of(record).items[0]
    assert _marks(record) == {"kind": True, "name": False} and item.refused_values == {}
    assert rp.checked_text(item) == f"{GOAL}\nname: Zed"


@pytest.fixture
def writing_workflow(workflow):
    (Path(workflow.folderpath) / "_commands" / "tag_record.py").write_text(TAG, encoding="utf-8")
    fastworkflow.RoutingRegistry.clear_registry()
    fastworkflow.RoutingRegistry.get_definition(workflow.folderpath, load_cached=False)
    return workflow


def test_an_accept_lead_with_a_restated_value_still_needs_the_explicit_yes(writing_workflow, picks):
    picks()
    proposal = SubTaskProposal(items=[_drafted_step("tag_record", name="Ann Lee", kind="book")])
    policy = re_.ProposalReplyPolicy(rp.model_edit_reader(planner_lm=_Reader(RESTATED_NAME)),
                                     app_workflow=writing_workflow)
    decision = policy.decide(proposal, "yes, but keep the name as it is")
    assert policy.read_by == "model"                    # the reader read it, and its reading changed nothing
    assert decision.verdict is re_.Verdict.REPROMPT and decision.message == re_.CHANGES_DATA_NEEDS_YES
    assert policy.decide(proposal, "yes, the name is right").message == re_.CHANGES_DATA_NEEDS_YES
    assert policy.decide(proposal, "yes").verdict is re_.Verdict.CONFIRM


def test_an_accept_lead_with_a_restated_value_is_refused_while_a_value_is_open(workflow, picks):
    picks()
    proposal = SubTaskProposal(items=[_drafted_step(kind="book")])          # the required name is missing
    restated_kind = [{"op": "change", "index": 1, "field": "inputs", "value": "kind=book"}]
    policy = re_.ProposalReplyPolicy(rp.model_edit_reader(planner_lm=_Reader(restated_kind)), app_workflow=workflow)
    decision = policy.decide(proposal, "yes, but keep the kind as it is")
    assert policy.read_by == "model"
    assert decision.verdict is re_.Verdict.REFUSE and decision.reason == re_.VALUES_MISSING_REASON
