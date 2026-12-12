"""Five deterministic rules in the post-model layers of the review's free-text reader (bd fix-9cip). The model's edits
are taken as it returns them; only what code does with them after is tested here. Typed edits are read by the code
reader and do not pass through these layers: each rule has a check that a typed edit is unchanged.

1. A packed input edit that clears one input (``kind=member, linked_name=``) keeps the clear when the reader's input
   edits of the step are merged (a bug: the clear was lost).
2. A quoted text that is a declared choice of an input of the step's command is never written into the step's entity
   input (a bug: ``'science'`` replaced the record's name); when exactly one input declares it and that input is open
   and the reader's edits leave it alone, it is that input's value.
3. One bare value (no input name) on a step with exactly one open value is that value.
4. With a certain removal reading, a reader drop of a step the reply names but does not remove is not applied.
5. A reader ``add`` after a step beyond the last adds at the end.

Integration: a temporary copy of ``books_workflow`` with two execution commands added, the real review engine and
reader, and the planner's model scripted (``DummyLM``).
"""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest

import fastworkflow
from fastworkflow.review import review_engine as re_
from fastworkflow.review import review_proposals as rp
from fastworkflow.review.review_engine import REVISED, proposal_of, reply_to_proposal
from fastworkflow.review.review_proposals import Means, SubTask, SubTaskInput, SubTaskProposal

from tests.test_review_reader_repairs import LINKED, TUTORIAL, _inputs, _Reader, _review

#: An execution command with a marked name and three inputs with declared choices; ``display`` shares one choice
#: (``fiction``) with ``shelf``.
SHELVE = '''
from typing import Literal

from pydantic import BaseModel, Field


class Signature:
    """Put one record on a shelf."""

    class Input(BaseModel):
        name: str = Field(description="the record", json_schema_extra={"copied_from_command_text": True})
        kind: Literal["book", "member", "branch"] = Field(description="what kind of record it is")
        shelf: Literal["fiction", "history", "science"] = Field(description="the shelf it goes on")
        display: Literal["fiction", "new"] = Field(default="new", description="the display it is shown in")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return f"{command_parameters.name} is on the {command_parameters.shelf} shelf"
'''


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    folder = tmp_path / "shelf_wf"
    shutil.copytree(TUTORIAL, folder, ignore=shutil.ignore_patterns("___command_info", "__pycache__", "versions"))
    (folder / "_commands" / "linked_records.py").write_text(LINKED, encoding="utf-8")
    (folder / "_commands" / "shelve_item.py").write_text(SHELVE, encoding="utf-8")
    fastworkflow.init({"FASTWORKFLOW_STATE_ROOT": str(tmp_path / "state")})
    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "off")       # an edit of inputs is rechecked, never drafted again
    fastworkflow.RoutingRegistry.clear_registry()
    fastworkflow.RoutingRegistry.get_definition(str(folder), load_cached=False)
    yield fastworkflow.Workflow.create(str(folder), workflow_id_str=f"shelf_{uuid.uuid4().hex[:8]}")
    fastworkflow.RoutingRegistry.clear_registry()


def _linked(goal: str = "show the records linked to Dune", **inputs: str) -> SubTask:
    return SubTask(goal=goal, means=Means(kind="plain", name="linked_records"),
                   inputs=[SubTaskInput(name=name, value=value) for name, value in inputs.items()])


def _shelve(workflow, goal: str = "put Dune on a shelf", **inputs: str) -> SubTask:
    """A ``shelve_item`` step with its check worked out (``rechecked``): its open values are the required ones it lacks."""
    item = SubTask(goal=goal, means=Means(kind="plain", name="shelve_item"), drafted_means="shelve_item",
                   inputs=[SubTaskInput(name=name, value=value) for name, value in inputs.items()])
    return rp.rechecked(workflow, item)


def _open(item: SubTask) -> tuple:
    return rp._open_input_names(item)


# ---- 1. a clear inside a packed input edit -------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["kind=member, linked_name=", "kind=member; linked_name=",
                                   "kind=member, linked_name=none"])
def test_a_clear_inside_a_packed_input_edit_is_kept(workflow, value):
    reader = _Reader([{"op": "change", "index": 1, "field": "inputs", "value": value}])
    host, store, record = _review(workflow, _linked(name="Dune", kind="book", linked_name="Ann Lee"), reader=reader)
    reply_to_proposal(host, store, record, "Dune is a member, and do not narrow it to Ann Lee")
    assert record.state == REVISED
    assert _inputs(record) == {"name": "Dune", "kind": "member"}


def test_a_packed_edit_that_clears_and_sets_the_same_input_sets_it(workflow):
    reader = _Reader([{"op": "change", "index": 1, "field": "inputs", "value": "linked_name=, linked_name=Emma"}])
    host, store, record = _review(workflow, _linked(name="Dune", linked_name="Ann Lee"), reader=reader)
    reply_to_proposal(host, store, record, "narrow it to Emma, not Ann Lee")
    assert _inputs(record) == {"name": "Dune", "linked_name": "Emma"}


def test_the_typed_packed_clear_is_unchanged(workflow):
    host, store, record = _review(workflow, _linked(name="Dune", kind="book", linked_name="Ann Lee"))
    reply_to_proposal(host, store, record, "change 1: inputs=kind=member, linked_name=")
    assert record.state == REVISED and _inputs(record) == {"name": "Dune", "kind": "member"}


# ---- 2. a quoted declared choice -----------------------------------------------------------------------------------

def test_a_quoted_declared_choice_fills_the_one_open_input_that_declares_it(workflow):
    step = _shelve(workflow, name="Dune", kind="book")
    assert _open(step) == ("shelf",)
    reader = _Reader([{"op": "change", "index": 1, "field": "goal", "value": "put Dune on the science shelf"}])
    host, store, record = _review(workflow, step, reader=reader)
    reply_to_proposal(host, store, record, "Put it on the 'science' shelf.")
    assert record.state == REVISED
    assert _inputs(record) == {"name": "Dune", "kind": "book", "shelf": "science"}


def test_a_quoted_declared_choice_takes_the_declared_spelling(workflow):
    step = _shelve(workflow, name="Dune", kind="book")
    reader = _Reader([{"op": "change", "index": 1, "field": "goal", "value": "put Dune on the science shelf"}])
    host, store, record = _review(workflow, step, reader=reader)
    reply_to_proposal(host, store, record, "Put it on the 'Science' shelf.")
    assert _inputs(record)["shelf"] == "science" and _inputs(record)["name"] == "Dune"


def test_a_quoted_choice_two_inputs_declare_is_written_nowhere(workflow):
    step = _shelve(workflow, name="Dune", kind="book")
    reader = _Reader([{"op": "change", "index": 1, "field": "goal", "value": "put Dune in fiction"}])
    host, store, record = _review(workflow, step, reader=reader)
    reply_to_proposal(host, store, record, "It belongs in 'fiction'.")
    assert _inputs(record) == {"name": "Dune", "kind": "book"}


def test_a_quoted_choice_of_an_input_that_is_not_open_is_written_nowhere(workflow):
    step = _shelve(workflow, name="Dune", kind="book", shelf="history")
    assert _open(step) == ()
    reader = _Reader([{"op": "change", "index": 1, "field": "goal", "value": "put Dune on the science shelf"}])
    host, store, record = _review(workflow, step, reader=reader)
    reply_to_proposal(host, store, record, "Put it on the 'science' shelf.")
    assert _inputs(record) == {"name": "Dune", "kind": "book", "shelf": "history"}


def test_a_quoted_choice_the_readers_edits_set_is_left_to_them(workflow):
    step = _shelve(workflow, name="Dune", kind="book")
    reader = _Reader([{"op": "change", "index": 1, "field": "shelf", "value": "history"}])
    host, store, record = _review(workflow, step, reader=reader)
    reply_to_proposal(host, store, record, "Not 'science': history.")
    assert _inputs(record) == {"name": "Dune", "kind": "book", "shelf": "history"}


def test_a_quoted_word_that_is_no_declared_choice_is_still_the_name(workflow):
    step = _shelve(workflow, name="Dune", kind="book", shelf="history")
    reader = _Reader([{"op": "change", "index": 1, "field": "goal", "value": "put Emma on the history shelf"}])
    host, store, record = _review(workflow, step, reader=reader)
    reply_to_proposal(host, store, record, "The record is 'Emma'.")
    assert _inputs(record)["name"] == "Emma"


# ---- 3. one bare value on a step with one open value ---------------------------------------------------------------

def test_one_bare_value_on_a_step_with_one_open_value_is_that_value(workflow):
    step = _shelve(workflow, name="Dune", kind="book")
    reader = _Reader([{"op": "change", "index": 1, "field": "inputs", "value": "history"}])
    host, store, record = _review(workflow, step, reader=reader)
    reply_to_proposal(host, store, record, "In step 1 the shelf should be history.")
    assert record.state == REVISED
    assert _inputs(record) == {"name": "Dune", "kind": "book", "shelf": "history"}
    assert len(reader.prompts) == 1


def test_one_bare_value_on_a_step_with_two_open_values_is_still_refused(workflow):
    step = _shelve(workflow, name="Dune")
    assert set(_open(step)) == {"kind", "shelf"}
    bare = {"op": "change", "index": 1, "field": "inputs", "value": "history"}
    reader = _Reader([bare], [bare])
    host, store, record = _review(workflow, step, reader=reader)
    reply_to_proposal(host, store, record, "In step 1 the shelf should be history.")
    assert record.state == re_.AWAITING and _inputs(record) == {"name": "Dune"}
    assert len(reader.prompts) == 2 and "names no input" in reader.prompts[1]


def test_a_typed_bare_value_is_unchanged(workflow):
    step = _shelve(workflow, name="Dune", kind="book")
    proposal = SubTaskProposal(items=[step])
    typed = re_.parse_edits("change 1: inputs=history")
    with rp.workflow_scope(workflow.folderpath):
        edited = re_.apply_edits(proposal, typed)
    assert {each.name for each in edited.items[0].inputs} == {"name", "kind", ""}


# ---- 4. a reader drop of a step the reply names and does not remove ------------------------------------------------

def test_a_drop_of_a_named_step_the_reply_does_not_remove_is_not_applied(workflow):
    reader = _Reader([{"op": "drop", "index": 1}])
    host, store, record = _review(workflow, _linked(name="Dune"),
                                  _linked(goal="show the records linked to Emma", name="Emma"), reader=reader)
    reply_to_proposal(host, store, record, "Remove step 2; it is not needed. I want step 1 exactly as shown.")
    assert record.state == REVISED
    assert [each.goal for each in proposal_of(record).items] == ["show the records linked to Dune"]


def test_a_drop_of_a_step_the_reply_removes_stands(workflow):
    reader = _Reader([{"op": "drop", "index": 1}, {"op": "drop", "index": 2}])
    host, store, record = _review(workflow, _linked(name="Dune"),
                                  _linked(goal="show the records linked to Emma", name="Emma"),
                                  _linked(goal="show the records linked to Ann Lee", name="Ann Lee"), reader=reader)
    reply_to_proposal(host, store, record, "Remove step 1 and step 2. I want step 3 exactly as shown.")
    assert [each.goal for each in proposal_of(record).items] == ["show the records linked to Ann Lee"]


def test_the_rule_reads_only_a_certain_removal():
    proposal = SubTaskProposal(items=[SubTask(goal="list the books"), SubTask(goal="show one member")])
    drop = [rp.ProposedEdit(op="drop", index=1)]
    # no removal in the reply: the guard leaves the reader's drop to the guards after it
    assert rp._guard_removals(proposal, drop, "step 1 is wrong, take it away") == drop


# ---- 5. an add after a step beyond the last ------------------------------------------------------------------------

def test_a_reader_add_after_a_step_beyond_the_last_adds_at_the_end(workflow):
    reader = _Reader([{"op": "add", "after": 0, "value": "show the records linked to Emma"},
                      {"op": "add", "after": 2, "value": "show the records linked to Ann Lee"}])
    host, store, record = _review(workflow, _linked(name="Dune"), reader=reader)
    reply_to_proposal(host, store, record, "Add a step before it for Emma and one after it for Ann Lee.")
    assert record.state == REVISED
    assert [each.goal for each in proposal_of(record).items] == [
        "show the records linked to Emma", "show the records linked to Dune", "show the records linked to Ann Lee"]
    assert len(reader.prompts) == 1


def test_a_typed_add_after_a_step_beyond_the_last_is_still_refused():
    proposal = SubTaskProposal(items=[SubTask(goal="list the books")])
    with pytest.raises(rp.EditRefused):
        re_.apply_edits(proposal, re_.parse_edits("add after 3: goal=show one member"))


# ---- 6. a means that names the review's own command (bd fix-4cft) --------------------------------------------------

@pytest.mark.parametrize("means", ["plain:review_subtasks", "review_subtasks", "planning:review_subtasks",
                                   "plain:review_proposal", "ProposalReview/add", "Review Subtasks"])
def test_a_means_edit_naming_the_review_itself_is_left_out_and_the_rest_stands(workflow, means):
    reader = _Reader([{"op": "change", "index": 1, "field": "means", "value": means},
                      {"op": "change", "index": 1, "field": "inputs", "value": "kind=member"}])
    host, store, record = _review(workflow, _linked(name="Dune", kind="book"), reader=reader)
    reply_to_proposal(host, store, record, "Dune is a member.")
    assert record.state == REVISED
    assert proposal_of(record).items[0].means.name == "linked_records"
    assert _inputs(record) == {"name": "Dune", "kind": "member"}
    assert len(reader.prompts) == 1


def test_a_reading_whose_only_edit_names_the_review_is_read_once_more(workflow):
    reader = _Reader([{"op": "change", "index": 1, "field": "means", "value": "plain:review_subtasks"}],
                     [{"op": "change", "index": 1, "field": "inputs", "value": "kind=member"}])
    host, store, record = _review(workflow, _linked(name="Dune", kind="book"), reader=reader)
    reply_to_proposal(host, store, record, "Dune is a member.")
    assert record.state == REVISED and _inputs(record) == {"name": "Dune", "kind": "member"}
    assert len(reader.prompts) == 2 and "names the review itself" in reader.prompts[1]


def test_a_means_edit_naming_a_command_of_the_workflow_still_applies(workflow):
    reader = _Reader([{"op": "change", "index": 1, "field": "means", "value": "plain:shelve_item"}])
    host, store, record = _review(workflow, _linked(name="Dune", kind="book"), reader=reader)
    reply_to_proposal(host, store, record, "Step 1 should shelve it instead.")
    assert record.state == REVISED and proposal_of(record).items[0].means.name == "shelve_item"


def test_only_the_frameworks_global_review_commands_are_the_review():
    edit = lambda means: rp.ProposedEdit(op="change", index=1, field="means", value=means)  # noqa: E731
    assert rp._means_names_the_review(edit("plain:review_subtasks"))
    assert rp._means_names_the_review(edit("ProposalReview/edit"))
    assert not rp._means_names_the_review(edit("plain:Shelf/review_subtasks"))     # a workflow's own command
    assert not rp._means_names_the_review(edit("plain:linked_records"))
    assert not rp._means_names_the_review(rp.ProposedEdit(op="change", index=1, field="goal", value="review_subtasks"))


# ---- 7. an add that carries several goals in its parts (bd fix-4cft) -----------------------------------------------

def test_a_reader_add_with_several_parts_adds_one_step_per_part(workflow):
    reader = _Reader([{"op": "add", "after": 1, "value": "show the records linked to Emma and to Ann Lee",
                       "parts": ["show the records linked to Emma", "show the records linked to Ann Lee"]}])
    host, store, record = _review(workflow, _linked(name="Dune"), reader=reader)
    reply_to_proposal(host, store, record, "After it, add one step for Emma and one for Ann Lee.")
    assert record.state == REVISED
    assert [each.goal for each in proposal_of(record).items] == [
        "show the records linked to Dune", "show the records linked to Emma", "show the records linked to Ann Lee"]


def test_a_reader_add_with_one_part_is_one_step(workflow):
    reader = _Reader([{"op": "add", "after": 1, "value": "show the records linked to Emma",
                       "parts": ["show the records linked to Emma"]}])
    host, store, record = _review(workflow, _linked(name="Dune"), reader=reader)
    reply_to_proposal(host, store, record, "After it, add a step for Emma.")
    assert [each.goal for each in proposal_of(record).items] == [
        "show the records linked to Dune", "show the records linked to Emma"]
