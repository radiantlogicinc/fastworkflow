"""A sub-task draft's inputs from the shared parameter extractor (fix-48np, stage 1).

``draft_round1_proposal`` fills each sub-task's inputs with the values the shared extractor gives on the
sub-task's text (``parameter_extraction.extract_arguments``: the execution commands' LLM extractor and
its checks). A value that a declared producer (``from_``) an earlier sub-task runs is ``from sub-task N``, not
extracted. Stage 1 was display only; since fix-48np.1 the drafted inputs are run (``resolve_inputs``).

Gate 1a of the issue: the shared extractor runs outside the CME workflow, with no CME workflow object at
all, and leaves no state behind on the app workflow.

Integration: real workflows (``tests/books_workflow``, a copy of the library example with its
trained heads), the real routing, the real DSPy extractor and the real checks. The model boundary is a
scripted ``DummyLM`` that records each request. No test calls a model.
"""

from __future__ import annotations

import copy
import uuid
from pathlib import Path

import dspy
import pytest
from dspy.utils import DummyLM

import fastworkflow
from fastworkflow.review import review_proposals
from fastworkflow._workflows.command_metadata_extraction.parameter_extraction import extract_arguments
from fastworkflow.review.review_proposals import Means, SubTask, SubTaskInput, draft_inputs, resolve_inputs, run_text
from fastworkflow.agent.run_listing import has_trained_heads
from fastworkflow.parameters import signatures
from tests.test_approval_binding import annotated_library  # noqa: F401 - the library copy with its trained heads

#: The tutorial: its execution commands are the vehicle of the extraction and review checks.
EXEC_TUTORIAL = str(Path(__file__).resolve().parent / "books_workflow")
TUTORIAL = EXEC_TUTORIAL
NOTE_START = "(A first extraction from this command was refused:"
EMMA = "who wrote Emma and how many copies do we have"    # heads: book_by_title in the top-k
JOKE = "tell Ann a joke about cats"                        # heads: no command fits


class _ScriptedLM(DummyLM):
    """Answers the extractor's calls in order and records the text of each request."""

    def __init__(self, answers):
        super().__init__(answers, adapter=dspy.JSONAdapter())
        self.prompts: list[str] = []

    def forward(self, prompt=None, messages=None, **kwargs):
        self.prompts.append("\n".join(str(m.get("content", "")) for m in (messages or [])) or str(prompt))
        return super().forward(prompt=prompt, messages=messages, **kwargs)


@pytest.fixture(autouse=True)
def _framework(tmp_path, monkeypatch, no_planner_key):
    fastworkflow.init({"FASTWORKFLOW_STATE_ROOT": str(tmp_path / "workflow_contexts")})
    fastworkflow.RoutingRegistry.clear_registry()
    # Jev's "is this field given" check is a model call: off, so the scripted LM answers alone.
    monkeypatch.setitem(fastworkflow._env_vars, "FW_JEV_FIELD_GIVEN", "off")
    # Drafting is on by default; set explicitly so a developer's environment cannot turn it off here.
    monkeypatch.setitem(fastworkflow._env_vars, "FW_DRAFT_ARGUMENTS", "on")
    # One extractor LM is scripted in CALL order across the sub-tasks: drafts run one after another here (fix-awg8).
    monkeypatch.setenv("FW_SUBTASK_WORKERS", "1")
    yield
    fastworkflow.RoutingRegistry.clear_registry()


@pytest.fixture
def scripted(monkeypatch):
    """Make the extractor answer *answers* in order; returns the LM (its ``prompts`` are the requests)."""
    def script(*answers: dict) -> _ScriptedLM:
        lm = _ScriptedLM(list(answers))
        monkeypatch.setattr(signatures.dspy_utils, "get_lm", lambda *a, **k: lm)
        return lm
    return script


def _workflow(folder: str) -> fastworkflow.Workflow:
    fastworkflow.RoutingRegistry.get_definition(folder, load_cached=False)
    return fastworkflow.Workflow.create(folder, workflow_id_str=f"draft_{uuid.uuid4().hex[:8]}")


@pytest.fixture
def library(annotated_library):  # noqa: F811
    from fastworkflow.examples.library.application.library import Library

    wf = _workflow(str(annotated_library))
    root = Library()
    wf.root = root
    wf.record = root
    return wf


@pytest.fixture
def library_heads(library, monkeypatch):
    """The library copy, for a test that needs its trained heads to pick each sub-task's means.

    A command the local model picks is checked by the remote decision model (fix-o1lg.2: with no remote
    answer the pick is only a candidate, and the part is asked about, not bound), so that model's answer is scripted
    here: a request about a book's title gets ``Library/book_by_title``, any other request gets "none"."""
    if not has_trained_heads(library):
        pytest.skip("the library example's trained heads are not on this machine (fastworkflow train it first)")
    from tests.conftest import script_matcher

    script_matcher(monkeypatch, lambda text: ({"Library/book_by_title": 0.9, "none": 0.05}
                                              if ("Emma" in text or "Dune" in text) else {"none": 0.95}))
    return library


# ---------------------------------------------------------------- gate 1a: outside the CME workflow


def test_the_shared_extractor_fills_a_command_with_no_cme_workflow(scripted):
    wf = _workflow(TUTORIAL)
    before = copy.deepcopy(dict(wf.context))
    lm = scripted({"reasoning": "the title", "title": "Dune"})

    result = extract_arguments(wf, "book_by_title", "who wrote Dune")

    assert result.valid and result.refusal is None and not result.retried
    assert result.params.title == "Dune"
    assert len(lm.prompts) == 1 and "who wrote Dune" in lm.prompts[0]
    assert dict(wf.context) == before          # nothing stored on the app workflow (no parameter loop, no stage)


def test_a_marked_value_not_in_the_request_is_refused_by_the_guard_retried_once_and_refused(scripted):
    wf = _workflow(TUTORIAL)
    lm = scripted({"reasoning": "a guess", "title": "Dune Messiah"},
                  {"reasoning": "a guess again", "title": "Dune Messiah"})

    result = extract_arguments(wf, "book_loans", "who has Foundation on loan")

    assert result.retried and not result.valid
    assert result.refusal == "title='Dune Messiah' is not written in the request"
    assert NOTE_START not in lm.prompts[0]
    # the retry reads the refusal after the text; the checks read the text alone (so the note's own words never pass)
    assert NOTE_START in lm.prompts[1] and "title='Dune Messiah' is not written in the request" in lm.prompts[1]


def test_the_retry_can_fix_a_refused_value(scripted):
    wf = _workflow(TUTORIAL)
    scripted({"reasoning": "a guess", "title": "Dune Messiah"}, {"reasoning": "copied", "title": "Foundation"})

    result = extract_arguments(wf, "book_loans", "who has Foundation on loan")

    assert result.retried and result.valid and result.params.title == "Foundation"


def test_a_missing_required_value_is_named(scripted):
    wf = _workflow(TUTORIAL)
    scripted({"reasoning": "no author", "author": "NOT_FOUND"}, {"reasoning": "still none", "author": "NOT_FOUND"})

    result = extract_arguments(wf, "author_books", "show every book by this author in the library")

    assert not result.valid and result.missing == ["author"]
    assert result.refusal == "missing required argument author"


def test_an_execution_command_gets_the_execution_checks(scripted):
    """The same entry point on an execution command: argument_checks refuses an invented value and retries."""
    wf = _workflow(TUTORIAL)
    lm = scripted({"reasoning": "name", "query": "Bob Jones"}, {"reasoning": "copied", "query": "Ann Lee"})

    result = extract_arguments(wf, "find_member", "find the member Ann Lee")

    assert result.valid and result.params.query == "Ann Lee"
    assert len(lm.prompts) == 2 and NOTE_START in lm.prompts[1]


def test_two_extractions_in_a_row_share_no_state(scripted):
    """No hidden state between calls: the second command's extraction sees only its own text and answer."""
    wf = _workflow(TUTORIAL)
    scripted({"reasoning": "t", "title": "Dune"}, {"reasoning": "a", "author": "Octavia Butler"})

    first = extract_arguments(wf, "book_by_title", "who wrote Dune")
    second = extract_arguments(wf, "author_books", "what titles did Octavia Butler write")

    assert first.params.title == "Dune" and second.params.author == "Octavia Butler"
    assert not hasattr(second.params, "title")


# ---------------------------------------------------------------- the draft (stage 1)


def test_the_draft_shows_the_extracted_arguments(library_heads, scripted):
    lm = scripted({"reasoning": "the title", "title": "Emma"})

    draft = review_proposals.draft_round1_proposal(library_heads, [EMMA, JOKE])

    first = draft.items[0]
    assert first.means == Means(kind="plain", name="Library/book_by_title")
    assert first.inputs == [SubTaskInput(name="title", value="Emma", drafted=True)]
    assert first.check == ""
    assert "(title: Emma)" in draft.rendering()
    assert "inputs: title=Emma" in draft.model_rendering()
    assert EMMA in lm.prompts[0]                  # each sub-task's means is extracted from its own text


def test_the_draft_shows_a_refusal_and_no_values(library_heads, scripted):
    """book_by_title is an execution command: the guard refuses a drafted title the request does not write
    on both fills, and the draft holds that refused value apart from its inputs (``refused_values``, bd fix-wsnf), so
    the review shows the refusal and never runs it."""
    scripted({"reasoning": "a guess", "title": "Persuasion"}, {"reasoning": "again", "title": "Persuasion"})

    draft = review_proposals.draft_round1_proposal(library_heads, [EMMA, JOKE])

    item = draft.items[0]
    assert item.inputs == [] and item.refused_values == {"title": "Persuasion"}
    assert item.check == "title='Persuasion' is not written in the request"
    assert item.check_missing == [] and item.check_refused == ["title"]


def test_with_the_switch_off_the_draft_makes_no_extraction(library_heads, scripted, monkeypatch):
    lm = scripted()
    monkeypatch.setitem(fastworkflow._env_vars, review_proposals.DRAFT_ARGUMENTS_ENV_VAR, "off")

    draft = review_proposals.draft_round1_proposal(library_heads, [EMMA, JOKE])

    assert lm.prompts == [] and draft.items[0].inputs == []
    assert draft.items[0].check                    # the empty-argument check, as before


def test_drafting_is_on_by_default(library_heads, scripted, monkeypatch):
    """On unless switched off (fix-48np.1, after the round-2 measurement): with the variable unset, the draft extracts."""
    lm = scripted({"reasoning": "the title", "title": "Emma"}, *[{"reasoning": "the member", "member": "Ann"}] * 3)
    monkeypatch.setattr(fastworkflow, "_env_vars",
                        {k: v for k, v in fastworkflow._env_vars.items()
                         if k != review_proposals.DRAFT_ARGUMENTS_ENV_VAR})
    monkeypatch.delenv(review_proposals.DRAFT_ARGUMENTS_ENV_VAR, raising=False)

    assert review_proposals.drafting_on() is True
    draft = review_proposals.draft_round1_proposal(library_heads, [EMMA, JOKE])

    assert lm.prompts and draft.items[0].inputs == [SubTaskInput(name="title", value="Emma", drafted=True)]


@pytest.mark.parametrize("value", ["off", "0", "false", "no", "OFF"])
def test_drafting_is_off_only_when_switched_off(monkeypatch, value):
    monkeypatch.setitem(fastworkflow._env_vars, review_proposals.DRAFT_ARGUMENTS_ENV_VAR, value)
    assert review_proposals.drafting_on() is False


def test_a_value_an_earlier_sub_task_produces_is_marked_from_that_sub_task(library, scripted):
    """open_book's book_uid is declared from find_book: after a find_book sub-task it is 'from sub-task 1', not guessed."""
    scripted({"reasoning": "no uid in the text", "book_uid": "NOT_FOUND"})
    earlier = [SubTask(goal="find the book Dune", means=Means(kind="plain", name="Library/find_book"))]
    item = SubTask(goal="open it", means=Means(kind="plain", name="Library/open_book"))

    drafted = draft_inputs(library, item, "open it", earlier)

    assert drafted.refusal is None
    assert list(drafted.inputs) == [SubTaskInput(name="book_uid", from_subtask=1, drafted=True)]


def test_with_no_producer_before_it_the_value_is_not_marked(library, scripted):
    scripted({"reasoning": "no uid in the text", "book_uid": "NOT_FOUND"})
    item = SubTask(goal="open it", means=Means(kind="plain", name="Library/open_book"))

    drafted = draft_inputs(library, item, "open it", [])

    assert drafted.inputs == () and drafted.refusal == "missing required argument book_uid"


def test_a_missing_value_is_kept_by_name_on_the_item_and_the_review_line_reads_the_names(library, scripted):
    scripted({"reasoning": "no title", "title": "NOT_FOUND"}, {"reasoning": "still none", "title": "NOT_FOUND"})
    item = SubTask(goal="find the book", means=Means(kind="plain", name="Library/book_by_title"))

    drafted = review_proposals.drafted_item(library, item, "find the book", [])

    assert drafted.check_missing == ["title"] and drafted.check == "missing required argument title"
    # the line reads the names, not the text: change the text and the line stays; drop the names and it is the refusal
    reworded = drafted.model_copy(update={"check": "the title is needed"})
    assert "the required value 'title' is missing" in review_proposals._check_line(1, reworded)
    assert 'change 1: title=...' in review_proposals._check_line(1, reworded)
    # with no names the check text alone opens nothing on an execution step (``open_values``: only what is the user's
    # to give, read from the names; book_by_title is an execution command)
    assert review_proposals._check_line(1, reworded.model_copy(update={"check_missing": []})) == ""
    given = reworded.model_copy(update={"inputs": [SubTaskInput(name="title", value="Emma")]})
    assert review_proposals._check_line(1, given) == ""          # given since the draft: the note is stale
    assert "check_missing" not in SubTask(goal="g").model_dump()  # empty: absent from the serialized item


def test_drafted_inputs_are_run_as_the_review_shows_them():
    """Stage 1 showed drafted inputs and did not run them; fix-48np.1 runs them: a drafted value is resolved as a given
    one, and a drafted 'from sub-task N' takes N's output once N has run."""
    item = SubTask(goal="who wrote Emma", means=Means(kind="plain", name="Library/book_by_title"),
                   inputs=[SubTaskInput(name="title", value="Emma", drafted=True),
                           SubTaskInput(name="n", from_subtask=1, drafted=True)])

    before = resolve_inputs(item, {})
    assert before.named == {"title": "Emma"} and before.missing == (1,)

    after = resolve_inputs(item, {1: "3"})
    assert after.named == {"title": "Emma", "n": "3"} and after.missing == ()
    assert run_text(item, after) == "who wrote Emma (inputs: title=Emma, n=3)"


def test_a_drafted_input_round_trips_through_the_review_json():
    item = SubTask(goal="g", inputs=[SubTaskInput(name="title", value="Emma", drafted=True)])
    proposal = review_proposals.SubTaskProposal(items=[item])
    assert review_proposals.SubTaskProposal.from_text(proposal.model_dump_json()) == proposal


# ---------------------------------------------------------------- the copy-it-exactly sentence (fix-48np)


def _signature_text(folder: str, name: str) -> str:
    from fastworkflow import ModuleType
    from fastworkflow.parameters import command_arguments
    from fastworkflow.parameters.signatures import InputForParamExtraction

    fastworkflow.RoutingRegistry.get_definition(folder, load_cached=False)
    model = fastworkflow.RoutingRegistry.get_definition(folder).get_command_class(
        name, ModuleType.COMMAND_PARAMETERS_CLASS)
    signature = InputForParamExtraction.create_signature_from_pydantic_model(model, command_arguments.option_sentences(model))
    return "\n".join(f"{n}: {f.json_schema_extra.get('desc', '')}" for n, f in signature.output_fields.items())


def test_a_composite_commands_str_field_is_told_to_copy_only_when_it_is_marked(annotated_library):  # noqa: F811
    from fastworkflow.parameters.command_arguments import IN_REQUEST_STR_SENTENCE
    text = _signature_text(str(annotated_library), "Library/note_member")
    # member and text both carry copied_from_command_text; a field without it is told nothing about copying, as on
    # an execution command (bd fix-ftdl.6.5: the sentences come from the field's own declarations, on both kinds)
    assert text.count(IN_REQUEST_STR_SENTENCE.rstrip(".")) == 2           # member and text, once each


def test_an_execution_commands_fields_are_told_nothing_new():
    from fastworkflow.parameters.command_arguments import IN_REQUEST_STR_SENTENCE
    assert IN_REQUEST_STR_SENTENCE.rstrip(".") not in _signature_text(TUTORIAL, "count_overdue")


def test_a_failed_draft_extraction_is_logged_and_shows_no_inputs(library, monkeypatch, caplog):
    def refuse(self, *args, **kwargs):
        raise AssertionError("the parameter-extraction model was called")

    monkeypatch.setattr(signatures.InputForParamExtraction, "extract_parameters", refuse)
    item = SubTask(goal="who wrote Emma", means=Means(kind="plain", name="Library/book_by_title"))

    with caplog.at_level("WARNING"):
        assert draft_inputs(library, item, "who wrote Emma", []) is None
    assert any("could not draft the inputs of Library/book_by_title (AssertionError" in r.getMessage()
               for r in caplog.records)


# ---------------------------------------------------------------- the check is worked out again when the inputs change

def _refused_name_plan(**check) -> "review_proposals.SubTaskProposal":
    item = SubTask(goal="do you have a book called Emma", means=Means(kind="plain", name="find_record"),
                   inputs=[SubTaskInput(name="kind", value="book", drafted=True)], drafted_means="find_record", **check)
    return review_proposals.SubTaskProposal(items=[item])


def _revised(plan, *changes):
    import types

    from fastworkflow.review.review_engine import Change, apply_edits

    host = types.SimpleNamespace(_app_workflow=_workflow(EXEC_TUTORIAL), _current_planner_lm=None)
    return apply_edits(plan, [Change(index=1, field="inputs", value=value) for value in changes]).revised(host, plan)


def test_a_review_edit_that_fixes_a_refused_value_clears_the_line_and_one_that_does_not_keeps_it():
    # (no agent model: a guard's refusal of an execution step's value is the user's to fix; with one it is the agent's)
    plan = _refused_name_plan(check="name='Emma_X' is not written in the request", check_refused=["name"])
    # the draft's refusal of a value it left out names the field and how to change it
    assert 'Reply "change 1: name=..." to change it.' in plan.user_rendering(no_agent=True)

    fixed = _revised(plan, "name=Emma")
    assert fixed.items[0].check == "" and "Cannot run" not in fixed.user_rendering(no_agent=True)

    # a value the user typed counts as written (bd fix-tlny.1: ``checked_text``), as the gate and the run count it
    typed = _revised(plan, "name=Zed")
    assert typed.items[0].check == "" and "Cannot run" not in typed.user_rendering(no_agent=True)

    # an edit that still does not fix it keeps a refusal: a template token is never a value, typed or not
    wrong = _revised(plan, "name={name}")
    assert wrong.items[0].check == "missing required argument name" and wrong.items[0].check_missing == ["name"]


def test_a_refusal_of_a_value_the_item_does_not_show_is_cleared_by_an_edit_that_names_it():
    plan = review_proposals.SubTaskProposal(items=[SubTask(
        goal="do you have a book called Emma", means=Means(kind="plain", name="find_record"),
        inputs=[SubTaskInput(name="name", value="Emma", drafted=True)], drafted_means="find_record",
        check="kind='author' is not one of book, member", check_refused=["kind"])])
    assert 'change 1: kind=...' in plan.user_rendering(no_agent=True)
    cleared = _revised(plan, "kind=none")
    assert cleared.items[0].check == "" and "Cannot run" not in cleared.user_rendering(no_agent=True)


def test_a_reply_to_the_values_question_rechecks_the_item():
    from fastworkflow._workflows.plan_metadata_extraction import resolution

    plan = _refused_name_plan(check="name='Emma_X' is not written in the request", check_refused=["name"])
    given = resolution._overlay(plan, 0, {"name": "Emma"}, _workflow(EXEC_TUTORIAL))
    assert given.items[0].check == "" and "Cannot run" not in given.user_rendering()
    # the user typed it, so it counts as written (bd fix-tlny.1): the gate took it, the review does not refuse it
    typed = resolution._overlay(plan, 0, {"name": "Zed"}, _workflow(EXEC_TUTORIAL))
    assert typed.items[0].check == "" and "Cannot run" not in typed.user_rendering()
    still = resolution._overlay(plan, 0, {"name": "{name}"}, _workflow(EXEC_TUTORIAL))
    assert still.items[0].check == "missing required argument name" and still.items[0].check_missing == ["name"]


# ---------------------------------------------------------------- a value the user typed counts as written (bd fix-tlny.1)

def _find_record(*inputs: SubTaskInput) -> SubTask:
    return SubTask(goal="do you have a book called Emma", means=Means(kind="plain", name="find_record"),
                   inputs=list(inputs), drafted_means="find_record")


def test_checked_text_is_the_goal_and_a_line_for_each_value_the_user_gave():
    item = _find_record(SubTaskInput(name="name", value="Zed"), SubTaskInput(name="kind", value="book", drafted=True))
    assert review_proposals.checked_text(item) == "do you have a book called Emma\nname: Zed"
    earlier = _find_record(SubTaskInput(name="name", from_subtask=1))
    assert review_proposals.checked_text(earlier) == "do you have a book called Emma"


def test_a_value_typed_at_the_value_question_is_not_refused_by_the_review_and_runs():
    from fastworkflow._workflows.plan_metadata_extraction import resolution
    from fastworkflow.parameters import command_arguments

    workflow = _workflow(EXEC_TUTORIAL)
    plan = review_proposals.SubTaskProposal(items=[_find_record()])
    given = resolution._overlay(plan, 0, {"name": "Zed"}, workflow)
    item = given.items[0]
    assert item.check == "" and item.check_refused == [] and item.check_missing == []
    # the run checks the same value against its own text (``run_text``) and binds it
    command = command_arguments.stated_input(workflow.folderpath, "find_record")
    resolved = resolve_inputs(item, {})
    args, _notes = command_arguments.checked_arguments(command, dict(resolved.named), run_text(item, resolved), workflow)
    assert args["name"] == "Zed"


def test_a_value_typed_as_a_review_edit_is_not_refused_and_replaces_a_refused_drafted_value():
    plan = review_proposals.SubTaskProposal(items=[_find_record().model_copy(update={
        "check": "name='Emma_X' is not written in the request", "check_refused": ["name"],
        "refused_values": {"name": "Emma_X"}})])
    edited = _revised(plan, "name=Zed")
    item = edited.items[0]
    assert item.check == "" and [(each.name, each.value) for each in item.inputs] == [("name", "Zed")]
    # the refused drafted value never comes back once the user replaced it
    assert item.refused_values == {}


def test_a_review_edit_clears_only_the_refused_values_it_names():
    from fastworkflow.review.review_engine import Change, apply_edits

    plan = review_proposals.SubTaskProposal(items=[_find_record().model_copy(update={
        "refused_values": {"name": "Emma_X", "kind": "author"}})])
    named = apply_edits(plan, [Change(index=1, field="inputs", value="kind=book")])
    assert named.items[0].refused_values == {"name": "Emma_X"}
    cleared = apply_edits(plan, [Change(index=1, field="inputs", value="name=none")])
    assert cleared.items[0].refused_values == {"kind": "author"}
    every = apply_edits(plan, [Change(index=1, field="inputs", value="none")])
    assert every.items[0].refused_values == {}


def test_a_drafted_value_the_goal_does_not_write_is_still_refused():
    item = _find_record(SubTaskInput(name="name", value="Zed", drafted=True))
    checked = review_proposals.rechecked(_workflow(EXEC_TUTORIAL), item)
    assert checked.check == "name='Zed' is not written in the request" and checked.check_refused == ["name"]


def test_a_pronoun_the_user_typed_still_reads_as_missing():
    from fastworkflow._workflows.plan_metadata_extraction import resolution

    # (with one subject in the request a pronoun is that subject: the rule of ``check.check_stated``, unchanged)
    plan = review_proposals.SubTaskProposal(items=[_find_record().model_copy(update={"goal": "do you have a book"})])
    given = resolution._overlay(plan, 0, {"name": "it"}, _workflow(EXEC_TUTORIAL))
    assert given.items[0].check_missing == ["name"] and given.items[0].check == "missing required argument name"


def test_a_misspelt_name_the_user_typed_is_the_validators_refusal(library):
    from fastworkflow._workflows.plan_metadata_extraction import resolution

    item = SubTask(goal="add a note to a member's record that he prefers email reminders",
                   means=Means(kind="plain", name="Library/note_member"), drafted_means="Library/note_member",
                   inputs=[SubTaskInput(name="text", value="prefers email reminders", drafted=True)])
    plan = review_proposals.SubTaskProposal(items=[item])
    misspelt = resolution._overlay(plan, 0, {"member": "Raj Patle"}, library).items[0]
    # the guards take the typed name as written; the Input's validator refuses it, naming the field and the closest name
    assert misspelt.check == "no member matches 'Raj Patle' (did you mean Raj Patel?)"
    assert misspelt.refused_without_field == ""
    # the validator's refusal names its field (bd fix-tlny.2): the line says how to change it
    assert misspelt.check_refused == ["member"] and misspelt.check_by == review_proposals.CHECK_BY_VALIDATORS
    assert misspelt.check_reasons == {"member": misspelt.check}
    # ... and, since the validator offers the closest name as data (bd fix-bu7d), the reply that takes it
    assert misspelt.check_suggestions == {"member": ["Raj Patel"]}
    assert ("Reply \"change 1: member='Raj Patel'\" to use it, or \"change 1: member=...\" to give another."
            in review_proposals._check_line(1, misspelt))
    right = resolution._overlay(plan, 0, {"member": "Raj Patel"}, library).items[0]
    assert right.check == "" and right.check_refused == []


# ---------------------------------------------------------------- a validator's rewrite is not guarded again

_SINGULAR = '''
"""tag_records: a command whose validator rewrites a marked value."""
from typing import Literal

import fastworkflow

from pydantic import BaseModel, Field, model_validator


class Signature:
    """Tag the records of one group."""

    plain_utterances = ["tag the contractors group"]

    class Input(BaseModel):
        name: str = Field(description="the group", json_schema_extra={"copied_from_command_text": True})
        kind: Literal["group", "person"] = Field(default="group", description="the kind of record")

        @model_validator(mode="after")
        def singular(self, info):
            if self.name.endswith("s"):
                self.name = self.name[:-1]
            return self


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str, input: Signature.Input) -> fastworkflow.CommandResponse:
        return fastworkflow.CommandResponse(response=f"tag the {input.kind} {input.name}")
'''


@pytest.fixture
def singular_workflow(tmp_path):
    import shutil

    folder = tmp_path / "singular_tutorial"
    shutil.copytree(EXEC_TUTORIAL, folder, ignore=shutil.ignore_patterns("___command_info", "__pycache__", "versions"))
    (folder / "_commands" / "tag_records.py").write_text(_SINGULAR, encoding="utf-8")
    return _workflow(str(folder))


def test_a_validators_rewrite_of_a_marked_value_is_not_refused_by_a_later_check(singular_workflow, scripted):
    """The validator writes the singular, which the request does not write: the draft keeps the value the checks
    stand behind (the one the request writes), so the later checks (the values question's, the run's) pass, and the run's
    own validators write the singular again."""
    from fastworkflow.parameters import command_arguments

    scripted({"reasoning": "the group", "name": "contractors", "kind": "group"})
    goal = "tag the contractors group"
    item = SubTask(goal=goal, means=Means(kind="plain", name="tag_records"))
    drafted = review_proposals.drafted_item(singular_workflow, item, goal, [])

    assert drafted.check == "" and {each.name: each.value for each in drafted.inputs}.get("name") == "contractors"
    command = command_arguments.stated_input(singular_workflow.folderpath, "tag_records")
    raw = {each.name: each.value for each in drafted.inputs}
    assert not command_arguments.argument_gaps(command, raw, goal).names
    args, _ = command_arguments.checked_arguments(command, raw, goal, singular_workflow)
    assert args["name"] == "contractor"


_COUNT_LINE = '''
"""count_line: a command with a marked int that defaults to 0."""
import fastworkflow
from pydantic import BaseModel, Field


class Signature:
    """Write one line for an owner."""

    plain_utterances = ["write a line for Ann Lee"]

    class Input(BaseModel):
        owner: str = Field(description="the owner", json_schema_extra={"copied_from_command_text": True})
        count: int = Field(default=0, description="how many, when the request gives a number",
                           json_schema_extra={"copied_from_command_text": True})


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str, input: Signature.Input) -> fastworkflow.CommandResponse:
        return fastworkflow.CommandResponse(response=f"write the line of {input.owner}")
'''


def test_a_refused_draft_does_not_keep_an_int_at_its_default_for_a_later_check_to_refuse(singular_workflow, scripted):
    """The request gives no number: the draft's refusal of the owner keeps the values the checks stand behind, and the
    count's default is not one of them, so the values question asks for the owner alone (not a whole number)."""
    from fastworkflow.parameters import command_arguments

    (Path(singular_workflow.folderpath) / "_commands" / "count_line.py").write_text(_COUNT_LINE, encoding="utf-8")
    fastworkflow.RoutingRegistry.clear_registry()   # the definition loaded before the command was written
    workflow = _workflow(singular_workflow.folderpath)
    scripted({"reasoning": "r", "owner": "Bob", "count": 0}, {"reasoning": "r", "owner": "Bob", "count": 0})
    goal = "write a line for Ann Lee"
    item = SubTask(goal=goal, means=Means(kind="plain", name="count_line"))
    drafted = review_proposals.drafted_item(workflow, item, goal, [])

    assert "count" not in {each.name for each in drafted.inputs}
    command = command_arguments.stated_input(workflow.folderpath, "count_line")
    raw = {p.name: next((each.value for each in drafted.inputs if each.name == p.name), None) for p in command.params}
    assert command_arguments.argument_gaps(command, raw, goal).names == ("owner",)


# ---------------------------------------------------------------- the duplicate rule's note, and no stale refusal line

_CONNECTED = '''
"""connected: a command with a required and an optional marked name."""
import fastworkflow
from pydantic import BaseModel, Field


class Signature:
    """Show the records connected to one record."""

    plain_utterances = ["show the records connected to Payroll"]

    class Input(BaseModel):
        name: str = Field(description="the record", json_schema_extra={"copied_from_command_text": True})
        connected_name: str = Field(default="", description="one connected record to narrow to",
                                    json_schema_extra={"copied_from_command_text": True})


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str, input: Signature.Input) -> fastworkflow.CommandResponse:
        return fastworkflow.CommandResponse(response=f"show the records connected to {input.name}")
'''


@pytest.fixture
def connected_workflow(singular_workflow):
    (Path(singular_workflow.folderpath) / "_commands" / "connected.py").write_text(_CONNECTED, encoding="utf-8")
    fastworkflow.RoutingRegistry.clear_registry()   # the definition loaded before the command was written
    return _workflow(singular_workflow.folderpath)


def test_a_draft_that_puts_one_written_name_in_two_fields_shows_the_note_and_no_refusal(connected_workflow, scripted):
    """The optional field is left empty with a note under the item (not "Cannot run as shown"), and the extractor is
    not asked a second time (nothing was refused)."""
    lm = scripted({"reasoning": "r", "name": "Payroll", "connected_name": "Payroll"})
    goal = "show the records connected to Payroll"
    item = SubTask(goal=goal, means=Means(kind="plain", name="connected"))

    drafted = review_proposals.drafted_item(connected_workflow, item, goal, [])

    line = "connected_name left empty: 'Payroll' is written once in your request and is the name."
    assert drafted.check == "" and {each.name: each.value for each in drafted.inputs} == {"name": "Payroll"}
    assert drafted.check_notes == {"connected_name": line} and len(lm.prompts) == 1
    shown = review_proposals.SubTaskProposal(items=[drafted]).user_rendering()
    assert f"   {line}" in shown and "Cannot run" not in shown
    # the note goes with a reply that leaves the field out, and is worked out again when an edit puts it back
    rechecked = review_proposals.rechecked(connected_workflow, drafted)
    assert rechecked.check_notes == {"connected_name": line}
    edited = review_proposals.rechecked(connected_workflow, drafted.model_copy(update={"inputs": [
        *drafted.inputs, SubTaskInput(name="connected_name", value="Payroll")]}))
    assert edited.check_notes == {"connected_name": line} and edited.check == ""


def test_a_draft_that_leaves_a_refused_value_out_prints_no_refusal_about_it(connected_workflow, scripted):
    """The draft refuses an optional value the request does not write: an execution step holds the refused value apart
    (``refused_values``, bd fix-wsnf), keeps the values the checks accepted (a guard's refusal of one argument keeps
    the others), and with an agent model its review shows no refusal line (the agent finds the values)."""
    scripted({"reasoning": "r", "name": "Payroll", "connected_name": "Billing"},
             {"reasoning": "r", "name": "Payroll", "connected_name": "Billing"})
    goal = "show the records connected to Payroll"
    item = SubTask(goal=goal, means=Means(kind="plain", name="connected"))

    drafted = review_proposals.drafted_item(connected_workflow, item, goal, [])

    assert {each.name: each.value for each in drafted.inputs} == {"name": "Payroll"}
    assert drafted.refused_values == {"connected_name": "Billing"}
    assert "Cannot run" not in review_proposals.SubTaskProposal(items=[drafted]).user_rendering()


def test_the_error_reshow_rechecks_a_refusal_of_a_value_the_item_does_not_hold():
    """An unreadable review reply shows the steps again: a refusal of a value the item does not hold is worked out
    again first (``review_engine._structured_error_prompt``), as a revised review's is."""
    from fastworkflow.review.review_engine import _structured_error_prompt

    plan = _refused_name_plan(check="kind='author' is not one of book, member", check_refused=["kind"])
    plan = plan.model_copy(update={"items": [plan.items[0].model_copy(update={
        "inputs": [SubTaskInput(name="name", value="Emma", drafted=True)]})]})
    assert "Cannot run as shown" in plan.user_rendering(no_agent=True)

    shown = _structured_error_prompt(plan, _workflow(EXEC_TUTORIAL), "")

    assert "Cannot run as shown" not in shown and shown.startswith("I couldn't tell what to change.")


# ---------------------------------------------------------------- one check and one reader for every bound step (bd fix-tlny.2)

_LEND_COPY = '''
"""lend_copy: an execution command with a field another command fills and a validator that names its field."""
import fastworkflow
from pydantic import BaseModel, Field, model_validator


class Signature:
    """Lend a copy of one book to a borrower."""

    class Input(BaseModel):
        book_uid: str = Field(description="the book's uid, as find_book lists it",
                              json_schema_extra={"from_command_output": "find_book.book_uids"})
        borrower: str = Field(description="the borrower's name", json_schema_extra={"copied_from_command_text": True})

        @model_validator(mode="after")
        def known(self, info):
            if not self.book_uid.startswith("b"):
                raise fastworkflow.Refused(f"no book has the uid {self.book_uid}", field="book_uid")
            if self.borrower == "Zed":
                raise fastworkflow.Refused("no borrower is called Zed (did you mean Ann?)", field="borrower")
            return self

    plain_utterances = ["lend b1 to Ann"]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str, input: Signature.Input) -> fastworkflow.CommandResponse:
        return fastworkflow.CommandResponse(response=f"lent {input.book_uid} to {input.borrower}")
'''


@pytest.fixture
def lend_workflow(singular_workflow):
    (Path(singular_workflow.folderpath) / "_commands" / "lend_copy.py").write_text(_LEND_COPY, encoding="utf-8")
    fastworkflow.RoutingRegistry.clear_registry()   # the definition loaded before the command was written
    return _workflow(singular_workflow.folderpath)


def _lend(goal: str, **values) -> SubTask:
    return SubTask(goal=goal, means=Means(kind="plain", name="lend_copy"), drafted_means="lend_copy",
                   inputs=[SubTaskInput(name=name, value=value, drafted=True) for name, value in values.items()])


def test_an_execution_step_is_checked_by_the_one_check(lend_workflow):
    by = review_proposals
    missing = by.rechecked(lend_workflow, _lend("lend a copy to Ann", borrower="Ann"))
    assert missing.check_missing == ["book_uid"] and missing.check_by == by.CHECK_BY_GUARDS
    assert missing.check == "missing required argument book_uid"

    guarded = by.rechecked(lend_workflow, _lend("lend b1 to Ann", book_uid="b1", borrower="Bob"))
    assert guarded.check_refused == ["borrower"] and guarded.check_by == by.CHECK_BY_GUARDS
    assert "not written in the request" in guarded.check_reasons["borrower"]

    named = by.rechecked(lend_workflow, _lend("lend b1 to Zed", book_uid="b1", borrower="Zed"))
    assert named.check_refused == ["borrower"] and named.check_by == by.CHECK_BY_VALIDATORS
    assert named.check == "no borrower is called Zed (did you mean Ann?)" and named.refused_without_field == ""
    assert named.check_reasons == {"borrower": named.check}

    # a field another command's output fills is the agent's to look up: the refusal is not put on it
    produced = by.rechecked(lend_workflow, _lend("lend x9 to Ann", book_uid="x9", borrower="Ann"))
    assert produced.check_by == by.CHECK_BY_VALIDATORS and produced.check_refused == []
    assert produced.refused_without_field == ""

    # a drafted value the checks refused (not shown) is checked as the value the step would be asked about
    hidden = by.rechecked(lend_workflow, _lend("lend b1 to Zed", book_uid="b1").model_copy(
        update={"refused_values": {"borrower": "Zed"}}))
    assert hidden.check_refused == ["borrower"] and [each.name for each in hidden.inputs] == ["book_uid"]

    clean = by.rechecked(lend_workflow, _lend("lend b1 to Ann", book_uid="b1", borrower="Ann"))
    assert clean.check == "" and clean.check_by == "" and clean.check_reasons == {}
    # the new facts are absent from the serialized item when empty, so bindings and fingerprints do not move
    assert "check_reasons" not in clean.model_dump() and "check_by" not in clean.model_dump()


def test_open_values_reads_the_stored_facts_by_one_rule(lend_workflow):
    by = review_proposals
    assert by.open_values(SubTask(goal="tell a joke"), no_agent=True) is None              # ad hoc

    missing = by.rechecked(lend_workflow, _lend("lend a copy to Ann", borrower="Ann"))
    # with an agent model, an execution step's missing value another command's output fills (book_uid, from find_book)
    # is the agent's to find; with none, it is asked
    assert missing.check_output_filled == ["book_uid"]
    assert by.open_values(missing, no_agent=False) is None
    opened = by.open_values(missing, no_agent=True)
    assert opened.missing == ("book_uid",) and opened.values == {"borrower": "Ann"}

    # a missing required value no command's output fills (borrower) is the user's in either mode
    no_borrower = by.rechecked(lend_workflow, _lend("lend b1", book_uid="b1"))
    assert no_borrower.check_missing == ["borrower"]
    for no_agent in (False, True):
        assert by.open_values(no_borrower, no_agent=no_agent).missing == ("borrower",)
        assert by.blocks(no_borrower, no_agent=no_agent)
    # both missing: with an agent model only the borrower is opened
    neither = by.rechecked(lend_workflow, _lend("lend a copy"))
    assert sorted(neither.check_missing) == ["book_uid", "borrower"]
    assert by.open_values(neither, no_agent=False).missing == ("borrower",)

    guarded = by.rechecked(lend_workflow, _lend("lend b1 to Ann", book_uid="b1", borrower="Bob"))
    assert by.open_values(guarded, no_agent=False) is None
    assert [name for name, _ in by.open_values(guarded, no_agent=True).invalid] == ["borrower"]

    named = by.rechecked(lend_workflow, _lend("lend b1 to Zed", book_uid="b1", borrower="Zed"))
    for no_agent in (False, True):
        reading = by.open_values(named, no_agent=no_agent)
        assert reading.invalid == (("borrower", named.check),) and reading.missing == ()
        assert reading.reason == named.check                         # the validator's own message words the question

    # not drafted for its command: the run drafts it (agent model); with no agent model it is the user's
    undrafted = named.model_copy(update={"drafted_means": ""})
    assert by.open_values(undrafted, no_agent=False) is None
    assert by.open_values(undrafted, no_agent=True) is not None

    # a refusal that names no field is the reason, with nothing open
    without = named.model_copy(update={"check_refused": [], "check_reasons": {}, "refused_without_field": "no"})
    assert by.open_values(without, no_agent=True).reason == "no" and not by.open_values(without, no_agent=True).names

    # a value an earlier part produces is never open
    earlier = missing.model_copy(update={"inputs": [*missing.inputs, SubTaskInput(name="book_uid", from_subtask=1)]})
    assert by.open_values(earlier, no_agent=True).names == () and by.open_values(earlier, no_agent=True).earlier == (
        "book_uid",)


@pytest.mark.parametrize("value", ["{name}", "<name>"])
def test_a_held_value_the_check_screens_out_is_open_and_the_line_says_so(value):
    """A value the step holds that the guards read as missing (a template token) is open, with its reason, and the
    review draws the "Cannot run yet" line for it (it used to hide the line because the step held a value)."""
    item = review_proposals.rechecked(_workflow(EXEC_TUTORIAL), _find_record(SubTaskInput(name="name", value=value)))
    assert item.check_missing == ["name"]
    reading = review_proposals.open_values(item, no_agent=False)
    assert reading.missing == ("name",)
    line = review_proposals._check_line(1, item)
    assert "the required value 'name' is missing" in line and 'change 1: name=...' in line
    assert f"(the name {value!r} is a placeholder, not a value)" in line


def test_an_execution_steps_line_is_drawn_only_for_what_is_the_users_to_give(lend_workflow):
    by = review_proposals
    missing = by.SubTaskProposal(items=[by.rechecked(lend_workflow, _lend("lend a copy to Ann", borrower="Ann"))])
    assert "Cannot run" not in missing.user_rendering()                       # the agent finds it
    assert 'change 1: book_uid=...' in missing.user_rendering(no_agent=True)
    named = by.SubTaskProposal(items=[by.rechecked(lend_workflow, _lend("lend b1 to Zed", book_uid="b1", borrower="Zed"))])
    assert ("Cannot run as shown: no borrower is called Zed (did you mean Ann?). "
            'Reply "change 1: borrower=..." to change it.') in named.user_rendering()


def test_a_typed_change_of_an_execution_steps_own_field_is_an_input_edit(lend_workflow):
    from fastworkflow.review.review_engine import Change, _normalize_parsed_subtask_edits, apply_edits, parse_edits

    plan = review_proposals.SubTaskProposal(items=[_lend("lend b1 to Ann", book_uid="b1")])
    with review_proposals.workflow_scope(lend_workflow.folderpath):
        edits = _normalize_parsed_subtask_edits(plan, parse_edits("change 1: borrower=Ann"))
    assert edits == [Change(index=1, field="inputs", value="borrower=Ann")]
    applied = apply_edits(plan, edits)
    assert {each.name: each.value for each in applied.items[0].inputs} == {"book_uid": "b1", "borrower": "Ann"}


def _gate(workflow, item, *, no_agent: bool):
    from fastworkflow._workflows.plan_metadata_extraction import resolution
    from fastworkflow.core import waiting

    turn = resolution.Turn(workflow=workflow, no_agent=no_agent, can_ask=True, port=waiting.Holder())
    state = resolution.PlanResolution(parts=[{"text": item.goal, "outcome": "match", "ambiguous": [],
                                              "command_scores": {}, "state": "open", "chosen": True}],
                                      stage=resolution.STAGE_VALUES)
    _, question = resolution.step(state, review_proposals.SubTaskProposal(items=[item]), turn)
    return question, turn.port.get()


def test_the_unreviewed_gate_asks_about_a_validator_refusal_that_names_a_field(library):
    """Owner decision D2: the gate reads the same facts as the review, so a value the Input's validator refuses with a
    named field is asked about before the run (it used to be refused at run time, the part falling to the agent)."""
    from fastworkflow.parameters.parameter_clarification import ParameterLoop

    item = SubTask(goal="add a note to Raj Patle's record that he prefers email reminders",
                   means=Means(kind="plain", name="Library/note_member"), drafted_means="Library/note_member",
                   inputs=[SubTaskInput(name="text", value="prefers email reminders", drafted=True),
                           SubTaskInput(name="member", value="Raj Patle", drafted=True)])
    question, held = _gate(library, item, no_agent=False)
    assert question is not None and "Raj Patel" in question
    assert ParameterLoop.from_state(held.payload["loop"]).open == ["member"]


def test_the_gate_asks_an_execution_step_only_what_is_the_users_to_give(lend_workflow):
    from fastworkflow.parameters.parameter_clarification import ParameterLoop

    named = _lend("lend b1 to Zed", book_uid="b1", borrower="Zed")
    question, held = _gate(lend_workflow, named, no_agent=False)
    assert question is not None and ParameterLoop.from_state(held.payload["loop"]).open == ["borrower"]
    # with an agent model, a value another command's output fills and a missing value are the agent's
    assert _gate(lend_workflow, _lend("lend x9 to Ann", book_uid="x9", borrower="Ann"), no_agent=False)[0] is None
    assert _gate(lend_workflow, _lend("lend a copy to Ann", borrower="Ann"), no_agent=False)[0] is None
    # with none, the missing value is asked
    question, held = _gate(lend_workflow, _lend("lend a copy to Ann", borrower="Ann"), no_agent=True)
    assert question is not None and ParameterLoop.from_state(held.payload["loop"]).open == ["book_uid"]


# ---------------------------------------------------------------- a drafted value the checks refused is shown refused

RJA = "tell me about rja patel"
RJA_REFUSAL = "no member matches 'rja patel' (did you mean Raj Patel?)"


@pytest.mark.parametrize("second", ["NOT_FOUND", "rja patel"])
def test_a_drafted_misspelt_name_on_a_composite_step_is_shown_as_the_validators_refusal(library, scripted, second):
    """bd fix-bu7d: the draft of a composite step (member_report) holds the drafted
    value its validator refused (``refused_values``), so the review shows the refusal with its "did you mean", never "missing", whether the one
    second fill withdraws the name or repeats it."""
    from fastworkflow.review.review_engine import Change, apply_edits

    by = review_proposals
    lm = scripted({"reasoning": "r", "member": "rja patel", "loans": False, "notes": False},
                  {"reasoning": "r", "member": second, "loans": False, "notes": False})
    item = SubTask(goal=RJA, means=Means(kind="plain", name="Library/member_report"))

    drafted = by.drafted_item(library, item, RJA, [])

    assert len(lm.prompts) == 2 and NOTE_START in lm.prompts[1] and RJA_REFUSAL in lm.prompts[1]
    assert drafted.refused_values == {"member": "rja patel"}
    assert [each.name for each in drafted.inputs] == []          # a refused value is never among the inputs
    assert drafted.check == RJA_REFUSAL and drafted.check_missing == []
    assert drafted.check_refused == ["member"] and drafted.check_by == by.CHECK_BY_VALIDATORS
    assert drafted.check_reasons == {"member": RJA_REFUSAL}
    for no_agent in (False, True):
        line = by._check_line(1, drafted, no_agent=no_agent)
        # the name the validator offers (``Refused(suggestions=...)``) is given as the reply that takes it
        assert line == (f"Cannot run as shown: {RJA_REFUSAL}. Reply \"change 1: member='Raj Patel'\" to use it, "
                        'or "change 1: member=..." to give another.')
        assert by.blocks(drafted, no_agent=no_agent)             # the step never runs with the refused value
        row = next(row for row in by.item_fields(library, drafted, no_agent=no_agent) if row["name"] == "member")
        assert (row["state"], row["value"], row["source"], row["why"], row["blocking"]) == (
            by.FIELD_REFUSED, "rja patel", by.SOURCE_DRAFTED, RJA_REFUSAL, True)
        assert row["suggestions"] == ["Raj Patel"]
    assert drafted.check_suggestions == {"member": ["Raj Patel"]}
    text = by.SubTaskProposal(items=[drafted]).user_rendering()
    assert f"Cannot run as shown: {RJA_REFUSAL}." in text and "is missing" not in text

    # a review edit that names the field replaces the refused value, which never comes back; clearing it leaves the
    # required value missing
    plan = by.SubTaskProposal(items=[drafted])
    from fastworkflow.review.review_engine import parse_edits

    # the reply the line gives is read by the typed-edit reader as that input, quotes removed
    from fastworkflow.review.review_engine import _normalize_parsed_subtask_edits

    with by.workflow_scope(library.folderpath):
        edits = _normalize_parsed_subtask_edits(plan, parse_edits("change 1: member='Raj Patel'"))
    assert edits == [Change(index=1, field="inputs", value="member='Raj Patel'")]
    fixed = by.rechecked(library, apply_edits(plan, edits).items[0])
    assert [(each.name, each.value) for each in fixed.inputs] == [("member", "Raj Patel")]
    assert fixed.refused_values == {} and fixed.check == "" and not by.blocks(fixed, no_agent=False)
    assert fixed.check_suggestions == {} and "check_suggestions" not in fixed.model_dump()
    cleared = by.rechecked(library, apply_edits(plan, [Change(index=1, field="inputs", value="none")]).items[0])
    assert cleared.refused_values == {} and cleared.check_missing == ["member"] and cleared.check_refused == []


@pytest.mark.parametrize("second", ["NOT_FOUND", "Zed"])
def test_a_drafted_misspelt_name_on_an_execution_step_is_shown_as_the_validators_refusal(lend_workflow, scripted, second):
    """The same draft, the same facts and the same line for an execution step (bd fix-bu7d: one rule for both kinds)."""
    by = review_proposals
    goal, refusal = "lend b1 to Zed", "no borrower is called Zed (did you mean Ann?)"
    lm = scripted({"reasoning": "r", "book_uid": "b1", "borrower": "Zed"},
                  {"reasoning": "r", "book_uid": "b1", "borrower": second})
    item = SubTask(goal=goal, means=Means(kind="plain", name="lend_copy"))

    drafted = by.drafted_item(lend_workflow, item, goal, [])

    assert len(lm.prompts) == 2 and NOTE_START in lm.prompts[1]
    assert drafted.refused_values == {"borrower": "Zed"}
    assert "borrower" not in [each.name for each in drafted.inputs]
    assert drafted.check == refusal and drafted.check_missing == []
    assert drafted.check_refused == ["borrower"] and drafted.check_by == by.CHECK_BY_VALIDATORS
    for no_agent in (False, True):
        line = by._check_line(1, drafted, no_agent=no_agent)
        assert line == f'Cannot run as shown: {refusal}. Reply "change 1: borrower=..." to change it.'
        assert by.blocks(drafted, no_agent=no_agent)
        row = next(row for row in by.item_fields(lend_workflow, drafted, no_agent=no_agent) if row["name"] == "borrower")
        assert (row["state"], row["value"], row["source"], row["why"], row["blocking"]) == (
            by.FIELD_REFUSED, "Zed", by.SOURCE_DRAFTED, refusal, True)


def test_a_drafted_value_only_a_guard_refused_is_held_on_an_execution_step(library, scripted):
    """member_report is an execution command. An execution step's draft keeps a drafted value only a GUARD refused
    apart from its inputs (bd fix-wsnf): the value the request does not write is shown refused, never run, and with an
    agent model it is the agent's to find; with none it blocks the step."""
    by = review_proposals
    scripted({"reasoning": "r", "member": "Ann Lee", "loans": False, "notes": False},
             {"reasoning": "r", "member": "Ann Lee", "loans": False, "notes": False})
    goal = "tell me about that member"
    item = SubTask(goal=goal, means=Means(kind="plain", name="Library/member_report"))

    drafted = by.drafted_item(library, item, goal, [])

    assert drafted.refused_values == {"member": "Ann Lee"} and drafted.check_suggestions == {}
    assert [each.name for each in drafted.inputs] == []
    assert drafted.check == "member='Ann Lee' is not written in the request" and drafted.check_refused == ["member"]
    row = next(row for row in by.item_fields(library, drafted, no_agent=True) if row["name"] == "member")
    assert (row["state"], row["value"], row["suggestions"]) == (by.FIELD_REFUSED, "Ann Lee", [])
    assert by.blocks(drafted, no_agent=True)


def test_refused_takes_suggestions_for_exactly_one_field():
    refused = fastworkflow.Refused("no member matches 'x'", field="member", suggestions=["Raj Patel", "Raj Patel", "Ann Lee"])
    assert refused.suggestions == {"member": ("Raj Patel", "Ann Lee")} and refused.fields == ("member",)
    assert fastworkflow.Refused("no", field="member").suggestions == {}
    assert fastworkflow.Refused("no", field="member", suggestions=[]).suggestions == {}
    for bad in (dict(suggestions=["a"]), dict(field=["a", "b"], suggestions=["x"]),
                dict(field="a", suggestions="x"), dict(field="a", suggestions=[1])):
        with pytest.raises(TypeError):
            fastworkflow.Refused("no", **bad)
    # the failed answer of a call that refused from its body is unchanged
    assert refused.as_output().command_response.artifacts == {"refused_fields": ["member"]}


def test_a_validators_refusal_carries_who_refused_and_the_values_it_offers(library):
    """The structured carriers (never the message text): the refused call names the fields a validator of the ``Input``
    refused (what the pipeline's one second fill reads) and the values it offers, and the gaps and a question's data
    (``parameter_request``) carry the offered values as the additive key ``suggestions``."""
    from fastworkflow.intent import intent_loop
    from fastworkflow.parameters import validate as one_driver
    from fastworkflow.parameters.command_arguments import stated_input

    # member_report is an execution command; the gate's question below carries the refusal's data
    command = stated_input(library.folderpath, "Library/member_report")
    with intent_loop.on_owner_record(library, "Library/member_report"):
        refusal = one_driver.validate(command.input_model, {"member": "rja patel"}, command_text=RJA, workflow=library,
                                      command_name="Library/member_report").refusal
    assert refusal.fields == ("member",) and not refusal.guard
    assert refusal.suggestions == {"member": ("Raj Patel",)}
    # a declared pattern is the framework's rule, not a validator: no field is named as the validator's
    show_book = stated_input(TUTORIAL, "show_book")
    mismatch = one_driver.validate(show_book.input_model, {"book_uid": "x1"}, command_text="show x1", workflow=None,
                                   command_name="show_book").refusal
    assert mismatch.fields == ("book_uid",) and mismatch.guard and mismatch.suggestions == {}


def test_the_gates_question_carries_the_offered_values_as_data(library):
    item = SubTask(goal="add a note to Raj Patle's record that he prefers email reminders",
                   means=Means(kind="plain", name="Library/note_member"), drafted_means="Library/note_member",
                   inputs=[SubTaskInput(name="text", value="prefers email reminders", drafted=True),
                           SubTaskInput(name="member", value="Raj Patle", drafted=True)])
    question, held = _gate(library, item, no_agent=False)
    assert "did you mean Raj Patel?" in question
    request = held.payload["loop"]["request"]
    assert request["invalid"] == ["member"] and request["suggestions"] == {"member": ["Raj Patel"]}


def test_the_extraction_of_a_misspelt_name_ends_refused_when_the_second_fill_takes_it_away(library, scripted):
    """The shared extractor (the pipeline's rule for a validator's refusal): the second fill answers NOT_FOUND, the name
    is put back and refused again, so the result and the span's diagnostics agree: member is refused, not missing."""
    from fastworkflow.intent import intent_loop

    lm = scripted({"reasoning": "r", "member": "rja patel", "loans": False, "notes": False},
                  {"reasoning": "r", "member": "NOT_FOUND", "loans": False, "notes": False})
    diagnostics: dict = {}
    with intent_loop.on_owner_record(library, "Library/member_report"):
        result = extract_arguments(library, "Library/member_report", RJA, diagnostics)
    assert len(lm.prompts) == 2 and result.retried and not result.valid
    assert [name for name, _ in result.extraction.invalid] == ["member"] and list(result.extraction.missing) == []
    assert RJA_REFUSAL in result.refusal
    assert (diagnostics["invalid_fields"], diagnostics["missing_fields"]) == (["member"], [])
    assert diagnostics["validation_hook"]["refused_fields"] == ["member"]
    assert diagnostics["validation_hook"]["message"] == RJA_REFUSAL
