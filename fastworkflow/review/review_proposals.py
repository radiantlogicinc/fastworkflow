"""The framework's review proposal, round 1 (sub-tasks), as a typed Pydantic object.

Each proposal is registered under its spec name, which is the name of the framework command that reviews it
(``review_subtasks``, an execution command).

``from_text`` reads a proposal from the one-line text ``review_subtasks`` passes to ``review_proposal``:

* sub-tasks: ``goal; goal; ...`` (outcomes, inputs and means are then set by edits or by the candidates builder).

``draft_round1_proposal`` drafts the round-1 proposal of a split result for the turn's gate: each part's means is the
one decision of ``fastworkflow/_workflows/plan_metadata_extraction/resolution.py`` (``part_intent``: exact name, then the
detection chain over the execution commands; bd fix-o1lg). The gate itself is in
workflow_execution_context (``_subtask_gate``).
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Optional, Sequence

import dspy
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_serializer, model_validator

from fastworkflow.utils import subtask_pool
from fastworkflow.utils.display_names import display_name, with_raw
from fastworkflow.observability import tracing
from fastworkflow.core import turn_cache, turn_progress
from fastworkflow.review.review_step_refs import NUMBER_LIST as _NUMBER_LIST, removal_reading
from fastworkflow.review.review_engine import (
    KIND_SUB_TASKS, Add, Change, Drop, EditParseError, EditRefused, Merge, NoEditsRead, Proposal,
    Split, _reader_notes, _SafeValues, note_reader_drop, reads_as_another_form, register_proposal)

logger = logging.getLogger(__name__)

MEANS_PLAIN = "plain"
MEANS_FROM_SCRATCH = "from_scratch"

#: Which check produced a review item's ``check`` (``SubTask.check_by``, bd fix-tlny.2).
CHECK_BY_GUARDS = "guards"
CHECK_BY_VALIDATORS = "validators"

class Means(BaseModel):
    """How a sub-task is done: a command (plain), or built from scratch (round 2).

    Text forms (the reply reader and the rendering): ``plain:NAME`` and ``from_scratch``.
    """

    kind: Literal["plain", "from_scratch"] = MEANS_FROM_SCRATCH
    name: str = ""

    @model_validator(mode="after")
    def _name_matches_kind(self):
        if self.kind == MEANS_FROM_SCRATCH and self.name:
            raise ValueError("a from_scratch sub-task names no command")
        if self.kind != MEANS_FROM_SCRATCH and not self.name:
            raise ValueError(f"a {self.kind} sub-task names its command")
        return self

    def render(self) -> str:
        return MEANS_FROM_SCRATCH if self.kind == MEANS_FROM_SCRATCH else f"{self.kind}:{self.name}"

    @classmethod
    def from_text(cls, text: str) -> "Means":
        """The text form of a means (``plain:NAME``, ``from_scratch``); anything else refused."""
        text = text.strip()
        if text == MEANS_FROM_SCRATCH:
            return cls(kind=MEANS_FROM_SCRATCH)
        kind, _, name = text.partition(":")
        if kind == MEANS_PLAIN and name.strip():
            return cls(kind=kind, name=name.strip())
        raise ValueError("means must be from_scratch or plain:NAME")

    def __str__(self) -> str:
        return self.render()


_FROM_SUBTASK = re.compile(r"^(?:(?P<name>[A-Za-z_]\w*)\s*=\s*)?from sub-task\s+(?P<number>\d+)$", re.IGNORECASE)
_NAMED_VALUE = re.compile(r"^(?P<name>[A-Za-z_]\w*)\s*=\s*(?P<value>.*)$", re.DOTALL)
_NAMED_COLON = re.compile(r"^(?P<name>[A-Za-z_]\w*)\s*:\s*(?P<value>.*)$", re.DOTALL)


class SubTaskInput(BaseModel):
    """One input of a sub-task: a value the user gave, or ``from sub-task N`` (an earlier sub-task's output).

    Exactly one of ``value`` and ``from_subtask`` is set. ``name`` is the input's name when it has one.
    """

    name: str = ""
    value: Optional[str] = None
    from_subtask: Optional[int] = Field(default=None, ge=1)
    #: The framework drafted it (``draft_inputs``: the shared extractor on the sub-task's text, or a declared
    #: producer that an earlier sub-task runs), not the user. Shown like any input; see ``resolve_inputs``.
    drafted: bool = False

    @model_validator(mode="after")
    def _exactly_one_source(self):
        if (self.value is None) == (self.from_subtask is None):
            raise ValueError("an input is a value or 'from sub-task N', not both and not neither")
        return self

    def render(self) -> str:
        text = f"from sub-task {self.from_subtask}" if self.from_subtask is not None else str(self.value)
        return f"{self.name}={text}" if self.name else text

    @classmethod
    def from_text(cls, text: str) -> "SubTaskInput":
        """Read one input's text: ``name=value``, ``name=from sub-task N``, ``from sub-task N`` or a bare value."""
        text = text.strip()
        if match := _FROM_SUBTASK.match(text):
            return cls(name=match.group("name") or "", from_subtask=int(match.group("number")))
        if match := _NAMED_VALUE.match(text):
            return cls(name=match.group("name"), value=_strip_outer_quotes(match.group("value")))
        if match := _NAMED_COLON.match(text):
            return cls(name=match.group("name"), value=_strip_outer_quotes(match.group("value")))
        return cls(value=_strip_outer_quotes(text))


#: The most other plans the which-command question names (``resolution.MAX_ALTERNATIVES``; no-agent mode lists with it).
MAX_PLAN_ALTERNATIVES = 3


class SubTask(BaseModel):
    """One sub-task of a request: its goal, its desired outcome, its inputs, and its means.

    ``goal`` is the sub-task's prompt (what the user asked for this piece). ``outcome`` is the desired outcome, as
    text: a predicate about the world ("Ann holds a loan on Dune"), not a command. ``means`` is the bound means: an
    execution command (``plain:NAME``) or ``from_scratch``.

    Arch 19.0 invariants 1 and 3: a sub-task is a goal with bound means, never a bare command list, and no goal is
    completed because its bound command returned success. A goal is complete only when the finish check
    (``observation_offloading/finish_check``) confirms its outcome; ``CommandOutput.success`` never marks one done.
    Round 1 keeps ``outcome`` as the user reviewed it and does not verify it.
    """

    goal: str
    outcome: str = ""
    inputs: list[SubTaskInput] = Field(default_factory=list)
    means: Means = Field(default_factory=Means)
    #: What the framework's check said about the means, shown on the line: a refused argument of the bound command
    #: (``rechecked``). Empty when the check passed or no check ran. Not a completion: an advisory note.
    check: str = ""
    #: The required arguments ``check`` says are simply missing (as data: the review line asks for exactly these, never
    #: reads them back from ``check``'s text). Empty when ``check`` is a refusal of something else. Not shown; absent
    #: from the serialized item when empty.
    check_missing: list[str] = Field(default_factory=list, json_schema_extra={"review_hidden": True})
    #: For a name in ``check_missing`` whose extracted value was refused as not given (a pronoun, a word of the workflow's
    #: vocabulary): the value with the reason (``Extraction.screened``), so the question that asks for it says why. Not
    #: shown; absent from the serialized item when empty.
    check_screened: dict[str, str] = Field(default_factory=dict, json_schema_extra={"review_hidden": True})
    #: The arguments ``check`` says are refused (not missing), by name: the review line says how to change each one with a
    #: structured edit, also one the item does not show. Not shown; absent from the serialized item when empty.
    check_refused: list[str] = Field(default_factory=list, json_schema_extra={"review_hidden": True})
    #: The refusal when the draft's values were refused and the refusal names no argument (a validator's
    #: ``Refused(message)`` with no field, a rule of the ``Input``): nothing
    #: is missing to ask for, so the part is not asked about (``resolution.step``). Not shown; absent from the serialized
    #: item when empty.
    refused_without_field: str = Field(default="", json_schema_extra={"review_hidden": True})
    #: The optional fields the duplicate rule left not given in the draft (``ask.left_empty_line``): field -> the note, one
    #: plain line the review shows under the item (not a refusal: the item runs without them). Kept while the item does
    #: not hold the field. Absent from the serialized item when empty.
    check_notes: dict[str, str] = Field(default_factory=dict, json_schema_extra={"review_hidden": True})
    #: Why each name of ``check_refused`` is refused, and why each screened name of ``check_missing`` reads as missing (a
    #: value held that is a pronoun or a template token): name -> the reason, as ``Extraction.invalid`` and
    #: ``Extraction.screened`` word it (``rechecked``, bd fix-tlny.2). ``open_values`` reads it. Not shown; absent from the
    #: serialized item when empty.
    check_reasons: dict[str, str] = Field(default_factory=dict, json_schema_extra={"review_hidden": True})
    #: The values a validator's refusal offers for a name of ``check_refused`` (``fastworkflow.Refused(suggestions=...)``,
    #: bd fix-bu7d): name -> the values, in the validator's order. Written only by ``rechecked``; the review line and the
    #: payload row (``item_fields``) read it. Not shown; absent from the serialized item when empty.
    check_suggestions: dict[str, list[str]] = Field(default_factory=dict, json_schema_extra={"review_hidden": True})
    #: Which check produced ``check``: ``CHECK_BY_GUARDS`` (the framework's guards), ``CHECK_BY_VALIDATORS`` (the
    #: ``Input``'s validators) or "" (no check, or none ran). ``open_values`` reads it. Not shown; absent when empty.
    check_by: str = Field(default="", json_schema_extra={"review_hidden": True})
    #: The ``Input`` fields of an execution step's command that another command's output fills (``from_command_output``,
    #: ``output_filled_fields``), written by ``rechecked``: with an agent model such a field missing is the agent's to look
    #: up, while any other required field missing is the user's to give. Not shown; absent when empty.
    check_output_filled: list[str] = Field(default_factory=list, json_schema_extra={"review_hidden": True})
    #: The means the draft drafted this sub-task's inputs for (``draft_inputs`` ran on its goal), or "" when it did not
    #: (drafting off, the draft failed, or the user added the sub-task; a split or merged one keeps its first item's).
    #: fix-48np.1: a sub-task whose means is still the drafted one is not drafted again at run time. Not shown.
    drafted_means: str = Field(default="", json_schema_extra={"review_hidden": True})
    #: The sub-tasks this one joins, when the split had more than MAX_SUBTASKS and ``split_merge.reduce_to_cap`` joined some
    #: (``JoinedSubtask``): the review shows the joined item, and a run whose item is still as drafted runs each part as
    #: a job of its own (``expand_joined_parts``). ``parts_fingerprint`` is the item as drafted; an edit of the goal, outcome,
    #: inputs or means makes it differ, and the item then runs as the one job it reads. Not shown.
    parts: list[str] = Field(default_factory=list, json_schema_extra={"review_hidden": True})
    parts_fingerprint: str = Field(default="", json_schema_extra={"review_hidden": True})
    #: The user answered the review with "look it up" for this part (``ProposalReview/look_up``, bd fix-ftdl.4.3): while
    #: it runs, a command that writes (``command_writes.write_commands``) is refused unrun at the one dispatch of every
    #: command (``CommandExecutor._invoke_command_impl``), whatever means the re-pick ended on. Kept by every later edit
    #: of the item. Not shown; absent from the serialized item when False.
    read_only: bool = Field(default=False, json_schema_extra={"review_hidden": True})
    #: The commands closest to this part when no command serves it for sure (``resolution.closest_commands``: the
    #: decision's candidates, without the ones the user answered "none of these" to), at most 3: the review's line for
    #: an ad hoc item and the hint its planner and agent get (bd fix-i438.4, fix-i438.8). Absent when empty.
    closest: list[str] = Field(default_factory=list, json_schema_extra={"review_hidden": True})
    #: The drafted values the bound command's checks refused, by name (bd fix-wsnf, fix-bu7d): a value a validator of
    #: the command refused, and also a value a guard refused (``draft_inputs``). Never among the inputs (the run would not use them), they are what the check
    #: reads for a field the inputs do not hold (``rechecked``: the review shows the refusal, never "missing"), what the
    #: gate's values question asks about (``resolution._values_question``) and the value the payload row shows
    #: (``item_fields``); a field among them is unbound at run time, so the run never falls back to that field's default.
    #: An ``inputs`` edit that names the field removes its entry. Absent when empty.
    refused_values: dict[str, str] = Field(default_factory=dict, json_schema_extra={"review_hidden": True})
    #: The means this step had when the user handed it to the agent in the review (``handed_to_agent``, bd fix-tlny.3):
    #: ``plain:NAME``. The step is ad hoc (``from_scratch``), takes no values, is never decided again by a
    #: later edit (``SubTaskProposal.revised``), and its run does not re-match its goal to a command. Cleared when a command
    #: is bound again (``step N: use NAME``). Not shown; absent from the serialized item when empty.
    handed_from: str = Field(default="", json_schema_extra={"review_hidden": True})
    #: The step is the user's request as written, sent to the agent unsplit (don't split, bd fix-tlny.6): like a handed
    #: step it is never decided again by a later edit; cleared when a command is bound to it. Not shown; absent from the
    #: serialized item when False.
    as_written: bool = Field(default=False, json_schema_extra={"review_hidden": True})
    #: The starting plan of a step that goes to the agent (bd fix-5puk; ``starting_plan_offered``): the planner's text
    #: plan made for the review (``planner_plan``), the user's own (``user_plan``, set by ``starting plan N: <steps>``,
    #: one line per step; it wins over the planner's), and the item as it stood when the planner's was made
    #: (``plan_key``, ``starting_plan_key``): an edit of the goal, outcome or inputs changes it, which drops the user's
    #: plan and plans again (``with_starting_plans``). Part of the binding, so of the fingerprint, when set; cleared on
    #: a step no longer offered one. Not shown as fields; absent from the serialized item when empty.
    planner_plan: str = Field(default="", json_schema_extra={"review_hidden": True})
    user_plan: str = Field(default="", json_schema_extra={"review_hidden": True})
    plan_key: str = Field(default="", json_schema_extra={"review_hidden": True})
    #: The item this one came from before this reply (set by ``apply_edits``; not serialized).
    _before_item: Optional["SubTask"] = PrivateAttr(default=None)
    #: ``apply_edits`` made this item and set ``_before_item`` (None then means an added step), so ``revised`` pairs it with
    #: that item and never by position (bd fix-2uu3; not serialized).
    _paired: bool = PrivateAttr(default=False)
    #: This reply asked for look_up on this item (set by ``apply_edits``; not serialized).
    _look_up: bool = PrivateAttr(default=False)

    @field_validator("inputs", mode="before")
    @classmethod
    def _inputs_from_text(cls, value: Any) -> Any:
        """Edits and the one-line form give inputs as text: each piece is read by ``SubTaskInput.from_text``."""
        if isinstance(value, str):
            value = [value] if value.strip() else []
        return [SubTaskInput.from_text(item) if isinstance(item, str) else item for item in (value or [])]

    @field_validator("means", mode="before")
    @classmethod
    def _means_from_text(cls, value: Any) -> Any:
        return Means.from_text(value) if isinstance(value, str) else value

    @model_validator(mode="after")
    def _bound_again_is_not_handed(self):
        """A step bound to a command again (``step N: use NAME``) is no longer handed to the agent, nor the request kept
        whole (``as_written``, bd fix-tlny.6), and has no starting plan (bd fix-5puk)."""
        if self.means.kind != MEANS_FROM_SCRATCH and self.handed_from:
            self.handed_from = ""
        if self.means.kind != MEANS_FROM_SCRATCH and self.as_written:
            self.as_written = False
        if self.means.kind != MEANS_FROM_SCRATCH and (self.planner_plan or self.user_plan or self.plan_key):
            # a step bound to a command runs that command: it has no starting plan (bd fix-5puk)
            self.planner_plan = self.user_plan = self.plan_key = ""
        return self

    @model_serializer(mode="wrap")
    def _omit_empty_check_missing(self, handler):
        data = handler(self)
        if isinstance(data, dict) and not data.get("check_missing"):
            data.pop("check_missing", None)
        if isinstance(data, dict) and not data.get("check_screened"):
            data.pop("check_screened", None)
        if isinstance(data, dict) and not data.get("check_refused"):
            data.pop("check_refused", None)
        if isinstance(data, dict) and not data.get("refused_without_field"):
            data.pop("refused_without_field", None)
        if isinstance(data, dict) and not data.get("check_notes"):
            data.pop("check_notes", None)
        if isinstance(data, dict) and not data.get("check_reasons"):
            data.pop("check_reasons", None)
        if isinstance(data, dict) and not data.get("check_suggestions"):
            data.pop("check_suggestions", None)
        if isinstance(data, dict) and not data.get("check_by"):
            data.pop("check_by", None)
        if isinstance(data, dict) and not data.get("check_output_filled"):
            data.pop("check_output_filled", None)
        if isinstance(data, dict) and not data.get("read_only"):
            data.pop("read_only", None)
        if isinstance(data, dict) and not data.get("closest"):
            data.pop("closest", None)
        if isinstance(data, dict) and not data.get("refused_values"):
            data.pop("refused_values", None)
        if isinstance(data, dict) and not data.get("handed_from"):
            data.pop("handed_from", None)
        if isinstance(data, dict) and not data.get("as_written"):
            data.pop("as_written", None)
        for name in ("planner_plan", "user_plan", "plan_key"):
            if isinstance(data, dict) and not data.get(name):
                data.pop(name, None)
        return data


def handed_to_agent(item: "SubTask") -> "SubTask":
    """*item* handed to the agent in the review (bd fix-tlny.3): ad hoc (``from_scratch``), with ``handed_from`` the means
    it had, and everything that belonged to that command cleared (its inputs, the check's facts, the refused drafted
    values, the drafted means, the closest commands). The goal, the outcome, the look-up-only mark and the joined parts
    stay. A step that is already ad hoc is returned as it is (handing it over changes nothing)."""
    if item.means.kind == MEANS_FROM_SCRATCH:
        return item
    return item.model_copy(update={
        "means": Means(), "handed_from": item.means.render(),
        "inputs": [], "check": "", "check_missing": [], "check_screened": {}, "check_refused": [],
        "check_reasons": {}, "check_suggestions": {}, "check_by": "", "check_output_filled": [],
        "refused_without_field": "", "check_notes": {},
        "refused_values": {}, "drafted_means": "", "closest": []})


def handed_command(item: "SubTask") -> str:
    """The command *item* was handed over from (the name of its ``handed_from``), or "" when it was not handed over."""
    return item.handed_from.partition(":")[2] if item.handed_from else ""


def kept_whole(proposal: "SubTaskProposal") -> "SubTaskProposal":
    """*proposal* after "don't split" (bd fix-tlny.6): ONE step, the user's request as written (``request``) as its goal,
    ``as_written``, ad hoc (``from_scratch``) with no inputs, checks or closest commands, look-up only when EVERY step was
    (one look-up-only step must not make the whole request refuse every write). The caller checks ``request`` is set."""
    item = SubTask(goal=proposal.request, as_written=True,
                   read_only=bool(proposal.items) and all(step.read_only for step in proposal.items))
    return proposal.model_copy(update={"items": [item]})


def is_kept_whole(proposal: Any) -> bool:
    """Whether *proposal* is the one step of a request kept whole (``kept_whole``)."""
    items = getattr(proposal, "items", None) or []
    return len(items) == 1 and bool(getattr(items[0], "as_written", False))


def offers_unsplit(proposal: Any) -> bool:
    """Whether the review of *proposal* offers "don't split": it came from a split (``request`` is set) and is not
    already the one step of the request kept whole (bd fix-tlny.6)."""
    return bool(getattr(proposal, "request", "")) and not is_kept_whole(proposal)


#: The line of a step that is the user's request kept whole (bd fix-tlny.6).
AS_WRITTEN_LINE = "Your request as you wrote it, not split; the agent will work this out."


def means_line(means: "Means") -> str:
    """What the review says a bound item runs (bd fix-1wiy), as the chat card says it (``tmReviewMeansText``): "runs X"
    for a command, "" for an item no command serves. X is the command as a person reads it, then its raw name in
    parentheses, which a reply such as ``step N: use <command>`` may give (bd fix-dxhw): "runs open book
    (Library/open_book)"; the raw name is left out only when it is identical to the shown text ("runs list"), the one
    rule of ``display_names.with_raw``."""
    if means.kind == MEANS_PLAIN and means.name:
        return f"runs {with_raw(means.name)}"
    return ""


def ad_hoc_line(closest: list[str]) -> str:
    """What the review says about a part no command serves (bd fix-i438.8): the agent works it out, and the closest
    commands nobody rejected, when there are any, each as a person reads it (``display_name``) with the raw name, the
    one ``step N: use <command>`` takes, beside it in parentheses (bd fix-dxhw)."""
    line = "No command matched; the agent will work this out."
    if closest:
        line += " Closest: " + ", ".join(with_raw(name) for name in closest) + "."
    return line


# ----------------------------------------------------------------------
# The starting plan of a step that goes to the agent (bd fix-5puk)
# ----------------------------------------------------------------------

#: The prefix of ``plan_key`` while a reply that set the user's plan is applied (``with_starting_plan_edit``): the user's
#: plan was given for the item as this reply leaves it, so ``with_starting_plans`` keeps it however the key moved.
USER_PLAN_MARK = "user|"

#: The review's head line of a step's starting plan, shown above the plan (indented), by who wrote it and the mode.
STARTING_PLAN_LINE = ('Starting plan (the agent starts here and revises it as it goes; reply "starting plan {index}: '
                      '<steps>" to change it):')
STARTING_PLAN_YOURS_LINE = 'Starting plan (yours; "starting plan {index}: reset" restores the planner\'s):'
SUGGESTED_PLAN_LINE = "Suggested plan (not run here):"
SUGGESTED_PLAN_YOURS_LINE = ('Suggested plan (yours, not run here; "starting plan {index}: reset" restores the '
                             "planner's):")
#: The line of a step that goes to the agent and reads an earlier step's output: its plan needs that output.
PLAN_AFTER_STEP_LINE = "Its starting plan is made when it runs, after step {step}."
#: The refusals of a ``starting plan N: <steps>`` edit.
STARTING_PLAN_BOUND = 'Step {index} runs {command}, so it has no starting plan. Reply "agent {index}" first.'
STARTING_PLAN_AFTER_STEP = "Step {index} has no starting plan yet: its starting plan is made when it runs, after step {step}."
STARTING_PLAN_JOINED = "Step {index} joins several requests, each planned when it runs, so it has no starting plan."
STARTING_PLAN_EMPTY = ('The starting plan for step {index} is empty. Give its steps, or reply "starting plan {index}: '
                       "reset\" to restore the planner's.")
#: The value of a ``starting plan N:`` edit that drops the user's plan, so the planner's is shown again.
STARTING_PLAN_RESET = "reset"


def _linked_step(item: "SubTask") -> Optional[int]:
    """The latest earlier step *item* reads the output of (a ``from sub-task N`` input), or None."""
    linked = [each.from_subtask for each in item.inputs if each.from_subtask is not None]
    return max(linked) if linked else None


def _joined_as_drafted(item: "SubTask") -> bool:
    """Whether *item* joins parts that still run as jobs of their own (``expand_joined_parts``)."""
    return bool(item.parts) and item.parts_fingerprint == _fingerprint(item)


def starting_plan_offered(item: "SubTask") -> bool:
    """Whether the review offers *item* a starting plan (bd fix-5puk): it goes to the agent (``from_scratch``: ad hoc from
    the start, handed over, or the request as written), reads no earlier step's output (no ``from sub-task N`` input: its
    plan would need that output) and is not a joined item still as drafted (its parts are planned when each runs). Any
    other step is planned when it runs, as before."""
    return item.means.kind == MEANS_FROM_SCRATCH and _linked_step(item) is None and not _joined_as_drafted(item)


def starting_plan_refusal(index: int, item: "SubTask") -> str:
    """Why step *index* (*item*) takes no starting plan, as the refusal of ``starting plan N: <steps>`` says it; "" when it
    is offered one."""
    if item.means.kind != MEANS_FROM_SCRATCH:
        return STARTING_PLAN_BOUND.format(index=index, command=item.means.name)
    if (step := _linked_step(item)) is not None:
        return STARTING_PLAN_AFTER_STEP.format(index=index, step=step)
    if _joined_as_drafted(item):
        return STARTING_PLAN_JOINED.format(index=index)
    return ""


def starting_plan_key(item: "SubTask") -> str:
    """What a starting plan is made from (``SubTask.plan_key``): a digest of the goal, the desired outcome, the inputs as
    rendered, the closest commands, ``handed_from`` and ``as_written``."""
    import hashlib

    facts = [item.goal, item.outcome, [each.render() for each in item.inputs], list(item.closest), item.handed_from,
             bool(item.as_written)]
    return hashlib.sha256(json.dumps(facts, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def starting_plan_text(item: "SubTask") -> str:
    """The starting plan the review shows for *item*: the user's when set, else the planner's; "" when there is none."""
    return item.user_plan or item.planner_plan


def starting_plan_by(item: "SubTask") -> str:
    """Who wrote the starting plan shown for *item*: ``you``, ``planner``, or "" when there is none."""
    return "you" if item.user_plan else "planner" if item.planner_plan else ""


_PLAN_STEP_MARKER = re.compile(r"^\s*(?:[-*\u2022]\s+|(?:step\s*)?\d{1,3}\s*[.):]\s+)", re.IGNORECASE)
_INLINE_STEP_MARKER = re.compile(r"\s+(?=\d{1,3}[.)]\s)")


def normalised_plan(text: str) -> str:
    """A starting plan as the user wrote it, one line per step (what the finish check's ``parse_plan`` reads): kept by
    line when it has new lines; else split on ``;``, or before each inline ``N.`` / ``N)`` marker when it begins with
    one. Steps with no marker at all are numbered. "" for an empty plan."""
    text = (text or "").strip()
    if "\n" in text:
        pieces = text.splitlines()
    elif ";" in text:
        pieces = text.split(";")
    elif re.match(r"^\d{1,3}[.)]\s", text):
        pieces = _INLINE_STEP_MARKER.split(text)
    else:
        pieces = [text]
    lines = [piece.strip().rstrip(";").strip() for piece in pieces]
    lines = [line for line in lines if line]
    if lines and not any(_PLAN_STEP_MARKER.match(line) for line in lines):
        lines = [f"{number}. {line}" for number, line in enumerate(lines, 1)]
    return "\n".join(lines)


def with_starting_plan_edit(index: int, item: "SubTask", value: str) -> "SubTask":
    """*item* (step *index*) after ``starting plan N: <steps>`` (bd fix-5puk): the user's plan, normalised
    (``normalised_plan``), and ``plan_key`` marked (``USER_PLAN_MARK``) so the plan stands when the same reply also edits
    the goal, outcome or inputs; ``reset`` drops the user's plan. Refused (``EditRefused``) on a step that is not
    offered one (``starting_plan_refusal``) and for an empty plan."""
    if (reason := starting_plan_refusal(index, item)):
        raise EditRefused(reason)
    if (value or "").strip().lower().rstrip(".!") == STARTING_PLAN_RESET:
        return item.model_copy(update={"user_plan": "", "plan_key": item.plan_key.removeprefix(USER_PLAN_MARK)})
    plan = normalised_plan(value)
    if not plan:
        raise EditRefused(STARTING_PLAN_EMPTY.format(index=index))
    return item.model_copy(update={"user_plan": plan,
                                   "plan_key": USER_PLAN_MARK + item.plan_key.removeprefix(USER_PLAN_MARK)})


def _with_starting_plan(item: "SubTask", make_plan) -> "SubTask":
    """*item* with its starting plan brought up to date (``with_starting_plans``)."""
    if not starting_plan_offered(item):
        if item.planner_plan or item.user_plan or item.plan_key:
            return item.model_copy(update={"planner_plan": "", "user_plan": "", "plan_key": ""})
        return item
    key = starting_plan_key(item)
    marked = item.plan_key.startswith(USER_PLAN_MARK)
    made_for = item.plan_key.removeprefix(USER_PLAN_MARK)
    if made_for == key:
        return item.model_copy(update={"plan_key": key}) if marked else item
    # the item changed since its plan was made (or it was never planned): the user's plan stands only when this reply
    # gave it, and the planner plans again
    update: dict[str, Any] = {"user_plan": item.user_plan if marked else ""}
    if make_plan is None:
        update.update(planner_plan="", plan_key="")
    else:
        update.update(planner_plan=str(make_plan(item) or "").strip(), plan_key=key)
    return item.model_copy(update=update)


def with_starting_plans(proposal: "SubTaskProposal", make_plan=None) -> "SubTaskProposal":
    """*proposal* with each step's starting plan brought up to date (bd fix-5puk), in order, one call at a time: a step
    that is not offered one (``starting_plan_offered``) has the three fields cleared; a step offered one whose
    ``plan_key`` differs from the item as it stands (an added or handed-over step, a goal, outcome or inputs edit) is
    planned again by *make_plan* (``(item) -> plan text``; the engine's ``WorkflowExecutionContext._starting_plan``),
    which drops the user's plan unless this reply gave it (``USER_PLAN_MARK``). A step whose key is unchanged is not
    planned again. With no *make_plan*, a changed step's plans are dropped and nothing is planned."""
    items = [_with_starting_plan(item, make_plan) for item in proposal.items]
    if all(new is old for new, old in zip(items, proposal.items)):
        return proposal
    return proposal.model_copy(update={"items": items})


def has_starting_plan(proposal: Any) -> bool:
    """Whether some step of *proposal* shows a starting plan (``reply_forms`` then offers its form)."""
    return any(starting_plan_text(item) and starting_plan_offered(item)
               for item in getattr(proposal, "items", None) or [] if isinstance(item, SubTask))


def starting_plan_lines(index: int, item: "SubTask", *, no_agent: bool) -> list[str]:
    """The review's lines about step *index*'s starting plan (bd fix-5puk), unindented: the head line and the plan, one
    line per step, indented by three spaces; for a step that reads an earlier step's output (with an agent model), the
    line that its plan is made when it runs; none when the planner made no plan, and none for a bound step."""
    if item.means.kind != MEANS_FROM_SCRATCH:
        return []
    text = starting_plan_text(item)
    if text and starting_plan_offered(item):
        if no_agent:
            head = SUGGESTED_PLAN_YOURS_LINE if item.user_plan else SUGGESTED_PLAN_LINE
        else:
            head = STARTING_PLAN_YOURS_LINE if item.user_plan else STARTING_PLAN_LINE
        return [head.format(index=index), *(f"   {line}" for line in text.splitlines() if line.strip())]
    if not no_agent and (step := _linked_step(item)) is not None:
        return [PLAN_AFTER_STEP_LINE.format(step=step)]
    return []


_META_INPUT_KEYS = frozenset({"means", "goal", "outcome", "desired_outcome", "check"})


def _strip_outer_quotes(value: str) -> str:
    stripped = (value or "").strip()
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in "\"'":
        return stripped[1:-1].strip()
    return stripped


def extract_quoted_names(text: str) -> list[str]:
    """Literal entity names the user wrapped in quotes (not contractions like don't)."""
    if not text:
        return []
    found: list[str] = []
    for match in re.finditer(r'"([^"\n]{2,})"', text):
        name = match.group(1).strip()
        if name and name not in found:
            found.append(name)
    for match in re.finditer(r"(?<![A-Za-z0-9])'([^'\n]{2,})'(?![A-Za-z0-9])", text):
        name = match.group(1).strip()
        if name and name not in found:
            found.append(name)
    return found


def _split_input_assignments(stripped: str) -> list[str]:
    """Split key=value fragments without breaking quoted values."""
    if not (_NAMED_VALUE.match(stripped) or _NAMED_COLON.match(stripped) or _FROM_SUBTASK.match(stripped)):
        return [stripped]
    pieces: list[str] = []
    start = 0
    in_quote: Optional[str] = None
    index = 0
    while index < len(stripped):
        char = stripped[index]
        if in_quote:
            if char == in_quote:
                in_quote = None
            index += 1
            continue
        if char in "\"'":
            in_quote = char
            index += 1
            continue
        if char in ",;":
            rest = stripped[index + 1 :]
            if re.match(r"\s*(?=[A-Za-z_]\w*\s*[=:]|from sub-task\s+\d+)", rest, re.I):
                piece = stripped[start:index].strip()
                if piece:
                    pieces.append(piece)
                start = index + 1
            index += 1
            continue
        match = re.match(r"\s+and\s+(?=[A-Za-z_]\w*\s*[=:])", stripped[index:], re.I)
        if match:
            piece = stripped[start:index].strip()
            if piece:
                pieces.append(piece)
            start = index + match.end()
            index = start
            continue
        index += 1
    tail = stripped[start:].strip()
    if tail:
        pieces.append(tail)
    return pieces if pieces else [stripped]


def _input_edit_part_key(part: str) -> Optional[str]:
    stripped = (part or "").strip()
    if match := _NAMED_VALUE.match(stripped):
        return match.group("name").lower()
    if match := _NAMED_COLON.match(stripped):
        return match.group("name").lower()
    return None


def _input_edit_parts(stripped: str) -> list[str]:
    """Split an ``inputs`` edit into separate key=value pieces; commas inside values stay intact."""
    if _NAMED_VALUE.match(stripped) or _NAMED_COLON.match(stripped) or _FROM_SUBTASK.match(stripped):
        parts = _split_input_assignments(stripped)
        if len(parts) > 1:
            kept: list[str] = []
            for part in parts:
                text = part.strip()
                if not text:
                    continue
                key = _input_edit_part_key(text)
                if key and key in _META_INPUT_KEYS:
                    continue
                kept.append(text)
            return kept if kept else [stripped]
    return [stripped]


def dropped_input_part(existing: list[SubTaskInput], text: str) -> Optional[str]:
    """The part of a packed ``inputs`` edit that applying *text* over *existing* would lose, or None (fix-j6xa).

    ``inputs=member=Z, check=x`` packs two inputs, and ``_input_edit_parts`` drops a part named ``check``, ``goal``,
    ``outcome`` or ``means`` (text a model can put there by mistake), so the edit would lose it without a word. A
    part is lost when applying the pieces one at a time gives another list than applying the text as one edit; the
    caller refuses it. One input per edit (``inputs=check=x``) is read as written.
    """
    stripped = (text or "").strip()
    if not (_NAMED_VALUE.match(stripped) or _NAMED_COLON.match(stripped) or _FROM_SUBTASK.match(stripped)):
        return None
    parts = [part.strip() for part in _split_input_assignments(stripped) if part.strip()]
    if len(parts) < 2:
        return None
    one_by_one = list(existing)
    for part in parts:
        one_by_one = _merge_one_subtask_input(one_by_one, part)
    as_one = merge_subtask_input_edit(existing, stripped)
    if [(e.name, e.value, e.from_subtask) for e in one_by_one] == [(e.name, e.value, e.from_subtask) for e in as_one]:
        return None
    return next((part for part in parts if _input_edit_part_key(part) in _META_INPUT_KEYS), None)


#: An input's value that clears the input: ``kind=none`` removes ``kind``, and so does an empty value (``kind=``).
_CLEARING_VALUES = frozenset({"none", "null"})


def _clears(value: Optional[str]) -> bool:
    """Whether an input's new *value* removes the input: ``none``, ``null`` or nothing at all (``name=``)."""
    text = (value or "").strip().lower()
    return not text or text in _CLEARING_VALUES


def _is_clearing_change(edit: Change) -> bool:
    """A one-input clearing change (``name=none``, ``name=``): it is applied on its own, never merged with other input
    edits."""
    if edit.field != "inputs":
        return False
    parts = _input_edit_parts((edit.value or "").strip())
    return (len(parts) == 1 and _input_edit_part_key(parts[0]) is not None
            and SubTaskInput.from_text(parts[0]).from_subtask is None
            and _clears(SubTaskInput.from_text(parts[0]).value))


def _raw_input_value(part: str) -> Optional[str]:
    """The text after ``name=`` (or ``name:``) of one input piece, quotes still on; None for a piece with no name."""
    stripped = part.strip()
    if _FROM_SUBTASK.match(stripped):
        return None
    match = _NAMED_VALUE.match(stripped) or _NAMED_COLON.match(stripped)
    return match.group("value").strip() if match else None


def unreadable_input_value(text: str) -> Optional[str]:
    """Why an ``inputs`` edit cannot be applied as the person wrote it (fix-2vyv), or None when it can.

    Two spellings the reader would silently misread are refused instead, so no edit is lost without a word:

    - a quoted ``none`` or ``null`` (``member="none"``): the quotes cannot make it the literal word, because ``none``
      and ``null`` clear an input wherever an input is rewritten from its text, so it is refused, not read as a clear;
    - a quoted value cut short by the reader: it holds the quote mark it is wrapped in and also ``, name=`` /
      ``, name:`` / `` and name=``, so the reader ends the value at the inner mark and starts another input.
    """
    stripped = (text or "").strip()
    parts = _split_input_assignments(stripped)
    for part in parts:
        raw = _raw_input_value(part)
        if not raw:
            continue
        mark = raw[0]
        if mark in "\"'" and len(raw) >= 2 and raw[-1] == mark and raw[1:-1].strip().lower() in _CLEARING_VALUES:
            return (f"A quoted {raw[1:-1].strip().lower()!r} cannot be set as a value: the words none and null clear an "
                    "input. Use other wording for the value.")
        if len(parts) > 1 and mark in "\"'" and raw[-1] != mark:
            closing = raw.find(mark, 1)
            if closing != -1 and closing < len(raw) - 1:
                return ("A quoted value holds its own quote mark and also ', name=' (or ', name:' or ' and name='), "
                        "so it cannot be read as one value. Quote it with the other kind of quote mark, or reword it.")
    return None


def _merge_one_subtask_input(existing: list[SubTaskInput], text: str) -> list[SubTaskInput]:
    """Update or add one input by name and keep the item's other inputs."""
    new_input = SubTaskInput.from_text(text)
    result = list(existing)
    if new_input.name:
        if new_input.from_subtask is None and _clears(new_input.value):
            # ``name=none`` or ``name=`` clears that one input (``inputs=none`` clears them all): the review shows it
            # removed, as the step runs.
            return [each for each in result if each.name != new_input.name]
        for position, each in enumerate(result):
            if each.name == new_input.name:
                result[position] = new_input
                return result
        result.append(new_input)
        return result
    for position, each in enumerate(result):
        if not each.name:
            result[position] = new_input
            return result
    result.append(new_input)
    return result


def merge_subtask_input_edit(existing: list[SubTaskInput], text: str) -> list[SubTaskInput]:
    """One ``inputs`` change: update or add inputs and keep the item's other inputs (commas stay in values)."""
    stripped = (text or "").strip()
    if stripped.lower() == "none":
        return []
    result = list(existing)
    for part in _input_edit_parts(stripped):
        result = _merge_one_subtask_input(result, part)
    return result


def _inputs_user_kept(before: SubTask | None, after: SubTask) -> list[SubTaskInput]:
    """Inputs *after* carries that differ from *before* (set in the same reply as a goal or means change)."""
    if before is None:
        return list(after.inputs)
    before_named = {each.name: each for each in before.inputs if each.name}
    kept: list[SubTaskInput] = []
    for each in after.inputs:
        if each.name:
            if each.name not in before_named or each != before_named[each.name]:
                kept.append(each)
        else:
            unnamed_before = [inp for inp in before.inputs if not inp.name]
            if not unnamed_before or each != unnamed_before[0]:
                kept.append(each)
    return kept


def _untouched_fallback(before: SubTask | None, edited: SubTask, means: "Means") -> Optional[list[SubTaskInput]]:
    """The inputs a re-draft of *edited* (the step as the edit left it) falls back to (``_overlay_inputs``), or None:
    *before*'s inputs without the names the edit removed, so a re-draft never overrides what the edit left of the step's
    inputs (bd fix-wn60): an input the edit did not touch keeps its value, one it changed takes the new value (the kept
    inputs are merged over this), and one it removed stays removed. None when there is no earlier step or the re-drafted
    step's command *means* is not the earlier one: a means change never carries the earlier command's inputs over."""
    if before is None or means != before.means:
        return None
    left = {each.name for each in edited.inputs if each.name}
    return [each for each in before.inputs if not each.name or each.name in left]


def _overlay_inputs(
    drafted: SubTask,
    kept: list[SubTaskInput],
    fallback_existing: Optional[list[SubTaskInput]] = None,
) -> SubTask:
    if fallback_existing and kept:
        merged = list(fallback_existing)
        for each in kept:
            merged = merge_subtask_input_edit(merged, each.render())
        return drafted.model_copy(update={"inputs": merged})
    if not kept:
        return drafted
    merged = merge_subtask_input_edit(drafted.inputs, kept[0].render())
    for each in kept[1:]:
        merged = merge_subtask_input_edit(merged, each.render())
    return drafted.model_copy(update={"inputs": merged})


def _input_user_line(inp: SubTaskInput) -> str:
    if inp.from_subtask is not None:
        text = f"from sub-task {inp.from_subtask}"
    else:
        text = inp.value or ""
    return f"{inp.name}: {text}" if inp.name else text


#: The review's badge of a part whose command changes data (" - changes data" on its line, ``badges`` in the payload).
CHANGES_DATA_BADGE = "changes data"
#: The review's badge of an ad hoc part (no command matched it, ``MEANS_FROM_SCRATCH``) when the agent that will plan
#: it can reach a command that changes data: the workflow has one and an agent model is set. Code cannot tell which
#: commands the agent will call (it can move between records), so every such part may change data.
MAY_CHANGE_DATA_BADGE = "may change data"
#: The review's badge of a part the user asked only to look up (``SubTask.read_only``, bd fix-ftdl.4.3): it changes no
#: data, whatever its command, since every write is refused while it runs.
LOOK_UP_ONLY_BADGE = "look up only"

#: Appended to an ad hoc item's line in the rendered review text in no-agent mode (only then).
NOT_RUN_HERE_SUFFIX = " - not run here (no agent model); a suggested plan is returned"


def ad_hoc_badge(workflow_folderpath: Optional[str] = None) -> str:
    """The badge of an ad hoc part (no command serves it, or the user handed it to the agent) that is not look up only:
    ``MAY_CHANGE_DATA_BADGE`` when the workflow has a command that writes (``command_writes.write_commands``), an agent
    model is set (``no_agent_mode.agent_model_specified``: with none, an ad hoc part is not run here) and the approval
    gate does not enforce, else "". When the gate enforces, the agent's writes inside the part are confirmed when it
    calls them, through the approval card naming the command and its values (``approval_binding.unconfirmed_write``, bd
    fix-i438.5): no badge and no explicit yes up front. ``SubTaskProposal.badges`` reads it, and the review payload
    carries it (``ad_hoc_badge``, the badge a step handed to the agent would carry; bd fix-tlny.7)."""
    from fastworkflow.core.command_writes import write_commands
    from fastworkflow.core.no_agent_mode import agent_model_specified
    from fastworkflow.review.review_engine import MODE_ENFORCE, switch_mode

    writes = write_commands(workflow_folderpath) if workflow_folderpath else frozenset()
    return MAY_CHANGE_DATA_BADGE if bool(writes) and agent_model_specified() and switch_mode() != MODE_ENFORCE else ""


@register_proposal
class SubTaskProposal(Proposal):
    kind = KIND_SUB_TASKS
    spec = "review_subtasks"
    title = "Sub-tasks"
    item_template = "{index}. {goal} (inputs: {inputs}; means: {means}); desired outcome: {outcome}{check}"
    min_items = 1
    items: list[SubTask] = Field(default_factory=list)
    #: The message that started the turn, when the split made two or more parts of it (set by the engine before the
    #: review opens, bd fix-tlny.6): what "don't split" sends to the agent as one step. In ``binding`` only when set.
    request: str = ""

    @model_serializer(mode="wrap")
    def _omit_empty_request(self, handler):
        data = handler(self)
        if isinstance(data, dict) and not data.get("request"):
            data.pop("request", None)
        return data

    def binding(self) -> dict:
        """The items, and ``request`` only when it is set (so a binding written before it, or of a turn that was not
        split, is unchanged and its fingerprint does not move)."""
        binding = super().binding()
        if self.request:
            binding["request"] = self.request
        return binding

    def badges(self, workflow_folderpath: Optional[str] = None) -> list[str]:
        """Each part's badge, the one definition of what the review says a part does to the data: ``LOOK_UP_ONLY_BADGE``
        for a part the user asked only to look up, ``CHANGES_DATA_BADGE`` for any other part that names a command that
        writes (``command_writes.write_commands``), ``MAY_CHANGE_DATA_BADGE`` for an ad hoc part when the workflow has a
        command that writes, an agent model is set and the approval gate does not enforce (when it enforces, the agent's
        writes inside the part are confirmed at call time, bd fix-i438.5) (``no_agent_mode.agent_model_specified``: with none, an ad hoc
        part is not run here), else "". The text, the payload and ``changes_data`` read it."""
        from fastworkflow.core.command_writes import write_commands

        writes = write_commands(workflow_folderpath) if workflow_folderpath else frozenset()
        ad_hoc = ad_hoc_badge(workflow_folderpath)
        return [LOOK_UP_ONLY_BADGE if item.read_only
                else ad_hoc if item.means.kind == MEANS_FROM_SCRATCH
                else CHANGES_DATA_BADGE if item.means.name in writes
                else "" for item in self.items]

    def changes_data(self, workflow_folderpath: Optional[str] = None) -> bool:
        """Whether a part changes or may change data (badge ``CHANGES_DATA_BADGE`` or ``MAY_CHANGE_DATA_BADGE``): the
        turn then needs an explicit yes."""
        return bool({CHANGES_DATA_BADGE, MAY_CHANGE_DATA_BADGE} & set(self.badges(workflow_folderpath)))

    def cannot_run(self, *, no_agent: bool) -> list[int]:
        """The numbers (from 1) of the steps that keep this review from being accepted (``blocks``, bd fix-tlny.4), read
        from the items' stored facts: the caller rechecks them first when it needs fresh ones."""
        return [index for index, item in enumerate(self.items, 1) if blocks(item, no_agent=no_agent)]

    def cannot_run_message(self, *, no_agent: bool) -> str:
        """The message an accept of this review is refused with while a step blocks (``cannot_run_message``), else ""."""
        return cannot_run_message(self.items, no_agent=no_agent)

    def user_rendering(self, workflow_folderpath: Optional[str] = None, *, no_agent: bool = False) -> str:
        lines = [f"{self.title}:"]
        offer = offered_value(self.items, no_agent=no_agent)      # the one refused value a bare name answers
        for index, (item, badge) in enumerate(zip(self.items, self.badges(workflow_folderpath)), 1):
            input_bits = [_input_user_line(each) for each in item.inputs]
            suffix = f" ({', '.join(input_bits)})" if input_bits else ""
            write_badge = f" - {badge}" if badge else ""
            if no_agent and item.means.kind == MEANS_FROM_SCRATCH:
                # No agent model: this item will not be run here (its review entry is ``not_run_here``).
                write_badge = NOT_RUN_HERE_SUFFIX
            lines.append(f"{index}. {item.goal}{suffix}{write_badge}")
            if item.means.kind == MEANS_FROM_SCRATCH and not no_agent and item.as_written:
                lines.append(f"   {AS_WRITTEN_LINE}")         # don't split (bd fix-tlny.6)
            elif item.means.kind == MEANS_FROM_SCRATCH and not no_agent and (command := handed_command(item)):
                # handed to the agent in the review (bd fix-tlny.3): say so, and how to put the command back
                lines.append(f"   You handed this step to the agent instead of {command}; it will work this out. "
                             f'Reply "step {index}: use {command}" to put the command back.')
            elif item.means.kind == MEANS_FROM_SCRATCH and not no_agent:
                lines.append(f"   {ad_hoc_line(item.closest)}")
            elif (bound := means_line(item.means)):
                # The command the item runs, as the chat card says it (bd fix-1wiy): a yes is a yes to that command.
                lines.append(f"   {bound}")
            # the starting plan of a step that goes to the agent, shown in full (bd fix-5puk)
            lines.extend(f"   {line}" for line in starting_plan_lines(index, item, no_agent=no_agent))
            bare = offer[2] if offer is not None and offer[0] == index else ()
            note = (_check_line(index, item, no_agent=no_agent, bare=bare)
                    if item.means.kind != MEANS_FROM_SCRATCH else "")
            if item.means.kind != MEANS_FROM_SCRATCH and blocks(item, no_agent=no_agent):
                # a step the accept is refused for (bd fix-tlny.4): its line says how to hand it to the agent instead
                suffix = (BLOCKED_STEP_SUFFIX_NO_AGENT if no_agent else BLOCKED_STEP_SUFFIX).format(index=index)
                note = note or f"Cannot run as shown: {item.refused_without_field or item.check}."
                note = f"{note} {suffix}"
            if note:
                lines.append(f"   {note}")
            lines.extend(f"   {line}" for line in item.check_notes.values())
        return "\n".join(lines)

    def model_rendering(self) -> str:
        import string

        lines = [f"{self.title}:"]
        for index, item in enumerate(self.items, 1):
            values = self.item_values(item)
            values["index"] = index
            try:
                lines.append(string.Formatter().vformat(self.item_template, (), _SafeValues(values)))
            except (ValueError, AttributeError):
                lines.append(f"{index}. " + ", ".join(f"{k}={v}" for k, v in values.items() if k != "index"))
        return "\n".join(lines)

    def rendering(self) -> str:
        return self.user_rendering()

    def revised(self, host: Any, before: Proposal) -> "SubTaskProposal":
        """With drafting on, re-draft a sub-task when its goal, means, add or look_up changed (fix-48np.1, fix-kk46.3).

        Inputs the user set in the same reply are kept: re-draft, then overlay those inputs. Each item is compared with
        the item it came from (``apply_edits`` records it: an added step came from none), never with the item at its
        position (bd fix-2uu3), drafting on or off. A step handed to the agent (``handed_from``) or sent as written
        (``as_written``) is never decided again: a goal edit keeps it with the agent (bd fix-tlny.3); a command named for
        it again (``step N: use NAME``) re-drafts it as any means edit does.
        """
        workflow = getattr(host, "_app_workflow", None)
        if workflow is None:
            return self
        before_items = list(before.items) if isinstance(before, SubTaskProposal) else []
        if not drafting_on():
            return self.model_copy(update={"items": [
                _rechecked_if_changed(workflow, item, _paired_before(item, position, before_items))
                for position, item in enumerate(self.items)]})
        items: list[SubTask] = []
        for position, item in enumerate(self.items):
            before_item = getattr(item, "_before_item", None)
            kept_by_user = bool(item.handed_from or item.as_written)
            if getattr(item, "_paired", False):
                pass                                    # ``apply_edits`` said where it came from (None: an added step)
            elif before_item is None and before_items:
                if item in before_items:
                    before_item = before_items[before_items.index(item)]
                else:
                    matched_swapped = next(
                        (b for b in before_items if (b.goal, b.means, b.inputs) == (item.goal, item.means, item.inputs)),
                        None,
                    )
                    if matched_swapped is not None:
                        item = matched_swapped.model_copy()
                        before_item = matched_swapped
                    elif len(self.items) == len(before_items):
                        before_item = before_items[position]
            kept = _inputs_user_kept(before_item, item)
            # the step's number in the proposal: its decision and draft spans (under ``fw.review.revision``) carry it
            step = position + 1
            if kept_by_user and item.means.kind == MEANS_FROM_SCRATCH:
                pass                                    # the user's choice: the agent works it out, nothing re-decides it
            elif getattr(item, "_look_up", False):
                item = redraft_for_look_up(workflow, item, items, part=step)
                item = _overlay_inputs(item, kept)
            elif before_item is None and item.means.kind == MEANS_FROM_SCRATCH:
                built = decided_item(workflow, item.goal, part=step)
                picked = built.means
                item = item.model_copy(update={"means": picked})
                if item.means.kind != MEANS_FROM_SCRATCH:
                    item = drafted_item(workflow, item, item.goal, items, part=step)
                    item = _overlay_inputs(item, kept)
            elif (before_item is not None and item.goal != before_item.goal
                  and item.means == before_item.means):
                built = decided_item(workflow, item.goal, part=step)
                picked = built.means
                edited = item
                if picked.kind != MEANS_FROM_SCRATCH:
                    item = item.model_copy(update={"means": picked})
                item = drafted_item(workflow, item, item.goal, items, part=step)
                item = _overlay_inputs(item, kept,
                                       fallback_existing=_untouched_fallback(before_item, edited, item.means))
            elif (before_item is not None and item.means.kind != MEANS_FROM_SCRATCH
                  and (item.means != before_item.means or item.drafted_means != item.means.name)):
                edited = item
                item = drafted_item(workflow, item, item.goal, items, part=step)
                item = _overlay_inputs(item, kept,
                                       fallback_existing=_untouched_fallback(before_item, edited, item.means))
            items.append(_rechecked_if_changed(workflow, item, before_item))
        return self.model_copy(update={"items": items})

    def item_values(self, item: Any) -> dict[str, Any]:
        values = super().item_values(item)
        values["inputs"] = ", ".join(each.render() for each in item.inputs) or "none"
        values["means"] = item.means.render()
        values["outcome"] = item.outcome or "not stated"
        values["check"] = f" [check: {item.check}]" if item.check else ""
        return values

    @classmethod
    def from_text(cls, text: str) -> "SubTaskProposal":
        """A proposal from its text: ``goal; goal; ...`` (the goals only), or the JSON of a draft (a list of sub-task
        objects, or ``{"items": [...]}``), which is how the gate passes its candidates' draft to the review."""
        stripped = (text or "").strip()
        # A step passes the draft as text quoted by repr (single quotes around JSON that holds double quotes).
        if len(stripped) >= 2 and stripped[0] in "'\"" and stripped[-1] == stripped[0]:
            stripped = stripped[1:-1].strip()
        if stripped[:1] in ("{", "["):
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError:
                data = None
            if isinstance(data, (dict, list)):
                return cls(items=data["items"] if isinstance(data, dict) else data)
        goals = [part.strip() for part in text.split(";") if part.strip()]
        return cls(items=[SubTask(goal=goal) for goal in goals])


def _paired_before(item: "SubTask", position: int, before_items: list) -> Optional["SubTask"]:
    """The item *item* came from before this reply: the one ``apply_edits`` recorded (None for an added step), else (an
    item ``apply_edits`` did not make) the one at the same position."""
    if getattr(item, "_paired", False):
        return getattr(item, "_before_item", None)
    return before_items[position] if position < len(before_items) else None


def _line_facts(item: "SubTask", *, no_agent: bool):
    """The open values the review's line for *item* is about (``open_values``), or None when it shows no line: a
    step only for what is the user's to give."""
    facts = open_values(item, no_agent=no_agent)
    if facts is None or not (facts.names or facts.reason) or not (item.check or facts.reason):
        return None
    return facts


def offered_value(items: Sequence["SubTask"], *, no_agent: bool) -> Optional[tuple[int, str, tuple[str, ...]]]:
    """``(step number, field, names)`` when the review has exactly ONE refused value its validator offers values for,
    across all its steps (bd fix-bu7d), else None: then, and only then, a reply that is exactly one of *names* is that
    edit (``review_engine.bare_name_edit``) and the step's line says so. With two or more such values a bare name is
    not read, since it could not say which value it is for. *names* leaves out an offered value another reply form
    reads (``review_engine.reads_as_another_form``: a yes, a no, a typed edit): that form wins, so such a name is given
    only as ``change N: field=...``. Read from the items' stored facts (``_line_facts``): the caller rechecks first when
    it needs fresh ones."""
    found = [(index, name, tuple(facts.suggestions[name]))
             for index, item in enumerate(items, 1)
             if (facts := _line_facts(item, no_agent=no_agent)) is not None
             for name, _ in facts.invalid if facts.suggestions.get(name)]
    if len(found) != 1:
        return None
    index, name, names = found[0]
    return index, name, tuple(value for value in names if not reads_as_another_form(value))


def _check_line(index: int, item: "SubTask", *, no_agent: bool = False, bare: Sequence[str] = ()) -> str:
    """The review line for a bound step whose values the checks refuse (``check``, worked out again whenever the item's
    inputs change: ``rechecked``): what is missing and how to give it (the reply grammar the review reads), then a
    refused value in the check's own words and how to change it (also one the item does not show; a validator's refusal
    that names a field names it; when the validator offers values for it, ``check_suggestions``, each is given as the
    reply that takes it, and each name of *bare*, the names ``offered_value`` says answer it alone, as that short
    reply), else the refusal in its own words. What is open is read by ``open_values`` (bd
    fix-tlny.2): a step shows its line only for what is the user's to give (with an agent model, a validator's refusal that names a field: a missing value or a guard's refusal is
    the agent's to find, so no line). A value held that the guards screened out (a pronoun, a template token) is open."""
    facts = _line_facts(item, no_agent=no_agent)
    if facts is None:
        return ""
    lines: list[str] = []
    names = list(facts.missing)
    if names:
        quoted = " and ".join(repr(name) for name in names)
        replies = "; ".join(f"change {index}: {name}=..." for name in names)
        reasons = {**item.check_screened, **item.check_reasons}
        why = "".join(f" (the {name} {reasons[name]})" for name in names if reasons.get(name))
        lines.append(f"Cannot run yet: the required value{'s' if len(names) > 1 else ''} {quoted} "
                     f"{'are' if len(names) > 1 else 'is'} missing{why}. "
                     f'Reply "{replies}" to give {"them" if len(names) > 1 else "it"}.')
    refused = [name for name, _ in facts.invalid]
    if refused:
        replies = "; ".join(f"change {index}: {name}=..." for name in refused)
        use = [f'"change {index}: {name}={_edit_value(value)}"'
               for name in refused for value in item.check_suggestions.get(name, ())]
        short = [f'"{value}"' for value in bare]
        if short and len(use) == 1:
            # the one refused value of the review: the offered name alone is the reply (``offered_value``)
            lines.append(f"Cannot run as shown: {item.check}. "
                         f'Reply {short[0]} or {use[0]} to use it, or "{replies}" to give another.')
        elif short:
            lines.append(f"Cannot run as shown: {item.check}. "
                         f'Reply {" or ".join(short)} to use one, or "{replies}" to give another.')
        elif use:
            # the values the validator offers, each as the reply that takes it (bd fix-bu7d)
            lines.append(f"Cannot run as shown: {item.check}. "
                         f'Reply {" or ".join(use)} to use {"it" if len(use) == 1 else "one"}, '
                         f'or "{replies}" to give another.')
        else:
            lines.append(f"Cannot run as shown: {item.check}. "
                         f'Reply "{replies}" to change {"them" if len(refused) > 1 else "it"}.')
    elif not item.check_missing:
        lines.append(f"Cannot run as shown: {item.check or facts.reason}.")
    return " ".join(lines)


def _edit_value(value: str) -> str:
    """*value* as a typed ``change N: field=value`` edit writes it: a value of several words in single quotes, the
    review's own hint for multi-word names (``merge_subtask_input_edit`` reads it back whole); as it is when it is one
    word or holds a single quote itself."""
    return f"'{value}'" if " " in value and "'" not in value else value


def _input_signature(inputs) -> list[tuple]:
    """What an input list says, for telling whether it changed: each input's name, value and source sub-task."""
    return [(each.name, each.value, each.from_subtask) for each in inputs]


def _rechecked_if_changed(workflow, item: "SubTask", before: Optional["SubTask"]) -> "SubTask":
    """*item* rechecked (``rechecked``) when its inputs or its means differ from *before* (the item before this reply), or
    when its check refuses a value the item does not hold (the draft's refusal of a value it left out: the item as
    shown runs without it, so any reply that revises the review shows what the inputs now earn)."""
    held = {each.name for each in item.inputs if each.value or each.from_subtask is not None}
    if before is not None and item.means == before.means and \
            _input_signature(item.inputs) == _input_signature(before.inputs) and \
            all(name in held for name in item.check_refused):
        return item
    return rechecked(workflow, item)


def checked_text(item: "SubTask") -> str:
    """The text *item*'s values are checked against ("written in the request"): its goal, then one ``name: value`` line
    for each input the user gave (typed at a value question or as a review edit; not drafted, not ``from sub-task N``),
    the line form of ``ParameterLoop.tail`` (bd fix-tlny.1). So a value the user typed counts as written, as the gate's
    value loop and the run (``run_text``) already count it, and a value the framework drafted is checked against the goal
    alone."""
    lines = [f"{each.name}: {each.value}" for each in item.inputs
             if each.name and each.value is not None and each.from_subtask is None and not each.drafted]
    return "\n".join([item.goal, *lines])


def counted_in_request(item: "SubTask"):
    """The duplicate rule's count while *item* is checked against ``checked_text``: a value is counted no more often
    than the user's request writes it (``check.user_written``: the turn's own message when the turn bound it, else the
    step's goal), so the ``name: value`` lines of the values the user typed never let two marked fields hold a value the
    request writes once."""
    from fastworkflow.parameters import check as one_guard

    return one_guard.user_written(one_guard.bound_user_written() or item.goal)


def output_filled_fields(command) -> set[str]:
    """The ``Input`` fields of *command* another command's output fills (``from_command_output``): an id such as a
    book_uid, which the agent looks up. A validator's refusal of one on an execution step is not the user's to give
    (bd fix-wsnf; moved here from ``resolution`` by bd fix-tlny.2)."""
    fields = getattr(getattr(command, "input_model", None), "model_fields", None) or {}
    return {name for name, info in fields.items()
            if isinstance(info.json_schema_extra, dict) and info.json_schema_extra.get("from_command_output")}


def checked_command(workflow, item: "SubTask"):
    """The command *item*'s values are checked as (a ``StatedCommand``): its execution command stated as one
    (``command_arguments.stated_input``); None for an ad hoc item or a command that cannot be read."""
    from fastworkflow.parameters import command_arguments

    if workflow is None:
        return None
    if item.means.kind == MEANS_PLAIN:
        return command_arguments.stated_input(workflow.folderpath, item.means.name)
    return None


def rechecked(workflow, item: "SubTask") -> "SubTask":
    """*item* with its check worked out again from its inputs as they stand (no model call): the ONE place that runs the
    guards and validators on a review item (bd fix-tlny.2).
    A refusal the inputs no longer earn is gone and one they now earn is shown: the guards on every argument
    (``command_arguments.argument_gaps``, the values an earlier part produces are nobody's to give), and when they pass
    and no value waits on an earlier part, the ``Input``'s validators (``checked_arguments``, the checks the run makes on
    these values). Both read ``checked_text``: a value the user gave counts as written, a drafted one must be written in
    the goal. Either means is checked with the drafted values the draft holds as refused (``refused_values``, bd
    fix-bu7d) for the fields its inputs do not hold, so a validator's refusal of a drafted value is shown as a refusal,
    never as a missing value; on an execution means a validator's refusal of a field another command's output fills is
    left to the agent (``output_filled_fields``). The facts: ``check`` (the line's text), ``check_missing``,
    ``check_refused`` (a validator refusal that names a field names it here), ``check_reasons`` (why each refused or
    screened name is open), ``check_suggestions`` (the values a validator's refusal offers for a refused name), ``check_screened``, ``check_by`` (which check spoke), ``refused_without_field`` and ``check_notes``. An ad
    hoc item, or a check that cannot be made, leaves *item* as it is."""
    from fastworkflow.intent import intent_loop
    from fastworkflow.parameters import command_arguments
    from fastworkflow.parameters import ask as one_ask, check as one_guard, rules

    if item.means.kind != MEANS_PLAIN or workflow is None:
        return item
    plain = item.means.kind == MEANS_PLAIN
    try:
        command = checked_command(workflow, item)
        if command is None:
            return item
        earlier = {each.name for each in item.inputs if each.from_subtask is not None and each.name}
        raw = {p.name: next((each.value for each in item.inputs if each.name == p.name and each.value), None)
               for p in command.params}
        # a drafted value the checks refused is not among the inputs, but it is what the step is asked about
        raw.update({name: value for name, value in item.refused_values.items()
                    if name in raw and raw[name] is None and name not in earlier})
        check, refused_without_field, check_by = "", "", ""
        named: tuple[tuple[str, str], ...] = ()
        offered: dict = {}
        with intent_loop.on_owner_record(workflow, command.name), counted_in_request(item):
            # on a tie the gap is the validators' refusal (``one_guard.validators_first``), its message the line
            text = checked_text(item)
            gaps = command_arguments.argument_gaps(command, raw, text, workflow=workflow).from_earlier(earlier)
            if gaps.invalid:
                name, why = gaps.invalid[0]
                check = gaps.reason or f"{name}={raw.get(name)!r} {why}"
                check_by = CHECK_BY_VALIDATORS if gaps.reason else CHECK_BY_GUARDS
            elif gaps.missing:
                check = "missing required argument " + ", ".join(gaps.missing)
                check_by = CHECK_BY_GUARDS
            elif not earlier:
                try:
                    command_arguments.checked_arguments(command, raw, text, workflow)
                except command_arguments.CommandCallError as refusal:
                    check, check_by = str(refusal), CHECK_BY_VALIDATORS
                    message = getattr(refusal, "refusal", None) or str(refusal)
                    names = ()
                    if isinstance(refusal, command_arguments.CommandInputError):
                        names = tuple(name for name in command_arguments.refusal_gaps(command, refusal).names
                                      if name in raw)
                    if not names:
                        refused_without_field = check
                    else:
                        # a field another command's output fills is the agent's to look up on an execution step
                        produced = output_filled_fields(command) if plain else set()
                        named = tuple((name, message) for name in names if name not in produced)
                        offered = getattr(refusal, "suggestions", None) or {}
    except Exception as exc:  # noqa: BLE001 - the check is advisory: the run makes its own
        logger.warning("could not check the inputs of %s again (%s: %s)", item.means.name, type(exc).__name__, exc)
        return item
    invalid = tuple(gaps.invalid) or named
    offered = gaps.suggestions if gaps.invalid else offered
    # The duplicate rule leaves an optional field empty when the step runs (``checked_arguments`` applies it to the
    # reviewed values): the review shows that field removed beside its note, never a value that will not run.
    left_empty = one_ask.left_empty_lines(gaps.left_empty)
    inputs = [each for each in item.inputs if each.from_subtask is not None or each.name not in left_empty]
    held = {each.name for each in inputs if each.value or each.from_subtask is not None}
    screened = {**{name: text for name, text in item.check_screened.items() if name in gaps.missing},
                **{name: text for name, text in gaps.screened if text and name in gaps.missing}}
    # a value the step holds that the guards read as not given (a template token, which ``Gap.screened`` does not word):
    # its reason is kept too, so the value is open although the step holds it (``open_values``)
    held_missing = {name: f"{raw[name]!r} {one_guard.PLACEHOLDER_WHY}" if rules.placeholder_like(str(raw[name]))
                    else f"{raw[name]!r} is not a value it can take"
                    for name in gaps.missing if raw.get(name) not in (None, "") and name not in screened}
    return item.model_copy(update={
        "inputs": inputs,
        "check": check, "check_missing": list(gaps.missing),
        "check_refused": [name for name, _ in invalid],
        "check_screened": screened,
        "check_reasons": {**held_missing, **screened, **{name: why for name, why in invalid}},
        "check_suggestions": {name: list(offered[name]) for name, _ in invalid if offered.get(name)},
        "check_by": check_by,
        "check_output_filled": sorted(output_filled_fields(command)) if plain else [],
        "check_notes": {**{name: line for name, line in item.check_notes.items() if name not in held},
                        **left_empty},
        "refused_without_field": refused_without_field})


def open_values(item: "SubTask", *, no_agent: bool, command=None):
    """The values of *item*'s bound command that are still open, read from the facts ``rechecked`` stored (no check is
    made here, no model is called): the ONE answer to "which values are open" for the gate's value question, the review
    text and, later, the accept check and the payload (bd fix-tlny.2). An ``Extraction``: ``missing`` (the required
    names not given, or given as a value the guards screened out, a pronoun or a template token), ``invalid`` (each
    refused name with why), the screened reasons, the duplicate rule's notes (``left_empty``), the values held that are
    not open, the names an earlier part produces (``earlier``) and ``reason`` (a refusal that names no field; for a
    validator's refusal of named fields, its own message, which the question words).

    None when nothing here is the user's to give: an ad hoc item; an agent model is set and the step's inputs were not
    drafted for its command (the run drafts them); an execution step with an agent model whose
    only gaps are the agent's (a guard's refusal, or a missing field another command's output fills). An execution step
    with an agent model reports a missing required field that no other command's output fills (the user
    is asked for it, at the gate or in the review, and an unattended turn runs as drafted) and the validators'
    refusals that name a field. A command with no parameters has no facts, so its
    ``Extraction`` opens nothing (the caller knows the command and says whether it has parameters).

    *command* (the bound command as the caller's question states it, optional): with it, a refused value the GUARDS
    refused (``check_by``) also has its reason in a person's words (``Extraction.in_words``, ``ask.guard_reasons``),
    which a question's data shows; the facts and what is open are the same without it."""
    from fastworkflow.parameters import ask
    from fastworkflow.parameters.parameter_clarification import Extraction

    if item.means.kind != MEANS_PLAIN:
        return None
    if not (no_agent or item.drafted_means == item.means.name):
        return None
    agent_plain = item.means.kind == MEANS_PLAIN and not no_agent
    earlier = tuple(dict.fromkeys(each.name for each in item.inputs if each.from_subtask is not None and each.name))
    held = {each.name: each.value for each in item.inputs
            if each.name and each.from_subtask is None and each.value not in (None, "")}
    reasons = {**item.check_screened, **item.check_reasons}
    # a name the check says is missing while the step holds a value for it is open only when the value was screened out
    # (a pronoun, a template token): a held value with no such reason is a fact the inputs no longer earn. With an agent
    # model, an execution step's missing field that another command's output fills is the agent's to look up; any other
    # missing required field (no default, not ``from_command_output``) is the user's to give.
    missing = tuple(
        name for name in item.check_missing if name not in earlier and (name not in held or name in reasons)
        and not (agent_plain and name in item.check_output_filled))
    if agent_plain and item.check_by != CHECK_BY_VALIDATORS and not missing:
        return None
    # with an agent model only a validator's refusal of an execution step's value is the user's; a guard's is the agent's
    invalid = () if agent_plain and item.check_by != CHECK_BY_VALIDATORS else tuple(
        (name, reasons.get(name) or item.check) for name in item.check_refused if name not in earlier)
    open_names = set(missing) | {name for name, _ in invalid}
    reason = "" if agent_plain else item.refused_without_field
    if not reason and invalid and item.check_by == CHECK_BY_VALIDATORS:
        reason = invalid[0][1]
    refused = {name: text for name, _ in invalid
               if (text := held.get(name, item.refused_values.get(name))) not in (None, "")}
    by_guards = command is not None and item.check_by == CHECK_BY_GUARDS
    return Extraction(values={name: value for name, value in held.items() if name not in open_names},
                      missing=missing, invalid=invalid, earlier=earlier, reason=reason,
                      suggestions={name: tuple(item.check_suggestions[name]) for name, _ in invalid
                                   if item.check_suggestions.get(name)},
                      refused=refused,
                      in_words=ask.guard_reasons(command, refused, dict(invalid)) if by_guards else {},
                      screened=tuple((name, item.check_screened[name]) for name in missing
                                     if item.check_screened.get(name)),
                      left_empty=() if agent_plain else tuple(item.check_notes.values()))


def _open_input_names(item: "SubTask") -> tuple[str, ...]:
    """The names of *item*'s open values (``open_values``, in the session's mode: no agent model is no-agent mode), for
    the reader's layers; () when nothing is open or nothing here is the user's to give."""
    from fastworkflow.core.no_agent_mode import agent_model_specified

    facts = open_values(item, no_agent=not agent_model_specified())
    return tuple(dict.fromkeys(facts.names)) if facts is not None else ()


def blocks(item: "SubTask", *, no_agent: bool) -> bool:
    """Whether *item* keeps the review from being accepted (bd fix-tlny.4): a step whose command stays checked never runs
    with a missing or refused value. One predicate for the accept, the review text and (later) the payload, read from
    the facts ``rechecked`` stored (no check is made here): ``open_values`` has a missing or refused name, or the step is
    bound and its values were refused with no field named (``refused_without_field``) while it was drafted for its
    command or no agent model is set. So exactly what the gate would ask about, plus a validator's refusal that names a
    field, plus a refusal that names none. NOT blocked: an ad hoc step; a step never drafted for its command with an
    agent model (drafting off, a failed draft: the run drafts it); an execution step's guard-refused value, or missing
    value that another command's output fills, with an agent model (the agent finds it; a missing required value no
    output fills blocks). ``change N: check=...`` cannot unblock a step: the hidden facts are
    read, never ``check``."""
    facts = open_values(item, no_agent=no_agent)
    if facts is not None and (facts.missing or facts.invalid):
        return True
    return (item.means.kind == MEANS_PLAIN and bool(item.refused_without_field)
            and (no_agent or item.drafted_means == item.means.name))


#: The head of the message an accept refused for open values gets (bd fix-tlny.4).
CANNOT_RUN_HEAD = "Not run yet: these steps cannot run as they are."
#: The closing line. It ends "Then reply yes if the review is shown again." (bd fix-bu7d): a reply that only gives the
#: open values runs at once on a turn that needs no explicit yes, and every other reply brings the review back.
CANNOT_RUN_CLOSING = ('For each step, give the values (for example "{example}") or reply "agent N" to have the agent work '
                      'that step out instead. Then reply yes if the review is shown again.')
CANNOT_RUN_CLOSING_NO_AGENT = ('For each step, give the values (for example "{example}") or reply "agent N" to leave that '
                               'step unrun and get a suggested plan for it (no agent model is set here). Then reply yes '
                               'if the review is shown again.')
#: Appended to a blocked step's own line in the review text (bd fix-tlny.4).
BLOCKED_STEP_SUFFIX = 'Or reply "agent {index}" to have the agent work out this step instead.'
BLOCKED_STEP_SUFFIX_NO_AGENT = 'Or reply "agent {index}" to leave this step unrun with a suggested plan.'


def _names_phrase(names: Sequence[str]) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def blocked_step_sentence(index: int, item: "SubTask", *, no_agent: bool) -> str:
    """The one sentence that says why blocked step *index* cannot run (bd fix-tlny.4): ``Step N, runs member report
    (Library/member_report): member UID is missing.`` (as ``means_line`` words it; field names as a person reads them,
    bd fix-dxhw), each refused value with its
    reason, or a refusal that names no field in its own words with the ways out."""
    facts = open_values(item, no_agent=no_agent)
    missing = list(facts.missing) if facts is not None else []
    invalid = list(facts.invalid) if facts is not None else []
    reasons = {**item.check_screened, **item.check_reasons}
    parts: list[str] = []
    if missing:
        said = [name for name in missing if reasons.get(name)]
        if len(missing) == 1:
            why = f" ({reasons[missing[0]]})" if said else ""
        else:
            why = "".join(f" (the {display_name(name)} {reasons[name]})" for name in said)
        parts.append(f"{_names_phrase([display_name(name) for name in missing])} "
                     f"{'is' if len(missing) == 1 else 'are'} missing{why}")
    for name, why in invalid:
        shown = display_name(name)
        parts.append(f"{shown} is refused: {why}" if item.check_by == CHECK_BY_VALIDATORS else f"{shown} {why}")
    if not parts:
        message = item.refused_without_field or item.check
        parts.append(f'it cannot run as shown: {message}; choose another command ("step {index}: use <command>") or '
                     f'hand it to the agent ("agent {index}")')
    return f"Step {index}, {means_line(item.means)}: {'; '.join(parts)}."


def cannot_run_message(items: Sequence["SubTask"], *, no_agent: bool) -> str:
    """The message an accept refused for open values gets (bd fix-tlny.4), or "" when no step blocks (``blocks``): the
    head, one ``blocked_step_sentence`` per blocked step, and the closing line (how to give the values or hand the step
    over; the no-agent wording when no agent model is set)."""
    blocked = [(index, item) for index, item in enumerate(items, 1) if blocks(item, no_agent=no_agent)]
    if not blocked:
        return ""
    example = next((f"change {index}: {facts.names[0]}=..." for index, item in blocked
                    if (facts := open_values(item, no_agent=no_agent)) is not None and facts.names),
                   f"change {blocked[0][0]}: <name>=...")
    closing = (CANNOT_RUN_CLOSING_NO_AGENT if no_agent else CANNOT_RUN_CLOSING).format(example=example)
    return "\n".join([CANNOT_RUN_HEAD, *(blocked_step_sentence(index, item, no_agent=no_agent)
                                         for index, item in blocked), closing])


#: The states of a review step's field in the review payload (``item_fields``, bd fix-tlny.7).
FIELD_GIVEN = "given"                 # the step holds a value the checks accept
FIELD_FROM_EARLIER = "from_earlier"   # an earlier step's output gives it (``from sub-task N``)
FIELD_MISSING = "missing"             # open (``open_values``) and the step holds no value: the user must give it
FIELD_REFUSED = "refused"             # a value the checks refuse (``check_refused``, ``refused_values``), or a held
                                      # value the guards read as not given (a pronoun, a template token)
FIELD_LEFT_EMPTY = "left_empty"       # the duplicate rule leaves this optional field empty (``check_notes``)
FIELD_NOT_GIVEN = "not_given"         # anything else: optional and empty, or required and not the user's to give here
#: Where a field's value came from: the user typed it, the framework drafted it, or an earlier step gives it.
SOURCE_USER, SOURCE_DRAFTED, SOURCE_STEP = "user", "drafted", "step"


def _field_choices(param, command) -> list[str]:
    """The declared choices of *param*: its ``Param.values``, else the text choices its ``Input`` field declares
    (``_string_choices``, as ``refused_choice_message`` reads an execution field)."""
    if param.values:
        return [str(value) for value in param.values]
    info = (getattr(getattr(command, "input_model", None), "model_fields", None) or {}).get(param.name)
    try:
        return _string_choices(info.annotation) if info is not None else []
    except Exception:  # noqa: BLE001 - choices are a hint to the client; none is a free value
        return []


def item_fields(workflow, item: "SubTask", *, no_agent: bool) -> list[dict[str, Any]]:
    """One row per declared parameter of *item*'s bound command, in declared order, for the review payload (bd
    fix-tlny.7): ``{name, type, required, choices, description, value, source, from_step, state, why, suggestions,
    blocking}``. [] for
    an ad hoc item or a command that cannot be read. No check is made and no model is called: the rows read the facts
    ``rechecked`` stored (the caller rechecks first, as the accept check does) through ``open_values``, the one answer
    the review text and the accept rule (``blocks``) read, so the payload cannot disagree with either.

    A parameter the classifier alone decides (``classifier_decides``, ``Param.alone``) is left out: nobody gives it.
    ``type`` is the stated command's (``str``, ``bool``, ``int``, ``float``, ``list[str]``, ``enum``) and ``choices``
    the declared strings. ``source`` is ``user``, ``drafted``, ``step`` or None, ``from_step`` the step number of a
    ``from sub-task N`` value. ``state`` (the ``FIELD_*`` constants): ``from_earlier``; ``missing`` (open with no value);
    ``refused`` (in ``check_refused``, a drafted value held in ``refused_values``, which is the value shown, or a held
    value the guards screened out); ``given`` (a value is held); ``left_empty`` (``check_notes``); else ``not_given``,
    which is also a required field that is not open (an agent model is set and the step was never drafted, or an
    execution step's value the agent finds): ``required`` true and ``blocking`` false. ``why`` is the reason the checks
    gave (``check_reasons``, the screened reason, the duplicate rule's note). ``suggestions`` are the values a
    validator's refusal offers for a refused field (``check_suggestions``, bd fix-bu7d), [] when none or the field is not
    refused. ``blocking`` is true for a field ``open_values`` reports open."""
    if item.means.kind == MEANS_FROM_SCRATCH:
        return []
    try:
        command = checked_command(workflow, item)
    except Exception as exc:  # noqa: BLE001 - the rows are additive: a command that cannot be read has none
        logger.warning("could not read the parameters of %s (%s: %s)", item.means.name, type(exc).__name__, exc)
        return []
    if command is None:
        return []
    facts = open_values(item, no_agent=no_agent)
    missing = set(facts.missing) if facts is not None else set()
    invalid = {name for name, _ in facts.invalid} if facts is not None else set()
    reasons = {**item.check_screened, **item.check_reasons}
    rows: list[dict[str, Any]] = []
    for param in command.params:
        if param.alone:
            continue
        name = param.name
        held = next((each for each in item.inputs if each.name == name
                     and (each.from_subtask is not None or each.value not in (None, ""))), None)
        value, source, from_step = None, None, None
        if held is not None and held.from_subtask is not None:
            source, from_step = SOURCE_STEP, held.from_subtask
        elif held is not None:
            value, source = held.value, SOURCE_DRAFTED if held.drafted else SOURCE_USER
        elif name in item.refused_values:
            value, source = item.refused_values[name], SOURCE_DRAFTED
        if from_step is not None:
            state = FIELD_FROM_EARLIER
        elif name in missing:
            state = FIELD_REFUSED if value is not None else FIELD_MISSING
        elif name in invalid or name in item.check_refused or (held is None and name in item.refused_values):
            state = FIELD_REFUSED
        elif value is not None:
            state = FIELD_GIVEN
        elif name in item.check_notes:
            state = FIELD_LEFT_EMPTY
        else:
            state = FIELD_NOT_GIVEN
        why = reasons.get(name, "") if state in (FIELD_MISSING, FIELD_REFUSED) else ""
        if state == FIELD_REFUSED and not why and name in item.check_refused:
            why = item.check                            # as ``open_values`` words a refusal with no reason of its own
        if state == FIELD_LEFT_EMPTY:
            why = item.check_notes[name]
        rows.append({"name": name, "type": param.type, "required": bool(param.required),
                     "choices": _field_choices(param, command), "description": param.desc,
                     "value": value, "source": source, "from_step": from_step, "state": state, "why": why,
                     "suggestions": list(item.check_suggestions.get(name, ())) if state == FIELD_REFUSED else [],
                     "blocking": name in missing or name in invalid})
    return rows


# ----------------------------------------------------------------------
# Stage 3:the round-1 draft's means, from the one decision (resolution.part_intent)
# ----------------------------------------------------------------------


def decided_item(workflow, goal: str, *, exclude=(), part: Optional[int] = None) -> "SubTask":
    """A sub-task for *goal* whose means is what ``resolution.part_intent`` decides (``draft_choice``: a match is
    bound, anything else is ``from_scratch``; an ambiguity is asked about before the review). No inputs are drafted
    here."""
    from fastworkflow._workflows.plan_metadata_extraction import resolution

    name, kind = resolution.draft_choice(resolution.part_intent(workflow, goal, exclude=exclude, part=part))
    if name is None:
        return SubTask(goal=goal, means=Means())
    return SubTask(goal=goal, means=Means(kind=MEANS_PLAIN, name=name))


#: The review command's argument values for each proposal (a value is not a command name).
PROPOSAL_KINDS = {1: SubTaskProposal}


# ----------------------------------------------------------------------
# The gate's predicates and candidates (fix-3rsq.plan-review.2.2, .2.3)
# ----------------------------------------------------------------------

#: The ``items`` text the gate passes the review with: the draft itself is handed over through ``draft_scope`` (a step's
#: text is parsed as a command's arguments, which would cut a JSON draft at its first space).
DRAFT_ITEMS = "draft"
_draft_var: contextvars.ContextVar[Optional["SubTaskProposal"]] = contextvars.ContextVar(
    "fw_review_draft", default=None)


@contextlib.contextmanager
def draft_scope(proposal: "SubTaskProposal"):
    """The draft a review opened with ``DRAFT_ITEMS`` puts to the user, for the length of the framework call that opens it."""
    token = _draft_var.set(proposal)
    try:
        yield
    finally:
        _draft_var.reset(token)


_folder_var: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("fw_review_folder", default=None)


@contextlib.contextmanager
def workflow_scope(folder: Optional[str]):
    """The workflow folder a reply is read for, for the length of the read: the input names its commands declare
    (``declared_params``) are what the reply guards know about it. None keeps the enclosing scope; with no scope
    at all, nothing is declared."""
    if folder is None:
        yield
        return
    token = _folder_var.set(folder)
    try:
        yield
    finally:
        _folder_var.reset(token)


def declared_params(command: Optional[str] = None) -> tuple:
    """The ``Param`` records the scope's workflow declares: those of *command* (an execution command's ``Input`` fields
    the checks can state, ``command_arguments.stated_input``), or, when None, of every execution command
    of the workflow (not the framework's core commands, nor one that does not load). Empty outside a ``workflow_scope``,
    for a command the workflow does not have or one with no ``Input``."""
    folder = _folder_var.get()
    if not folder:
        return ()
    from fastworkflow.parameters.command_arguments import stated_input

    if command:
        executed = stated_input(folder, command)
        return tuple(executed.params) if executed is not None else ()
    params = []
    for name in _execution_command_names(folder):
        if (executed := stated_input(folder, name)) is not None:
            params.extend(executed.params)
    return tuple(params)


def _execution_command_names(folder: str) -> list[str]:
    """The workflow's own execution commands that load (no core command of the framework), in directory order."""
    from fastworkflow import RoutingRegistry

    try:
        routing = RoutingRegistry.get_definition(folder)
    except Exception:  # noqa: BLE001 - a workflow that cannot be read declares nothing here
        return []
    directory = routing.command_directory
    skipped = set(directory.core_command_names) | set(routing.not_loading())
    return [name for name in directory.get_execution_commands() if name not in skipped]


def declared_input_names() -> frozenset[str]:
    """The input names the workflow's commands declare (``declared_params``)."""
    return frozenset(p.name for p in declared_params())


def entity_input_names() -> frozenset[str]:
    """The declared inputs that hold a value written in the request (``copied_from_command_text`` or
    ``record_named_in_command_text`` on a str): the entity a step is about."""
    return frozenset(p.name for p in declared_params() if p.type == "str" and p.in_request)


def draft_for(items_text: str) -> Optional["SubTaskProposal"]:
    """The gate's draft when a review is asked with ``DRAFT_ITEMS`` inside ``draft_scope``; None otherwise."""
    return _draft_var.get() if items_text == DRAFT_ITEMS else None


def _prefetch_intents(workflow, subtasks: list[str]) -> bool:
    """Decide every sub-task's intent together (``resolution.part_intent``), so the one-after-another loop that follows
    finds each in the turn's memo and the remote model's calls wait together. True when it did, and then it also
    announced each sub-task's match stage, in order.

    Only when there is something to wait on and a place to keep it: the remote model can be asked, more than one
    distinct text, pooling on, and the turn's memo bound (the workers write into the caller's memo). A failed prefetch
    is dropped: the loop decides that text again. Never raises.
    """
    from fastworkflow.intent import intent_detector
    from fastworkflow._workflows.plan_metadata_extraction import resolution

    texts = list(dict.fromkeys(subtasks))
    if (len(texts) < 2 or not subtask_pool.is_parallel(len(texts)) or not turn_cache.active()
            or not intent_detector.matcher_available()):
        return False

    numbers = {text: number for number, text in reversed(list(enumerate(subtasks, 1)))}    # a text's first part

    def decide(text: str) -> None:
        try:
            resolution.part_intent(workflow, text, part=numbers[text])
        except Exception as exc:  # noqa: BLE001 - the sequential loop decides again
            logger.info(f"the prefetched intent failed ({type(exc).__name__}: {exc}); it is decided again in order")

    total = len(subtasks)
    for number in range(1, total + 1):
        turn_progress.emit(turn_progress.STAGE_MATCH, number, total)
    subtask_pool.map_in_order([functools.partial(decide, text) for text in texts])
    return True


def draft_round1_proposal(workflow, subtasks: list[str]) -> SubTaskProposal:
    """The draft round-1 proposal for a split result (fix-3rsq.plan-review.2.3).

    Each sub-task's means is the one decision ``resolution.part_intent`` makes (``decided_item``): a match is bound;
    anything else is ``from_scratch`` here, and an ambiguity is asked about before the review (``resolution.step``,
    bd fix-o1lg S4/S5), which binds the answer. Each sub-task with a command for its means gets its
    inputs drafted from its text (``draft_inputs``, fix-48np: the shared parameter extractor; the values the review
    shows are the ones the run uses, fix-48np.1).
    """
    total = len(subtasks)
    prefetched = _prefetch_intents(workflow, subtasks)
    items = []
    for number, sub_task in enumerate(subtasks, 1):
        if not prefetched:
            turn_progress.emit(turn_progress.STAGE_MATCH, number, total)
        items.append(decided_item(workflow, sub_task, part=number))
    proposal = SubTaskProposal(items=items)

    # A draft reads the sub-tasks before it only through their MEANS (``_producers``), which the proposal already
    # holds, never their drafted inputs: so the drafts are independent and wait on the model together. Each draft is
    # one sub-task's own text, and the items come back in sub-task order.
    def draft(number: int, item: SubTask, sub_task: str) -> SubTask:
        drafted = drafted_item(workflow, item, sub_task, list(proposal.items[:number - 1]), part=number)
        if parts := list(getattr(sub_task, "parts", ()) or ()):
            drafted = drafted.model_copy(update={"parts": parts})
            drafted = drafted.model_copy(update={"parts_fingerprint": _fingerprint(drafted)})
        return drafted

    items = subtask_pool.map_in_order(
        [functools.partial(draft, number, item, sub_task)
         for number, (item, sub_task) in enumerate(zip(proposal.items, subtasks), 1)],
        before=lambda index: turn_progress.emit(turn_progress.STAGE_DRAFT, index + 1, total))
    return SubTaskProposal(items=items)


def _fingerprint(item: SubTask) -> str:
    """The item as the draft made it: what an edit of the goal, outcome, inputs or means changes."""
    return json.dumps([item.goal, item.outcome, item.means.render(), [each.model_dump() for each in item.inputs]],
                      sort_keys=True, default=str)


def expand_joined_parts(workflow, subtasks: list[str], plan: Optional[SubTaskProposal],
                        *, no_agent: Optional[bool] = None
                        ) -> tuple[list[str], Optional[SubTaskProposal]]:
    """``(subtasks, plan)`` with each joined item that is still as drafted replaced by its parts, in order.

    One level only: each part is drafted on its own (``draft_round1_proposal``, as a split sub-task is) and is a leaf. An
    item whose goal, outcome, inputs or means the review changed runs as the one job it now reads. ``from sub-task N``
    inputs of the other items follow the renumbering (N names the first part of a joined item N). Nothing changes when
    no item has parts, so a split within the cap is run exactly as before.

    Nobody reviewed a leaf and nothing asks its values (bd fix-tlny.5), so when *no_agent* is given (the run's mode), a
    bound leaf whose values are open (``open_values`` of its ``rechecked`` facts: a missing or refused value) is handed to
    the agent (``handed_to_agent``: ad hoc, ``handed_from`` the command it was drafted for), as the review said the agent
    works the joined item out. A leaf with nothing open runs its command.
    """
    if plan is None or len(plan.items) != len(subtasks) or not any(item.parts for item in plan.items):
        return subtasks, plan
    first_number: dict[int, int] = {}
    expanded: list[SubTask] = []
    goals: list[str] = []
    for number, item in enumerate(plan.items, 1):
        first_number[number] = len(expanded) + 1
        if item.parts and item.parts_fingerprint == _fingerprint(item):
            for leaf in draft_round1_proposal(workflow, list(item.parts)).items:
                if no_agent is not None and _leaf_values_open(workflow, leaf, no_agent=no_agent):
                    leaf = handed_to_agent(leaf)
                expanded.append(leaf.model_copy(update={"parts": [], "parts_fingerprint": ""}))
                goals.append(leaf.goal)
        else:
            expanded.append(item.model_copy(update={"parts": [], "parts_fingerprint": ""}))
            goals.append(subtasks[number - 1])
    renumbered = []
    for item in expanded:
        inputs = [each.model_copy(update={"from_subtask": first_number.get(each.from_subtask, each.from_subtask)})
                  if each.from_subtask is not None else each for each in item.inputs]
        renumbered.append(item.model_copy(update={"inputs": inputs}))
    return goals, SubTaskProposal(items=renumbered)


def _leaf_values_open(workflow, leaf: SubTask, *, no_agent: bool) -> bool:
    """Whether the bound *leaf* of a joined item has a missing or refused value (``expand_joined_parts``)."""
    if leaf.means.kind != MEANS_PLAIN:
        return False
    facts = open_values(rechecked(workflow, leaf), no_agent=no_agent)
    return facts is not None and bool(facts.missing or facts.invalid)


def refused_choice_message(workflow, edited: Proposal) -> Optional[str]:
    """Why *edited* (a proposal after a reply's edits) sets an input to a value outside the choices its command declares,
    or None when none does (fix-j9qk).

    Only an input the edits set is checked: a (name, value) the item already held under the same means is left alone, so
    an earlier draft is never refused here. A choice is a ``Literal`` or ``Enum`` value of the field of the means'
    ``Input`` (scalar fields only; compared by ``rules.allowed_member``: case, whitespace, underscores, hyphens and
    dashes are not significant). A means whose ``Input`` cannot be read, a from-scratch item,
    an input without a name, a ``from sub-task N`` input and a field with no declared choices are not checked.
    """
    from fastworkflow import ModuleType, RoutingRegistry
    from fastworkflow.parameters.rules import allowed_member
    folder = getattr(workflow, "folderpath", None)
    if not folder or not isinstance(edited, SubTaskProposal):
        return None
    for number, item in enumerate(edited.items, 1):
        if item.means.kind == MEANS_FROM_SCRATCH:
            continue
        before = getattr(item, "_before_item", None)
        held = {(each.name, each.value) for each in before.inputs} if before is not None and before.means == item.means else set()
        fresh = [each for each in item.inputs
                 if each.name and each.from_subtask is None and each.value is not None
                 and (each.name, each.value) not in held]
        if not fresh:
            continue
        try:
            params_class = RoutingRegistry.get_definition(folder).get_command_class(
                item.means.name, ModuleType.COMMAND_PARAMETERS_CLASS)
        except Exception:  # noqa: BLE001 - no readable Input: nothing to check against
            continue
        fields = getattr(params_class, "model_fields", None) or {}
        for each in fresh:
            info = fields.get(each.name)
            if info is None:
                continue
            try:
                allowed = _string_choices(info.annotation)
                value = str(each.value).strip()
                if allowed and allowed_member(tuple(allowed), value) is None:   # the one rule (bd fix-gl1b)
                    return (f"Step {number}: {each.name} must be one of {', '.join(allowed)}; "
                            f"{value!r} is not allowed.")
            except Exception:  # noqa: BLE001 - a check that cannot be made never fails a reply
                continue
    return None


def _string_choices(annotation: Any) -> list[str]:
    """The sorted declared choices of a scalar field, or [] (not checked) when it is a container, declares none, or
    declares any non-string choice (an int or bool ``Literal``, an ``Enum`` with non-string values)."""
    import enum
    from typing import get_args, get_origin

    if _is_container(annotation):
        return []
    raw: list[Any] = []

    def collect(each: Any) -> None:
        if isinstance(each, type) and issubclass(each, enum.Enum):
            raw.extend(member.value for member in each)
        elif get_origin(each) is Literal:
            raw.extend(get_args(each))
        else:
            for argument in get_args(each):
                collect(argument)

    collect(annotation)
    if not raw or not all(isinstance(value, str) for value in raw):
        return []
    return sorted(raw)


def _is_container(annotation: Any) -> bool:
    """Whether *annotation* is a list, tuple or set, alone or inside an ``Optional``/``Union``."""
    from typing import get_args, get_origin

    if get_origin(annotation) in (list, tuple, set, frozenset):
        return True
    return any(_is_container(argument) for argument in get_args(annotation)) and get_origin(annotation) is not Literal


def drafted_item(workflow, item: SubTask, sub_task: str, earlier: list[SubTask],
                 part: Optional[int] = None) -> SubTask:
    """*item* with its inputs drafted from *sub_task* for its means (``draft_inputs``), its check (``rechecked``), and the means it was drafted for (``drafted_means``). With no draft (drafting
    off, from scratch, a failed draft) the inputs are empty and the check reads no values."""
    from fastworkflow.intent import intent_loop

    check = ""
    missing: list[str] = []
    refused: list[str] = []
    screened: dict[str, str] = {}
    inputs: list[SubTaskInput] = []
    if item.means.kind == MEANS_FROM_SCRATCH:
        return item.model_copy(update={"check": check, "check_missing": missing, "check_screened": screened,
                                       "check_refused": refused, "check_notes": {}, "check_reasons": {}, "check_by": "",
                                       "check_suggestions": {}, "check_output_filled": [], "inputs": inputs,
                                       "refused_without_field": "", "drafted_means": ""})
    # The draft's checks run the command's validators on the record it will run on, as the "/" path's do. Its spans are
    # the part's (``fw.resolve.part``) while the turn is in its resolve stage.
    with intent_loop.on_owner_record(workflow, item.means.name), \
            tracing.part_span(tracing.current_host(), tracing.SPAN_RESOLVE_PART, part):
        drafted = draft_inputs(workflow, item, sub_task, earlier, part=part)
        if drafted is not None:
            inputs = list(drafted.inputs)
            # why a drafted value reads as missing (a pronoun, a word of the vocabulary): the question and the review
            # say it
            screened = {name: text for name, text in drafted.screened if name in drafted.missing}
    drafted_item_ = item.model_copy(update={
        "check": check, "check_missing": missing, "check_screened": screened, "check_refused": refused,
        "check_suggestions": {}, "inputs": inputs, "check_notes": dict(drafted.left_empty) if drafted is not None else {},
        "refused_without_field": drafted.refused_without_field if drafted is not None else "",
        "refused_values": dict(drafted.refused_values) if drafted is not None else {},
        "drafted_means": item.means.name if drafted is not None else ""})
    if drafted_item_.refused_without_field:
        # The draft's refusal names no field and the draft keeps none of the values it refused (``_partial_inputs``):
        # worked out again from the inputs it would read them as missing, and ask for values the draft did give.
        return drafted_item_
    # The facts of every bound step are worked out by the one check (``rechecked``, bd fix-tlny.2) from the inputs as
    # they stand: the review never says "Cannot run as shown" about a value
    # the item does not hold, and a validator's refusal names its field. No model call.
    return rechecked(workflow, drafted_item_)


#: ``FW_DRAFT_ARGUMENTS`` (on by default since fix-48np.1): the draft fills each sub-task's inputs from the shared
#: extractor, and a bound sub-task then runs with the inputs the review shows (``reviewed_values``). ``off`` (or 0,
#: false, no) leaves the inputs empty and the run as before fix-48np.
DRAFT_ARGUMENTS_ENV_VAR = "FW_DRAFT_ARGUMENTS"


def drafting_on() -> bool:
    """Whether ``FW_DRAFT_ARGUMENTS`` is on (the default): the draft fills inputs, and the run takes them as its
    arguments. Only ``off``, ``0``, ``false`` or ``no`` turns it off."""
    import fastworkflow

    value = fastworkflow.get_env_var(DRAFT_ARGUMENTS_ENV_VAR, default="on")
    return str(value if value is not None else "on").strip().lower() not in ("off", "0", "false", "no")


@dataclass(frozen=True)
class DraftedInputs:
    """A sub-task's drafted inputs (each ``drafted``), and why its values do not stand (None when they do)."""

    inputs: tuple[SubTaskInput, ...] = ()
    refusal: Optional[str] = None
    #: The required arguments the refusal says are simply missing (nothing refused), by name.
    missing: tuple[str, ...] = ()
    #: ``(name, "'it' is a pronoun, not a value")`` of the missing ones whose extracted value the screens refused.
    screened: tuple[tuple[str, str], ...] = ()
    #: The refusal when it names no argument (``SubTask.refused_without_field``).
    refused_without_field: str = ""
    #: The arguments the refusal says are refused (not missing), by name (``SubTask.check_refused``).
    refused: tuple[str, ...] = ()
    #: The duplicate rule's notes of the optional fields it left not given (field -> line, ``SubTask.check_notes``).
    left_empty: tuple[tuple[str, str], ...] = ()
    #: ``(name, value)`` of the drafted values the checks refused (``SubTask.refused_values``, bd fix-wsnf, fix-bu7d).
    refused_values: tuple[tuple[str, str], ...] = ()


def _input_text(value: Any) -> str:
    """An argument as an input's text, in the form ``check_arguments`` reads back (a bool true/false, a list as JSON)."""
    from enum import Enum

    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Enum):
        return str(value.value)
    if isinstance(value, (list, tuple)):
        return json.dumps([str(v) for v in value])
    return str(value)


def _producers(workflow, means: Means, earlier: list[SubTask]) -> dict[str, int]:
    """``{field: N}``: the fields of *means*'s ``Input`` whose declared producer (``from_command_output``, resolved as
    ``available_from``) an earlier sub-task N runs as its command; the latest N."""
    from fastworkflow import ModuleType, RoutingRegistry

    folder = workflow.folderpath
    params_class = RoutingRegistry.get_definition(folder).get_command_class(
        means.name, ModuleType.COMMAND_PARAMETERS_CLASS)
    if params_class is None:
        return {}
    def runs(item: SubTask) -> set[str]:
        if item.means.kind == MEANS_FROM_SCRATCH:
            return set()
        return {item.means.name, item.means.name.rpartition("/")[2]}

    out: dict[str, int] = {}
    for name, info in params_class.model_fields.items():
        extra = info.json_schema_extra if isinstance(info.json_schema_extra, dict) else {}
        producers = {str(ref).rpartition(".")[0] for ref in extra.get("available_from") or ()}
        producers |= {p.rpartition("/")[2] for p in producers}
        for number, item in enumerate(earlier, 1):
            if producers & runs(item):
                out[name] = number
    return out


def _given(info: Any, value: Any) -> bool:
    from pydantic_core import PydanticUndefined

    from fastworkflow.parameters.signatures import NOT_FOUND

    if value is None or (isinstance(value, str) and value.strip() in ("", NOT_FOUND, "None")):
        return False
    if isinstance(value, (list, tuple)) and not value:
        return False
    default = info.default
    return default is PydanticUndefined or default is None or value != default


def draft_inputs(workflow, item: SubTask, sub_task: str, earlier: list[SubTask],
                 part: Optional[int] = None) -> Optional[DraftedInputs]:
    """The inputs of *item*'s means drafted from *sub_task* (fix-48np, stage 1), or None when no draft was made.

    A field whose declared producer (``from_command_output``) an earlier sub-task runs is ``from sub-task N``, not extracted. The
    other values are the shared extractor's (``parameter_extraction.extract_arguments``: the extractor execution
    commands use, with its checks), each one the extractor gave and the checks kept that is not the field's default.
    Values that are still refused, or a required value that is still missing, give the refusal and no
    values. None when the switch is off (``FW_DRAFT_ARGUMENTS=off``; on
    by default) or the extraction fails: the draft is advisory and never fails the turn.
    """
    from fastworkflow._workflows.command_metadata_extraction.parameter_extraction import (
        extract_arguments, traced_extraction)

    if not drafting_on():
        return None
    try:
        from_earlier = _producers(workflow, item.means, earlier)
        # In ONE ``fw.parameters`` span, by the writer the CME's parameter stage uses, with the part's number.
        result = traced_extraction(item.means.name, lambda bag: extract_arguments(workflow, item.means.name, sub_task, bag),
                                   valid=lambda found: found.valid, part=part)
    except Exception as exc:  # noqa: BLE001 - the draft is advisory: no inputs, as before
        # A warning, not a silent pass: a failure here (a provider error, a test's no-model guard) stays visible.
        logger.warning("could not draft the inputs of %s (%s: %s); the draft shows none",
                       item.means.name, type(exc).__name__, exc)
        return None
    inputs = [SubTaskInput(name=name, from_subtask=number, drafted=True) for name, number in from_earlier.items()]
    if result.params is None:
        return DraftedInputs(inputs=tuple(inputs))
    covered = bool(result.missing) and set(result.missing) <= set(from_earlier) and not result.extraction.invalid
    fields = type(result.params).model_fields
    # a marked value a validator rewrote is drafted as the checks accepted it: the later checks read it (the values
    # question's, the run's), and the run's validators rewrite it again
    values = {name: result.unvalidated.get(name, getattr(result.params, name, None)) for name in fields}
    left_empty = dict(result.left_empty)
    if not result.valid and not covered:
        kept, refusal, missing, by_validator = _partial_inputs(
            workflow, item, sub_task, values, fields, from_earlier, result.refusal,
            result.missing if not result.extraction.invalid else (),
            tuple(name for name, _ in result.extraction.invalid))
        # A drafted value a validator of the command refused is held apart from the inputs (bd fix-bu7d): the review
        # shows it with the refusal (``rechecked``) and it never runs. A value only a guard refused (not written in the
        # request, ...) is held too, as bd fix-wsnf has it.
        refused_values = tuple(
            (name, _input_text(values.get(name))) for name, _ in result.extraction.invalid
            if (name in by_validator or item.means.kind == MEANS_PLAIN)
            and name in fields and _given(fields[name], values.get(name)))
        return DraftedInputs(inputs=tuple(inputs + kept), refusal=refusal, missing=missing,
                             refused_values=refused_values,
                             screened=tuple(result.extraction.screened),
                             left_empty=tuple(result.left_empty.items()),
                             refused=tuple(name for name, _ in result.extraction.invalid)
                             if refusal and not missing else (),
                             refused_without_field=(refusal or "") if not result.extraction.names else "")
    for name, info in fields.items():
        value = values.get(name)
        if name in from_earlier or not _given(info, value):
            continue
        inputs.append(SubTaskInput(name=name, value=_input_text(value), drafted=True))
    return DraftedInputs(inputs=tuple(inputs), left_empty=tuple(left_empty.items()))


def _partial_inputs(workflow, item: SubTask, sub_task: str, values: dict, fields, from_earlier: dict,
                    refusal: Optional[str], missing: Sequence[str] = (),
                    invalid: Sequence[str] = ()) -> tuple[list[SubTaskInput], Optional[str], tuple, tuple]:
    """The inputs of a bound means whose draft is refused, the refusal, the required arguments that are simply missing
    (*missing*: the extractor's, when it found only those), for the review line, and the names of *invalid* (the fields
    the extraction refused) that a VALIDATOR of the command's ``Input`` refused (bd fix-bu7d).

    Who refused is read from the guards, never from a message: the guards run again on *values* (no model call,
    ``command_arguments.argument_gaps`` on the execution command stated as one,
    ``checked_command``); a refused name they do not report was refused by a validator, and so is one they report as the
    validators' own refusal on a tie (``Extraction.reason``).

    The values the checks stand behind are kept (the review shows them, and the run uses them); the missing or refused
    ones are left out and named in the refusal. A guard's or a validator's refusal of one field keeps the other values. A refusal that names no
    argument (a rule of the command) keeps no value, as before."""
    from fastworkflow.parameters import command_arguments

    none = [], refusal, tuple(missing), ()
    try:
        command = checked_command(workflow, item)
        if command is None:
            return none
        raw = {p.name: command_arguments._given_or_none(values.get(p.name)) for p in command.params}
        gaps = command_arguments.argument_gaps(command, raw, sub_task, workflow=workflow)
    except Exception as exc:  # noqa: BLE001 - the draft is advisory
        logger.warning("could not tell which arguments of %s are still missing (%s: %s)", item.means.name,
                       type(exc).__name__, exc)
        return none
    theirs = {name for name, _ in gaps.invalid} if gaps.reason else set()
    by_validator = tuple(name for name in invalid if name in theirs or name not in gaps.names)
    if not (gaps.names or by_validator):
        return [], refusal, tuple(missing), by_validator
    # the values the checks stand behind, as the valid draft keeps them: a default is not a drafted value (``_given``)
    kept = [SubTaskInput(name=name, value=_input_text(value), drafted=True)
            for name, value in gaps.values.items()
            if name in fields and name not in from_earlier and name not in by_validator
            and _given(fields[name], value)]
    only_missing = bool(gaps.missing) and not gaps.invalid
    if only_missing:
        refusal = "missing required argument " + ", ".join(gaps.missing)
    return kept, refusal, tuple(gaps.missing) if only_missing else tuple(missing), by_validator


def accepted_subtask_proposal(workflow) -> Optional[SubTaskProposal]:
    """The sub-task proposal the user accepted in the turn's review, read from the session's review store, or None.

    The hand-off hook (fix-3rsq.plan-review.2.9): the accepted record is CONFIRMED and was opened in the current turn.
    The gate also keeps it on the context as ``_turn_subtask_plan`` (the draft for a turn that was not reviewed).
    """
    from fastworkflow.review import approval_binding, review_engine

    store = approval_binding.store_for(workflow)
    if store is None:
        return None
    for record in reversed(store.records):
        if (record.command == "review_subtasks" and record.state == review_engine.CONFIRMED
                and record.created_turn == store.turn_seq):
            proposal = review_engine.proposal_of(record)
            return proposal if isinstance(proposal, SubTaskProposal) else None
    return None


def redraft_for_look_up(workflow, item: SubTask, earlier: list[SubTask], *, part: Optional[int] = None) -> SubTask:
    """Goal-preserving re-draft for ``look_up`` (fix-kk46.3): write commands re-match with writes excluded; read-only
    commands keep the means and re-draft inputs from the goal. *part* is the step's number, put on the decision's and the
    draft's spans."""
    from fastworkflow.core.command_writes import write_commands

    writes = write_commands(workflow.folderpath)
    if item.means.kind != MEANS_FROM_SCRATCH and item.means.name in writes:
        built = decided_item(workflow, item.goal, exclude=set(writes), part=part)
        new_means = built.means
        if new_means.kind == MEANS_FROM_SCRATCH:
            return item.model_copy(update={"means": new_means, "inputs": [], "drafted_means": "", "check": "", "check_missing": [],
                                                         "check_screened": {}, "check_refused": [], "check_notes": {},
                                                         "check_reasons": {}, "check_by": "",
                                                         "check_suggestions": {}, "check_output_filled": [],
                                                         "refused_without_field": ""})
        item = item.model_copy(update={"means": new_means})
        return drafted_item(workflow, item, item.goal, earlier, part=part)
    return drafted_item(workflow, item, item.goal, earlier, part=part)


# ----------------------------------------------------------------------
# The free-text reader (fix-3rsq.plan-review.2.7): one model call turns the user's words into typed edits
# ----------------------------------------------------------------------


class ProposedEdit(BaseModel):
    """One edit the reader reads from the reply, numbered as the proposal is shown.

    ``change`` sets ``field`` (goal, outcome, inputs or means) to ``value``; ``drop`` removes ``index``; ``add``
    inserts a sub-task with goal ``value`` after ``after`` (0: first); ``merge`` joins ``indexes`` into one with goal
    ``value``; ``split`` cuts ``index`` into one sub-task per ``parts`` goal.
    """

    model_config = ConfigDict(extra="forbid")
    op: Literal["change", "drop", "add", "merge", "split"]
    index: Optional[int] = None
    indexes: list[int] = Field(default_factory=list)
    after: Optional[int] = None
    field: str = ""
    value: str = ""
    parts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _normalize_llm_output(self) -> "ProposedEdit":
        if self.index == 0:
            self.index = None
        if (self.index is None and self.op in ("change", "drop", "split")
                and len(self.indexes) == 1 and self.indexes[0] >= 1):
            self.index = self.indexes[0]
        if self.op == "merge" and 0 in self.indexes:
            self.indexes = [each + 1 for each in self.indexes]
        if self.op == "add" and not self.value.strip() and self.parts:
            self.value = self.parts[0].strip()
        return self


class InvalidReadEdit(EditParseError):
    """An edit the reader read that names no field, an input its step does not have, or no goal or parts: a reading that
    cannot be applied as written, which the reader is asked to read again once (``model_edit_reader``)."""


class UnknownMeansEdit(EditRefused):
    """An edit the reader read whose means names no command a step can be bound to (``_known_means``): read again once
    like an ``InvalidReadEdit`` (``model_edit_reader``), and when still wrong the user is told which name is not a
    command and what the commands are, as a step number out of range is (bd fix-ftdl.11)."""


class PendingItemSlot(EditRefused):
    """Edits parsed from free text that need an item index on a multi-item proposal."""

    def __init__(self, message: str, proposed: list[ProposedEdit]):
        super().__init__(message)
        self.proposed = list(proposed)


class ReadSubTaskEdits(dspy.Signature):
    """You receive a numbered list of drafted sub-tasks (the proposal) and the user's reply about it. Read the reply as a list of edits to that list. The edits must make exactly the changes the reply asks for, and nothing more: a wrong or extra edit is worse than a missing one, so when in doubt give fewer edits.

    The proposal lines look like this:
      N. <goal> (inputs: a=1, b=2 | none; means: <command> | from_scratch); desired outcome: <text | not stated> [check: missing required argument c, d]
    - "inputs" are the values the step's command has now.
    - "[check: missing required argument c, d]" names values the command needs and does not have yet. A reply often gives values for exactly these names; set them as inputs.
    - The input names a step can take are the names in its inputs and in its [check: ...] list.

    Each edit has: op, index, indexes, after, field, value, parts. op is one of change, drop, add, merge, split.
    - change: index=N; field is one of inputs, means, outcome, goal.
    - drop: index=N.
    - add: after=<the step number to insert after> (0 inserts before step 1), and value = one plain goal sentence in the user's words. Number positions by the proposal as shown; the framework shifts them itself, so "add a step before step 1 and one after it" is one add with after=0 and one with after=1. The value is only the goal sentence: never a step number, "(inputs: ...)", "means:" or "desired outcome:".
    - merge: indexes = every step merged, value = the merged goal (when two sub-tasks are really one record or one job).
    - split: index = the step, parts = one full goal sentence per part, never short placeholders (when the user asks for one step per person or item named, or to replace a step with an explicit list).

    Input edits (the most common case):
    1. One change edit per input the reply changes or gives: field='inputs', value='<input_name>=<value>'.
    2. <input_name> is a bare name from the step's inputs or [check: ...] list. Never prefix it ('inputs.<input_name>=<value>' and 'step1.<input_name>=<value>' are refused), and never give a name with no value.
    3. Never put several inputs in one value, and never use JSON or a dict. Do not add quote characters around the value.
    4. To clear a wrong drafted input, use value='<input_name>=none'.
    5. Text the user wrapped in single or double quotes is one literal value: copy it whole and verbatim, without the quote marks, and never split it on "and" or commas or shorten it.
    6. When the reply gives values for a step's inputs, explicitly or implicitly, the edits for that step are input edits only: do not rewrite its goal, do not drop and re-add it, and do not change its means.
    7. Edit only the inputs whose value the reply changes or newly gives. An input that already has the value the reply mentions gets no edit. Example: on a step whose inputs are name=X and kind=<kind A>, the reply "X is a <kind B>, not a <kind A>" is the one edit kind=<kind B>.
    8. Read values given in prose as the input they fill:
       - "the name is 'X'", "the <kind> named 'X'", "look up the <kind> 'X'" -> the input that holds the record's name = X
       - "X is a <kind>", "X, a <kind>", "the <kind> X", "X is a <kind>, not a <other kind>" -> the input that holds the record's kind = <kind> (singular, lower case)
       - "what I want is its <description>", "I want to know <description>" -> the input that says what to report = the identifier for <description>
       - "Step N should be NAME as the KIND" -> both inputs on step N, unless one already has that value
       Example: on a step missing name and kind, "The record is 'X', which is a <kind>" is two edits: name=X and kind=<kind>.
    9. Set every input the reply clearly gives, also one its [check: ...] list does not name, and no input the reply does not mention.

    Inputs that select a choice (a kind, a type, a field to report) take one short lower-case identifier, with underscores between words. When the user describes the choice in prose, give the one identifier for the concept they name first or most centrally ("the date it is due" -> due_date, "copies" -> copy). Never give the input's own name as its value, and never a whole sentence.

    Change a step's means to from_scratch only when the user says the agent should work it out, to uncheck or not use its command, or that its command is wrong without naming another command or a corrected value. from_scratch removes the step's inputs, so give no inputs edit for that step.

    When the reply says a step acts on the wrong kind of record ("No, not the <record> itself: I want its <related records>, as you first had it"), it corrects an input value, usually the input that holds the record's kind or the kind of related record: give a change edit setting that input to the singular kind wanted, and keep the other inputs and the means. A leading "no", "still wrong" or a complaint about the result does not mean from_scratch, and does not mean the step should be added again.

    If you are asked again with the reason your edits cannot be applied, fix only that reason and give the same kind of edit again: "Step N has no input 'x'. Its inputs are: ..." means you misnamed the input, so give the same change with a name from that list (never switch to add, drop or goal edits for this reason); a reason that lists the allowed values means you should pick from that list the value that matches the user's words, and give only that input.

    "yes, but also ...", "not just X, I want ...", and "a drafted input is wrong or unknown, use your best judgment" ask for a change, add or merge edit, never an empty list. When the user asks for new steps ("add a step before step N that ..."), give one add per step asked for, with plain goal sentences in the user's words, and do not change the existing step. A reply that asks for no change ("yes", "looks good", "run it") gives an empty list.

    In order: if the reply gives input values, explicitly or implicitly, edit those inputs only, one edit per input whose value changes; otherwise, if it asks for steps added, removed, merged or split, or a new goal or outcome, give those edits; otherwise give no edit.
    """

    proposal: str = dspy.InputField(desc="the sub-tasks as shown to the user, numbered from 1")
    reply: str = dspy.InputField(desc="the user's reply, in their own words")
    edits: list[ProposedEdit] = dspy.OutputField(desc="the edits the reply asks for, in order; empty when it asks for none")


#: The reader once more, when the edits it read cannot be applied (``model_edit_reader``): the same instructions and
#: inputs, and the edits it gave with why they cannot be applied.
RepairSubTaskEdits = ReadSubTaskEdits.append(
    "refused", dspy.InputField(desc="the edits you read from this reply before, and why they cannot be applied; read "
                                    "the reply again and give edits that can be"), type_=str)


def _resolve_proposed_item(proposal: Proposal, index: Optional[int]) -> int:
    count = len(proposal.items)
    if index is None:
        if count == 1:
            return 1
        raise EditRefused(f"Which of the {count} steps do you mean?")
    return index


_MODEL_LINE_SUFFIX = re.compile(
    r"^\s*(?:(?:\d+)\.\s+)?(?P<goal>.*?)\s*"
    r"\(\s*inputs:\s*(?P<inputs>[^;)]*?)\s*;\s*means:\s*(?P<means>[^)]*?)\s*\)"
    r"(?:\s*;\s*desired outcome:\s*(?P<outcome>.*?))?(?:\s*\[check:.*\])?\s*$",
    re.I | re.S,
)


def _strip_leading_step_number(goal: str) -> str:
    return re.sub(r"^\s*\d+\.\s+", "", (goal or "").strip()).strip()


def _clean_goal_value(text: str) -> tuple[str, list[str], Optional[str], Optional[str]]:
    """Strip a copied ``model_rendering()`` line down to the goal phrase only."""
    raw = (text or "").strip()
    match = _MODEL_LINE_SUFFIX.match(raw)
    if match:
        goal = _strip_leading_step_number(match.group("goal"))
        inputs_raw = match.group("inputs") or ""
        inputs_parts = [piece.strip() for piece in inputs_raw.split(",") if piece.strip()]
        means = (match.group("means") or "").strip() or None
        outcome = (match.group("outcome") or "").strip() or None
        return goal, inputs_parts, means, outcome
    return _strip_leading_step_number(raw), [], None, None


_FUNCTION_CALL_EDIT = re.compile(
    r"^(?P<cmd>[A-Za-z_/]\w*)\s*\((?P<args>.+)\)\s*$",
    re.DOTALL,
)
_FUNCTION_CALL_ARG = re.compile(
    r"(\w+)\s*=\s*(?:'([^']*)'|\"([^\"]*)\"|([^,\s)]+))",
)


def _parse_function_call_args(args: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for match in _FUNCTION_CALL_ARG.finditer(args):
        value = match.group(2) or match.group(3) or match.group(4) or ""
        pairs.append((match.group(1), value.strip()))
    return pairs


def _split_function_call_edit(edit: ProposedEdit) -> list[ProposedEdit]:
    field = (edit.field or "").strip().lower()
    if edit.op != "change" or field not in ("goal", "means", "inputs"):
        return [edit]
    value = (edit.value or "").strip()
    match = _FUNCTION_CALL_EDIT.match(value)
    if not match:
        return [edit]
    pairs = _parse_function_call_args(match.group("args"))
    if not pairs:
        return [edit]
    inputs_value = ", ".join(f"{key}={val}" for key, val in pairs)
    return [edit.model_copy(update={"field": "inputs", "value": inputs_value})]


def _clean_proposed_edit(edit: ProposedEdit) -> ProposedEdit:
    field = (edit.field or "").strip().lower()
    if edit.op == "change" and field == "goal" and edit.value.strip():
        return edit.model_copy(update={"value": _clean_goal_value(edit.value)[0]})
    if edit.op == "add" and edit.value.strip() and (means := _clean_goal_value(edit.value)[2]):
        _known_means(means)     # an added step whose means names no command is a failed edit, never an ad hoc step
    if edit.op in ("add", "merge") and edit.value.strip():
        return edit.model_copy(update={"value": _clean_goal_value(edit.value)[0]})
    if edit.op == "split" and edit.parts:
        cleaned = [_clean_goal_value(part)[0] for part in edit.parts if (part or "").strip()]
        if cleaned:
            return edit.model_copy(update={"parts": cleaned})
    return edit


_STEP_FINE_CLAUSE = re.compile(
    r"\bsteps?\s+\d+(?:\s*(?:and|to|through|[-–—])\s*\d+)?\s+(?:look|are|is)\s+(?:fine|good|ok|okay|right)\b",
    re.I,
)
_CLAUSE_SPLIT = re.compile(r"(?:[.;!\n]|\s+[—–-]\s+)")
_READER_DROP_CUE = re.compile(r"\b(?:drop|remove|delete|skip|omit)\b", re.I)


def _reply_clauses(reply_text: str) -> list[str]:
    cleaned = _STEP_FINE_CLAUSE.sub("", reply_text or "")
    parts = [piece.strip() for piece in _CLAUSE_SPLIT.split(cleaned) if piece.strip()]
    return parts if parts else ([cleaned.strip()] if cleaned.strip() else [])


def _extract_step_numbers(segment: str, count: int) -> list[int]:
    from fastworkflow._workflows.plan_metadata_extraction import _item_validation

    return _item_validation.extract_step_numbers(segment, count)


def _clause_edit_overlap(clause: str, edit: ProposedEdit) -> bool:
    words = {word for word in re.findall(r"[a-z0-9]+", clause.lower()) if len(word) > 2}
    blob = f"{edit.field} {edit.value}".lower()
    edit_words = {word for word in re.findall(r"[a-z0-9]+", blob) if len(word) > 2}
    return bool(words & edit_words)


def _explicit_drop_in_reply(reply_text: Optional[str], step: int, count: int) -> bool:
    if not reply_text:
        return False
    for clause in _reply_clauses(reply_text):
        if _READER_DROP_CUE.search(clause) and step in _extract_step_numbers(clause, count):
            return True
    return False


def _expand_edit_to_steps(edit: ProposedEdit, steps: list[int]) -> list[ProposedEdit]:
    if not steps:
        return [edit]
    return [edit.model_copy(update={"index": step, "indexes": []}) for step in steps]


def _infer_missing_indexes_from_reply(
    proposal: Proposal,
    proposed: list[ProposedEdit],
    reply_text: Optional[str],
) -> list[ProposedEdit]:
    if not reply_text:
        return proposed
    count = len(proposal.items)
    if count <= 1:
        return proposed
    if not any(edit.op in ("change", "drop", "split") and edit.index is None for edit in proposed):
        return proposed

    clauses = _reply_clauses(reply_text)
    drop_steps: set[int] = set()
    expanded: list[ProposedEdit] = []

    for edit in proposed:
        if edit.index is not None:
            expanded.append(edit)
            continue
        if edit.op == "drop":
            steps: list[int] = list(removal_reading(reply_text, count).remove)
            for clause in clauses if not steps else ():
                if _READER_DROP_CUE.search(clause):
                    steps.extend(step for step in _extract_step_numbers(clause, count)
                                 if step not in removal_reading(clause, count).keep)
            if not steps and edit.indexes:
                steps = [idx for idx in edit.indexes if 1 <= idx <= count]
            steps = [step for step in dict.fromkeys(steps)]
            if steps:
                drop_steps.update(steps)
                expanded.extend(_expand_edit_to_steps(edit, steps))
            else:
                expanded.append(edit)
            continue
        expanded.append(edit)

    pending_changes = [edit for edit in expanded if edit.op == "change" and edit.index is None]
    resolved_changes: list[ProposedEdit] = []
    for edit in pending_changes:
        matched_steps: list[int] = []
        for clause in clauses:
            if _READER_DROP_CUE.search(clause):
                continue
            clause_steps = _extract_step_numbers(clause, count)
            if clause_steps and _clause_edit_overlap(clause, edit):
                matched_steps = clause_steps
                break
        if not matched_steps:
            for clause in clauses:
                if _READER_DROP_CUE.search(clause):
                    continue
                clause_steps = [
                    step for step in _extract_step_numbers(clause, count) if step not in drop_steps
                ]
                if clause_steps:
                    matched_steps = clause_steps
        matched_steps = [step for step in dict.fromkeys(matched_steps) if step not in drop_steps]
        if matched_steps:
            resolved_changes.extend(_expand_edit_to_steps(edit, matched_steps))
        else:
            resolved_changes.append(edit)

    result = [
        edit for edit in expanded
        if not (edit.op == "change" and edit.index is None)
    ] + resolved_changes
    for edit in expanded:
        if edit.op != "split" or edit.index is not None:
            continue
        nums = [
            step for step in dict.fromkeys(_extract_step_numbers(reply_text, count))
            if step not in drop_steps
        ]
        if len(nums) == 1:
            result.append(edit.model_copy(update={"index": nums[0], "indexes": []}))
        elif len(nums) > 1:
            result.extend(_expand_edit_to_steps(edit, nums))
        else:
            result.append(edit)
    return result


def _dedupe_proposed_edits(proposed: list[ProposedEdit]) -> list[ProposedEdit]:
    seen: set[tuple] = set()
    kept: list[ProposedEdit] = []
    for edit in proposed:
        if edit.op == "change":
            field = (edit.field or "").strip().lower()
            key = (edit.index, field, edit.value)
            if key in seen:
                continue
            seen.add(key)
        kept.append(edit)
    return kept


def _dedupe_engine_edits(
    edits: list,
    *,
    reply_text: Optional[str] = None,
    proposal: Optional[Proposal] = None,
) -> list:
    from collections import defaultdict

    count = len(proposal.items) if proposal is not None else 0
    drop_by_index: dict[int, Drop] = {}
    split_indexes: set[int] = set()
    merge_indexes: set[int] = set()
    changes: list[Change] = []
    others: list = []

    for edit in edits:
        if isinstance(edit, Drop):
            drop_by_index[edit.index] = edit
        elif isinstance(edit, Split):
            split_indexes.add(edit.index)
            others.append(edit)
        elif isinstance(edit, Merge):
            merge_indexes.update(edit.indexes)
            others.append(edit)
        elif isinstance(edit, Change):
            if _is_clearing_change(edit):
                others.append(edit)
            else:
                changes.append(edit)
        else:
            others.append(edit)

    # A merge of items that the same reply also drops ('make it a single step and drop the second step'): the dropped
    # member is already joined into the first by the merge, so the merge keeps the others, and a merge left with one
    # item is a change of that item's goal. Without this the engine refuses it: 'Item 2 is named by more than one edit'.
    if drop_by_index and merge_indexes & set(drop_by_index):
        rewritten: list = []
        for edit in others:
            if isinstance(edit, Merge) and set(edit.indexes) & set(drop_by_index) and min(edit.indexes) not in drop_by_index:
                rest = [index for index in edit.indexes if index not in drop_by_index]
                if len(rest) >= 2:
                    rewritten.append(edit.model_copy(update={"indexes": rest}))
                elif edit.values.get("goal"):
                    changes.append(Change(index=rest[0], field="goal", value=edit.values["goal"]))
                continue
            rewritten.append(edit)
        others = rewritten
        merge_indexes = {index for edit in others if isinstance(edit, Merge) for index in edit.indexes}

    whole_indexes = split_indexes | merge_indexes
    skip_drop: set[int] = set()
    skip_change: set[int] = set()
    for index in set(drop_by_index) & {change.index for change in changes}:
        if _explicit_drop_in_reply(reply_text, index, count):
            skip_change.add(index)
        else:
            skip_drop.add(index)
    skip_change |= whole_indexes

    surviving_changes: list[Change] = [
        change for change in changes
        if change.index not in skip_change
    ]
    surviving_drops = [
        drop for index, drop in drop_by_index.items()
        if index not in skip_drop
    ]

    by_index_field: dict[tuple[int, str], list[Change]] = defaultdict(list)
    for change in surviving_changes:
        by_index_field[(change.index, change.field)].append(change)

    merged_changes: list[Change] = []
    for (index, field), field_edits in by_index_field.items():
        if field == "inputs":
            merged_inputs: list[SubTaskInput] = []
            cleared: dict[str, None] = {}
            for field_edit in field_edits:
                merged_inputs = merge_subtask_input_edit(merged_inputs, field_edit.value)
                for part in _input_edit_parts((field_edit.value or "").strip()):
                    piece = SubTaskInput.from_text(part)
                    if piece.name and piece.from_subtask is None:
                        if _clears(piece.value):
                            cleared[piece.name] = None
                        else:
                            cleared.pop(piece.name, None)
            # A clear inside a packed edit (``kind=member, linked_name=``) merged from nothing would leave no trace: it
            # is kept as ``name=none``, unless a later piece sets that input again (bd fix-9cip).
            joined = ", ".join([*(item.render() for item in merged_inputs), *(f"{name}=none" for name in cleared)])
            there = list(proposal.items[index - 1].inputs) if proposal is not None and 1 <= index <= count else []
            if dropped_input_part(there, joined) and not any(dropped_input_part(there, each.value) for each in field_edits):
                # Each edit holds one input, but written back as one text a part named like a step field would be
                # dropped: keep the edits as written, one input each (fix-j6xa). A packed edit is read as before.
                merged_changes.extend(field_edits)
            else:
                merged_changes.append(Change(index=index, field="inputs", value=joined))
        else:
            merged_changes.append(field_edits[-1])

    # An input cleared on an item the reply drops, splits or merges away is moot (and the engine would refuse the item as
    # named twice); an input cleared and also set by the same reply is set (the set is what the user wrote).
    gone_items = {drop.index for drop in surviving_drops} | whole_indexes
    set_keys = {
        (change.index, key)
        for change in merged_changes if change.field == "inputs" and not _is_clearing_change(change)
        for key in (_input_edit_part_key(part) for part in _input_edit_parts((change.value or "").strip())) if key}
    others = [
        edit for edit in others
        if not (isinstance(edit, Change) and _is_clearing_change(edit)
                and (edit.index in gone_items
                     or (edit.index, _input_edit_part_key(_input_edit_parts((edit.value or "").strip())[0])) in set_keys))]
    return others + surviving_drops + merged_changes


def _normalize_reader_edits(
    proposal: Proposal,
    proposed: list[ProposedEdit],
    *,
    reply_text: Optional[str] = None,
) -> list[ProposedEdit]:
    count = len(proposal.items)
    normalized: list[ProposedEdit] = []
    for edit in proposed:
        if (
            edit.op == "merge"
            and isinstance(proposal, SubTaskProposal)
            and len(edit.indexes) == 2
            and reply_text
            and re.search(r"\b(?:swap|switch|reorder)\b", reply_text, re.I)
            and not re.search(r"\b(?:merge|combine|join|drop|remove|delete|skip|omit)\b", reply_text, re.I)
        ):
            idx_a, idx_b = edit.indexes[0], edit.indexes[1]
            if 1 <= idx_a <= count and 1 <= idx_b <= count and idx_a != idx_b:
                for src_idx, dst_idx in ((idx_a, idx_b), (idx_b, idx_a)):
                    src_item = proposal.items[src_idx - 1]
                    normalized.append(ProposedEdit(op="change", index=dst_idx, field="goal", value=src_item.goal))
                    normalized.append(
                        ProposedEdit(op="change", index=dst_idx, field="means", value=src_item.means.render())
                    )
                    normalized.append(
                        ProposedEdit(
                            op="change",
                            index=dst_idx,
                            field="inputs",
                            value=", ".join(inp.render() for inp in src_item.inputs) or "none",
                        )
                    )
                continue
        if edit.op == "merge" and (count < 2 or len(set(edit.indexes)) < 2):
            if edit.value.strip() and count == 1:
                normalized.append(
                    _clean_proposed_edit(
                        ProposedEdit(
                            op="change",
                            index=1,
                            field="goal",
                            value=_clean_goal_value(edit.value.strip())[0],
                        )
                    )
                )
            continue
        if edit.op in ("change", "drop", "split") and edit.index is None and len(edit.indexes) >= 2:
            for idx in edit.indexes:
                if 1 <= idx <= count:
                    normalized.append(
                        _clean_proposed_edit(edit.model_copy(update={"index": idx, "indexes": []}))
                    )
            continue
        if edit.op == "drop" and count == 1 and len(proposed) == 1:
            raise EditParseError("I could not read that as an edit.")
        if edit.op == "add" and len([part for part in edit.parts if (part or "").strip()]) >= 2:
            # An add carrying two or more goals in its parts is that many steps, added in order at the same place
            # (bd fix-4cft): its value is then often the whole reply or a copied line, never one of the steps.
            for part in (part for part in edit.parts if (part or "").strip()):
                normalized.append(_clean_proposed_edit(edit.model_copy(update={"value": part.strip(), "parts": []})))
            continue
        for piece in _split_function_call_edit(_clean_proposed_edit(edit)):
            normalized.append(piece)
    if not normalized:
        raise EditParseError("I could not read that as an edit.")
    return normalized


def _token_overlap(left: str, right: str) -> int:
    left_tokens = set(re.findall(r"[a-z0-9]+", (left or "").lower()))
    right_tokens = set(re.findall(r"[a-z0-9]+", (right or "").lower()))
    return len(left_tokens & right_tokens)


def _is_truncated_match(partial: str, full: str) -> bool:
    if not partial or partial.lower() == full.lower():
        return False
    if partial.lower() in full.lower():
        return True
    return _token_overlap(partial, full) >= 2


def _best_quoted_match(value: str, quoted: list[str]) -> Optional[str]:
    for name in quoted:
        if value.lower() == name.lower():
            return name
        if _is_truncated_match(value, name):
            return name
    return None


def _repair_change_inputs_value(value: str, quoted: list[str], reply_text: str = "") -> str:
    parts = _split_input_assignments(value)
    if len(parts) <= 1:
        # ``name=Kline`` with the reply quoting 'Kline and Sons Ltd': the value is compared with the quoted names, not the
        # whole ``name=value`` text.
        name, equals, rest = value.partition("=")
        match = _best_quoted_match(_strip_outer_quotes(rest if equals else value), quoted)
        if match and equals and not _said_literally(_strip_outer_quotes(rest), reply_text, quoted):
            return f"{name.strip()}={match}"
        return value
    repaired: list[str] = []
    for part in parts:
        inp = SubTaskInput.from_text(part)
        if inp.name and inp.value:
            match = _best_quoted_match(inp.value, quoted)
            if match and not _said_literally(inp.value, reply_text, quoted):
                inp = inp.model_copy(update={"value": match})
            repaired.append(inp.render())
        else:
            repaired.append(part)
    return ", ".join(repaired)


_WORD_EDGE = ",.;:?!()[]'\""


def _norm_word(word: str) -> str:
    return word.strip(_WORD_EDGE).lower()


def _repair_goal_value(value: str, quoted: list[str]) -> str:
    """Complete a name the reader cut short in a goal: the words of *value* that are a run of the quoted name (not all of
    it) are replaced by the whole name. Only that run is replaced: the rest of the sentence stays, so a goal that shares
    two words with a name is not overwritten by the name."""
    result = value
    for name in sorted(quoted, key=len, reverse=True):
        if name in result:
            continue
        name_words = [_norm_word(word) for word in name.split()]
        if len(name_words) < 2:
            continue
        words = list(re.finditer(r"\S+", result))
        best: Optional[tuple[int, int]] = None
        for start in range(len(words)):
            for end in range(len(words), start, -1):
                run = [_norm_word(match.group(0)) for match in words[start:end]]
                if len(run) >= len(name_words) or not all(run):
                    continue
                if len(run) < 2 and len(words) > 1:
                    continue
                if any(run == name_words[at:at + len(run)] for at in range(len(name_words) - len(run) + 1)):
                    if best is None or end - start > best[1] - best[0]:
                        best = (start, end)
                    break
        if best is not None:
            first, last = words[best[0]], words[best[1] - 1]
            tail = last.group(0)[len(last.group(0).rstrip(_WORD_EDGE)):]
            result = result[:first.start()] + name + tail + result[last.end():]
    return result


def _clause_containing_quote(reply_text: str, quoted_name: str) -> str:
    for clause in _reply_clauses(reply_text):
        if quoted_name in clause or quoted_name.lower() in clause.lower():
            return clause
    return reply_text


def _infer_kind_from_clause(clause: str, item: "SubTask") -> Optional[tuple[str, str]]:
    """``(input name, value)`` when the clause names exactly one value of one enum input that *item*'s bound command
    declares (and the item carries); None when the workflow declares no such input or the
    clause is not decisive."""
    if item.means.kind != MEANS_PLAIN:
        return None
    present = {inp.name for inp in item.inputs}
    lowered = clause.lower()
    found = [(p.name, value) for p in declared_params(item.means.name) if p.type == "enum" and p.name in present
             for value in p.values if re.search(rf"(?<![a-z0-9_]){re.escape(value.lower())}(?![a-z0-9_])", lowered)]
    return found[0] if len(found) == 1 else None


def _quoted_already_in_edits(edits: list, quoted_name: str) -> bool:
    for edit in edits:
        if not isinstance(edit, Change) or edit.field != "inputs":
            continue
        for part in _split_input_assignments(edit.value):
            inp = SubTaskInput.from_text(part)
            if inp.value and (inp.value.lower() == quoted_name.lower()
                              or quoted_name.lower() in inp.value.lower()):
                return True
    return False


def _target_index_for_quoted(
    proposal: SubTaskProposal,
    reply_text: str,
    quoted_name: str,
    dropped_indexes: set[int],
) -> Optional[int]:
    clause = _clause_containing_quote(reply_text, quoted_name)
    steps = [
        step for step in _extract_step_numbers(clause, len(proposal.items))
        if step not in dropped_indexes
    ]
    if len(steps) == 1:
        return steps[0]
    surviving = [
        index for index in range(1, len(proposal.items) + 1) if index not in dropped_indexes
    ]
    if len(surviving) == 1:
        return surviving[0]
    for index, item in enumerate(proposal.items, 1):
        if index in dropped_indexes:
            continue
        for inp in item.inputs:
            if inp.name in entity_input_names() and inp.value and inp.value.lower() in quoted_name.lower():
                return index
    return None


def _primary_entity_key(item: SubTask) -> Optional[str]:
    entity = entity_input_names()
    names = [inp.name for inp in item.inputs if inp.name in entity]
    return names[0] if names else None


_PART_OF_NAME = re.compile(r"\bpart\s+of\b", re.I)


def _inputs_declaring(item: SubTask, text: str) -> dict[str, str]:
    """``{input name: member}`` for each input of *item*'s bound command whose declared choices hold *text*
    (``rules.allowed_member``, the member in its declared spelling); {} for an ad hoc step or one whose ``Input`` cannot
    be read."""
    from fastworkflow import ModuleType, RoutingRegistry
    from fastworkflow.parameters.rules import allowed_member

    folder = _folder_var.get()
    if not folder or item.means.kind != MEANS_PLAIN:
        return {}
    try:
        fields = getattr(RoutingRegistry.get_definition(folder).get_command_class(
            item.means.name, ModuleType.COMMAND_PARAMETERS_CLASS), "model_fields", None) or {}
    except Exception:  # noqa: BLE001 - no readable Input: no declared choices
        return {}
    found: dict[str, str] = {}
    for name, info in fields.items():
        try:
            choices = _string_choices(info.annotation)
        except Exception:  # noqa: BLE001 - a field whose choices cannot be read declares none here
            continue
        if choices and (member := allowed_member(tuple(choices), text.strip())) is not None:
            found[name] = member
    return found


def _apply_quoted_names_from_reply(
    proposal: SubTaskProposal,
    edits: list,
    reply_text: str,
    quoted: list[str],
) -> list:
    repaired: list = []
    for edit in edits:
        if isinstance(edit, Change) and edit.field == "inputs":
            repaired.append(
                edit.model_copy(update={"value": _repair_change_inputs_value(edit.value, quoted, reply_text)})
            )
        elif isinstance(edit, Change) and edit.field == "goal":
            repaired.append(
                edit.model_copy(update={"value": _repair_goal_value(edit.value, quoted)})
            )
        elif isinstance(edit, (Merge, Add)) and edit.values.get("goal"):
            repaired.append(edit.model_copy(update={
                "values": {**edit.values, "goal": _repair_goal_value(edit.values["goal"], quoted)}}))
        else:
            repaired.append(edit)

    dropped_indexes = {edit.index for edit in repaired if isinstance(edit, Drop)}
    reader_edits = list(repaired)
    for quoted_name in _wanted_quoted_names(reply_text, quoted):
        if _quoted_already_in_edits(repaired, quoted_name):
            continue
        target_index = _target_index_for_quoted(proposal, reply_text, quoted_name, dropped_indexes)
        if target_index is None:
            continue
        target_item = proposal.items[target_index - 1]
        if declaring := _inputs_declaring(target_item, quoted_name):
            # A declared choice of an input of the step's command is never the entity's name (bd fix-9cip): it is the
            # value of the one input that declares it when that input is open and the reader's edits leave it alone,
            # and otherwise it is written nowhere.
            if len(declaring) == 1:
                (field, member), = declaring.items()
                if field in _open_input_names(target_item) and not _reader_touches_input(
                        reader_edits, target_index, field):
                    repaired.append(Change(index=target_index, field="inputs", value=f"{field}={member}"))
            continue
        primary_key = _primary_entity_key(target_item)
        if any(quoted_name.lower() in (inp.value or "").lower() for inp in target_item.inputs):
            continue  # the quoted text is already the value of an input of the step (maybe another one): not the name
        if not primary_key or _reader_touches_input(reader_edits, target_index, primary_key):
            continue
        clause = _clause_containing_quote(reply_text, quoted_name)
        if _PART_OF_NAME.search(clause) and not any(
                quoted_name.lower() in (inp.value or "").lower() for inp in target_item.inputs):
            # 'X is part of the name in step 1': X is a piece of the name, not the name. Setting it would replace the name
            # by its piece, and the whole name was not given, so the user is asked for it.
            read = [f"drop {edit.index}" for edit in repaired if isinstance(edit, Drop)]
            understood = f" I understood: {'; '.join(read)}." if read else ""
            raise EditRefused(
                f"You said '{quoted_name}' is part of the {primary_key} in step {target_index}, but I do not know the "
                f"whole {primary_key}.{understood} Give the whole {primary_key} in quotes, for example "
                f"'change {target_index}: inputs={primary_key}=<whole {primary_key}>'.")
        kv = [f"{primary_key}={quoted_name}"]
        if inferred := _infer_kind_from_clause(clause, target_item):
            kv.append(f"{inferred[0]}={inferred[1]}")
        repaired.append(Change(index=target_index, field="inputs", value=", ".join(kv)))
    return repaired


# ----------------------------------------------------------------------
# Deterministic guards on the reader's edits: the reader (a small model) misreads plain-English corrections in a few
# recurring ways. These act on what it returned, never on the prompt: a drop of a whole step that the reply aimed at an
# input becomes a clearing of that input; an edit for a step the reply never names, whose inputs another named step
# holds, goes to that step; a drop the reply does not ask for is not applied.
# ----------------------------------------------------------------------

#: A declared entity input (it holds the entity a step is about; ``entity_input_names``): a bare mention of its name in a
#: reply does not select it.
_NAME_PREFIXES = ("include_", "with_", "is_", "has_", "show_")
_REMOVE_VERBS = r"(?:drop|remove|delete|skip|omit|cut|leave\s+out|take\s+out|get\s+rid\s+of|replace)"
_STEP_WORD = r"(?:steps?|items?|sub-?tasks?)"
_STEP_LIST = _NUMBER_LIST
_REMOVE_STEP_OBJECT = re.compile(
    rf"\b{_REMOVE_VERBS}\s+(?:(?:the|these|those|this|that|both|all|extra|duplicate|stray|separate)\s+)*"
    rf"(?:{_STEP_WORD}\s+)?(?P<list>{_STEP_LIST})\b", re.I)
_REMOVE_STEP_PRONOUN = re.compile(rf"\b{_REMOVE_VERBS}\s+(?:it|them|those|these|that|this|both)\b", re.I)
_STEP_NOT_WANTED = re.compile(
    rf"\b{_STEP_WORD}\s+(?P<list>{_STEP_LIST})\s+(?:(?:should|must|can|could|needs?\s+to)\s+"
    r"(?:not\s+be\s+there|go|be\s+(?:removed|dropped|deleted))|"
    r"(?:is|are)\s+(?:a\s+|an\s+)?(?:duplicates?|stray|extra|unneeded|unnecessary|not\s+needed|not\s+wanted|not\s+there)|"
    r"(?:isn'?t|aren'?t)\s+needed)", re.I)
_MERGE_REPLY = re.compile(
    r"\b(?:merge|combine|join|single\s+step|one\s+step|one\s+single|a\s+single|just\s+one|only\s+one|"
    r"one\s+(?:name|entity|organi[sz]ation|record)|not\s+two)\b", re.I)
_CLEAR_CUE_BODY = (
    r"drop|remove|delete|clear|omit|skip|leave\s+(?:it\s+|those\s+|them\s+)?out|take\s+out|get\s+rid\s+of|without|"
    r"no\s+longer|(?:did\s+not|didn'?t|never)\s+ask(?:ed)?\s+for|not\s+asked\s+for")
_CLEAR_CUE_STRONG = re.compile(rf"\b(?:{_CLEAR_CUE_BODY})\b", re.I)
_CLEAR_CUE_WEAK = re.compile(rf"\b(?:{_CLEAR_CUE_BODY}|not\s+(?:the|its|their)|not\s+just|not\s+only)\b", re.I)


def _norm_phrase(text: str) -> str:
    return re.sub(r"[\s_\-]+", " ", (text or "").lower()).strip()


def _list_numbers(text: str, count: int) -> list[int]:
    """The step numbers in a list text such as '2, 3 and 5' or '4 to 6' (1..count)."""
    found: list[int] = []
    for lo, hi in re.findall(r"(\d+)\s*(?:to|through|-|–)\s*(\d+)", text):
        found.extend(range(int(lo), int(hi) + 1))
    found.extend(int(each) for each in re.findall(r"\d+", text))
    return [number for number in dict.fromkeys(found) if 1 <= number <= count]


def _leading_step_numbers(clause: str, count: int) -> list[int]:
    match = re.search(rf"{_STEP_WORD}\s+(?P<list>{_STEP_LIST})", clause, re.I)
    return _list_numbers(match.group("list"), count) if match else []


def _input_mentioned(clause: str, inp: SubTaskInput) -> bool:
    """The clause names this input: its name as a phrase (include_risk: 'risk', whole_list: 'whole list'; generic
    entity names such as unit or right never count) or its value (4 or more characters, not true/false)."""
    text = _norm_phrase(clause)
    name = (inp.name or "").lower()
    if name and name not in entity_input_names():
        variants = {_norm_phrase(name)}
        for prefix in _NAME_PREFIXES:
            if name.startswith(prefix):
                variants.add(_norm_phrase(name[len(prefix):]))
        if any(re.search(rf"(?<![a-z0-9]){re.escape(variant)}(?![a-z0-9])", text) for variant in variants if variant):
            return True
    value = _norm_phrase(inp.value or "")
    if len(value) >= 4 and value not in ("true", "false", "none") and inp.from_subtask is None:
        if re.search(rf"(?<![a-z0-9]){re.escape(value)}", text):
            return True
    return False


def _explicit_removed_steps(reply_text: str, count: int, proposal: Optional["SubTaskProposal"] = None) -> set[int]:
    """Steps the reply explicitly asks to remove ('remove steps 2, 3 and 4', 'step 2 should not be there', 'keep only
    step 1'). 'drop it' counts only when the clause does not name an input of the step it follows ('I did not ask for
    risk, so drop it' is about the risk setting). A step the reply says to keep ('do not remove step 2') is not one."""
    reading = removal_reading(reply_text, count)
    removed: set[int] = set(reading.remove)
    previous: list[int] = []
    for clause in _reply_clauses(reply_text):
        for match in _REMOVE_STEP_OBJECT.finditer(clause):
            removed.update(_list_numbers(match.group("list"), count))
        for match in _STEP_NOT_WANTED.finditer(clause):
            removed.update(_list_numbers(match.group("list"), count))
        if _REMOVE_STEP_PRONOUN.search(clause):
            lead = _leading_step_numbers(clause, count) or previous
            if proposal is not None:
                lead = [step for step in lead
                        if not any(inp.name and _input_mentioned(clause, inp) for inp in proposal.items[step - 1].inputs)]
            removed.update(lead)
        previous = _leading_step_numbers(clause, count) or previous
    if not reading.contradiction:
        removed -= set(reading.keep) - set(reading.remove)
    removed -= set(reading.uncertain)
    return removed


def _mentioned_steps(reply_text: str, count: int) -> set[int]:
    return set(_extract_step_numbers(_STEP_FINE_CLAUSE.sub("", reply_text or ""), count))


_OBJECT_END = re.compile(r"[,;:.!?]|\s+(?:and|but|so|then|because|since|which|instead|as)\b", re.I)
_PRONOUN_OBJECT = re.compile(r"^\s*(?:it|them|those|these|that|this|both|too|as\s+well)?\s*$", re.I)


def _removal_objects(clause: str, *, weak: bool) -> list[str]:
    """The text a removal cue in *clause* points at ('drop the whole-list setting' -> 'the whole-list setting'). A cue
    that points at a pronoun ('set tags to false, or remove it') points at what comes before it. A cue inside a quote
    is not one, and an object that names a step ('the separate Ann step') is a step, not an input."""
    masked = re.sub(r"(['\"])[^'\"]*\1", lambda m: " " * len(m.group(0)), clause)
    cue = _CLEAR_CUE_WEAK if weak else _CLEAR_CUE_STRONG
    objects: list[str] = []
    for match in cue.finditer(masked):
        rest = clause[match.end():]
        end = _OBJECT_END.search(masked[match.end():])
        obj = rest[:end.start()] if end else rest
        if _PRONOUN_OBJECT.match(obj):
            obj = clause[max(0, match.start() - 60):match.start()]
        if re.search(r"\b(?:steps?|items?)\b", obj, re.I):
            continue
        objects.append(obj)
    return objects


def _clear_requests(proposal: "SubTaskProposal", reply_text: str, *, weak: bool = False) -> list[tuple[int, str]]:
    """``(step, input name)`` pairs the reply asks to clear: a removal cue whose object names the input (its setting
    name or its value), in a clause that names the step (or the one step there is)."""
    count = len(proposal.items)
    found: list[tuple[int, str]] = []
    for clause in _reply_clauses(reply_text):
        objects = _removal_objects(clause, weak=weak)
        if not objects:
            continue
        steps = _extract_step_numbers(clause, count)

        def mentioned(inp: SubTaskInput) -> bool:
            return any(_input_mentioned(obj, inp) for obj in objects)

        for step in steps or ([1] if count == 1 else []):
            for inp in proposal.items[step - 1].inputs:
                if inp.name and mentioned(inp) and (step, inp.name) not in found:
                    found.append((step, inp.name))
        if not steps and count > 1:
            holders: dict[str, list[int]] = {}
            for index, item in enumerate(proposal.items, 1):
                for inp in item.inputs:
                    if inp.name and mentioned(inp):
                        holders.setdefault(inp.name, []).append(index)
            for name, where in holders.items():
                if len(where) == 1 and (where[0], name) not in found:
                    found.append((where[0], name))
    return found


def _clear_edit(step: int, name: str) -> ProposedEdit:
    return ProposedEdit(op="change", index=step, field="inputs", value=f"{name}=none")


def _edit_input_keys(edit: ProposedEdit) -> list[str]:
    field = (edit.field or "").strip().lower()
    if edit.op != "change":
        return []
    if field == "inputs":
        keys = [key for key in (_input_edit_part_key(part) for part in _input_edit_parts((edit.value or "").strip())) if key]
        return [key for key in keys if key not in _META_INPUT_KEYS]
    if field.startswith("inputs."):
        return [field[len("inputs."):]]
    if field and field not in ("goal", "outcome", "means", "check", "desired outcome", "desired_outcome"):
        return [field.replace(" ", "_")]
    return []


def _guard_drops_to_clears(proposal: "SubTaskProposal", proposed: list[ProposedEdit], reply_text: str) -> list[ProposedEdit]:
    """A drop of step N the reply does not ask for ('remove step N', 'step N should not be there'), where the reply
    names one of N's inputs (a setting or a value) with a removal cue, clears that input instead."""
    count = len(proposal.items)
    if any(edit.op == "drop" for edit in proposed) and not _MERGE_REPLY.search(reply_text):
        explicit = _explicit_removed_steps(reply_text, count, proposal)
        requests = _clear_requests(proposal, reply_text, weak=True)
        result: list[ProposedEdit] = []
        for edit in proposed:
            if edit.op == "drop" and edit.index is not None and 1 <= edit.index <= count and edit.index not in explicit:
                wanted = [name for step, name in requests if step == edit.index]
                if wanted:
                    result.extend(_clear_edit(edit.index, name) for name in wanted)
                    continue
            result.append(edit)
        return result
    return proposed


def _guard_unasked_drops(
    proposal: "SubTaskProposal", proposed: list[ProposedEdit], reply_text: str, refused: Optional[list[int]] = None,
) -> list[ProposedEdit]:
    """A drop the reply does not ask for goes to the one step it does ask to remove and the reader did not drop, or,
    when the reply never names that step, is not applied (its step numbers are added to *refused*)."""
    count = len(proposal.items)
    if count < 2 or not any(edit.op == "drop" for edit in proposed) or _MERGE_REPLY.search(reply_text):
        return proposed
    explicit = _explicit_removed_steps(reply_text, count, proposal)
    mentioned = _mentioned_steps(reply_text, count)
    uncovered = [step for step in sorted(explicit)
                 if not any(each.op == "drop" and each.index == step for each in proposed)]
    result: list[ProposedEdit] = []
    for edit in proposed:
        if edit.op == "drop" and edit.index is not None and 1 <= edit.index <= count and edit.index not in explicit:
            if len(uncovered) == 1 and edit.index not in mentioned:
                result.append(edit.model_copy(update={"index": uncovered.pop()}))
                continue
            if mentioned and edit.index not in mentioned:
                if refused is not None:
                    refused.append(edit.index)
                continue
        result.append(edit)
    return result


def _guard_retarget_changes(proposal: "SubTaskProposal", proposed: list[ProposedEdit], reply_text: str) -> list[ProposedEdit]:
    """An input change for a step the reply never names, whose inputs the step lacks, goes to the one named step that
    holds them."""
    count = len(proposal.items)
    mentioned = _mentioned_steps(reply_text, count)
    if count < 2 or not mentioned:
        return proposed
    result: list[ProposedEdit] = []
    for edit in proposed:
        if edit.op == "change" and edit.index is not None and 1 <= edit.index <= count and edit.index not in mentioned:
            keys = _edit_input_keys(edit)
            if keys and not set(keys) & {inp.name for inp in proposal.items[edit.index - 1].inputs}:
                holders = [step for step in sorted(mentioned)
                           if set(keys) <= {inp.name for inp in proposal.items[step - 1].inputs}]
                if len(holders) == 1:
                    edit = edit.model_copy(update={"index": holders[0]})
        result.append(edit)
    return result


def _guard_unreported_clears(proposal: "SubTaskProposal", proposed: list[ProposedEdit], reply_text: str) -> list[ProposedEdit]:
    """An input the reply asks to clear and no edit of the reader touches is cleared."""
    touched = {(each.index, key) for each in proposed for key in _edit_input_keys(each)}
    gone = {each.index for each in proposed if each.op in ("drop", "split")}
    gone.update(step for each in proposed if each.op == "merge" for step in each.indexes)
    result = list(proposed)
    for step, name in _clear_requests(proposal, reply_text):
        if (step, name) not in touched and step not in gone:
            result.append(_clear_edit(step, name))
            touched.add((step, name))
    return result


_ORDINAL_STEP_CUE = re.compile(r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|last|final|previous|next)\b", re.I)


def reconcile_dropped_items(proposal: Proposal, items: list[str], text: str) -> list[int]:
    """The steps a routed ``drop`` removes, checked against the reply's own words (``review_step_refs.removal_reading``).

    *items* are the step numbers another reader (the parameter extractor of the ``drop`` command) took from *text*.
    A reply that names the steps to remove by number removes all of those and no other (a list read short, or a step
    the reply says to keep, is corrected); a step the reply never named is not removed unless it points at a step by
    position ('the last step'). A reply with no certain reading raises ``EditRefused`` (the user is asked again, with the
    removal that was read shown back). Replies that name no step by number keep *items* as given.
    """
    count = len(proposal.items)
    numbers = [int(item) for item in items]
    reading = removal_reading(text, count)
    if unsure := [number for number in numbers if number in reading.uncertain]:
        raise EditRefused(
            f"I am not sure you want step {unsure[0]} removed: your words could mean a change to it, or a condition. "
            f"Reply 'drop {unsure[0]}' to remove it, or say what to change in it.")
    if reading.contradiction:
        clash = sorted(set(reading.remove) & set(reading.keep))
        raise EditRefused(
            f"I could not tell whether to remove or keep step {clash[0]}: you asked for both. "
            f"Which steps should I remove? (I read the removal of {_step_list_text(sorted(reading.remove))}.)")
    if reading.remove:
        # A step the extractor took that the reply neither names nor points at by position is not removed.
        extras = [number for number in numbers if number not in reading.remove and number not in reading.keep]
        if extras and _ORDINAL_STEP_CUE.search(text):
            return list(reading.remove) + extras
        return list(reading.remove)
    kept = [number for number in numbers if number in reading.keep]
    if kept:
        rest = [number for number in numbers if number not in reading.keep]
        if rest:
            return rest
        raise EditRefused(
            f"I read that as removing {_step_list_text(kept)}, but you said to keep "
            f"{'it' if len(kept) == 1 else 'them'}. Which steps should I remove?")
    return numbers


def certain_removals(proposal: Proposal, text: str) -> list[int]:
    """The steps *text* clearly asks to remove by number (``drop steps 2, 3 and 4``), or [] when it does not, or when it
    also says to keep one of them."""
    reading = removal_reading(text, len(proposal.items))
    return list(reading.remove) if reading.certain and not reading.uncertain else []


def _guard_removals(
    proposal: "SubTaskProposal", proposed: list[ProposedEdit], reply_text: str, kept_out: Optional[list[int]] = None,
) -> list[ProposedEdit]:
    """The reply's own words decide which steps go (``review_step_refs.removal_reading``), over what the reader returned.

    A drop of a step the reply says to keep ('keep only step 1', 'steps 1 to 4 are fine', 'do not remove step 2') is not
    applied, and a step the reply asks to remove that the reader left out is dropped: a reply that names several steps
    removes all of them. A reply that both removes and keeps the same step has no certain reading: nothing is dropped
    and the user is asked, with the removal that was read shown back."""
    count = len(proposal.items)
    if count < 2:
        return proposed
    reading = removal_reading(reply_text, count)
    if not reading.remove and not reading.keep and not reading.uncertain:
        return proposed
    readers_drops = [edit for edit in proposed if edit.op == "drop"]
    unsure = [step for edit in readers_drops
              for step in ([edit.index] if edit.index is not None else []) + list(edit.indexes)
              if step in reading.uncertain]
    if unsure:
        # A removal verb touched this step without a certain reading ('remove step 2's filter', 'skip step 2 if ...'), and
        # the reader dropped the step: not applied, the user is asked, with the removals that were certain shown back.
        understood = (f" (I did read the removal of {_step_list_text(list(reading.remove))}.)" if reading.remove else "")
        raise EditRefused(
            f"I am not sure you want step {unsure[0]} removed: your words could mean a change to it, or a condition."
            f"{understood} Reply 'drop {unsure[0]}' to remove it, or say what to change in it.")
    if reading.contradiction:
        if not readers_drops and not reading.remove:
            return proposed
        clash = sorted(set(reading.remove) & set(reading.keep))
        raise EditRefused(
            f"I could not tell whether to remove or keep step {clash[0]}: you asked for both. "
            f"Which steps should I remove? (I read the removal of {_step_list_text(sorted(reading.remove))}.)")
    kept = [edit for edit in readers_drops
            if edit.index in reading.keep and edit.index not in reading.remove
            or any(each in reading.keep and each not in reading.remove for each in edit.indexes)]
    result = [edit for edit in proposed if edit not in kept]
    if kept_out is not None:
        kept_out.extend(edit.index for edit in kept if edit.index is not None)
    if reading.certain and not reading.uncertain:
        # The reply says which steps go: a read drop of a step the reply names but does not remove ('remove step 2 ...
        # I want step 1 as shown' read as dropping step 1) is not applied (bd fix-9cip).
        named = set(_extract_step_numbers(reply_text, count))
        result = [edit for edit in result if not (
            edit.op == "drop"
            and (others := set(([edit.index] if edit.index is not None else []) + list(edit.indexes))
                 - set(reading.remove))
            and others <= named)]
    gone: set[int] = set()
    for edit in result:
        if edit.op == "drop":
            gone.update(([edit.index] if edit.index is not None else []) + list(edit.indexes))
        elif edit.op == "split" and edit.index is not None:
            gone.add(edit.index)
        elif edit.op == "merge":
            gone.update(edit.indexes[1:] if len(edit.indexes) > 1 else [])
    aimed_at_input = {step for step, _ in _clear_requests(proposal, reply_text, weak=True)}
    for step in reading.remove:
        if step not in gone and step not in aimed_at_input:
            result.append(ProposedEdit(op="drop", index=step))
    return result


def _step_list_text(steps: list[int]) -> str:
    labels = [str(step) for step in steps]
    if len(labels) <= 1:
        return f"step {labels[0]}" if labels else "no step"
    return f"steps {', '.join(labels[:-1])} and {labels[-1]}"


def _guard_switch_clause_in_goal(proposed: list[ProposedEdit], reply_text: str) -> None:
    """Refuse a reader edit whose goal is, or ends with, an explicit plan-switch clause copied from the reply (``step 7: use
    NAME``): the clause asks to change a plan, and as goal text it would damage the step it lands in (bd fix-1ma8.1)."""
    from fastworkflow.review.review_engine import switch_clause_in_goal_message
    from fastworkflow.review.review_plan_switch import goal_copies_switch_clause

    for edit in proposed:
        goals = ([edit.value] if edit.op in ("add", "merge") or (edit.op == "change" and edit.field == "goal")
                 else list(edit.parts) if edit.op == "split" else [])
        for goal in goals:
            if goal and (clause := goal_copies_switch_clause(goal, reply_text)):
                raise EditRefused(switch_clause_in_goal_message(clause))


def _guard_reader_edits(
    proposal: Proposal, proposed: list[ProposedEdit], reply_text: Optional[str],
) -> list[ProposedEdit]:
    """The deterministic guards on the reader's edits, in order. Raises ``EditRefused`` (a question for the user) when
    every edit left was a drop the reply does not ask for."""
    if not reply_text or not isinstance(proposal, SubTaskProposal) or not proposed:
        return proposed
    _guard_switch_clause_in_goal(proposed, reply_text)
    if len(proposal.items) == 1:
        proposed = [edit.model_copy(update={"index": 1}) if edit.index is None and edit.op in ("change", "drop") else edit
                    for edit in proposed]
    refused: list[int] = []
    kept_out: list[int] = []
    proposed = _guard_drops_to_clears(proposal, proposed, reply_text)
    proposed = _guard_retarget_changes(proposal, proposed, reply_text)
    proposed = _guard_removals(proposal, proposed, reply_text, kept_out)
    proposed = _guard_unasked_drops(proposal, proposed, reply_text, refused)
    proposed = _guard_unreported_clears(proposal, proposed, reply_text)
    if not proposed and kept_out:
        raise EditRefused(
            f"I read that as removing step {kept_out[0]}, but you said to keep it. Which steps should I remove?")
    if not proposed and refused:
        raise EditRefused(
            f"I read that as removing step {refused[0]}, but you did not ask for that. "
            "Which step or setting do you mean?")
    return proposed


def _reader_touches_input(edits: list, index: int, key: str) -> bool:
    """Whether the reader's own edits already set or clear input *key* of step *index*."""
    for edit in edits:
        if isinstance(edit, Change) and edit.index == index and edit.field == "inputs":
            for part in _input_edit_parts((edit.value or "").strip()):
                if _input_edit_part_key(part) == key.lower():
                    return True
    return False


def _negated_before(text: str, start: int) -> bool:
    return bool(re.search(
        r"(?:\bnot|\bwithout|\binstead\s+of|\brather\s+than|\bno\s+longer|\bnor)\b[^'\"]{0,18}$", text[:start], re.I))


def _wanted_quoted_names(reply_text: str, quoted: list[str]) -> list[str]:
    """The quoted names the reply asks for: one it rules out ('not 'X'', 'without 'X'') is not wanted."""
    wanted: list[str] = []
    for name in quoted:
        positions = [m.start() for m in re.finditer(re.escape(name), reply_text)]
        if positions and all(_negated_before(reply_text, pos) for pos in positions):
            continue
        wanted.append(name)
    return wanted


def _said_literally(value: str, reply_text: str, quoted: list[str]) -> bool:
    """The user wrote *value* as such (outside quotes, and not as 'not just VALUE'): a quoted name is not its completion."""
    if not value or not reply_text:
        return False
    text = reply_text
    for name in quoted:
        text = text.replace(name, " " * len(name))
    for match in re.finditer(rf"(?<![A-Za-z0-9_]){re.escape(value)}(?![A-Za-z0-9_])", text, re.I):
        if not re.search(r"\b(?:not|without|instead\s+of)\s+(?:just\s+|only\s+)?$", text[:match.start()], re.I):
            return True
    return False


@functools.lru_cache(maxsize=1)
def _review_command_names() -> frozenset[str]:
    """The framework's global commands (``fastworkflow/review/commands``: the review's own), as
    ``_means_names_the_review`` compares names (case, spaces, ``_`` and ``-`` ignored)."""
    from fastworkflow.core.command_directory import FRAMEWORK_COMMANDS_DIR

    stems = {path.stem for path in FRAMEWORK_COMMANDS_DIR.glob("*.py") if not path.name.startswith("_")}
    return frozenset(re.sub(r"[\s_\-]+", "", stem).lower() for stem in stems)


def _means_names_the_review(edit: ProposedEdit) -> bool:
    """Whether *edit* sets a step's means to one of the review's own commands (``review_subtasks``,
    ``ProposalReview/add``): the command that shows the review, never a command a step can run (bd fix-4cft)."""
    if edit.op != "change" or (edit.field or "").strip().lower() != "means":
        return False
    text = (edit.value or "").strip()
    _kind, colon, rest = text.partition(":")
    name = (rest if colon else text).strip().strip("'\"`")
    if re.match(r"^proposalreview\s*/", name, re.I):
        return True
    # the framework's commands are global: a workflow's own ``Shelf/review_subtasks`` is not one of them
    key = re.sub(r"[\s_\-]+", "", name).lower()
    return bool(key) and key in _review_command_names()


def _without_review_means(proposed: list[ProposedEdit]) -> list[ProposedEdit]:
    """*proposed* without the means edits that name the review's own command (``_means_names_the_review``): such an
    edit is the reader echoing the review, not something the reply asks for, so the rest of the reading stands. When it
    was the only edit, the reading has nothing left and is read once more (``InvalidReadEdit``)."""
    kept = [edit for edit in proposed if not _means_names_the_review(edit)]
    if proposed and not kept:
        raise InvalidReadEdit("A step's means names the review itself, not a command a step can run.")
    return kept


def _proposed_edits_to_engine(
    proposal: Proposal,
    proposed: list[ProposedEdit],
    *,
    reply_text: Optional[str] = None,
    quoted_names: bool = True,
) -> list:
    """The engine edits of the reader's *proposed* edits, after the reader's post-model code. ``quoted_names=False``
    (the value picks, ``review_value_picks.merged``) leaves out the completion that names an input from a quoted phrase
    of the reply (``_apply_quoted_names_from_reply``)."""
    proposed = _without_review_means(proposed)
    # A read add after a step beyond the last adds at the end (bd fix-9cip); a typed ``add after N`` is not read here.
    count = len(proposal.items)
    proposed = [edit.model_copy(update={"after": count}) if edit.op == "add" and edit.after is not None
                and edit.after > count else edit for edit in proposed]
    proposed = _normalize_reader_edits(proposal, proposed, reply_text=reply_text)
    proposed = _explicit_step_of_reply(proposal, proposed, reply_text)
    proposed = _infer_missing_indexes_from_reply(proposal, proposed, reply_text)
    proposed = _dedupe_proposed_edits(proposed)
    proposed = _guard_reader_edits(proposal, proposed, reply_text)
    proposed = [edit for edit in proposed if not (edit.op == "change" and not edit.field and any(
        other.op == "change" and other.field and other.index == edit.index and other.value == edit.value
        for other in proposed))]  # a field-less change that repeats one naming its field is that change, said twice
    count = len(proposal.items)
    if count > 1 and any(
        edit.op in ("change", "drop", "split") and edit.index is None for edit in proposed
    ):
        raise PendingItemSlot(f"Which of the {count} steps do you mean?", proposed)
    resolved: list = []
    for edit in proposed:
        if edit.op == "change":
            if not edit.field:
                raise InvalidReadEdit("An edit names no field to change.")
            resolved.append(_engine_edit(edit, _resolve_proposed_item(proposal, edit.index), proposal))
        elif edit.op == "drop":
            resolved.append(_engine_edit(edit, _resolve_proposed_item(proposal, edit.index), proposal))
        elif edit.op == "split":
            resolved.append(_engine_edit(edit, _resolve_proposed_item(proposal, edit.index), proposal))
        else:
            resolved.append(_engine_edit(edit, edit.index, proposal))
    resolved = _dedupe_engine_edits(resolved, reply_text=reply_text, proposal=proposal)
    if reply_text and isinstance(proposal, SubTaskProposal):
        quoted = extract_quoted_names(reply_text) if quoted_names else []
        if quoted:
            resolved = _apply_quoted_names_from_reply(proposal, resolved, reply_text, quoted)
            resolved = _dedupe_engine_edits(resolved, reply_text=reply_text, proposal=proposal)
        resolved = _drop_moved_values(proposal, resolved, reply_text)
    if isinstance(proposal, SubTaskProposal):
        resolved = _without_restated_values(proposal, resolved, reply_text or "")
    return resolved


#: A step the reply says it is about: ``step 3 should``, ``step 3's``, ``step 3:``, ``in step 3``, ``change 3:``.
_TARGET_STEP = re.compile(
    r"\b(?:in|for|on|change|fix|edit|update|make)\s+(?:step|item)\s+#?(\d+)\b"
    r"|\b(?:step|item)\s+#?(\d+)(?:'s|\s*:|\s+(?:should|must|needs?|wants?)\b)"
    r"|^\s*change\s+(\d+)\s*:",
    re.I | re.M)
#: A step named as where a value comes from, not as the step to change: ``the output of step 1's search``.
_SOURCE_BEFORE = re.compile(r"\b(?:of|from|after|before|than|like|to|as)\s+$", re.I)


def _explicit_step_of_reply(
    proposal: Proposal, proposed: list[ProposedEdit], reply_text: Optional[str]) -> list[ProposedEdit]:
    """The reader's ``change`` edits held to the one step the reply says it is about (``Step 3's name is too long``,
    ``change 3: ...``): when the reply names exactly one such step and the model numbered a change edit otherwise, the
    reply's number stands. A reply about several steps, or none, keeps the model's numbers."""
    count = len(proposal.items)
    if not reply_text or count < 2:
        return proposed
    named = {int(next(group for group in match.groups() if group)) for match in _TARGET_STEP.finditer(reply_text)
             if not _SOURCE_BEFORE.search(reply_text[:match.start()])}
    if len(named) != 1:
        return proposed
    step = next(iter(named))
    if not 1 <= step <= count:
        return proposed
    return [edit.model_copy(update={"index": step, "indexes": []})
            if edit.op == "change" and edit.index is not None and edit.index != step else edit
            for edit in proposed]


def _names_input(reply_text: str, name: str) -> bool:
    """Whether the reply names input *name* (``name``, ``connected name`` or ``connected_name``) as a word."""
    spoken = re.escape(name).replace("_", "[ _]")
    return re.search(rf"(?<![A-Za-z0-9]){spoken}(?![A-Za-z0-9])", reply_text, re.I) is not None


def _drop_moved_values(proposal: "SubTaskProposal", edits: list, reply_text: str) -> list:
    """The reader's input edits without one that copies a value another input of the same step holds (and keeps) into
    an input the reply never names (``GitLab is an application, not a feed`` read as ``name=<the person's value>``): the
    edit is left out and the read-back says so (``note_reader_drop``). An edit of an input the reply names stands,
    so ``the name is X and the person is Y`` is read as written."""
    items = proposal.items
    kept: list = []
    dropped: list[str] = []
    for edit in edits:
        if not (isinstance(edit, Change) and edit.field == "inputs" and 1 <= edit.index <= len(items)):
            kept.append(edit)
            continue
        item = items[edit.index - 1]
        try:
            after = {each.name: each for each in merge_subtask_input_edit(item.inputs, edit.value) if each.name}
        except Exception:  # noqa: BLE001 - an edit that cannot be read is left to apply_edits, which says why
            kept.append(edit)
            continue
        held = {each.name: each.value for each in item.inputs if each.name and each.from_subtask is None and each.value}
        parts = _input_edit_parts((edit.value or "").strip())
        left: list[str] = []
        for part in parts:
            new = SubTaskInput.from_text(part)
            value = (new.value or "").strip()
            source = next((name for name, held_value in held.items()
                           if name != new.name and held_value.strip().casefold() == value.casefold()
                           and after.get(name) is not None and (after[name].value or "") == held_value), None)
            if (new.name and new.from_subtask is None and value and source is not None
                    and held.get(new.name, "").strip().casefold() != value.casefold()
                    and not _names_input(reply_text, new.name)):
                dropped.append(f"I left {new.name} of step {edit.index} as it was: your reply does not name it, and "
                               f"{value!r} is the {source}.")
                note_reader_drop(dropped[-1])
                continue
            left.append(part)
        if len(left) == len(parts):
            kept.append(edit)
        elif left:
            kept.append(Change(index=edit.index, field="inputs", value=", ".join(left)))
    if dropped and not kept:
        raise EditRefused(" ".join(dropped) + " Say which input should change and to what, or reply yes to run it as "
                                              "shown.")
    return kept


def _without_restated_values(proposal: "SubTaskProposal", edits: list, reply_text: str) -> list:
    """The reader's input edits without each piece that sets an input to what it already holds (the same name, value
    and source, as ``_input_signature`` compares) when the reply does not write that value (``rules.written_at``): the
    piece changes nothing, so it is left out silently (edits that change nothing are never read back) and the input
    keeps its mark: a drafted value the reply does not write stays drafted (bd fix-okmg). A piece whose value the reply
    writes stands, so the value becomes the user's and counts as written (``checked_text``). An edit left with no piece
    is left out, and a reading left with no edit changes nothing. Edits read in code never come here."""
    from fastworkflow.parameters.rules import fold, written_at

    items = proposal.items
    folded = fold(reply_text).lower()
    kept: list = []
    for edit in edits:
        if not (isinstance(edit, Change) and edit.field == "inputs" and 1 <= edit.index <= len(items)):
            kept.append(edit)
            continue
        held = {each.name: each for each in items[edit.index - 1].inputs if each.name}
        stripped = (edit.value or "").strip()
        if stripped.lower() == "none":
            kept.append(edit)
            continue
        parts = _input_edit_parts(stripped)
        left: list[str] = []
        for part in parts:
            try:
                new = SubTaskInput.from_text(part)
            except ValueError:                  # left to apply_edits, which says why
                left.append(part)
                continue
            old = held.get(new.name) if new.name else None
            restated = old is not None and _input_signature([new]) == _input_signature([old])
            if restated and not (old.drafted and new.value and written_at(new.value, folded) >= 0):
                continue
            left.append(part)
        if len(left) == len(parts):
            kept.append(edit)
        elif left:
            kept.append(Change(index=edit.index, field="inputs", value=", ".join(left)))
    return kept


_PATH_PIECES = re.compile(r"[.\[\]\s]+")


def _input_names_of(item: "SubTask") -> Optional[frozenset[str]]:
    """The input names *item* can take: the ones it holds and its command's ``Input`` fields; None when nothing bounds the names: the workflow is
    not known here, the part is ad hoc, or its command declares no inputs the workflow can read."""
    names = {each.name for each in item.inputs if each.name}
    folder = _folder_var.get()
    if not folder:
        return None
    if item.means.kind != MEANS_PLAIN:
        return None     # an ad hoc part has no command whose inputs bound the names
    declared = {p.name for p in declared_params(item.means.name)}
    if item.means.kind == MEANS_PLAIN:
        # an execution command's every Input field, also one the checks cannot state
        from fastworkflow import ModuleType, RoutingRegistry

        try:
            params_class = RoutingRegistry.get_definition(folder).get_command_class(
                item.means.name, ModuleType.COMMAND_PARAMETERS_CLASS)
        except Exception:  # noqa: BLE001 - no readable Input: only the declared names bound them
            params_class = None
        declared |= set(getattr(params_class, "model_fields", None) or ())
    if not declared:
        return None     # a command the workflow does not declare (or one with no inputs): nothing bounds the names
    return frozenset(names | declared)


def _edited_input_name(proposal: "SubTaskProposal", number: Optional[int], field: str) -> str:
    """The input an edit's *field* names on item *number*: the field itself, or the last piece of a path the reader
    wrote (``sub_tasks[1].inputs.kind`` is ``kind``), whose item number, when the path writes one, must be *number*.
    A field that names no input the item can take raises ``EditParseError`` with the valid names (asked again), never
    an input with no name."""
    item = proposal.items[number - 1] if isinstance(number, int) and 1 <= number <= len(proposal.items) else None
    valid = _input_names_of(item) if item is not None else None
    if valid is not None and not _PATH_MARKS.search(field) and (shown := _named_among(field, valid)) is not None:
        return shown        # the name as the review shows it: ``book uid``, ``Book-UID`` (bd fix-3ybn)
    pieces = [piece for piece in _PATH_PIECES.split(field.strip()) if piece]
    name = pieces[-1] if pieces else field.strip()
    numbers = [int(piece) for piece in pieces[:-1] if piece.isdigit()]
    if numbers and number is not None and any(n != number for n in numbers):
        raise InvalidReadEdit(f"The edit of {field!r} names another step than step {number}.")
    if valid is not None and name not in valid and (shown := _named_among(name, valid)) is not None:
        name = shown
    if not re.fullmatch(r"[A-Za-z_]\w*", name) or (valid is not None and name not in valid):
        names = ", ".join(sorted(valid)) if valid else "none"
        raise InvalidReadEdit(f"Step {number} has no input {field!r}. Its inputs are: {names}.")
    return name


#: What makes an edit's field a path the reader wrote (``sub_tasks[1].inputs.kind``), not a name.
_PATH_MARKS = re.compile(r"[.\[\]]")


def _named_among(text: str, valid) -> Optional[str]:
    """The one of *valid* (a step's input names) that *text* names as the review shows it (``rules.field_named``:
    any case, spaces, hyphens or dashes for underscores), or None."""
    from fastworkflow.parameters.rules import field_named

    return field_named(text, sorted(valid))


def input_named(item: "SubTask", text: str) -> Optional[str]:
    """The input of *item* that *text* names as the review shows it (``_named_among``), among the names *item* can take
    (``_input_names_of``) only; None when nothing bounds the names or none (or several) has that key."""
    valid = _input_names_of(item)
    return _named_among(text, valid) if valid is not None else None


#: A name as the review shows it before ``=`` or ``:`` in an ``inputs`` edit: words joined by spaces, underscores,
#: hyphens or dashes, at the start of the edit or after ``,``, ``;`` or `` and ``.
_SHOWN_INPUT_NAME = re.compile(
    r"(?P<lead>^|[,;]|\s+and\s)(?P<space>\s*)"
    r"(?P<name>[^\W\d][\w\-\u2010-\u2015\u2212]*(?:[ \t]+[^\W\d][\w\-\u2010-\u2015\u2212]*){0,5}?)(?=\s*[=:])",
    re.IGNORECASE)


def canonical_input_names(item: "SubTask", value: str) -> str:
    """*value*, an ``inputs`` edit of *item*, with each input name written as the review shows it (``book uid=b7``,
    ``Book-UID=b7``) replaced by the declared name it is (``input_named``, bd fix-3ybn). Only a name *item* can take is
    replaced, never text inside quotes; anything else is left as written for the usual checks."""
    text = value or ""
    if _input_names_of(item) is None:
        return text
    out, position = [], 0
    for match in _SHOWN_INPUT_NAME.finditer(text):
        if _inside_quotes(text, match.start("name")):
            continue
        name = match.group("name")
        declared = input_named(item, name)
        if declared is None or declared == name:
            continue
        out.append(text[position:match.start("name")])
        out.append(declared)
        position = match.end("name")
    out.append(text[position:])
    return "".join(out)


def _inside_quotes(text: str, at: int) -> bool:
    """Whether position *at* of *text* lies inside a quoted value (``'...'`` or ``"..."``)."""
    quote: Optional[str] = None
    for char in text[:at]:
        if quote:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
    return quote is not None


def _check_input_names(proposal: "SubTaskProposal", number: Optional[int], value: str) -> None:
    """A whole-input edit (``field="inputs"``) is held to the step's real input names, as an edit of one named input is
    (``_edited_input_name``): each ``name=value`` piece must name an input the step can take, and a bare value with no
    name is refused when the step's inputs are known (it would land in no input, or in the wrong one). ``none`` (clear
    them all) and ``from sub-task N`` stand."""
    text = (value or "").strip()
    if not text or text.lower() == "none":
        return
    item = proposal.items[number - 1] if isinstance(number, int) and 1 <= number <= len(proposal.items) else None
    valid = _input_names_of(item) if item is not None else None
    for part in _input_edit_parts(text):
        piece = SubTaskInput.from_text(part)
        if piece.name:
            if piece.name.lower() not in _META_INPUT_KEYS:
                _edited_input_name(proposal, number, piece.name)
        elif piece.from_subtask is None and valid is not None:
            raise InvalidReadEdit(f"Step {number}: {part.strip()!r} names no input. Its inputs are: "
                                 f"{', '.join(sorted(valid)) or 'none'}.")


def _bare_value_to_the_one_open_input(item: "SubTask", value: str) -> str:
    """A read ``inputs`` edit of *item* whose one piece with no input name goes to the step's one open value
    (``open_values``), as a reply to a question with one open value takes the whole reply (bd fix-9cip): ``history`` is
    ``shelf=history`` when ``shelf`` is the only value still open and no other piece names it. Anything else is returned
    as read (two open values, or two bare pieces, are still refused by ``_check_input_names``)."""
    text = (value or "").strip()
    if not text or text.lower() == "none":
        return value
    parts = _input_edit_parts(text)
    pieces = [SubTaskInput.from_text(part) for part in parts]
    bare = [at for at, piece in enumerate(pieces) if not piece.name and piece.from_subtask is None]
    if len(bare) != 1:
        return value
    open_names = _open_input_names(item)
    if len(open_names) != 1 or any(piece.name == open_names[0] for piece in pieces):
        return value
    parts[bare[0]] = f"{open_names[0]}={parts[bare[0]].strip()}"
    return ", ".join(parts)


def edited_means(proposal: "SubTaskProposal", value: str) -> str:
    """The value of a means edit, read or typed, as it applies (``_known_means``); a means a step of *proposal* already
    holds (a swap moves it) is not checked again. Raises ``UnknownMeansEdit`` for a name that is no command."""
    if value.strip() in {item.means.render() for item in proposal.items}:
        return value
    return _known_means(value)


def _known_means(text: str) -> str:
    """The text form of a means the reader read (``plain:NAME``, a bare NAME, ``from_scratch``, or
    ``agent``/``none``, which hand the step to the agent unless a command has that name, bd fix-tlny.3) with
    its name resolved against the commands a step can be bound to (``review_plan_switch.known_plan_names`` and its
    resolver: case, spaces, ``_`` and the context prefix ignored), as ``<kind>:<qualified name>``. A name that resolves
    to no command, or to several, raises ``UnknownMeansEdit`` with the names (bd fix-ftdl.11): the step is never turned
    into an ad hoc one. Unchecked when no workflow is in scope or its commands cannot be read."""
    from fastworkflow.core import no_agent_mode
    from fastworkflow.review import review_plan_switch

    stripped = (text or "").strip()
    if stripped == MEANS_FROM_SCRATCH:
        return stripped
    folder = _folder_var.get()
    universe = review_plan_switch.known_plan_names(_FolderOnly(folder)) if folder else {}
    kind, colon, rest = stripped.partition(":")
    name = rest.strip() if colon and kind.strip() == MEANS_PLAIN else stripped
    state, names = review_plan_switch._resolve_name(name, universe) if universe else ("none", [])
    if state == "none" and not colon and review_plan_switch.hands_over(stripped):
        # ``means=agent`` / ``means=none``: the hand-over, unless a command of the workflow has that name (bd fix-tlny.3)
        return MEANS_FROM_SCRATCH
    if not universe:
        return stripped
    if state == "one":
        return f"{universe[names[0]]}:{names[0]}"
    if state == "many":
        raise UnknownMeansEdit(f"{name!r} names several commands: {', '.join(names)}. Name one of them.")
    every = sorted(universe)
    cap = no_agent_mode.AD_HOC_LIST_CAP
    listed = ", ".join(every[:cap]) + (f", and {len(every) - cap} more" if len(every) > cap else "")
    raise UnknownMeansEdit(f"{name!r} is not a command available here. The commands are: {listed}.")


def _engine_edit(edit: ProposedEdit, index: Optional[int] = None, proposal: Optional[Proposal] = None):
    """The review engine's typed edit for one read edit (the same edits the deterministic reader makes)."""
    number = edit.index if index is None else index
    if edit.op == "change":
        if not edit.field:
            raise InvalidReadEdit("An edit names no field to change.")
        field = edit.field.strip()
        field_key = field.lower().replace("_", " ")
        if field_key in ("desired outcome", "desired_outcome"):
            field = "outcome"
        elif field_key in ("title", "step title", "description", "summary", "prompt"):
            field = "goal"
        value = edit.value
        if isinstance(proposal, SubTaskProposal) and field not in ("goal", "outcome", "inputs", "means", "check"):
            name = _edited_input_name(proposal, number, field)
            if value.strip().startswith(f"{field}="):
                value = value.strip()[len(field) + 1:]
            value = f"{name}={value}"
            field = "inputs"
        elif isinstance(proposal, SubTaskProposal) and field == "inputs":
            if isinstance(number, int) and 1 <= number <= len(proposal.items):
                value = canonical_input_names(proposal.items[number - 1], value)
                value = _bare_value_to_the_one_open_input(proposal.items[number - 1], value)
            _check_input_names(proposal, number, value)
        elif isinstance(proposal, SubTaskProposal) and field == "means":
            value = edited_means(proposal, value)
        return Change(index=number, field=field, value=value)
    if edit.op == "drop":
        return Drop(index=number)
    if edit.op == "add":
        if not edit.value.strip():
            raise InvalidReadEdit("An added sub-task needs its goal.")
        after = 0 if edit.after is None else edit.after
        return Add(after=after, values={"goal": edit.value})
    if edit.op == "merge":
        return Merge(indexes=list(edit.indexes), values={"goal": edit.value} if edit.value.strip() else {})
    parts = [part for part in edit.parts if part.strip()]
    if not parts:
        raise InvalidReadEdit("A split needs at least one part.")
    return Split(index=number, parts=[{"goal": part} for part in parts])


def model_edit_reader(planner_lm=None):
    """The reader of free-text replies to a sub-task review, as the review engine calls it: ``(text, proposal) -> edits``.

    One model call (``ReadSubTaskEdits``, typed) on the planner's role. ``planner_lm`` is the planner's LM, or a callable
    giving it at reply time (the turn's stashed planner LM, read when the reply comes); None or a callable giving None
    takes ``LLM_PLANNER``. Any reply it cannot read as edits raises ``EditParseError``, which asks the user again and
    counts toward the review's reply cap. The edits are validated by the engine before they are applied.
    """

    def read(text: str, proposal: Proposal) -> list:
        # The review's own record of the read (bd fix-qjne.34 step 5): a child of the review, its model calls its own.
        host = tracing.current_host()
        span = tracing.start_span(host, tracing.SPAN_REVIEW_EDIT, parent_span_id=tracing.open_stage_id(host))
        facts: dict = {}
        try:
            edits = read_edits(text, proposal, facts)
        except BaseException as exc:
            tracing.end_span(host, span, status=tracing.status_for_dispatch_exception(exc), attributes={
                "edits_read": facts.get("read"), "edits_kept": 0, "repaired": facts.get("repaired", False),
                "refusal": str(exc) if isinstance(exc, UnknownMeansEdit) else None,
                "value_pick_calls": (facts.get("pick_facts") or {}).get("calls", 0), "value_picks_applied": [],
                "value_picks_structural": []})
            raise
        tracing.end_span(host, span, attributes={
            "edits_read": facts.get("read"), "edits_kept": len(edits), "repaired": facts.get("repaired", False),
            "refusal": facts.get("refusal"),
            "value_pick_calls": (facts.get("pick_facts") or {}).get("calls", 0),
            "value_picks_applied": facts.get("value_picks", []),
            "value_picks_structural": facts.get("value_picks_structural", [])})
        return edits

    def read_edits(text: str, proposal: Proposal, facts: dict) -> list:
        from fastworkflow.review import review_value_picks

        # The remote decision model's picks among code-listed value edits, asked while the reader reads (bd fix-odrk).
        waiting = review_value_picks.start(proposal, text, facts.setdefault("pick_facts", {}))

        def with_picks(edits: list, changes_nothing) -> list:
            picks = waiting() if waiting is not None else []
            structural: list = []
            if not picks and waiting is not None and changes_nothing():
                # The structural rule (bd fix-sw9q): the reader's own reading changes nothing, so no edit competes; the
                # first answer is applied when it ranks ahead of "none of these", whatever its probability, and every
                # later pick needs the bar. The review is read back as after any edit, so nothing runs without a yes.
                structural = waiting.structural(proposal, text)
            chosen = picks or structural
            result = review_value_picks.merged(proposal, edits, chosen, text) if chosen else None
            if result is None:
                return edits
            facts["value_picks"] = [each.label for each in chosen]
            facts["value_picks_structural"] = [each.label for each in structural]
            return result

        try:
            edits = read_with_the_model(text, proposal, facts)
        except (EditParseError, _NothingRepaired) as unread:
            # The reader read nothing: the picks alone, when there are any; else the reply is asked again as before.
            edits = with_picks([], lambda: True)
            if not edits:
                raise (unread.error if isinstance(unread, _NothingRepaired) else unread) from None
            return edits
        except EditRefused as refused:
            # A refused reading changes nothing either; a guard question about a command name or about which step is
            # meant is the user's to answer, so it is asked as before.
            if waiting is None or isinstance(refused, (UnknownMeansEdit, PendingItemSlot)):
                if waiting is not None:
                    waiting.abandon()
                raise
            edits = with_picks([], lambda: True)
            if not edits:
                raise
            return edits
        except BaseException:
            # A stop or any other error: the picks are not used; the thread makes no further call and is joined (for
            # at most one remote call's timeout), so no thread outlives the reply.
            if waiting is not None:
                waiting.abandon()
            raise
        return with_picks(edits, lambda: _reading_changes_nothing(proposal, edits, text))

    def read_with_the_model(text: str, proposal: Proposal, facts: dict) -> list:
        from fastworkflow.utils import dspy_utils

        # A callable that is not an LM (dspy.BaseLM is callable too) is asked for the LM now.
        lm = planner_lm() if callable(planner_lm) and not isinstance(planner_lm, dspy.BaseLM) else planner_lm
        if lm is None:
            lm = dspy_utils.get_lm("LLM_PLANNER")
        inputs = {"proposal": proposal.model_rendering() if isinstance(proposal, SubTaskProposal) else proposal.rendering(),
                  "reply": text}
        proposed = _predicted_edits(lm, ReadSubTaskEdits, inputs)
        facts["read"] = len(proposed)
        if not proposed:
            raise NoEditsRead("I could not read that as an edit.")
        notes = _reader_notes.get()
        said = len(notes) if notes is not None else 0
        try:
            return _validated_reader_edits(proposal, proposed, text)
        except _Unappliable as failed:
            if notes is not None:
                del notes[said:]              # what the first reading left out is not said of the second
            # One more read with the reason the edits cannot be applied, before the user is asked (bd fix-ftdl.8.28):
            # a model call of its own, whose span's input carries ``refused``.
            logger.info("the edits read from the reply cannot be applied (%s); reading it once more", failed.error)
            facts["repaired"] = True
            if isinstance(failed.error, UnknownMeansEdit):
                facts["refusal"] = str(failed.error)
            given = json.dumps([edit.model_dump(exclude_defaults=True) for edit in proposed], ensure_ascii=False)
            repaired = _predicted_edits(lm, RepairSubTaskEdits, {
                **inputs, "refused": f"Your edits: {given}\nThey cannot be applied: {failed.error}"})
            if not repaired:
                raise _NothingRepaired(failed.error)
            return _proposed_edits_to_engine(proposal, repaired, reply_text=text)

    return read


def _reading_changes_nothing(proposal: Proposal, edits: list, text: str) -> bool:
    """Whether the reader's *edits* change nothing, as the engine judges the reader's edits where it validates them
    (``review_engine._validate_edits_decision``): any decision but an edit (refused, asked again, or an accept of the
    plan as shown) is a reading that changes nothing."""
    from fastworkflow.review.review_engine import READ_REASON, Verdict, _validate_edits_decision

    if not edits:
        return True
    folder = _folder_var.get()
    decision = _validate_edits_decision(proposal, tuple(edits), reason=READ_REASON, text=text,
                                        workflow=_FolderOnly(folder) if folder else None)
    return decision.verdict is not Verdict.EDIT


class _NothingRepaired(Exception):
    """The second read gave no edit: ``error`` is what the user is told (raised as it is when no value pick stands)."""

    def __init__(self, error: Exception):
        super().__init__(str(error))
        self.error = error


def _predicted_edits(lm, signature, inputs: dict) -> list:
    """The edit model's edits for *inputs* (one call); a model failure is an unreadable reply (``EditParseError``)."""
    from fastworkflow.utils import dspy_utils

    try:
        with dspy_utils.role_context("LLM_PLANNER", lm):
            prediction = dspy.Predict(signature)(**inputs)
        return list(prediction.edits or [])
    except Exception as exc:  # noqa: BLE001 - an unreadable reply asks again; it never fails the turn
        logger.info("the reply could not be read as edits (%s)", type(exc).__name__)
        raise EditParseError("I could not read that as an edit.") from exc


def _validated_reader_edits(proposal: Proposal, proposed: list, text: str) -> list:
    """The reader's edits as the engine's typed edits, checked as the review will check them before they are shown: the
    fields, the inputs and the means each edit names (``_engine_edit``: ``InvalidReadEdit``, ``UnknownMeansEdit``), the
    edited proposal's schema and item numbers (``apply_edits``) and the choices its inputs declare (``refused_choice_message``). A failure of these
    checks raises ``_Unappliable`` (the reader is asked once more); the guards' questions to the user raise as they are."""
    from fastworkflow.review.review_engine import apply_edits

    try:
        edits = _proposed_edits_to_engine(proposal, proposed, reply_text=text)
    except (InvalidReadEdit, UnknownMeansEdit) as invalid:
        raise _Unappliable(invalid) from invalid
    try:
        edited = apply_edits(proposal, edits)
    except EditRefused as refused:
        raise _Unappliable(refused) from refused
    folder = _folder_var.get()
    if folder and (message := refused_choice_message(_FolderOnly(folder), edited)) is not None:
        raise _Unappliable(EditRefused(message))
    return edits


class _Unappliable(Exception):
    """The reader's edits fail a check the review makes before it shows them (``error``: what the user would be told)."""

    def __init__(self, error: Exception):
        super().__init__(str(error))
        self.error = error


@dataclass(frozen=True)
class _FolderOnly:
    """A workflow as ``refused_choice_message`` reads it: its folder."""

    folderpath: str


# ----------------------------------------------------------------------
# The hand-off (fix-3rsq.plan-review.2.9): a sub-task's inputs and the text its run gets
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedInputs:
    """A sub-task's inputs as values: the named ones, the unnamed ones, and the 'from sub-task N' ones that are not yet
    given (sub-task N has not run)."""

    named: dict[str, str] = field(default_factory=dict)
    unnamed: tuple[str, ...] = ()
    missing: tuple[int, ...] = ()


def resolve_inputs(item: SubTask, answers: Mapping[int, str]) -> ResolvedInputs:
    """The values of *item*'s inputs. ``answers`` maps a sub-task's 1-based number to the output its run gave (its
    Output where it has one, else its answer text); a ``from sub-task N`` input takes N's, and is missing until N ran."""
    named: dict[str, str] = {}
    unnamed: list[str] = []
    missing: list[int] = []
    for each in item.inputs:
        # A drafted input is resolved as a given one (fix-48np.1): the review showed it, so the run uses it.
        if each.from_subtask is not None:
            if each.from_subtask not in answers:
                missing.append(each.from_subtask)
                continue
            value = answers[each.from_subtask]
        else:
            value = each.value or ""
        if each.name:
            named[each.name] = value
        else:
            unnamed.append(value)
    return ResolvedInputs(named=named, unnamed=tuple(unnamed), missing=tuple(missing))


@dataclass(frozen=True)
class ValueProvenance:
    """A bound step's run values grouped by what is known of each (``value_provenance``, bd fix-0zlz).

    ``given``: the values the user wrote or accepted (``{field: value}``). ``shared``: a value the step's goal writes
    fewer times than the run gave it to fields, as ``(the value, times written, [fields])``: which field the user meant is
    not known. ``inferred``: the values worked out from the request and not written in it (``{field: value}``)."""

    given: dict = field(default_factory=dict)
    shared: list = field(default_factory=list)
    inferred: dict = field(default_factory=dict)


def value_provenance(item: SubTask, values: Mapping[str, Any], *, reviewed: bool,
                     shown: Mapping[str, Any] = ()) -> ValueProvenance:
    """*values* (a bound step's run values, ``ReviewedValues.values``) grouped by what is known of each (bd fix-0zlz).
    No model call.

    ``given``: on a turn whose review the user accepted (*reviewed*) every value the review showed (*shown*:
    ``ReviewedValues.shown``); on any turn an input the user typed (at a value question or as a review edit: an input of
    *item* that is not ``drafted`` and not ``from sub-task N``); and a drafted value the step's goal writes
    (``rules.written_count`` by ``rules.member_key``: case, spacing and dashes ignored) as often as the step's drafted
    values hold it or more. ``shared``: a drafted value the goal writes, held by more of the step's drafted values than
    the goal writes it. ``inferred``: every other value (a value drafted at run time, a bool the request does not write
    as a value, a choice read from the request's meaning)."""
    from fastworkflow.parameters import rules

    typed = {each.name for each in item.inputs
             if each.name and not each.drafted and each.from_subtask is None and each.value is not None}
    shown = dict(shown or {})
    goal = rules.member_key(item.goal)

    def users(name: str) -> bool:
        return name in typed or (reviewed and name in shown)

    holders: dict[str, list[str]] = {}
    for name, value in values.items():
        if value is not None and not users(name):
            holders.setdefault(rules.member_key(value), []).append(name)
    result = ValueProvenance()
    shared: dict[str, tuple] = {}
    for name, value in values.items():
        if value is None:
            continue
        if users(name):
            result.given[name] = value
            continue
        key = rules.member_key(value)
        written = rules.written_count(key, goal) if key else 0
        if not written:
            result.inferred[name] = value
        elif len(holders[key]) <= written:
            result.given[name] = value
        elif key not in shared:
            shared[key] = (str(value), written, list(holders[key]))
    result.shared.extend(shared.values())
    return result


def run_text(item: SubTask, resolved: ResolvedInputs) -> str:
    """The text a sub-task's run gets: its goal, its inputs and its desired outcome."""
    given = [f"{name}={value}" for name, value in resolved.named.items()] + list(resolved.unnamed)
    parts = []
    if given:
        parts.append("inputs: " + ", ".join(given))
    if item.outcome:
        parts.append(f"desired outcome: {item.outcome}")
    return f"{item.goal} ({'; '.join(parts)})" if parts else item.goal


# ----------------------------------------------------------------------
# The run of a reviewed sub-task (fix-48np.1): the inputs the review showed are the values that run
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class ReviewedValues:
    """A bound sub-task's values at run time: the ones the review showed (``shown``), the ones drafted at run time
    because the review never drafted the sub-task for its means (``drafted_at_run``), and the required fields still
    without a value (``unbound``)."""

    shown: dict[str, str] = field(default_factory=dict)
    drafted_at_run: dict[str, str] = field(default_factory=dict)
    unbound: tuple[str, ...] = ()

    @property
    def values(self) -> dict[str, str]:
        return {**self.drafted_at_run, **self.shown}


def reviewed_values(workflow, item: SubTask, resolved: ResolvedInputs, required: list[str], *,
                    earlier: list[SubTask], answers: Mapping[int, str], part: Optional[int] = None) -> ReviewedValues:
    """The values a bound sub-task runs with, when drafting is on (fix-48np.1).

    The inputs the review bound (*resolved*: drafted, edited by the user, or ``from sub-task N``) are presets: never
    extracted again. Only a sub-task the draft did not draft for its current means (``SubTask.drafted_means``: the
    draft failed, or the user added it) that leaves a *required* field unbound has its unbound fields drafted at run
    time, from the goal, by the draft's own function (``draft_inputs``: the shared extractor, its retry and the typed
    fill fallback), so the draft and the run follow the same rules. A sub-task the draft did draft is not drafted again.
    *part* is the number of the run part, put on the run-time draft's ``fw.parameters`` span.
    """
    shown = shown_values(workflow, item, resolved, answers)
    found: dict[str, str] = {}
    if item.drafted_means != item.means.name and any(name not in shown for name in required):
        drafted = draft_inputs(workflow, item, item.goal, earlier, part=part)
        unbound = [each for each in (drafted.inputs if drafted is not None else ()) if each.name not in shown]
        found = dict(resolve_inputs(SubTask(goal=item.goal, inputs=unbound), answers).named)
    values = {**found, **shown}
    # a field whose drafted value the checks refused is unbound too, required or not: the run never falls back to its
    # default (bd fix-wsnf); the agent takes over with the refusal
    refused = [name for name in item.refused_values if name not in values]
    return ReviewedValues(shown=shown, drafted_at_run=found,
                          unbound=tuple(dict.fromkeys([*(name for name in required if name not in values), *refused])))


def shown_values(workflow, item: SubTask, resolved: ResolvedInputs, answers: Mapping[int, str]) -> dict[str, str]:
    """``{field: value}``: the values of a bound sub-task the review showed (or the gate settled, for a part nobody
    reviewed), as the run reads them: its named inputs (*resolved*), with a ``from sub-task N`` input whose N gave a typed
    ``Output`` taken from that output's declared producer field (left out when the output holds none). No model call:
    values a run drafts because the draft never drafted the step are not among them (``reviewed_values``)."""
    shown = dict(resolved.named)
    for name, value in _produced_fields(workflow, item, answers).items():
        if value is None:
            # Sub-task N's typed output does not hold this input: N cannot produce it, so it has no value (its whole
            # output is not the value), and the run's checks refuse it as missing.
            shown.pop(name, None)
        else:
            shown[name] = value
    return shown


def runs_as_shown(workflow, item: SubTask, shown: Mapping[str, str], params: Mapping[str, Any]) -> bool:
    """Whether a call of *item*'s bound command with the validated values *params* (its ``Input`` as
    ``model_dump(mode="json")``, what the approval gate fingerprints) runs the values the review showed, *shown*
    (``shown_values``), and nothing else (bd fix-71h4). No model is called. The shown values are first put through the
    run's own checks on the step's checked text (the guards, then the ``Input``'s validators, as ``validator_rewrites``
    does), so a validator's rewrite of a shown value (a name in its declared spelling) and a default the guards fill count
    as the shown value; each field then matches when neither side gives a value (``check.is_given_value``: a default, or
    the extractor's "not given") or both give the same one (``_same_value``: case, quotes and spacing ignored). A value
    the call gives that was not shown, a shown value the call leaves out, or any other value is not a match. When the
    shown values cannot be checked (a guard or a validator refuses them) they are compared as shown."""
    from fastworkflow.intent import intent_loop
    from fastworkflow.parameters import check as one_guard
    from fastworkflow.parameters import command_arguments

    command = checked_command(workflow, item)
    fields = getattr(getattr(command, "input_model", None), "model_fields", None) or {}
    expected: dict[str, Any] = dict(shown)
    if command is not None and fields:
        try:
            raw = {p.name: shown.get(p.name) for p in command.params}
            with intent_loop.on_owner_record(workflow, command.name), counted_in_request(item):
                text = checked_text(item)
                guarded, _notes = command_arguments.check_arguments(command, raw, text)
                written = command_arguments.check_input(command, guarded, text, workflow)
            expected = {**guarded, **written}
        except Exception as exc:  # noqa: BLE001 - refused or unreadable: the shown values are compared as they are
            logger.debug("shown values of %s not checked (%s: %s)", item.means.name, type(exc).__name__, exc)
    names = list(fields) or sorted(set(params) | set(shown))
    for name in names:
        info = fields.get(name)
        default = None if info is None or info.is_required() else info.get_default(call_default_factory=True)
        call, want = params.get(name), expected.get(name)
        call_given = call is not None and call != "" and one_guard.is_given_value(call, default)
        want_given = want is not None and want != "" and one_guard.is_given_value(want, default)
        if not call_given and not want_given:
            continue
        if call_given and want_given and (
                _same_value(_input_text(want), call) or (name in shown and _same_value(shown[name], call))):
            continue
        return False
    return True


def _produced_fields(workflow, item: SubTask, answers: Mapping[int, str]) -> dict[str, Optional[str]]:
    """``{field: value}`` for the ``from sub-task N`` inputs of *item* whose sub-task N's output is a JSON object (a typed
    ``Output``): the value of the producer field the input's field declares (``from_command_output="find_book.book_uids"``),
    the one element of a one-element list, or None when that output holds none (N cannot produce the input, a field that
    declares no producer included). An input whose N answered in text keeps N's whole output (``resolve_inputs``)."""
    from fastworkflow import ModuleType, RoutingRegistry

    try:
        params_class = RoutingRegistry.get_definition(workflow.folderpath).get_command_class(
            item.means.name, ModuleType.COMMAND_PARAMETERS_CLASS)
    except Exception:  # noqa: BLE001 - no declared producers: the whole output stands
        return {}
    fields = getattr(params_class, "model_fields", {}) or {}
    out: dict[str, str] = {}
    for each in item.inputs:
        if each.from_subtask is None or not each.name or each.name not in fields \
                or each.from_subtask not in answers:
            continue
        extra = fields[each.name].json_schema_extra
        refs = (extra.get("available_from") or ()) if isinstance(extra, dict) else ()
        try:
            output = json.loads(answers[each.from_subtask])
        except (TypeError, ValueError):
            continue
        if not isinstance(output, dict):
            continue
        out[each.name] = None
        for ref in refs:
            key = str(ref).rpartition(".")[2]
            if key in output:
                value = output[key]
                if isinstance(value, list) and len(value) == 1:
                    value = value[0]
                out[each.name] = _input_text(value)
                break
    return out


def _same_value(shown: str, ran: Any) -> bool:
    """Whether a value that ran is the value the review showed: the same text, ignoring case, surrounding quotes and
    space (the checks may take the request's own spelling of it)."""
    def norm(text: str) -> str:
        return " ".join(str(text).strip().strip("\"'`").split()).casefold()

    return norm(shown) == norm(_input_text(ran) if not isinstance(ran, str) else ran)


def validator_rewrites(workflow, item: SubTask, values: Mapping[str, Any]) -> dict[str, Any]:
    """``{field: value}``: what the bound command's own ``Input`` validators make of *values* (the reviewed values a
    bound step is about to run with), for each field they rewrite (bd fix-btvd). No model is called: the run's own
    checks in the run's order on the run's text (``checked_text``, the text ``BoundCommandStep`` gives the command's
    validators): the guards (``command_arguments.check_arguments``), then the validators (``check_input``, which keeps a
    rewrite only when they pass). A field counts only when the guards left its value as shown (``_same_value``), so the
    whole difference is the validators'. Empty when the validators rewrite nothing, refuse, or the check cannot be made
    (the binding record then keeps any difference as a deviation)."""
    from fastworkflow.intent import intent_loop
    from fastworkflow.parameters import command_arguments

    if item.means.kind != MEANS_PLAIN or workflow is None or not values:
        return {}
    try:
        command = checked_command(workflow, item)
        if command is None or command.input_model is None:
            return {}
        raw = {p.name: values.get(p.name) for p in command.params}
        with intent_loop.on_owner_record(workflow, command.name), counted_in_request(item):
            text = checked_text(item)
            guarded, _notes = command_arguments.check_arguments(command, raw, text)
            written = command_arguments.check_input(command, guarded, text, workflow)
    except Exception as exc:  # noqa: BLE001 - only an explanation of a difference; without it the difference stands
        logger.debug("validator rewrites of %s not worked out (%s: %s)", item.means.name, type(exc).__name__, exc)
        return {}
    return {name: value for name, value in written.items()
            if name in values and _same_value(values[name], guarded.get(name))}


def binding_record(number: int, item: SubTask, reviewed: Optional[ReviewedValues], ran: Optional[Mapping[str, Any]],
                   deviation: Optional[str] = None, rewrites: Optional[Mapping[str, Any]] = None, *,
                   failed: Optional[str] = None, agent_ran: Optional[Mapping[str, Any]] = None,
                   part: Optional[int] = None) -> dict:
    """One sub-task's shown == run record for the turn span's ``subtask_bindings`` (fix-48np.1).

    *number* (``subtask``) is the step's number in the plan the run has; *part* (``part``) is the number of the
    ``fw.run.part`` it ran as, the turn's own number for it, which also counts the parts dropped at resolve, so the
    record joins its run part (bd fix-yaba; the caller reads it from the run's numbering, never works it out again).

    *ran* is the arguments the bound command ran with in code's own dispatch of the part (None when that dispatch did
    not reach the command); never the arguments of a later call the agent made (bd fix-noiw). A deviation is recorded
    when the review's values were refused or left a required field unbound (the agent then handled the sub-task, F2),
    a value was drafted at run time (it was not shown), or a value that ran is not the one shown and is not the
    command's own validators' rewrite of it.

    *rewrites* (``validator_rewrites``): the values the command's validators make of the shown ones. A shown value
    that ran as its validators' rewrite (a plural made singular, a name in its declared spelling) is no deviation: it is
    recorded under ``rewritten`` as ``{field: {"shown": ..., "ran": ...}}`` (bd fix-btvd; the key is present only when
    there is one), so "ran a value other than the one shown" means a change the command's validators did not make.

    *failed* (bd fix-noiw): the command's own message when it ran with *ran* and failed (``fastworkflow.Refused`` or an
    error it raised). The shown values did run, so ``match`` stays true when they are the values that ran; the failure
    is recorded once under ``failed``, a fact of the run and not a deviation. *agent_ran*: the values of the agent's
    own first successful run of the command after code's run did not succeed (it took the part over), under
    ``agent_ran``. Each key is present only when set.
    """
    shown = dict(reviewed.shown) if reviewed is not None else {}
    reasons = [deviation] if deviation else []
    rewritten: dict[str, dict[str, str]] = {}
    if reviewed is not None and reviewed.drafted_at_run:
        reasons.append(f"drafted at run time: {', '.join(sorted(reviewed.drafted_at_run))}")
    if ran is None and not reasons:
        reasons.append("the bound command did not run with the reviewed inputs")
    if ran is not None:
        differs = sorted(name for name, value in shown.items() if name not in ran or not _same_value(value, ran[name]))
        for name in list(differs):
            if name in (rewrites or {}) and _same_value(_input_text(rewrites[name]), ran[name]):
                rewritten[name] = {"shown": shown[name], "ran": _input_text(ran[name])}
                differs.remove(name)
        if differs:
            reasons.append(f"ran a value other than the one shown: {', '.join(differs)}")
    # ``command``: the bare command name the step is bound to (None for an ad hoc step); the span never stores a means'
    # text form (``plain:NAME``, ``from_scratch``), span contract 74, bd fix-xmir
    record = {"subtask": number, "part": part, "command": item.means.name or None, "shown": shown,
              "ran": {name: _input_text(value) for name, value in ran.items()} if ran is not None else None,
              "match": not reasons, "deviation": "; ".join(reasons) or None}
    if rewritten:
        record["rewritten"] = rewritten
    if failed:
        record["failed"] = failed
    if agent_ran is not None:
        record["agent_ran"] = as_input_texts(agent_ran)
    return record


def as_input_texts(values: Mapping[str, Any]) -> dict[str, str]:
    """*values* as a binding record holds them: each as an input's text (``_input_text``)."""
    return {name: _input_text(value) for name, value in values.items()}
