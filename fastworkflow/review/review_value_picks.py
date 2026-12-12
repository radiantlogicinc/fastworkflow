"""Value picks for the review's free-text reader (bd fix-odrk).

A reply such as "X is a group, not a login" corrects one input value of one step. The free-text reader (a generative
model) often rewrites the goal, picks the wrong field (two fields of one command can share a choice member) or leaves
the value out. Here code lists the value edits the reply can mean, and the remote decision model (Jev) picks among them:

1. ``candidates``: from the review as shown and each bound step's declared inputs, with no model call:
   - every declared choice member of a choice input that the reply writes at word boundaries by its key
     (``rules.member_written``); a member's plain plural ("rights" for ``right``) counts too, but only when no member
     of that input has the plural's key;
   - quoted spans ('...', "...", `...`) and bare name-like spans (runs of words that start with a capital letter or a
     digit, or hold an underscore; one that starts a sentence only when the review also writes it) for each free-text
     input, never a span that is an input name or a choice member of the command;
   - a clear of an optional input whose current value (or name) the reply writes, when the reply has a remove cue
     (remove, drop, clear, delete, without, leave ... empty, don't filter/limit/restrict, empty);
   - only the steps the reply names (``review_step_refs.step_numbers``), else every step; never an input that takes
     an earlier step's output; never a value equal to the current one; at most ``MAX_CANDIDATES``, in the order choice
     members, clears, quoted spans, bare spans.
2. ``remote_picks``: Jev is asked which ONE further change the reply asks for (or "none of these"), at most
   ``MAX_CALLS`` times: each accepted pick (probability at least ``ACCEPT_THRESHOLD``) removes the other candidates of
   its input and the same step's candidates of the same value on other inputs; the first "none of these" or answer
   below the bar ends it. No key, a failed call (reported through ``remote_outage.report``) or no candidate gives no
   pick, and the reader's reading stands as it is.
3. ``merged``: a pick overrides the reader's edit of the same step and input and is added when the reader read nothing
   for that input; a reader's setting of the picked value on ANOTHER input of the same step is dropped too (two inputs
   that share a choice member: the pick says which one the reply meant); the reader's other edits stand. The picks go
   through the reader's own post-model code (``_proposed_edits_to_engine``) and the merged edits through the review's checks (``apply_edits``, the declared
   choices); when they fail, the reader's edits stand unchanged. A pick never passes through the reader's quoted-name
   completion, so a quoted phrase of the reply never becomes another input beside it.
4. The structural rule (bd fix-sw9q; ``Waiting.structural``, applied by ``review_proposals.model_edit_reader``): when
   the reader's own reading of the reply changes nothing, as the engine judges it where it validates the reader's
   edits (``review_engine._validate_edits_decision`` gives no edit: no edit, edits that change nothing, refused, or an
   accept of the plan as shown), or the reader read nothing or was refused (but not a question about a command name or
   about which step is meant), the FIRST answer is applied when it names a candidate, so it ranks ahead of "none of
   these", whatever its probability, and the picking goes on from it with every later pick at the bar. No edit
   competes with it, and the review is read back as after any edit, so nothing runs without a yes.

The reader always runs (whether a reply is fully explained by picks cannot be decided in code); the picks are asked
for in a background thread while it runs (``start``, ``Waiting``), joined for at most one remote call's own timeout;
when the reader raises, the thread is told to stop and joined the same way. When the reader read nothing, the picks
alone are the reading. ``FW_REVIEW_VALUE_PICKS=off`` turns the stage off; it needs ``JEV_API_KEY``.

No ``from __future__ import annotations``: the ``Choice`` annotation of the signature must be evaluated.
"""
import concurrent.futures
import re
import threading
from dataclasses import dataclass
from typing import Optional

import dspy
from dspy.experimental import Choice

from fastworkflow.parameters.rules import fold, member_key, member_written, written_at
from fastworkflow.utils.logging import logger

#: The setting that turns the stage off (``off``, ``0`` or ``false``); on by default.
VALUE_PICKS_SETTING = "FW_REVIEW_VALUE_PICKS"
#: A pick is applied only at or above this probability.
ACCEPT_THRESHOLD = 0.9
#: The most candidate edits offered for one reply.
MAX_CANDIDATES = 12
#: The most remote calls for one reply.
MAX_CALLS = 4
#: The option that ends the picks.
NONE_OF_THESE = "none of these"
#: A candidate that clears the input.
CLEAR = ""
#: The keys of the pick facts that hold the first answer when it named a candidate below the bar, and the candidates
#: left after it (``remote_picks``; read by ``Waiting.structural``).
FIRST_BELOW_BAR = "_first_below_bar"
LEFT_AFTER_FIRST = "_left_after_first"

_QUOTED = re.compile(r"(?<![A-Za-z0-9])'([^']{1,80}?)'(?![A-Za-z0-9])|\"([^\"]{1,80}?)\"|`([^`]{1,80}?)`")
_TOKEN = re.compile(r"[A-Za-z0-9][\w\-]*")
_CLEAR_CUE = re.compile(
    r"\b(remove|drop|clear|delete|without|leave\b[^.;]{0,40}\bempty|don'?t\s+(?:filter|limit|restrict)"
    r"|do not\s+(?:filter|limit|restrict)|not\s+limit|empty)\b", re.I)


@dataclass(frozen=True)
class Candidate:
    """One value edit the reply can mean: set *field* of step *step* to *value* (``CLEAR``: remove it)."""

    step: int
    field: str
    value: str
    kind: str          # choice | clear | quoted | bare
    current: Optional[str]
    goal: str
    description: str

    @property
    def label(self) -> str:
        return f"step {self.step}: {self.field}={self.value if self.value != CLEAR else '(empty)'}"

    def edit_text(self) -> str:
        """The ``inputs`` edit the pick is applied as."""
        if self.value == CLEAR:
            return f"{self.field}="
        quote = '"' if "'" in self.value else "'"
        return f"{self.field}={quote}{self.value}{quote}"


def enabled() -> bool:
    import fastworkflow

    value = str(fastworkflow.get_env_var(VALUE_PICKS_SETTING, default="on") or "on").strip().lower()
    return value not in ("off", "0", "false")


# ---------------------------------------------------------------- candidates (code only)

def quoted_spans(reply: str) -> list[str]:
    spans: list[str] = []
    for match in _QUOTED.finditer(reply):
        span = next(group for group in match.groups() if group is not None).strip()
        if span and span not in spans:
            spans.append(span)
    return spans


def bare_spans(reply: str, shown: str) -> list[str]:
    """Runs of name-like words (a capital letter or digit first, or an underscore inside) joined by single spaces. A
    run that starts a sentence loses its leading words the review as shown does not write ("Please", "In")."""
    spans: list[str] = []
    text = _QUOTED.sub(" , ", reply)
    for sentence in re.split(r"(?<=[.;:!?])\s+|\n", text):
        tokens = list(_TOKEN.finditer(sentence))
        runs, run, previous_end = [], [], None
        for token in tokens:
            word = token.group(0)
            name_like = word[0].isupper() or word[0].isdigit() or "_" in word
            joined = previous_end is not None and sentence[previous_end:token.start()] == " "
            if name_like and (not run or joined):
                run.append(token)
            else:
                if run:
                    runs.append(run)
                run = [token] if name_like else []
            previous_end = token.end()
        if run:
            runs.append(run)
        for run in runs:
            words = [token.group(0) for token in run]
            if run[0].start() == tokens[0].start():
                while words and words[0] not in shown:
                    words.pop(0)
            span = " ".join(words).strip("-_")
            if span and span.lower() not in ("i", "step", "steps") and not span.isdigit() and span not in spans:
                spans.append(span)
    return spans


def _plural_written(member: str, members: tuple, reply: str) -> bool:
    plural = f"{member}s"
    return (not member.endswith("s") and member_key(plural) not in {member_key(each) for each in members}
            and member_written(plural, reply))


def candidates(proposal, reply: str) -> list:
    """The value edits *reply* can mean for the bound steps of *proposal* (a ``SubTaskProposal``), best kinds first,
    at most ``MAX_CANDIDATES``. Empty outside a ``workflow_scope``."""
    from fastworkflow.review.review_proposals import SubTaskProposal, declared_params
    from fastworkflow.review.review_step_refs import step_numbers

    if not isinstance(proposal, SubTaskProposal) or not reply or not reply.strip():
        return []
    items = list(proposal.items)
    named = set(step_numbers(reply, len(items)))
    shown = " ".join([item.goal for item in items] + [each.value or "" for item in items for each in item.inputs])
    quoted_all = quoted_spans(reply)
    bare_all = [span for span in bare_spans(reply, shown) if span not in quoted_all]
    clear_cue = bool(_CLEAR_CUE.search(reply))
    folded = fold(reply).lower()
    buckets: dict[str, list] = {"choice": [], "clear": [], "quoted": [], "bare": []}
    seen: set = set()
    for number, item in enumerate(items, 1):
        if named and number not in named:
            continue
        if item.means.kind != "plain" or not item.means.name:
            continue
        params = declared_params(item.means.name)
        if not params:
            continue
        linked = {each.name for each in item.inputs if each.name and each.from_subtask is not None}
        held = {each.name: each.value for each in item.inputs if each.name and each.from_subtask is None
                and each.value not in (None, "")}
        vocabulary = {member_key(p.name) for p in params} | {member_key(v) for p in params for v in p.values}

        def add(kind: str, param, value: str) -> None:
            current = held.get(param.name)
            if value == CLEAR:
                if current is None:
                    return
            elif current is not None and member_key(current) == member_key(value):
                return
            key = (number, param.name, member_key(value))
            if key in seen:
                return
            seen.add(key)
            buckets[kind].append(Candidate(step=number, field=param.name, value=value, kind=kind, current=current,
                                           goal=item.goal, description=param.desc or ""))

        for param in params:
            if param.name in linked or param.type in ("bool", "int", "float"):
                continue
            if param.values:
                for member in param.values:
                    if member_written(member, reply) or _plural_written(member, param.values, reply):
                        add("choice", param, member)
            current = held.get(param.name)
            if clear_cue and current is not None and not param.required and (
                    member_written(current, reply) if param.values
                    else written_at(current, folded) >= 0 or member_written(param.name, reply)):
                add("clear", param, CLEAR)
            if not param.values and param.type == "str":
                for span in quoted_all:
                    if member_key(span) not in vocabulary:
                        add("quoted", param, span)
                for span in bare_all:
                    if member_key(span) not in vocabulary:
                        add("bare", param, span)
    listed = buckets["choice"] + buckets["clear"] + buckets["quoted"] + buckets["bare"]
    return listed[:MAX_CANDIDATES]


# ---------------------------------------------------------------- the remote decision

def _short(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def member_clause(member: str, description: str) -> str:
    """The clause of an input's description that says what one choice means ("controls (the controls it trips)")."""
    for part in re.split(r";|\.\s", description or ""):
        part = part.strip()
        if ":" in part.split("(")[0]:
            part = part.split(":", 1)[1].strip()
        if re.match(re.escape(member) + r"\b", part):
            return part
    return ""


def describe(candidate: Candidate) -> str:
    """One plain line: the step's goal, the change, the current value, what the input (and the choice) means."""
    change = (f"clear {candidate.field} (leave it empty)" if candidate.value == CLEAR
              else f"set {candidate.field} to '{candidate.value}'")
    now = f"now '{candidate.current}'" if candidate.current is not None else "now empty"
    description = candidate.description
    clause = member_clause(candidate.value, description) if candidate.kind == "choice" else ""
    if clause:
        head = description.split(":", 1)[0] if ":" in description.split("(")[0] else ""
        meaning = f"{candidate.field}: {head + ': ' if head else ''}{clause}"
    else:
        meaning = f"{candidate.field}: {_short(description, 140)}"
    return f"In step {candidate.step} ({_short(candidate.goal, 90)}), {change} ({now}). {meaning}"


def steps_text(proposal) -> str:
    lines = []
    for number, item in enumerate(proposal.items, 1):
        inputs = ", ".join(each.render() for each in item.inputs) or "none"
        runs = item.means.name if item.means.kind == "plain" and item.means.name else "no command (the agent works it out)"
        lines.append(f"{number}. {_short(item.goal, 220)} (inputs: {inputs}; runs: {runs})")
    return "\n".join(lines)


def value_edit_signature(options: tuple):
    class ChooseValueEdit(dspy.Signature):
        """Decide which further change to an input value of a planned step a user's reply to the review asks for."""

        steps: str = dspy.InputField(desc="the planned steps as shown to the user, each with its input values")
        reply: str = dspy.InputField(desc="the user's reply to the review")
        already: str = dspy.InputField(desc="changes already taken from this reply")
        edit: Choice[options] = dspy.OutputField(
            desc="Which one further change of an input value does the reply ask for? 'none of these' if no further "
                 "change.")

    return ChooseValueEdit


def remote_picks(proposal, reply: str, listed: list, facts: Optional[dict] = None,
                 stop: Optional[threading.Event] = None, already: tuple = ()) -> list:
    """The candidates Jev picks for *reply*, in order, each at or above ``ACCEPT_THRESHOLD``; empty without a key, on
    a failed call, or when nothing is picked. *facts* gets ``calls``, ``failed`` and the probabilities. *stop*, once
    set, ends it before its next call (the reply was abandoned). *already* are picks taken before this call (the
    structural rule's continuation, ``Waiting.structural``). When the FIRST answer of a reply names a candidate below
    the bar, it is kept in *facts* (``FIRST_BELOW_BAR``, and the candidates left after it) for the structural rule and
    the picking ends as before. Never raises."""
    facts = facts if facts is not None else {}
    facts.setdefault("calls", 0)
    if not listed:
        return []
    from fastworkflow.agent import workflow_agent
    from fastworkflow.intent import remote_outage
    from fastworkflow.utils import dspy_utils

    try:
        lm = workflow_agent._jev_lm()
    except Exception:  # noqa: BLE001
        lm = None
    if lm is None:
        return []
    left = list(listed)
    picks: list = []
    steps = steps_text(proposal)
    try:
        while left and facts["calls"] < MAX_CALLS and not (stop is not None and stop.is_set()):
            options = tuple((each.label, describe(each)) for each in left) + (
                (NONE_OF_THESE, "The reply asks for none of these changes (any it asks for is already taken), or it "
                                "accepts, adds, removes, splits or merges steps, changes a step's command or goal, or "
                                "only explains."),)
            taken = "\n".join(f"- {each.label}" for each in [*already, *picks]) or "(none yet)"
            facts["calls"] += 1
            with dspy_utils.role_context("JEV", lm):
                choice = dspy.Predict(value_edit_signature(options))(steps=steps, reply=reply, already=taken).edit
            value, probability = workflow_agent._choice_value_and_probability(choice)
            facts.setdefault("answers", []).append((value, round(probability, 3)))
            if value == NONE_OF_THESE:
                break
            picked = next((each for each in left if each.label == value), None)
            if picked is None:
                break
            if probability < ACCEPT_THRESHOLD:
                if not picks and not already:
                    # The top answer names a candidate (so it ranks ahead of "none of these") but is below the bar:
                    # kept for the structural rule, which applies it only when the reader's reading changes nothing.
                    facts[FIRST_BELOW_BAR] = picked
                    facts[LEFT_AFTER_FIRST] = _left_after(left, picked)
                break
            picks.append(picked)
            left = _left_after(left, picked)
    except Exception as error:  # noqa: BLE001 - a failed pick leaves the reader's reading as it is
        marker = remote_outage.report(error, "review value pick")
        facts["failed"] = marker
        logger.info("the review's value picks failed (%s); the reader's reading stands", marker["error_class"])
        return []
    return picks


def _left_after(left: list, picked: Candidate) -> list:
    """The candidates still offered after *picked*: none of its input, none of the same step with its value."""
    return [each for each in left if not (each.step == picked.step and (
        each.field == picked.field or member_key(each.value) == member_key(picked.value)))]


class Waiting:
    """The picks being asked for in the background (``start``). ``wait()`` joins the thread for at most one remote
    call's own timeout (``dspy_utils.role_limits("JEV")``) and gives its picks, ``[]`` when it failed or did not end in
    time; ``abandon()`` (the reader raised: a guard question, a refusal, a stop) tells it to make no further call and
    joins it the same way. Neither raises, so the thread can never fail the reply."""

    def __init__(self, future: concurrent.futures.Future, stop: threading.Event, facts: dict):
        self._future, self._stop, self._facts = future, stop, facts

    def _join(self) -> list:
        from fastworkflow.utils import dspy_utils

        try:
            timeout, retries = dspy_utils.role_limits("JEV")
            return self._future.result(timeout=timeout * ((retries or 0) + 1))
        except concurrent.futures.TimeoutError:
            self._stop.set()
            self._facts["timed_out"] = True
            logger.info("the review's value picks did not end in time; the reader's reading stands")
            return []
        except BaseException:  # noqa: BLE001 - the stage is an extra; the reader stands
            logger.warning("the review's value picks failed", exc_info=True)
            return []

    def __call__(self) -> list:
        return self._join()

    def abandon(self) -> None:
        self._stop.set()
        self._join()

    def structural(self, proposal, reply: str) -> list:
        """The picks under the structural rule, for a reply whose reader's reading changes nothing: the first answer
        when it named a candidate below the bar (``FIRST_BELOW_BAR``), then the later picks, each at the bar as
        always, asked now (at most ``MAX_CALLS`` calls for the reply in all). Empty when the first answer was "none of
        these", no candidate, at or above the bar (the bar's own picks then stand) or no answer. Call after
        ``wait()``. Never raises: a failed later call leaves the first pick alone."""
        first = self._facts.get(FIRST_BELOW_BAR)
        if first is None:
            return []
        more = remote_picks(proposal, reply, list(self._facts.get(LEFT_AFTER_FIRST) or []), self._facts,
                            already=(first,))
        return [first, *more]


def start(proposal, reply: str, facts: dict) -> Optional[Waiting]:
    """The picks for *reply*, asked in a background thread while the reader reads it (``Waiting``), or None when the
    stage does not run (turned off, not a sub-task review, no candidate, no key). The thread runs under a copy of the
    caller's context with its span parenting (``tracing.traced_call``, as ``subtask_pool`` runs its calls), so its model
    calls are children of the review's edit span and carry the ``JEV`` role."""
    if not enabled():
        return None
    try:
        listed = candidates(proposal, reply)
    except Exception:  # noqa: BLE001 - the stage is an extra; the reader stands
        logger.warning("could not list the review reply's value candidates", exc_info=True)
        return None
    facts["candidates"] = len(listed)
    if not listed:
        return None
    from fastworkflow.agent import workflow_agent
    from fastworkflow.observability import tracing

    try:
        if workflow_agent._jev_lm() is None:
            return None
    except Exception:  # noqa: BLE001
        return None
    stop = threading.Event()
    pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="review-value-picks")
    future = pool.submit(tracing.traced_call(remote_picks, proposal, reply, listed, facts, stop))
    pool.shutdown(wait=False)
    return Waiting(future, stop, facts)


# ---------------------------------------------------------------- merging with the reader's edits

def merged(proposal, reader_edits: list, picks: list, reply: str) -> Optional[list]:
    """The reader's engine edits with *picks* applied: a pick replaces the reader's edit of the same step and input,
    or is added; every other edit of the reader stands. None when the picks do not pass the reader's post-model code
    or the merged edits fail the review's checks (the caller keeps the reader's edits)."""
    from fastworkflow.review.review_engine import Change, EditRefused, apply_edits
    from fastworkflow.review.review_proposals import (
        ProposedEdit, SubTaskInput, _FolderOnly, _folder_var, _input_edit_parts, _proposed_edits_to_engine,
        refused_choice_message)

    if not picks:
        return None
    try:
        # Not the reader's quoted-name completion: a pick sets one input to one listed value, and a quoted phrase of
        # the reply must not become another input beside it (``quoted_names=False``).
        engine_picks = _proposed_edits_to_engine(
            proposal, [ProposedEdit(op="change", index=each.step, field="inputs", value=each.edit_text())
                       for each in picks], reply_text=reply, quoted_names=False)
    except Exception as error:  # noqa: BLE001 - a pick the reader's own checks refuse is not applied
        logger.info("the review's value picks were not applied: %s", error)
        return None
    if not engine_picks:
        return None
    picked = {(each.step, each.field) for each in picks}
    # The reader's setting of a picked value on ANOTHER input of the same step is the shared-member confusion the
    # pick settles ("X is a member" read into ``connected=member`` when ``kind=member`` was meant): it is left out.
    picked_values = {(each.step, member_key(each.value)) for each in picks if each.value != CLEAR}

    def replaced(index: int, part: str) -> bool:
        piece = SubTaskInput.from_text(part)
        return (index, piece.name) in picked or (
            piece.from_subtask is None and (index, member_key(piece.value or "")) in picked_values)

    kept: list = []
    for edit in reader_edits:
        if not (isinstance(edit, Change) and edit.field == "inputs"):
            kept.append(edit)
            continue
        parts = _input_edit_parts((edit.value or "").strip())
        left = [part for part in parts if not replaced(edit.index, part)]
        if len(left) == len(parts):
            kept.append(edit)
        else:
            kept.extend(Change(index=edit.index, field="inputs", value=part) for part in left)
    edits = kept + list(engine_picks)
    try:
        edited = apply_edits(proposal, edits)
    except EditRefused as error:
        logger.info("the review's value picks were not applied: %s", error)
        return None
    folder = _folder_var.get()
    if folder and refused_choice_message(_FolderOnly(folder), edited) is not None:
        return None
    return edits
