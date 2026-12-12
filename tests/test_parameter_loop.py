"""The parameter clarification loop (fix-yu3l.4, ``fastworkflow/parameters/parameter_clarification.py``).

One loop asks for the values a command still lacks, whoever the caller is: a turn part bound to a command, or the CME's
parameter stage. The reply RESUMES THE PART THAT ASKED: the turn is not run again from its request, so the parts before it are not run a second time, there is no
second split and no second review, and the matcher is not asked about a part whose command is known.

First the pieces with no turn around them (the reader, the progress rule, the state and the upgrade of an old saved
session, the CME merge by name), then whole turns on the library example, driven as tests/test_refusal_gaps.py and
tests/test_no_agent_not_run_entries.py are: the real context on the annotated library copy, no agent model, the planner's split, the
matcher and the shared extractor's model scripted, and every model call or network connection refused.
"""
from __future__ import annotations

import json

import dspy
from dspy.utils import DummyLM
import pytest
from pydantic import BaseModel, Field

from fastworkflow.review import approval_binding
from fastworkflow.core import no_agent_mode
from fastworkflow.parameters import parameter_clarification as loops
from fastworkflow.parameters import command_arguments as pc
from fastworkflow.agent import workflow_agent
from fastworkflow.review.approval_binding import Surface
from fastworkflow.parameters.parameter_clarification import ParameterLoop
from fastworkflow.core.turn import TurnStatus
from fastworkflow.agent.workflow_agent import build_query_with_next_steps as REAL_BUILD
from fastworkflow.engine.workflow_execution_context import NOT_RUN_ARTIFACT, WorkflowExecutionContext
from tests.network_guard import refuse_network
from tests.scripted_extractor import ScriptedExtractor
from tests.test_approval_binding import _finish, annotated_library, todo  # noqa: F401
from tests.helpers_round1_gate import gated  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401
from tests.conftest import script_matcher
from tests.helpers_parameter_loop import (  # noqa: F401 - moved helpers and fixtures
    NOTE_PLAN, BOOK_PLAN, HOST, MEMBER, NOTE, ABOUT_EMMA, A_NOTE, ABOUT_DUNE, _offline, no_agent, _reply, _request,
    _runs, _loop, _single_note_part, _as_a_new_process, _TextPlanner)

# These turns bind the library's execution commands.
pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

NAMES = ["member", "text"]


def _lookups(env) -> list[tuple[str, str]]:
    """What the turn's book_by_title and note_member runs were given, in order: ``(command, value)``, one per run of a
    part (each an execution command, run once per part with no nested look-up)."""
    found = []
    for output in env.ctx._turn_outputs:
        name = str(output.command_name).rpartition("/")[2]
        if name in ("book_by_title", "note_member"):
            parameters = output.command_parameters
            key = "title" if name == "book_by_title" else "member"
            found.append((name, str(parameters.get(key) if isinstance(parameters, dict)
                                    else getattr(parameters, key, None))))
    return found


def _note_values(env) -> list[dict]:
    """The values each note_member run of the turn was given."""
    return [{"member": getattr(output.command_parameters, "member", None),
             "text": getattr(output.command_parameters, "text", None)}
            for output in env.ctx._turn_outputs if output.command_name == NOTE_PLAN]


EMMA_RAN = ("book_by_title", "Emma")
NOTE_RAN = ("note_member", MEMBER)
DUNE_RAN = ("book_by_title", "Dune")


# ======================================================================================================================
# The reader
# ======================================================================================================================

@pytest.mark.parametrize("reply, open_names, expected", [
    ("cancel", NAMES, ("decline", {})),
    ("Never mind.", NAMES, ("decline", {})),
    ("ok", [], ("free", {})),                                         # a yes accepts nothing
    ("yes", ["text"], ("values", {"text": "yes"})),                   # one value is open: the word is the value
    ("yes", NAMES, ("free", {})),                                     # two open: not readable
    ("member: Zed Quill", NAMES, ("values", {"member": "Zed Quill"})),
    ("MEMBER = Zed Quill\ntext: gone fishing", NAMES, ("values", {"member": "Zed Quill", "text": "gone fishing"})),
    ("please set member: Zed Quill", NAMES, ("free", {})),            # the name must open the line
    ("colour: red", NAMES, ("free", {})),                             # not one of the command's own parameters
    ("Zed Quill", ["member"], ("values", {"member": "Zed Quill"})),   # a bare value when exactly one is open
    ("Zed Quill", NAMES, ("free", {})),
    ("hmm, I am not sure", NAMES, ("values", {"member": "hmm", "text": "I am not sure"})),  # two parts, two open (rule e)
    ("", ["member"], ("free", {})),
])
def test_a_reply_is_read_strictly_and_in_code(reply, open_names, expected):
    assert loops.read_reply(reply, NAMES, open_names) == expected


def test_a_comma_separated_reply_fills_the_open_values_in_order():
    assert loops.read_reply("Zed Quill, gone fishing", NAMES, NAMES) == (
        "values", {"member": "Zed Quill", "text": "gone fishing"})
    # The part count must equal the number of open values, and no part may be empty.
    assert loops.read_reply("Zed Quill, gone, fishing", NAMES, NAMES) == ("free", {})
    assert loops.read_reply("Zed Quill, ", NAMES, NAMES) == ("free", {})


# ======================================================================================================================
# The loop: the progress rule, on the library's note_member (two required arguments), with no turn around it
# ======================================================================================================================

@pytest.fixture
def note_member(annotated_library):  # noqa: F811
    """note_member's values as the loop asks them."""
    from fastworkflow.parameters import command_arguments

    command = command_arguments.stated_input(str(annotated_library), NOTE_PLAN)
    assert command is not None
    return command


def _opened(command, request=A_NOTE, **kwargs):
    gaps = pc.argument_gaps(command, {p.name: None for p in command.params}, request)
    return loops.open_loop(command, gaps, request_text=request, **kwargs)


def test_the_first_question_names_every_missing_value_and_the_state_holds_them(note_member):
    loop, asked = _opened(note_member, origin=1)

    assert asked.kind == loops.ASK_AGAIN and "does not give the member and text" in asked.question
    assert asked.request == {"command": NOTE_PLAN, "missing": ["member", "text"], "invalid": [], "values": {}}
    assert (loop.command, loop.open, loop.asks, loop.stalled, loop.origin) == (
        NOTE_PLAN, ["member", "text"], 1, 0, 1)
    assert loop.question == asked.question and loop.request == asked.request
    assert "policy" not in loop.to_state() and "pending" not in loop.to_state()    # one asking rule: no policy, no flag


def test_a_reply_that_closes_one_value_keeps_it_and_asks_for_the_other(note_member):
    loop, _ = _opened(note_member)
    again = loops.advance(loop, f"member: {MEMBER}", note_member)

    assert again.kind == loops.ASK_AGAIN and again.question.endswith("Which text should I use? " + no_agent_mode.ANSWER_ONLY_NOTE)
    assert again.request["missing"] == ["text"] and again.request["values"] == {"member": MEMBER}
    assert loop.values == {"member": MEMBER} and loop.open == ["text"] and (loop.asks, loop.stalled) == (2, 0)
    done = loops.advance(loop, NOTE, note_member)                # one value is open: the bare reply is that value
    assert done.kind == loops.COMPLETE and loop.open == [] and loop.values == {"member": MEMBER, "text": NOTE}


def test_a_reply_that_closes_nothing_is_asked_once_more_then_the_loop_ends_naming_exactly_what_is_missing(note_member):
    loop, _ = _opened(note_member)
    again = loops.advance(loop, "hmm I am not sure", note_member)

    assert again.kind == loops.ASK_AGAIN and again.question.startswith(loops.RETRY) and loop.stalled == 1
    ended = loops.advance(loop, "still not sure", note_member)
    assert ended.kind == loops.EXHAUSTED and ended.missing == ("member", "text")
    assert ended.describe == "missing required arguments member, text"


def test_progress_starts_the_count_again_and_the_reason_never_names_a_value_that_was_given(note_member):
    loop, _ = _opened(note_member)
    loops.advance(loop, "hmm well", note_member)
    assert loop.stalled == 1
    loops.advance(loop, f"member: {MEMBER}", note_member)
    assert loop.stalled == 0 and loop.open == ["text"]
    loops.advance(loop, "", note_member)
    ended = loops.advance(loop, "", note_member)
    assert ended.kind == loops.EXHAUSTED and ended.missing == ("text",)
    assert ended.describe == "missing required argument text"


def test_cancel_declines_and_names_what_was_still_open(note_member):
    loop, _ = _opened(note_member)
    loops.advance(loop, f"member: {MEMBER}", note_member)

    declined = loops.advance(loop, "cancel", note_member)
    assert declined.kind == loops.DECLINED and declined.missing == ("text",)


def test_free_text_is_given_to_the_callers_extractor_and_only_what_was_open_is_taken(note_member):
    loop, _ = _opened(note_member)
    read = []

    def extract(text):
        read.append(text)
        return {"member": MEMBER, "text": "NOT_FOUND"}

    again = loops.advance(loop, f"it is for {MEMBER} I think", note_member, extract=extract)

    # The extractor read the request with the reply after it; the value it found closed one open value.
    assert read == [f"{A_NOTE}\nit is for {MEMBER} I think"]
    assert again.kind == loops.ASK_AGAIN and not again.question.startswith(loops.RETRY)
    assert loop.values == {"member": MEMBER} and loop.open == ["text"] and loop.stalled == 0


def test_an_extractor_that_fails_reads_nothing(note_member):
    loop, _ = _opened(note_member)

    def extract(text):
        raise RuntimeError("the extractor's model is away")

    again = loops.advance(loop, "it is for someone", note_member, extract=extract)
    assert again.kind == loops.ASK_AGAIN and again.question.startswith(loops.RETRY) and loop.stalled == 1


def test_a_reply_that_reads_as_nothing_is_no_progress_in_every_session_there_is_no_once_policy(note_member):
    """Step 6: the "once" policy (any reply kept as text for the part's own call, ``complete``) is gone. The same loop,
    given a reply nothing reads, asks again and counts it."""
    loop, _ = _opened(note_member)

    again = loops.advance(loop, "It is for Zed Quill.", note_member)
    assert again.kind == loops.ASK_AGAIN and loop.open == ["member", "text"] and (loop.asks, loop.stalled) == (2, 1)


def test_a_value_an_earlier_part_produces_is_never_open(note_member):
    """``not_asked``: the member comes from an earlier part of the turn, so only the text is the user's to give."""
    gaps = pc.argument_gaps(note_member, {"member": None, "text": None}, A_NOTE).from_earlier({"member"})
    assert gaps.names == ("text",)
    assert gaps.state_of("member") == (loops.STATE_EARLIER, "") and gaps.state_of("text") == (loops.STATE_MISSING, "")
    loop, asked = loops.open_loop(note_member, gaps, request_text=A_NOTE)
    assert asked.request["missing"] == ["text"] and asked.question.endswith("Which text should I use? " + no_agent_mode.ANSWER_ONLY_NOTE)

    done = loops.advance(loop, NOTE, note_member, not_asked={"member"})
    assert done.kind == loops.COMPLETE and loop.open == [] and loop.given == ["text"]


def test_a_readable_reply_that_leaves_a_value_open_asks_again_there_is_no_fallback_that_runs_the_part(note_member):
    loop, _ = _opened(note_member)

    again = loops.advance(loop, f"member: {MEMBER}", note_member)
    assert again.kind == loops.ASK_AGAIN and loop.open == ["text"] and loop.stalled == 0


def test_checks_that_still_refuse_after_the_reply_are_measured_against_the_last_question(note_member):
    """``reopen``: the loop said complete, the part ran its own (stricter) checks and they still refuse something."""
    loop, _ = _opened(note_member)
    assert loops.advance(loop, f"member: {MEMBER}\ntext: {NOTE}", note_member).kind == loops.COMPLETE
    still = loops.Extraction(missing=("text",), values={"member": MEMBER})

    again = loops.reopen(loop, note_member, still)             # member was closed: progress, a plain question
    assert again.kind == loops.ASK_AGAIN and not again.question.startswith(loops.RETRY) and loop.open == ["text"]
    assert loops.advance(loop, f"text: {NOTE}", note_member).kind == loops.COMPLETE
    again = loops.reopen(loop, note_member, still)             # nothing closed: asked once more
    assert again.kind == loops.ASK_AGAIN and again.question.startswith(loops.RETRY) and loop.stalled == 1
    assert loops.advance(loop, f"text: {NOTE}", note_member).kind == loops.COMPLETE
    assert loops.reopen(loop, note_member, still).kind == loops.EXHAUSTED


# ======================================================================================================================
# The state: plain data, and the upgrade of a session saved before the loop existed
# ======================================================================================================================

def test_the_loop_is_plain_data_and_survives_json(note_member):
    loop, _ = _opened(note_member, origin=1)
    loops.advance(loop, f"member: {MEMBER}", note_member)

    state = json.loads(json.dumps(loop.to_state()))
    assert ParameterLoop.from_state(state) == loop
    assert ParameterLoop.from_state(None) is None and ParameterLoop.from_state({}) is None
    # A key an earlier build did not write takes its default; a key this build does not know is an error (old saved
    # sessions are not supported).
    assert ParameterLoop.from_state({"command": NOTE_PLAN}) == ParameterLoop(command=NOTE_PLAN)
    with pytest.raises(TypeError):
        ParameterLoop.from_state({"command": NOTE_PLAN, "later_key": 1})


OLD_PINNED = {
    "skill_refusal_pending": True, "skill_refusal_answered": False,
    "refusal_progress": {"command": NOTE_PLAN, "open": ["text"], "stalled": 1, "asks": 3, "base": A_NOTE,
                         "given": {"member": MEMBER}, "question": "You chose ...", "params": ["member", "text"]},
    "pending_refusal_request": {"command": NOTE_PLAN, "confirm": True, "missing": ["text"], "invalid": [],
                                "values": {"member": MEMBER}},
    "suspended_user_message": f"{A_NOTE}\nmember: {MEMBER}", "subtasks": [],
}


def test_the_keys_of_an_old_saved_question_are_not_a_loop():
    """Old saved sessions are not supported (bd fix-o1lg): the keys a state carried before the loop existed are no
    loop, and nothing converts them."""
    assert not hasattr(loops, "loop_from_old_state")
    assert ParameterLoop.from_state(OLD_PINNED.get("parameter_loop")) is None


# ======================================================================================================================
# The CME stage: a reply written as name: value is merged by name
# ======================================================================================================================

class _TitleAndAuthor(BaseModel):
    title: str = Field(description="the book's title")
    author: str = Field(description="who wrote it")


def _merged(stored, reply):
    from fastworkflow._workflows.command_metadata_extraction.parameter_extraction import ParameterExtraction

    merged = ParameterExtraction._extract_and_merge_missing_parameters(stored, reply)
    return merged.title, merged.author


def test_the_cme_merge_reads_a_name_value_reply_by_name():
    from fastworkflow._workflows.command_metadata_extraction.parameter_extraction import NOT_FOUND

    both = _TitleAndAuthor.model_construct(title=NOT_FOUND, author=NOT_FOUND)
    # Stored whole before: "title: Dune" became the title.
    assert _merged(both, "title: Dune") == ("Dune", NOT_FOUND)
    assert _merged(both, "author=Frank Herbert") == (NOT_FOUND, "Frank Herbert")
    assert _merged(both, "title: Dune\nauthor: Frank Herbert") == ("Dune", "Frank Herbert")
    assert _merged(both, "author: Frank Herbert, title: Dune") == ("Dune", "Frank Herbert")
    # A value the user changes on the way is taken too, as long as the reply also fills something that was asked.
    one = _TitleAndAuthor.model_construct(title="Emma", author=NOT_FOUND)
    assert _merged(one, "title: Dune\nauthor: Frank Herbert") == ("Dune", "Frank Herbert")


def test_every_other_reply_takes_the_positional_merge_as_before():
    from fastworkflow._workflows.command_metadata_extraction.parameter_extraction import NOT_FOUND

    both = _TitleAndAuthor.model_construct(title=NOT_FOUND, author=NOT_FOUND)
    assert _merged(both, "Dune, Frank Herbert") == ("Dune", "Frank Herbert")
    # One part for two open values is unclear (rule e): nothing is filled and the question is asked again.
    assert _merged(both, "Dune") == (NOT_FOUND, NOT_FOUND)
    assert _merged(both, "Dune: Part Two") == (NOT_FOUND, NOT_FOUND)
    assert _merged(both, "the title: Dune") == (NOT_FOUND, NOT_FOUND)
    # With one value open the whole reply is it, a colon in it included (rule d).
    one = _TitleAndAuthor.model_construct(title="Emma", author=NOT_FOUND)
    assert _merged(one, "Dune: Part Two") == ("Emma", "Dune: Part Two")
    assert _merged(one, "the title: Dune") == ("Emma", "the title: Dune")
    # A named line sets a field the question showed (rule b): the title was shown with its value.
    assert _merged(one, "title: Dune") == ("Dune", NOT_FOUND)


# ======================================================================================================================
# Whole turns, no agent model: the reply resumes the part that asked
# ======================================================================================================================


def _review_fields(out, step: int) -> dict[str, str]:
    """``{name: state}`` of review step *step*'s fields (the review payload, bd fix-tlny.7)."""
    item = out.command_outputs[-1].command_response.artifacts["review"]["items"][step - 1]
    return {field["name"]: field["state"] for field in item["fields"]}


def _asked_at_part_two(env):
    """A turn of three parts that is reviewed: no value question is asked before the review (bd fix-tlny.5), so the
    review is the first thing the turn says, nothing has run, and part 2 (note_member, no member and no text in the
    request) shows both values open, which keep the review from being accepted."""
    asked = env.ctx.process_turn(f"{ABOUT_EMMA}; {A_NOTE}; {ABOUT_DUNE}", approval_surface=HOST)
    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    artifacts = asked.command_outputs[-1].command_response.artifacts
    assert "review" in artifacts and artifacts.get("question_kind") != "parameter", asked.answer
    assert _review_fields(asked, 2) == {"member": "missing", "text": "missing"}
    assert artifacts["review"]["items"][1]["blocking"] is True
    return asked


#: The reply that gives part 2's two values in the review.
NOTE_VALUES = f"change 2: member={MEMBER}; change 2: text={NOTE}"


def test_the_reply_completes_the_part_that_asked_then_one_review_then_every_part_runs_once(no_agent):
    asked = _asked_at_part_two(no_agent)
    ctx = no_agent.ctx

    # Nothing has run: every part is resolved, and the review, with part 2's values open, is the first thing it says.
    assert not _runs(no_agent, BOOK_PLAN) and _lookups(no_agent) == []
    assert ctx._waiting.kind == "review" and ctx._plan_resolution is None
    splits, matched = len(no_agent.splits), len(no_agent.matched)

    review = _reply(no_agent, NOTE_VALUES)

    # The values are in the review: nothing is missing now; still nothing has run.
    assert review.status is TurnStatus.AWAITING_USER, review.answer
    artifacts = review.command_outputs[-1].command_response.artifacts
    assert artifacts.get("question_kind") != "parameter" and len(artifacts["review"]["items"]) == 3
    assert _review_fields(review, 2) == {"member": "given", "text": "given"}
    assert _lookups(no_agent) == [] and ctx._plan_resolution is None
    done = _reply(no_agent, "yes")

    assert done.status is TurnStatus.COMPLETED, done.answer
    # Every part ran once, in order, with the values the user gave.
    assert _lookups(no_agent) == [EMMA_RAN, NOTE_RAN, DUNE_RAN] and len(_runs(no_agent, BOOK_PLAN)) == 2
    bindings = {record["subtask"]: record for record in ctx._turn_subtask_bindings}
    assert bindings[3]["ran"] == {"title": "Dune"}
    # note_member ran with the values the user gave; the library has no member of that name, so the command itself
    # refused it (its own refusal, not a missing value)
    assert _note_values(no_agent) == [{"member": MEMBER, "text": NOTE}]
    assert bindings[2]["shown"] == {"member": MEMBER, "text": NOTE}, bindings[2]
    # The shown values ran and the command refused them (bd fix-noiw): no deviation, the refusal under `failed`.
    assert bindings[2]["ran"] == {"member": MEMBER, "text": NOTE} and bindings[2]["match"] is True, bindings[2]
    assert "no member is named" in bindings[2]["failed"] and "agent_ran" not in bindings[2]
    reasons = [str(stop.get("reason")) for output in done.command_outputs
               for stop in output.command_response.artifacts.get("fw_not_run", [])]
    assert any("no member is named" in reason for reason in reasons), reasons     # the command's own message
    # No second split, and the matcher was not asked again.
    assert len(no_agent.splits) == splits == 1 and len(no_agent.matched) == matched
    assert ctx._turn_subtask_review == "reviewed"
    assert [line[:6] for line in done.answer.splitlines() if line.startswith("### ")] == ["### 1.", "### 2.", "### 3."]
    assert ctx._plan_resolution is None


def test_cancel_at_an_unreviewed_parts_value_question_drops_it_and_agent_n_sets_a_reviewed_step_aside(no_agent):
    """Replaces the test of a value question cancelled before a review (owner approval, bd fix-tlny.5 D4): a reviewed
    turn asks no value question any more. A single unreviewed part is still asked, and cancel drops it (not run, naming
    what was still missing); on a reviewed turn the step whose values are open is handed over in the review (``agent
    N``: with no agent model it is not run here) and the parts after it go on."""
    _single_note_part(no_agent)

    done = _reply(no_agent, "cancel")

    assert done.status is TurnStatus.COMPLETED, done.answer
    (stop,) = [stop for stop in done.command_outputs[-1].command_response.artifacts[NOT_RUN_ARTIFACT]
               if stop["command"] == NOTE_PLAN]
    assert stop["reason"] == "it was declined while its arguments member, text were still missing"
    assert _lookups(no_agent) == []

    no_agent.parts = [ABOUT_EMMA, A_NOTE, ABOUT_DUNE]
    _asked_at_part_two(no_agent)
    review = _reply(no_agent, "agent 2")

    assert review.status is TurnStatus.AWAITING_USER, review.answer
    items = review.command_outputs[-1].command_response.artifacts["review"]["items"]
    assert [item["goal"] for item in items] == [ABOUT_EMMA, A_NOTE, ABOUT_DUNE]
    assert items[1]["bound"] is False and items[1]["blocking"] is False
    done = _reply(no_agent, "yes")

    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _lookups(no_agent) == [EMMA_RAN, DUNE_RAN]
    assert [stop for stop in done.command_outputs[-1].command_response.artifacts[NOT_RUN_ARTIFACT]
            if stop.get("request") == A_NOTE]


def test_a_reply_with_no_progress_at_an_unreviewed_parts_question_is_asked_once_more_then_the_part_is_not_run(no_agent):
    """Replaces the test of a value question with no progress before a review (owner approval, bd fix-tlny.5 D4): the
    same asking rule on the one part of a turn that is not reviewed."""
    _single_note_part(no_agent)

    again = _reply(no_agent, "hmm I am not sure")
    assert again.status is TurnStatus.AWAITING_USER and again.answer.startswith("That did not give a value I could use.")
    assert _request(again)["missing"] == ["member", "text"] and _lookups(no_agent) == []
    done = _reply(no_agent, "really I am not sure")

    assert done.status is TurnStatus.COMPLETED, done.answer
    (stop,) = [stop for stop in done.command_outputs[-1].command_response.artifacts[NOT_RUN_ARTIFACT]
               if stop["command"] == NOTE_PLAN]
    assert "missing required arguments member, text" in stop["reason"]
    assert _lookups(no_agent) == [] and no_agent.ctx._waiting is None


def test_the_question_survives_a_save_and_the_reply_resumes_the_same_part_after_the_restore(no_agent):
    asked = _asked_at_part_two(no_agent)
    ctx = no_agent.ctx
    blob = json.loads(json.dumps(ctx.serialize_state(channel_id="loop-restore")))

    # The review is what is out (bd fix-tlny.5): the resolution is over, and the open values are the review's.
    assert blob["waiting"]["kind"] == "review" and blob["plan_resolution"] is None
    assert not {"parameter_loop", "plan_choice", "skill_refusal_pending", "skill_refusal_answered", "refusal_progress",
                "pending_refusal_request"} & set(blob)
    _as_a_new_process(ctx, blob)

    assert ctx._awaiting_user is True and ctx._resolution_pending is False
    assert ctx.waiting.question == asked.answer
    # After the restore the open values still block the accept.
    refused = _reply(no_agent, "yes")
    assert refused.status is TurnStatus.AWAITING_USER and _lookups(no_agent) == []
    assert "member and text are missing" in refused.answer, refused.answer
    splits = len(no_agent.splits)
    review = _reply(no_agent, NOTE_VALUES)
    assert review.status is TurnStatus.AWAITING_USER and _lookups(no_agent) == []
    done = _reply(no_agent, "yes")

    assert done.status is TurnStatus.COMPLETED
    assert _lookups(no_agent) == [EMMA_RAN, NOTE_RAN, DUNE_RAN]
    assert len(no_agent.splits) == splits == 1
    assert [line[:6] for line in done.answer.splitlines() if line.startswith("### ")] == ["### 1.", "### 2.", "### 3."]
    assert _note_values(no_agent) == [{"member": MEMBER, "text": NOTE}]      # it ran with them (and refused the member)


def test_a_session_saved_before_the_loop_existed_is_ignored(no_agent):
    """A hand-built old blob: a pending value question as an earlier build saved it (the flags, the
    progress record, the request data, a ``parameter_loop`` and a ``plan_choice`` key), with no ``plan_resolution`` key.
    Old saved sessions are not supported (bd fix-o1lg): those keys are ignored, so no question is pending after the
    restore."""
    ctx = no_agent.ctx
    # The command named exactly: one part the user named, so its values are asked at the gate (no review).
    no_agent.parts = [NOTE_PLAN]
    first = ctx.process_turn(NOTE_PLAN, approval_surface=HOST)
    assert first.status is TurnStatus.AWAITING_USER and first.command_outputs[-1].command_response.artifacts.get(
        "question_kind") == "parameter", first.answer
    blob = json.loads(json.dumps(ctx.serialize_state(channel_id="old-blob")))
    blob.pop("plan_resolution")
    new = blob.pop("waiting")["payload"]["loop"]
    blob.update({
        "skill_refusal_pending": True, "skill_refusal_answered": False,
        "refusal_progress": {"command": NOTE_PLAN, "open": ["member", "text"], "stalled": 0, "asks": 1, "base": A_NOTE,
                             "given": {}, "question": first.answer, "params": ["member", "text"]},
        "pending_refusal_request": dict(new["request"]),
        "parameter_loop": dict(new), "plan_choice": {"origin": 0, "choices": [{"name": "x"}], "pending": True},
    })
    _as_a_new_process(ctx, blob)

    assert ctx._plan_resolution is None and ctx._resolution_pending is False
    assert not {"refusal_progress", "skill_refusal_pending", "pending_refusal_request", "parameter_loop",
                "plan_choice"} & set(ctx.serialize_state(channel_id="old-blob"))


def test_a_value_bound_to_an_earlier_part_is_never_asked_for(no_agent, monkeypatch):
    """The note's member is declared to come from part 1's output ("from sub-task 1", what a field's
    ``from_command_output`` gives): the question asks for the text only, and nobody is asked for the member."""
    from fastworkflow.review import review_proposals

    real = review_proposals._producers
    monkeypatch.setattr(review_proposals, "_producers",
                        lambda workflow, means, earlier: {"member": 1} if means.name == NOTE_PLAN and earlier
                        else real(workflow, means, earlier))
    no_agent.parts = [ABOUT_EMMA, A_NOTE]

    asked = no_agent.ctx.process_turn(f"{ABOUT_EMMA}; {A_NOTE}", approval_surface=HOST)

    # The review shows the text open and the member from step 1 (nobody is asked for it).
    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    assert _review_fields(asked, 2) == {"member": "from_earlier", "text": "missing"}
    review = _reply(no_agent, f"change 2: text={NOTE}")
    assert review.status is TurnStatus.AWAITING_USER
    item = review.command_outputs[-1].command_response.artifacts["review"]["items"][1]
    assert {"name": "member", "from_subtask": 1} == {k: item["inputs"][0][k] for k in ("name", "from_subtask")}
    assert any(each["name"] == "text" and each["value"] == NOTE for each in item["inputs"])
    done = _reply(no_agent, "yes")
    assert done.status is TurnStatus.COMPLETED
    # What part 1 gave is not a member the checks take (it is a book). The part then ends as not run naming the
    # member, as a part whose earlier part did not produce its value does; it is not asked for, then or now.
    (stop,) = [stop for stop in done.command_outputs[-1].command_response.artifacts.get(NOT_RUN_ARTIFACT, [])
               if stop["command"] == NOTE_PLAN]
    assert "member" in stop["reason"] and "text" not in stop["reason"].split("(")[1].split(")")[0]


# ======================================================================================================================
# A whole turn with an agent model: one question, the reply resumes the part, and no second question
# ======================================================================================================================


