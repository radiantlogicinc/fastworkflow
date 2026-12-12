"""
Transport-free, synchronous workflow execution core.

Embedders (e.g. FastAPI) should use one WorkflowExecutionContext per session:
bind_app_workflow once, call process_turn per request in a worker thread or
asyncio task (ContextVar isolates active workflow per thread/task), and close()
on session end.

Topology B (no user_message_queue): ask_user is non-blocking — it suspends the
ReAct trajectory in memory and the turn returns an awaiting_user
CommandOutput; the next process_turn(answer) resumes it. A suspended turn
never hangs, so there is no timeout; embedders abandon an unanswered
clarification with cancel_pending() per their own session lifecycle.

ChatSession composes this core for CLI/REPL (queues, ChatWorker, keep_alive).
"""


from __future__ import annotations

import contextlib
import json
import threading
import weakref
import os
import re
import time
import sqlite3
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from queue import Queue
from typing import Any, Callable, Mapping, Optional

import litellm  # noqa: F401  (must precede dspy; see fastworkflow/utils/dspy_utils.py)
import dspy

import fastworkflow
import fastworkflow.core.turn
from fastworkflow.engine import active_workflow
from fastworkflow.observability import metrics, tracing
from fastworkflow.review import approval_binding
from fastworkflow.intent import intent_loop
from fastworkflow.core import no_agent_mode, turn_cache
from fastworkflow.core import waiting as waiting_module
from fastworkflow.parameters import check as one_guard
from fastworkflow.parameters import withheld_checks
from fastworkflow.observation_offloading.state import current_execute_alias
from fastworkflow.session.session_state_store import SCHEMA_VERSION, IncompatibleSessionState
from fastworkflow.session.state_serialization import validate_state
from fastworkflow.observability import store as observability_store
from fastworkflow.observability.execution_recorder import ExecutionRecorder, record_execution
from fastworkflow.core.turn import TurnResult, TurnStatus, mint_turn_key
from fastworkflow.utils.logging import logger
from fastworkflow.utils import dspy_logger, dspy_utils
from fastworkflow.engine.suspension import (
    STOPPED_NOT_RUN,
    STOPPED_SUMMARY,
    NoSuspendedAgentStateError,
)

#: A sub-task that hits the ReAct step cap is continued by a fresh executor at most this many times.
MAX_HANDOFFS = 2
#: A stopped turn's answer lists at most this many of the commands it ran, the last ones (``_commands_run_block``).
STOPPED_COMMANDS_LISTED = 30


def _compact_parameters(parameters: Any) -> list[str]:
    """A command output's parameters as ``name=value`` words for one line: the values given (None and "" are left
    out), each cut at 60 characters. ``[]`` for a command with none, and for anything that is not a model or a map."""
    if hasattr(parameters, "model_dump"):
        try:
            parameters = parameters.model_dump()
        except Exception:  # noqa: BLE001 - a line of the stopped answer never fails the turn
            return []
    if not isinstance(parameters, Mapping):
        return []
    words = []
    for key, value in parameters.items():
        if value is None or value == "":
            continue
        shown = " ".join(str(value).split())
        words.append(f"{key}={shown[:60]}{'...' if len(shown) > 60 else ''}")
    return words

#: The refusal for a direct action run while a question waits for the user's answer.
AWAITING_ANSWER_REFUSAL_MESSAGE = (
    "A question is waiting for the user's answer; reply to it before sending a request or an action. "
    "To drop it instead, reply \"cancel\" (\"no\" for a review or an approval) or, at the CLI prompt, type //cancel; "
    "over HTTP or MCP call cancel_pending, which drops any question. A reply \"cancel\" to the agent's own "
    "question is only an answer to it: to drop that one, call cancel_pending."
)


def _opened_part(trajectory: dict[str, Any]) -> str:
    """The context instances a run's observations entered, one line each; "" when none.

    Read from the observation headers fastworkflow prints, so the ids are exact
    where a summary of the run would drop them.
    """
    from fastworkflow.observation_offloading.labels import printed_instances

    opened: dict[tuple[str, str, str], None] = {}
    for key, observation in trajectory.items():
        if key.startswith("observation_") and isinstance(observation, str):
            opened.update(dict.fromkeys(printed_instances(observation)))
    if not opened:
        return ""
    lines = [f"- {name} {instance_id}" + (f" ({label})" if label else "")
             for name, instance_id, label in opened]
    return "Opened in this sub-task:\n" + "\n".join(lines)


#: The artifact key under which the final answer of a split turn lists its parts (``_answer_parts``).
TURN_PARTS_ARTIFACT = "fw_sub_tasks"
#: The artifact key under which the turn lists its stopped or refused parts (no-agent mode; ``fastworkflow.core.no_agent_mode``).
NOT_RUN_ARTIFACT = no_agent_mode.NOT_RUN_ARTIFACT


#: The artifact that carries the data of a plan-choice question (``question_kind`` "command_choice").
COMMAND_CHOICE_ARTIFACT = "command_choice"

_CLAUSE_BREAK = re.compile(r"[.:;](?=\s|$)|\n")


def closest_hint_text(names) -> str:
    """The line a part no command serves for sure gives its planner and agent (bd fix-i438.4): the closest commands
    *names*; "" when there are none. ``WorkflowExecutionContext._closest_hint`` and the review's starting plan
    (``_starting_plan``, bd fix-5puk) both word it here."""
    names = list(names or [])
    if not names:
        return ""
    shown = ", ".join(name.split("/")[-1] for name in names)
    return (f"No command matched this request for sure. The closest commands are: {shown}. Use one only when it "
            "does what the request asks.")


def _heading_title(text: str, limit: int = 80) -> str:
    """A short heading for a sub-task's text: its first clause, cut at a word when still long.

    The clause ends at the first ". ", ": ", "; " or newline that leaves at least 3 words; a text with
    no such break and at most ``limit`` characters is returned as it is (whitespace collapsed).
    Never empty: a blank text comes back trimmed.
    """
    stripped = (text or "").strip()
    for match in _CLAUSE_BREAK.finditer(stripped):
        if len(stripped[:match.start()].split()) >= 3:
            stripped = stripped[:match.start()]
            break
    title = " ".join(stripped.split())
    if len(title) <= limit:
        return title or (text or "").strip()
    cut = title[:limit - 1]
    if title[limit - 1] != " " and " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip() + "\u2026"


def _join_parts(parts: list[str]) -> str:
    """One sub-task's answers, one per run in hand-off order; a lone answer is unlabelled.

    A run that repeats the previous run's answer word for word adds nothing, so it is dropped.
    """
    parts = [part for i, part in enumerate(parts) if i == 0 or part != parts[i - 1]]
    if len(parts) == 1:
        return parts[0]
    return "\n\n".join(f"Part {i} of {len(parts)}:\n{part}" for i, part in enumerate(parts, 1))


def _part_runs(parts: list[str]) -> list[dict[str, int]]:
    """The runs ``_join_parts`` labels, as data: ``{index, of, start, end}`` for each run's answer (the text after its
    ``Part i of n:`` label line), as character offsets into ``_join_parts(parts)``. ``[]`` when the part was not
    continued (one run after the repeats are dropped, so the text carries no label)."""
    parts = [part for i, part in enumerate(parts) if i == 0 or part != parts[i - 1]]
    if len(parts) == 1:
        return []
    runs, position = [], 0
    for index, part in enumerate(parts, 1):
        position += len(f"Part {index} of {len(parts)}:\n")
        runs.append({"index": index, "of": len(parts), "start": position, "end": position + len(part)})
        position += len(part) + 2
    return runs


def _agent_result_attributes(result: Any, attempts: int) -> dict[str, Any]:
    """What the agent loop returned (its run part's facts).

    Read defensively: a suspended run returns a Prediction with no
    ``final_answer``, and distillation passes their own result shapes through
    the same choke point.
    """
    return {
        "attempts": attempts,
        "final_answer": getattr(result, "final_answer", None),
        "suspended": bool(getattr(result, "suspended", False)),
        "clarification": getattr(result, "clarification", None),
        "exhausted": bool(getattr(result, "exhausted", False)),
    }


class CommandCancelledError(BaseException):
    """
    Raised when a command cannot continue (e.g. the nested intent-clarification
    ask_user is reached with no user_message_queue).

    Subclasses BaseException so fastWorkflowReAct's ``except Exception`` does not
    swallow it; _execute_message converts it to a failed CommandOutput.
    """


@dataclass(frozen=True)
class _RestoredAgentResult:
    """Stand-in for a restored agent result.

    The finalize path reads exactly one attribute off _turn_agent_result
    (``exhausted``) plus whether it is None at all, so a restore carries those
    two facts rather than a dspy Prediction it could not encode anyway.
    """

    exhausted: bool = False


def _parse_isoformat(value: Optional[str]) -> Optional[datetime]:
    """Parse a serialized timestamp, tolerating a missing or malformed one.

    A timestamp only feeds duration reporting, so a bad one degrades a metric.
    Raising here would fail a restore that is otherwise complete.
    """
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except (ValueError, TypeError):
        logger.warning(f"Unparseable timestamp in restored turn state: {value!r}")
        return None


def _parameters_dict(params: Any) -> dict:
    """A command's parameters as a dict: an ``Input`` instance or a dict (None: {})."""
    if params is None:
        return {}
    if hasattr(params, "model_dump"):
        return params.model_dump()
    return dict(params)


_AGENT_RAN_IT = "the agent ran it instead"
_AGENT_DID_NOT_RUN_IT = "and the agent did not run it either"


def _code_did_not_run(stop: str, *, agent_ran_it: bool) -> str:
    """The ``subtask_bindings`` deviation of a bound part whose own dispatch did not reach its command (*stop* says
    why), true to what the agent then did: it ran the command successfully (``agent_ran`` is recorded beside it) or it
    did not."""
    return f"code did not run it ({stop}), {_AGENT_RAN_IT if agent_ran_it else _AGENT_DID_NOT_RUN_IT}"


def _bound_dispatch_outcome(output: Any, *, has_input: bool) -> tuple[Optional[dict], Optional[str]]:
    """``(ran, failed)`` of a bound part's own dispatch (``BoundCommandStep.dispatched``; bd fix-noiw).

    *ran* is the values the command ran with, or None when the dispatch never reached the command: no output, a refusal
    before it ran (the parameter checks, the approval gate: no parameters on the output) or a policy block. *failed* is
    the command's own message when it ran and failed (``fastworkflow.Refused`` or an error it raised), else None.
    *has_input*: the command declares an ``Input`` (a command with none runs with no parameters)."""
    if output is None or output.command_response.artifacts.get("policy_blocked"):
        return None, None
    if output.command_parameters is None and has_input:
        return None, None
    if output.command_response.success:
        return _parameters_dict(output.command_parameters), None
    message = str(output.command_response.response or "").strip()
    return _parameters_dict(output.command_parameters), message or "the command failed"


@dataclass
class _TurnFrame:
    """The turn's sub-task state and its agent. Its fields are serialised under top-level keys of the session blob
    (``serialize_state``), except ``evidence_floors`` and ``initial_plan_text``."""

    subtasks: list[str] = field(default_factory=list)
    #: Original sub-task number of each entry in ``subtasks``; a hand-off continuation shares its origin.
    origins: list[int] = field(default_factory=list)
    subtask_index: int = 0
    subtask_answers: list[str] = field(default_factory=list)
    #: Parallel to ``subtask_answers``: each run's typed Output as JSON, "" when the run produced none.
    subtask_outputs: list[str] = field(default_factory=list)
    subtask_exhausted: bool = False
    evidence_floors: dict[int, int] = field(default_factory=dict)
    initial_plan_text: str = ""
    agent: Any = None
    #: The turn's sub-task plan (review_proposals.SubTaskProposal: the accepted proposal, or the draft).
    subtask_plan: Any = None


def _turn_property(field_name: str) -> property:
    """A property over one field of the turn frame (``_turn_frame()``)."""

    def fget(self):
        return getattr(self._turn_frame(), field_name)

    def fset(self, value):
        setattr(self._turn_frame(), field_name, value)

    return property(fget, fset)


#: The payload key of a review the framework's own command opened (``run_framework_command``): the call to run again
#: under the accepted record, ``{"command", "params", "text"}``.
FRAMEWORK_CALL_KEY = "framework_call"

#: The turn's answer when the sub-task review is declined or expires: nothing runs (fix-3rsq.plan-review.2.6).
SUBTASK_REVIEW_DECLINED = ("You declined the sub-task review, so nothing was run. "
                           "Send the request again to review it again.")
#: The answer of a turn whose every part was cancelled while it was being resolved (before its review).
EVERY_PART_CANCELLED = "Nothing was run: every part of the request was cancelled."
SUBTASK_REVIEW_EXPIRED = ("The sub-task review expired before you answered, so nothing was run, and your message "
                          "was not taken as a reply to it. Send the request again to start a new review.")

#: Owner of pending state saved before pending state was tagged with its conversation (fix-newconv-pending). Such
#: state is parked, never applied to a conversation automatically.
UNOWNED_PENDING = "unowned"
#: "No owner set": the live pending state belongs to the conversation the context is bound to.
_OWNER_UNSET = object()
#: The serialized keys of a parked pending snapshot: the suspended turn and what it waits on, without the history,
#: the approvals (cancelled, never parked) or the experiment labels (per context, not per conversation).
_PARKED_PENDING_KEYS = (
    "plan_resolution", "turn_part_facts",
    "subtasks", "subtask_origins", "subtask_index", "subtask_answers",
    "subtask_outputs", "subtask_exhausted", "subtask_plan", "next_step",
    "react",
    "turn", "waiting",
)


def _owner_key(owner) -> str:
    """The key a parked snapshot is filed under: the conversation id, "none" or the unowned marker."""
    return "none" if owner is None else str(owner)


def _owner_encoded(owner):
    """The owner as the serialized blob carries it: a conversation id, None, or the unowned marker."""
    return owner if owner is None or owner == UNOWNED_PENDING else int(owner)


def _owner_from_state(state: dict[str, Any]):
    """The conversation a serialized pending state belongs to. A blob with no conversation_id key is unowned."""
    if "conversation_id" not in state:
        return UNOWNED_PENDING
    value = state["conversation_id"]
    if value is None or value == UNOWNED_PENDING:
        return value
    return int(value)


class _FreshDefault:
    """A non-data descriptor: an instance attribute whose first read, on an object built without ``__init__``
    (state restore, a test), makes a fresh value from ``factory`` and stores it on the instance. Once the instance
    has the attribute (``__init__`` or an assignment), the instance's own value is read and this is not consulted."""

    def __init__(self, factory):
        self._factory = factory
        self._name = ""

    def __set_name__(self, owner, name):
        self._name = name

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        value = self._factory()
        obj.__dict__[self._name] = value
        return value


class WorkflowExecutionContext:
    """
    Owns NLU (cme_workflow), the bound app workflow, and message execution.

    No queues, threads, or session lifecycle — inject optional queues from
    ChatSession for trace/output/ask_user when running in CLI mode.
    """

    #: Whether this context reads the agent model's absence as no-agent mode (``no_agent_mode``). Off for a context
    #: built without asking (an embedder or a test that scripts its own agent LM); the entry points that serve
    #: users (``fastworkflow run_cli``, the FastAPI server) turn it on.
    detect_no_agent_mode = False

    # Defaults for an object built without ``__init__`` (state restore, tests): every attribute ``__init__`` or
    # ``_begin_turn`` sets that code reads elsewhere. Immutable ones sit on the class; mutable ones are made fresh
    # per instance on first read.
    @property
    def _plan_resolution(self) -> Optional[Any]:
        """The turn's pending resolution (``resolution.PlanResolution``): it belongs to the plan metadata extraction
        workflow, so it lives in that workflow's context under ``plan_resolution`` (saved with the session under the same
        key). It holds the resolution's progress only: a question that is out (which command, or a bound plan's values) is
        the turn's waiting record (``_waiting``), as the command metadata extraction workflow's is. A context built without the plan workflow (a test double) keeps it on the instance."""
        workflow = self.__dict__.get("_plan_workflow")
        if workflow is None:
            return self.__dict__.get("_plan_resolution_unbound")
        return workflow.context.get("plan_resolution")

    @_plan_resolution.setter
    def _plan_resolution(self, value: Optional[Any]) -> None:
        workflow = self.__dict__.get("_plan_workflow")
        if workflow is None:
            self.__dict__["_plan_resolution_unbound"] = value
        elif value is None:
            workflow.context.pop("plan_resolution", None)
        else:
            workflow.context["plan_resolution"] = value

    _turn_parts_of_answer: Optional[tuple[str, list[dict[str, Any]]]] = None
    _turn_not_run = _FreshDefault(list)
    _ask_user_rounds = _FreshDefault(list)
    #: Each question's span facts by its attempt number (``_question_span_facts``).
    _turn_questions = _FreshDefault(dict)
    _trace_stages = _FreshDefault(tracing.TurnStages)

    def __init__(
        self,
        run_as_agent: bool = False,
        session_key: Optional[str] = None,
        mirror_action_log_to_file: bool = False,
        generate_insights: bool = False,
        trace_sink: Optional[tracing.TraceSink] = None,
        detect_no_agent_mode: bool = False,
    ):
        """
        Args:
            detect_no_agent_mode: If True, an unset agent model (``LLM_AGENT``) puts the context in no-agent mode
                         (``fastworkflow.core.no_agent_mode``): its turns take no agent model step.
            session_key: Stable id (e.g. channel_id) for cme/app workflow persistence.
                         When omitted, cme uses an ephemeral uuid (CLI one-off sessions).
            mirror_action_log_to_file: DEPRECATED no-op. The cwd
                         action.jsonl debug mirror was retired; use the in-process
                         ``action_log`` property (live) or the observability DB
                         (post-mortem) instead. Kept one release for external
                         callers, then removed.
            generate_insights: If True, enable teacher/student distillation on each
                         agent turn (Topology A / CLI only).
            trace_sink: Observability sink for boundary spans and turn records
                         (observability design §3.1), reached via this context,
                         never the transport queues. When omitted, the context
                         opens the app workflow's own sink when a workflow is
                         bound (``bind_app_workflow``). A sink passed here --
                         including an explicit ``tracing.NoOpTraceSink()``,
                         which records no spans or turn records -- is always
                         kept. Observation offloading still writes its
                         evidence and events to the workflow's
                         observability database whatever the sink.
        """
        self._session_key = session_key
        self._run_as_agent = run_as_agent
        if detect_no_agent_mode:
            self.detect_no_agent_mode = True
        self._app_workflow: Optional[fastworkflow.Workflow] = None
        self._keep_alive = False
        # Deprecated no-op, retained one release for ctor compatibility [R25].
        self._mirror_action_log_to_file = mirror_action_log_to_file

        self._user_message_queue: Optional[Queue] = None
        self._command_output_queue: Optional[Queue] = None
        self._command_trace_queue: Optional[Queue] = None

        self._conversation_history: dspy.History = dspy.History(messages=[])
        self._action_log: list[dict[str, Any]] = []

        from fastworkflow.engine.command_executor import CommandExecutor
        self._CommandExecutor = CommandExecutor

        # The turn's sub-task state and its agent (_subtasks, _workflow_tool_agent, ...: properties over it).
        self._frame = _TurnFrame()
        self._context_change_listener = None

        self._next_step = 0

        # Insights-distillation (teacher/student) state — CLI/Topology-A only.
        self._generate_insights = generate_insights
        self._distillation_insights_count = 0

        # Observability (design §3.1): sink + identity + span bookkeeping.
        # The sink is a per-context attribute, not transport state [R28].
        self._trace_sink: tracing.TraceSink = trace_sink or tracing.NoOpTraceSink()
        #: Whether the caller chose the sink (here or via ``set_trace_sink``).
        #: A chosen sink is never replaced; only an automatic one follows the
        #: bound app workflow. Tracked explicitly because a caller may choose
        #: the no-op sink, which must stay chosen.
        self._trace_sink_supplied: bool = trace_sink is not None
        #: The workflow folder the automatic sink records into, when there is one.
        self._auto_sink_folder: Optional[str] = None
        self._metrics_sink: metrics.MetricsSink = metrics.NoOpMetricsSink()
        self._channel_id: Optional[str] = None
        self._conversation_id: Optional[int] = None
        # fix-newconv-pending: the conversation the live pending state belongs to, when it is not the bound one (set
        # by apply_serialized_state from the saved blob), and the pending state parked per conversation.
        self._pending_owner_override = _OWNER_UNSET
        self._parked_pending: dict[str, list[dict[str, Any]]] = {}
        self._embedder_owns_conversations: bool = False
        # The experiment container's labels, bound beside channel/conversation
        # identity and stamped onto every TurnResult this context produces
        # (`fix-bn1`, `[XR17]`). None on every ordinary turn.
        self._experiment_id: Optional[str] = None
        self._task_id: Optional[str] = None
        self._attempt: Optional[int] = None
        self._claim_epoch: Optional[int] = None
        self._server_incarnation: Optional[str] = None
        self._experiment_claim_store: Any = None
        self._trace_span_stack: list[tracing.Span] = []
        # The turn's stage and part spans (bd fix-qjne.34): which is open, and how many times each was opened (saved
        # with the turn, so a resumed turn reopens the same spans).
        self._trace_stages = tracing.TurnStages()
        self._turn_root_span: Optional[tracing.Span] = None

        # Turn accumulator state (one logical turn = one key, across suspensions)
        self._turn_outputs: list = []
        # The combined answer of a split turn and its parts as data (``_answer_parts``); None until one is built.
        self._turn_parts_of_answer: Optional[tuple[str, list[dict[str, Any]]]] = None
        # The stops of this turn's parts that were not run here (no-agent mode), as ``fw_not_run`` lists them.
        self._turn_not_run: list[dict[str, Any]] = []
        # Bound here and not only in _begin_turn, because _build_turn_result is
        # reachable on a context that never began a turn in THIS process: resume
        # continues the same logical turn and deliberately skips _begin_turn
        # (see _serialize_turn_accumulator). The read at finalize guards on
        # `is not None`, so an attribute that does not exist made the guard
        # itself raise AttributeError — a missing binding wearing the costume of
        # a null check. fix-ajv.20.
        self._execution_recorder: Optional[ExecutionRecorder] = None
        self._turn_key: Optional[str] = None
        # A stop the user asked for (bd fix-sd2t, ``request_stop``). The REQUEST is the event and the key of the turn
        # it was made for (a stop made for one turn never stops another). It is recorded only while a per-message
        # call is in flight on this context (``_stop_call``; ``_stop_call_depth`` > 0), and dropped when that call
        # ENDS (completed, failed or suspended on a question) and when a new turn begins, in one step with minting
        # its key (``_begin_turn``). It is NOT dropped when a reply resumes its turn: a stop recorded once the
        # reply's call is in flight stops the reply's run. ``_stop_lock`` serialises exactly these: the entry and the
        # outermost exit of a call, the drop and mint of ``_begin_turn``, and the body of ``request_stop``. So a
        # request is written before the end-of-call drop (and dropped by it) or refused after it, never written
        # after it. The lock is held for a few statements, never across work, I/O, a callback or another lock, and
        # no path takes it twice on one thread. The LATCH ``_turn_stopped`` (a stop took effect in this call's run,
        # ``_stop_now``) belongs to the turn's thread, is reset when a run starts and stays readable after the call.
        self._stop_event = threading.Event()
        self._stop_turn_key: Optional[str] = None
        self._turn_stopped: bool = False
        self._stop_lock = threading.Lock()
        # How many per-message calls are open on this context (``_stop_call``): the outermost one drops the request.
        self._stop_call_depth: int = 0
        self._turn_started_at: Optional[datetime] = None
        self._turn_user_message: str = ""
        self._turn_refined_message: Optional[str] = None
        self._turn_suspended_ms: int = 0
        self._suspend_began_at: Optional[datetime] = None
        # fix-4da9: the replies a review took before it settled, as {"reply"} rounds of the open ask_user entry
        # (the final reply is not here: it closes the span). Reset when the entry opens.
        self._ask_user_rounds: list[dict[str, str]] = []
        self._turn_entry_workflow_name: str = ""
        self._turn_entry_context: str = ""
        # Unattended turn: nobody is there to answer, so the agent has no
        # ask_user for the whole logical turn. Set when the turn begins.
        self._turn_unattended: bool = False
        # The sub-task review gate's state for the turn (fix-3rsq.plan-review.2.2/.2.6/.2.8): the marker the turn span
        # carries, and the plan the gate built (the accepted one after a review; the draft when no one could answer).
        self._turn_subtask_review: str = "not_applicable"
        # `intent_learning`: what each part's settling knew, by part text, until the plan is run (`_record_planned_parts`).
        self._turn_part_facts: Optional[dict] = None
        self._turn_subtask_plan = None
        # fix-48np.1: one shown == run record per bound sub-task the turn ran with drafting on (review_proposals.
        # binding_record); the turn span carries them as ``subtask_bindings``.
        self._turn_subtask_bindings: list = []
        # ``(binding record, command, first output index)`` of a bound part whose agent run waited for a yes: its
        # ``agent_ran`` is read from the turn's outputs when the turn ends (``_settle_binding_followups``, bd fix-71h4).
        self._turn_binding_followups: list = []
        # The run parts (0-based origins) whose answer is their bound command's own response, written by
        # code with no model step (``bound_command_step``); ``fw.run.part`` and ``fw.answer`` say ``code`` for them.
        self._turn_code_answered: set = set()
        # The run parts (0-based origins) bound to one command whose code dispatch did not succeed and in which no
        # command succeeded after it: their answer is code's (``bound_command_step.not_done_answer``, bd fix-eunu),
        # origin -> the reason ``fw.run.part`` carries.
        self._turn_not_done: dict = {}
        # who answered each run part noted this turn (``_note_run_part``), read by ``fw.answer``'s ``written_by``
        self._turn_part_answerers: list = []
        # fix-1ma8.1: the parts the resolution asked which command is meant (``resolution.finish``'s records); the
        # resolve stage span carries them as ``command_questions``.
        self._turn_command_questions: list = []
        # fix-hfqv: the split the model was asked for this turn (request, raw, merged, changed_by, attempts); the
        # ``fw.split`` stage span carries it. Recording only.
        self._turn_split: dict = {}
        self._turn_agent_result: Any = None
        self._turn_history_baseline: int = 0
        # turn_key of the newest turn that both completed and contributed a
        # conversation-history entry — the row feedback attaches to (ruling
        # I3). Serialized with session state so a cross-process resume keys
        # feedback off a real turn instead of inferring one from SQL.
        self._last_completed_turn_key: Optional[str] = None
        # Ack from the last turn-record emission: True stored, False queued and
        # not yet durable, None no sink at all. Read by embedders that trim
        # conversation history (ruling I1/I2).
        self._last_turn_record_stored: Optional[bool] = None
        # Whether the last finalize contributed a conversation-history entry —
        # i.e. whether it grew the durable memory the label schedule counts.
        self._last_turn_added_memory: bool = False

        # Phase 9 step 4: the CME's heads serve every session, so an old CME is refused here, for
        # every runtime path (chat, MCP, FastAPI). Training does not construct this class.
        from fastworkflow.train.artifact_versioning import require_construction_record
        require_construction_record(
            fastworkflow.get_internal_workflow_path("command_metadata_extraction"))
        require_construction_record(
            fastworkflow.get_internal_workflow_path("plan_metadata_extraction"))

        cme_id = (
            f"cme_{session_key}"
            if session_key
            else f"cme_{uuid.uuid4().hex}"
        )
        self._cme_workflow = fastworkflow.Workflow.create(
            fastworkflow.get_internal_workflow_path("command_metadata_extraction"),
            workflow_id_str=cme_id,
            workflow_context={},    # a fresh context: a workflow created again under one id starts with nothing pending
        )

        plan_workflow_id = (
            f"plan_{session_key}"
            if session_key
            else f"plan_{uuid.uuid4().hex}"
        )
        plan_path = fastworkflow.get_internal_workflow_path("plan_metadata_extraction")
        self._plan_workflow = fastworkflow.Workflow.create(
            plan_path,
            workflow_id_str=plan_workflow_id,
        )
        from fastworkflow.utils import python_utils

        proposal_review_cb = python_utils.get_module(
            os.path.join(
                plan_path,
                "_commands",
                "ProposalReview",
                "_ProposalReview.py",
            ),
            plan_path,
        )
        # The review record is the ROOT of this workflow: it has no parent. A wildcard answer
        # from the head (bd fix-1hs8) names no command, so the CME walks to the parent, and a
        # non-root record with no parent crashed there (AttributeError: no get_parent).
        # A workflow created again under the same id (a restart or restore on one channel) is the
        # same object and already has its root: the root can be set once, so that record is reused.
        self._plan_resolution = None     # the pending resolution lives in the plan workflow's context: start clean
        existing_root = self._plan_workflow.root
        if existing_root is None:
            self._plan_workflow.root = proposal_review_cb.ProposalReview()
        else:
            self._plan_workflow.record = existing_root

        plan_cme_id = (
            f"plan_cme_{session_key}"
            if session_key
            else f"plan_cme_{uuid.uuid4().hex}"
        )
        self._plan_cme = fastworkflow.Workflow.create(
            fastworkflow.get_internal_workflow_path("command_metadata_extraction"),
            workflow_id_str=plan_cme_id,
            workflow_context={"app_workflow": self._plan_workflow},
        )
        self._install_waiting_ports()

        self.clear_conversation_history()

    def _turn_frame(self) -> "_TurnFrame":
        frame = self.__dict__.get("_frame")
        if frame is None:
            # A context built with __new__ (no __init__) starts with an empty turn frame.
            frame = self._frame = _TurnFrame()
        return frame

    # Sub-task split of one turn (see _run_agent / _run_subtasks_from).
    _subtasks = _turn_property("subtasks")
    # Original sub-task number of each entry in _subtasks; a hand-off continuation shares its origin.
    _origins = _turn_property("origins")
    _subtask_index = _turn_property("subtask_index")
    _subtask_answers = _turn_property("subtask_answers")
    _subtask_outputs = _turn_property("subtask_outputs")
    # Set when a sub-task hit the step cap with no hand-off left: the turn is then exhausted.
    _subtask_exhausted = _turn_property("subtask_exhausted")
    # Finish check (fix-3xts): the first step each sub-task origin's outputs count from,
    # and the run's initial plan as the planner wrote it.
    _evidence_floors = _turn_property("evidence_floors")
    _initial_plan_text = _turn_property("initial_plan_text")
    # The turn's ReAct agent.
    _workflow_tool_agent = _turn_property("agent")

    @property
    def _turn_subtask_plan(self):
        """The turn's sub-task plan (review_proposals.SubTaskProposal): the accepted proposal, or the draft when the
        turn was not reviewed. It is on the turn frame, so a suspended turn keeps it (fix-3rsq.plan-review.2.9)."""
        return self._turn_frame().subtask_plan

    @_turn_subtask_plan.setter
    def _turn_subtask_plan(self, plan) -> None:
        self._turn_frame().subtask_plan = plan

    @property
    def session_key(self) -> Optional[str]:
        return self._session_key

    # ------------------------------------------------------------------
    # Observability: sink wiring + identity plumbing (design §3.1 [R1][R28])
    # ------------------------------------------------------------------

    @property
    def trace_sink(self) -> tracing.TraceSink:
        return self._trace_sink

    def set_trace_sink(self, sink: Optional[tracing.TraceSink]) -> None:
        """Wire an observability sink chosen by the caller; it is never replaced.

        ``None`` hands the choice back to the context: the sink becomes the
        automatic one again, opened for the bound app workflow now or at the
        next ``bind_app_workflow``. To record no spans or turn records, pass
        ``tracing.NoOpTraceSink()``; observation offloading still writes its
        evidence to the workflow's observability database.
        """
        if sink is None:
            self._trace_sink = tracing.NoOpTraceSink()
            self._trace_sink_supplied = False
            self._auto_sink_folder = None
            if self._app_workflow is not None:
                self._open_auto_sink(self._app_workflow)
            return
        self._trace_sink = sink
        self._trace_sink_supplied = True
        self._auto_sink_folder = None

    def _open_auto_sink(self, workflow: fastworkflow.Workflow) -> None:
        """Open the app workflow's observability sink for a context given none.

        Recording is always on, so a context an embedder builds without a sink
        records into the bound workflow's own DB, owner-only and pruned when
        the sink opens, exactly as fastWorkflow's entry points do. Rebinding to
        another workflow moves the automatic sink to that workflow's DB. The
        internal command-metadata workflow is never a recording target.
        ``get_observability_sink`` never raises: a store that cannot be opened
        leaves the context on the no-op sink.
        """
        folder = str(getattr(workflow, "folderpath", "") or "")
        if not folder:
            return
        resolved = os.path.realpath(folder)
        internal_root = os.path.dirname(os.path.realpath(
            fastworkflow.get_internal_workflow_path("command_metadata_extraction")
        ))
        if resolved == internal_root or resolved.startswith(internal_root + os.sep):
            return
        if self._auto_sink_folder == resolved and tracing.get_sink(self) is not None:
            return
        sink = observability_store.get_observability_sink(folder)
        self._trace_sink = sink or tracing.NoOpTraceSink()
        self._auto_sink_folder = resolved if sink is not None else None

    @property
    def metrics_sink(self) -> metrics.MetricsSink:
        return self._metrics_sink

    def set_metrics_sink(self, sink: Optional[metrics.MetricsSink]) -> None:
        """Wire a metrics sink (None restores the no-op default)."""
        self._metrics_sink = sink or metrics.NoOpMetricsSink()

    def bind_observability_identity(
        self,
        channel_id: Optional[str] = None,
        conversation_id: Optional[int] = None,
        embedder_owns_conversations: Optional[bool] = None,
        experiment_id: Optional[str] = None,
        task_id: Optional[str] = None,
        attempt: Optional[int] = None,
    ) -> None:
        """Bind channel/conversation identity BEFORE the turn.

        The embedder owns identity: FastAPI binds its channel_id, the CLI a
        synthetic ``cli:<session-start>`` channel. Stamped onto every
        span and TurnResult this context produces. A None argument leaves
        the corresponding binding unchanged (conversation ids rotate without
        re-binding the channel).

        ``embedder_owns_conversations=True`` (additive) disables the WEC's
        own conversation self-minting for this context. FastAPI passes it:
        its minting chokepoint carries the legacy-store floor and syncs it
        back, so a WEC self-mint on its degraded path would mint
        a floor-less id that can alias a legacy conversation and split the
        session across two ids once the chokepoint's own mint succeeds.
        """
        # Validate FIRST, mutate second: a rejected experiment triple must not
        # leave the context half-bound with a new channel_id and the old labels.
        if experiment_id is not None or task_id is not None or attempt is not None:
            self._bind_experiment_labels(experiment_id, task_id, attempt)
        if channel_id is not None:
            self._channel_id = channel_id
        if conversation_id is not None and conversation_id != self._conversation_id:
            # fix-newconv-pending: the live pending state settles before the conversation changes, and the new
            # conversation's parked pending state (if any) comes back.
            self._settle_pending_for_conversation(conversation_id)
            self._conversation_id = conversation_id
            self._restore_parked_pending(conversation_id)
        if embedder_owns_conversations is not None:
            self._embedder_owns_conversations = embedder_owns_conversations

    def bind_experiment_claim(self, claim: dict[str, Any], store: Any) -> None:
        """Bind only a store-issued claim, never caller-supplied raw labels."""
        store.validate_attempt_claim(claim)
        self._validate_experiment_labels(
            claim.get("experiment_id"), claim.get("task_id"), claim.get("attempt")
        )
        if not claim.get("epoch") or not claim.get("server_incarnation"):
            raise ValueError("an experiment claim needs epoch and server_incarnation")
        self._experiment_id = claim["experiment_id"]
        self._task_id = claim["task_id"]
        self._attempt = int(claim["attempt"])
        self._claim_epoch = int(claim["epoch"])
        self._server_incarnation = claim["server_incarnation"]
        self._experiment_claim_store = store
        self._channel_id = claim["channel_id"]
        self._conversation_id = int(claim["conversation_id"])

    @property
    def observability_experiment_claim(self) -> dict[str, Any]:
        if self._experiment_id is None:
            return {}
        return {
            "experiment_id": self._experiment_id,
            "task_id": self._task_id,
            "attempt": self._attempt,
            "epoch": self._claim_epoch,
            "server_incarnation": self._server_incarnation,
        }

    def assert_experiment_claim_current(self) -> None:
        """Fence turn admission and each registered command dispatch."""
        if self._experiment_id is None:
            return
        # The in-process ExperimentHarness predates registered external
        # channels and remains compatible. A registered binding always carries
        # both fields and can never degrade to this legacy/internal path.
        if self._claim_epoch is None and self._server_incarnation is None:
            return
        if self._claim_epoch is None or self._server_incarnation is None:
            raise RuntimeError("experiment claim fencing metadata is incomplete")
        if self._experiment_claim_store is not None:
            self._experiment_claim_store.validate_attempt_claim(
                self.observability_experiment_claim
            )

    def _bind_experiment_labels(
        self,
        experiment_id: Optional[str],
        task_id: Optional[str],
        attempt: Optional[int],
    ) -> None:
        """Validate and bind the experiment triple.

        All three or none. A turn labelled with an experiment but no task
        belongs to an experiment and to no task: it contributes to a numerator
        and to no denominator, and every GROUP BY in the scoring layer is
        silently wrong. Refusing here is the only cheap place to catch it.

        The `isinstance(attempt, int)` check is load-bearing and not decorative.
        SQLite's INTEGER is a type AFFINITY, not a constraint -- a string bound
        to it that cannot be losslessly converted is stored as TEXT -- so the
        column's declared type protects nothing on its own. This is what makes
        `attempt` safe to leave otherwise unpoliced.
        """
        resolved = self._validate_experiment_labels(
            experiment_id if experiment_id is not None else self._experiment_id,
            task_id if task_id is not None else self._task_id,
            attempt if attempt is not None else self._attempt,
        )
        self._experiment_id, self._task_id, self._attempt = resolved

    @staticmethod
    def _validate_experiment_labels(
        experiment_id: Optional[str],
        task_id: Optional[str],
        attempt: Optional[int],
    ) -> tuple[str, str, int]:
        """Check the triple and return it. Pure: assigns nothing."""
        if not experiment_id or not task_id:
            raise ValueError(
                "an experiment binding needs both experiment_id and task_id; "
                f"got experiment_id={experiment_id!r}, task_id={task_id!r}"
            )
        if isinstance(attempt, bool) or not isinstance(attempt, int):
            raise ValueError(f"attempt must be an int, got {type(attempt).__name__}")
        if attempt <= 0:
            raise ValueError(f"attempt must be positive, got {attempt}")
        return experiment_id, task_id, attempt

    def _ensure_observability_conversation(self) -> None:
        """Mint a conversation id when no embedder bound one.

        FastAPI and the CLI both bind one before the first turn. Code that
        embeds this context directly has no such layer, so its turns would be
        filed outside any conversation and grouped nowhere. Minting here keeps
        identity ownership with the embedder wherever one exists — a bound id
        is never replaced — while giving bare embedders the same grouping.

        Never fails a turn: an unmintable id (wedged or corrupt DB) leaves the
        turn conversation-less, exactly as before.

        Scope guard (ruling C2): an embedder that declared
        ``embedder_owns_conversations`` (FastAPI) mints through its own
        chokepoint, which carries the legacy-store floor and syncs it back;
        self-minting on its degraded path would mint a floor-less id that can
        alias a pre-existing legacy conversation and split the session across
        two ids once the chokepoint's own mint succeeds. For such embedders a
        failed mint leaves the turn conversation-less by design.
        """
        if self._conversation_id is not None or getattr(
            self, "_embedder_owns_conversations", False
        ):
            return
        store = getattr(tracing.get_sink(self), "store", None)
        if store is None:
            return
        try:
            # Mint against the channel the sink files this turn's row under.
            self._conversation_id = store.mint_conversation_id(
                self._channel_id or "",
                experiment_id=self._experiment_id,
                task_id=self._task_id,
                attempt=self._attempt,
            )
        except sqlite3.IntegrityError:
            # NOT swallowed. `idx_conv_experiment_attempt` is UNIQUE precisely so
            # that a second conversation under one (experiment, task, attempt)
            # is refused, and degrading that refusal to a conversation-less turn
            # would defeat the invariant silently: the attempt would keep running
            # and its turns would land outside any conversation, which is exactly
            # the unreconstructable state the index exists to prevent. An
            # ordinary turn cannot reach this arm -- the index is partial on
            # experiment_id IS NOT NULL.
            raise
        except Exception as exc:
            logger.warning(
                f"Could not mint a conversation id ({type(exc).__name__}: {exc}); "
                "this turn is recorded without a conversation"
            )

    @property
    def observability_channel_id(self) -> Optional[str]:
        return self._channel_id

    @property
    def observability_conversation_id(self) -> Optional[int]:
        return self._conversation_id

    @property
    def current_turn_key(self) -> Optional[str]:
        """The open logical turn's key, or None between turns."""
        return self._turn_key

    @property
    def trace_span_stack(self) -> list[tracing.Span]:
        """Open-span stack for parenting nested spans (single-turn: I5)."""
        return self._trace_span_stack

    @property
    def trace_stages(self) -> tracing.TurnStages:
        """The turn's stage and part spans (``tracing.enter_stage``)."""
        return self._trace_stages

    @property
    def trace_quiet(self) -> bool:
        """Whether the work spans of what runs now (steps, commands, their decisions) are not recorded: the framework's
        own command (the turn's review, ``run_framework_command``) runs, and is recorded as its stage (``fw.review``) and
        the review's own spans (bd fix-qjne.34 step 5)."""
        from fastworkflow.agent.workflow_agent import in_framework_call

        return in_framework_call()

    # ------------------------------------------------------------------
    # Stop (bd fix-sd2t): a free-form agent run ends at its next step boundary
    # ------------------------------------------------------------------

    def request_stop(self, turn_key: Optional[str] = None) -> bool:
        """Ask the running turn to stop. True when the request was recorded.

        Safe from any thread and may be repeated. Returns False, with nothing recorded, when no per-message call
        is in flight on this context (``_stop_call``): between turns, while a turn is suspended on a question, and
        in the instant before a call has entered (a caller told False there may ask again). *turn_key* is the
        logical turn's key (``current_turn_key``, ``TurnOutput.turn_key``): one that is not the context's current
        key is ignored (False), so a late stop never stops the next turn. Without a key the request is for the
        turn whose key the context holds now.

        It takes effect only while the turn's own agent runs free-form (``_stop_now``): at the agent's next step
        boundary the run ends, the action a model call in flight picked is not run, the later parts of the turn are
        not run, and the turn is COMPLETED with a code-written answer. A "/" turn, a fast-path command and no-agent mode ignore it. The model call or command
        in flight is not cut short. True says only that the request was recorded.

        How long a recorded request lives:

        * It is dropped when the call it was recorded during ends, whatever the turn's state then. The check
          above, the write here and that drop are serialised (``_stop_lock``), so a request is never written after
          the drop: it cannot reach a later run, in particular not the reply to a question this call ended on.
        * A new turn drops any request in one step with minting its key (``_begin_turn``): one recorded earlier in
          the same call (keyless, or naming the key the context still held) is lost although True was returned,
          and one made once the new key exists is kept. This is also the case of a reply that turns out to begin
          a new turn.
        * A reply to a question does NOT drop it: the reply continues the suspended turn under the same key, so a
          request recorded once the reply's call is in flight stops the reply's run at its first step boundary.

        The lock is held for the few statements below only; the turn's thread holds it as briefly (a call's entry
        and exit, a turn's start), so this never waits on the turn's work.
        """
        with self._stop_mutex():
            if getattr(self, "_stop_call_depth", 0) <= 0:
                return False
            running = self._turn_key
            if turn_key is not None and turn_key != running:
                return False
            # The key first: the predicate reads the event and then the key, with no lock (``_stop_now``).
            self._stop_turn_key = running
            self._stop_event.set()
            return True

    def _stop_mutex(self):
        """The lock of the stop bookkeeping (a context built with ``__new__`` gets one on first use)."""
        lock = getattr(self, "_stop_lock", None)
        if lock is None:
            lock = self._stop_lock = threading.Lock()
        return lock

    def _clear_stop_request(self) -> None:
        """Drop the stop REQUEST (the event and the key it names). The latch ``_turn_stopped`` is not touched.
        The caller holds ``_stop_lock``."""
        event = getattr(self, "_stop_event", None)
        if event is None:       # a context built with __new__
            event = self._stop_event = threading.Event()
        event.clear()
        self._stop_turn_key = None

    def _reset_turn_stopped(self) -> None:
        """A run starts (a new turn, or a reply's run of its turn): no stop has taken effect in it yet. The request
        is not touched."""
        self._turn_stopped = False

    @contextlib.contextmanager
    def _stop_call(self):
        """One per-message call on this context (``_execute_message``, ``process_action``, a stand-alone
        ``run_framework_command``). While one is open a stop can be recorded (``request_stop``). When the
        outermost one ends, by a return, an error or a control signal, with the turn completed, failed or suspended
        on a question, the stop request is dropped in the same locked step that says no call is in flight: a stop
        asked for during this run never reaches a later one, and none can be written after the drop.
        ``_turn_stopped`` stays readable. The lock is taken at the entry and at the exit only, never around the
        call's work, so the work may call ``request_stop`` and ``_begin_turn`` itself."""
        with self._stop_mutex():
            self._stop_call_depth = getattr(self, "_stop_call_depth", 0) + 1
        try:
            yield
        finally:
            with self._stop_mutex():
                self._stop_call_depth = max(0, self._stop_call_depth - 1)
                if self._stop_call_depth == 0:
                    self._clear_stop_request()

    def _stop_now(self) -> bool:
        """Whether the turn's own agent must stop now: the ``should_stop`` of the turn frame's agent, read live at
        each step boundary (``fastWorkflowReAct._run_loop``), and of a part about to start (``_run_entry``).

        True only when a stop request is recorded AND it names this turn's key, and never in no-agent mode. The request it reads is one recorded during this call (``request_stop`` records none
        outside a call). Latches ``_turn_stopped`` the first time it is True; the request itself stays until the
        call ends (``_stop_call``).

        Takes no lock: it runs on the turn's thread at every step boundary. The only writer on another thread is
        ``request_stop``, which writes the key and then sets the event, so an event read as set has its key
        written; concurrent requests are serialised and all write the key the context holds, which only this
        thread changes (``_begin_turn``, which drops any request in the same locked step). A stored key therefore
        equals this turn's key only for a request made for this turn; the drops happen on this thread.
        """
        event = getattr(self, "_stop_event", None)
        if event is None or not event.is_set():
            return False
        if getattr(self, "_stop_turn_key", None) != self._turn_key:
            return False
        if getattr(self, "no_agent_mode", False) is True:
            # No agent model: no free-form run exists to stop. Code runs the bounded steps it can, so the turn is
            # left whole (no part is skipped, nothing is latched).
            return False
        if not getattr(self, "_turn_stopped", False):
            logger.info("Turn %s: stopped at the user's request", self._turn_key)
        self._turn_stopped = True
        return True

    def _arm_stop(self) -> None:
        """Give the turn frame's agent the stop predicate. Called wherever that agent is built and before each of its
        runs, so an agent assigned from outside carries it too."""
        agent = self._turn_frame().agent
        if agent is not None:
            with contextlib.suppress(AttributeError, TypeError):
                agent.should_stop = self._stop_now

    def _commands_run_block(self) -> str:
        """What a stopped turn ran, for its answer and its conversation summary: one line per command of the turn's
        command outputs (ONE source, so a command's ``ok`` or ``failed`` is its own output's), with the command's
        name, its parameters and no result text (the results are in the outputs themselves). A command that raised
        is an output too, and is listed as failed. Not listed, because no command of the workflow ran: a question
        and its reply, the framework's own commands (the reviews), a call the policy blocked or a write refused
        on a look-up-only part, a repeat the approval gate answered with what already ran (an approved run itself is
        listed once, from its own output), and the routing's own outputs (``wildcard``: a request no command was run for, and the ``abort``
        that ends its question). The last ``STOPPED_COMMANDS_LISTED``, with a line counting the earlier ones.
        "" when no command ran.
        """
        lines = []
        for output in getattr(self, "_turn_outputs", None) or []:
            name = str(output.command_name or "")
            artifacts = getattr(output.command_response, "artifacts", None) or {}
            if (not name or name == "wildcard" or output.is_ask_user or output.framework
                    or artifacts.get("policy_blocked") or artifacts.get("write_refused")
                    or artifacts.get("already_ran")):
                continue
            text = " ".join([name.rsplit("/", 1)[-1], *_compact_parameters(output.command_parameters)])
            if len(text) > 200:
                text = f"{text[:200]}..."
            lines.append(f"- `{text}`: {'ok' if output.success else 'failed'}")
        if not lines:
            return ""
        earlier = len(lines) - STOPPED_COMMANDS_LISTED
        head = "Commands run before the stop:"
        if earlier > 0:
            lines = lines[earlier:]
            head = (f"Commands run before the stop (the last {STOPPED_COMMANDS_LISTED}; "
                    f"{earlier} earlier {'one is' if earlier == 1 else 'ones are'} not listed):")
        return "\n".join([head, *lines])

    def _record_stopped_turn(self, message: str, actions: list, result_text: str,
                             block: str) -> tuple[str, Optional[str]]:
        """A stopped turn's conversation-history entry, written in code (no model call, where
        ``summarize_and_record_turn`` asks a model): the request, that the user stopped the turn (in the third
        person: a later turn's model reads it) and what ran. The traces keep the shape a summarized turn's have,
        and are None when nothing ran, as there."""
        summary = "\n\n".join(part for part in (message, STOPPED_SUMMARY, block) if part)
        traces = json.dumps({
            "user_query": message,
            "agent_workflow_interactions": actions,
            "final_agent_response": result_text,
        }, default=str) if actions else None
        self.append_conversation_turn(summary, traces)
        return summary, traces

    def clear_action_log(self) -> None:
        """Clear in-memory action log for a new agent turn."""
        self._action_log.clear()

    def append_action_log(self, record: dict[str, Any]) -> None:
        """Append one agent/workflow interaction record (in-memory only)."""
        self._action_log.append(record)

    @property
    def action_log(self) -> list[dict[str, Any]]:
        return self._action_log

    # ------------------------------------------------------------------
    # Turn accumulator (v2.21: capture + TurnResult return type only)
    # ------------------------------------------------------------------

    def _begin_turn(self, user_message: str, unattended: bool = False) -> None:
        """Atomic turn start: reset accumulator, mint key, stamp started_at.

        Never called while awaiting_user — a message during suspension is the
        resume answer and continues the same logical turn.
        """
        self.assert_experiment_claim_current()
        self._ensure_observability_conversation()
        # The turn frame's own state (its sub-tasks and its agent) is left as it was: _clear_subtask_state clears the
        # sub-task state when a run starts, and a message that resumes a suspended turn still finds its sub-tasks.
        self._turn_outputs = []
        self._turn_parts_of_answer = None
        self._turn_not_run = []
        # The stop request is dropped and the new key minted in ONE locked step (``_stop_lock``): a stop recorded before
        # it saw the old key and is dropped, one recorded after it sees the new key and is kept. Never the other order,
        # which would wipe a stop made for this turn.
        with self._stop_mutex():
            self._clear_stop_request()
            self._turn_key = mint_turn_key()
        self._reset_turn_stopped()
        self._turn_started_at = datetime.now(timezone.utc)
        self._turn_user_message = user_message
        self._turn_unattended = bool(unattended)
        self._plan_resolution = None
        self._turn_part_facts = None
        self._turn_subtask_review = "not_applicable"
        self._turn_subtask_plan = None
        self._turn_subtask_bindings = []
        self._turn_binding_followups = []
        self._turn_code_answered, self._turn_part_answerers = set(), []
        self._turn_not_done = {}
        self._turn_command_questions = []
        self._turn_split = {}
        turn_cache.begin_turn()
        self._turn_refined_message = None
        self._turn_suspended_ms = 0
        self._suspend_began_at = None
        self._ask_user_rounds = []
        self._turn_questions = {}
        self._turn_answer_facts = None
        self._turn_agent_result = None
        self._turn_history_baseline = len(self.conversation_history.messages)
        approval_binding.on_new_turn(self, self._app_workflow, unattended=self._turn_unattended)
        # the calls the turn's commands refused, which a classifier check may not repeat (bd fix-9a84)
        withheld_checks.begin_turn(self._app_workflow)

        self._turn_entry_workflow_name = ""
        self._turn_entry_context = ""
        with contextlib.suppress(Exception):
            if self._app_workflow is not None:
                self._turn_entry_workflow_name = (
                    self._app_workflow.folderpath.split("/")[-1]
                )
                self._turn_entry_context = (
                    self._app_workflow._current_command_context_name or ""
                )

        # Context-mutation baseline (D3 as amended): a shallow snapshot of the
        # app workflow's context, diffed at finalize so the root span records
        # what the turn's commands STORED into context — the "storing
        # information in context" feature is otherwise invisible in logs.
        # Sink-gated (zero cost with observability off); not serialized, so a
        # cross-process resume finalizes without a mutation record.
        self._turn_context_snapshot = None
        with contextlib.suppress(Exception):
            if self._app_workflow is not None and tracing.get_sink(self) is not None:
                self._turn_context_snapshot = dict(self._app_workflow.context)

        # Turn-scoped execution ledger (arch §12.1). Sink-gated like the other
        # capture projections: with observability off this must cost nothing.
        self._execution_recorder = (
            ExecutionRecorder() if tracing.get_sink(self) is not None else None
        )

        # Open the fw.turn root span (deterministic id [R6]; emitted at open so
        # a suspended turn is visible before — and closable after — a process
        # boundary). Off the stack: children parent to it via the deterministic
        # root id, which survives suspension where the stack does not.
        self._trace_span_stack.clear()
        self._trace_stages = tracing.TurnStages()
        self._turn_root_span = tracing.start_span(
            self,
            tracing.SPAN_TURN,
            span_id=tracing.root_span_id(self._turn_key),
            attributes={
                "turn_key": self._turn_key,
                "channel_id": self._channel_id,
                "conversation_id": self._conversation_id,
                "user_message": user_message,
                "unattended": self._turn_unattended,
            },
            context=self._turn_entry_context or None,
            use_stack=False,
            emit_open=True,
        )

    def append_turn_output(self, command_output: fastworkflow.CommandOutput) -> None:
        """Append one command execution to the current turn's accumulator."""
        if command_output.framework is None:
            command_output.framework = self._is_framework_command(command_output.command_name)
        if command_output.sub_task is None:
            command_output.sub_task = self._executing_sub_task()
        self._turn_outputs.append(command_output)
        fastworkflow.core.turn.warn_on_unserializable_artifacts(command_output)

    def _executing_sub_task(self) -> Optional[int]:
        """The 1-based number of the sub-task the turn is executing (the answer's ``### N.`` number), read from the
        turn frame; None unless the turn runs several sub-tasks."""
        turn = self._turn_frame()
        index = turn.subtask_index
        if len(set(turn.origins)) < 2 or not 0 <= index < len(turn.origins):
            return None
        return turn.origins[index] + 1

    def _is_framework_command(self, command_name: str) -> bool:
        """Whether *command_name* is one of the framework's own commands in the app workflow's command
        directory (``CommandMetadata.framework``). Framework commands are global and registered under
        their bare name, so a workflow's own command of the same leaf (qualified by its context) is not
        one. False when the directory cannot be read: the output is then simply not marked."""
        if self._app_workflow is None or not command_name:
            return False
        try:
            routing = fastworkflow.RoutingRegistry.get_definition(self._app_workflow.folderpath)
            meta = routing.command_directory.map_command_2_metadata.get(command_name)
        except Exception:  # noqa: BLE001 - an unreadable directory marks nothing
            return False
        return bool(meta is not None and meta.framework)

    def append_ask_user_entry(self, question: str) -> fastworkflow.CommandOutput:
        """Append an unanswered ask_user exchange entry and return it.

        Role inversion: command_parameters holds the agent's question; the
        response holds the user's answer ("" + success=False while unanswered).

        Also opens the fw.question human-wait span (deterministic id per
        attempt; emitted at open so the wait is visible while the turn
        is suspended), with its kind and parent (``_question_span_facts``).
        Both topologies funnel through here: Topology A via
        _ask_user_tool, Topology B via _note_agent_suspension.
        """
        # `is_ask_user`, not the name: this count feeds a DETERMINISTIC span id,
        # so a failed command called `ask_user` would not just miscount, it
        # would make two real ask_user spans collide on one id. fix-ajv.17.
        attempt = sum(1 for output in self._turn_outputs if output.is_ask_user)
        self._ask_user_rounds = []
        entry = fastworkflow.CommandOutput(
            command_name="ask_user",
            ask_user_entry=True,
            command_parameters=question,
            command_response=
                fastworkflow.CommandResponse(response="", success=False),
            started_at=datetime.now(timezone.utc),
        )
        self.append_turn_output(entry)

        if self._turn_key:
            facts = self._question_span_facts()
            self._turn_questions[str(attempt)] = facts
            tracing.start_span(
                self,
                tracing.SPAN_QUESTION,
                kind=tracing.KIND_HUMAN_WAIT,
                span_id=tracing.deterministic_span_id(
                    self._turn_key, tracing.SPAN_QUESTION, attempt
                ),
                parent_span_id=facts["parent"],
                command_name="ask_user",
                attributes={"kind": facts["kind"], "part": facts["part"], "asked": question, "attempt": attempt},
                use_stack=False,
                emit_open=True,
            )
        return entry

    def _question_span_facts(self) -> dict[str, Any]:
        """``{kind, part, parent}`` of the question being asked, from the turn's waiting record: a resolve part's question
        (which command, its values) is a child of that part's span; a question of the run (an agent's, a decision
        step's, an approval's, a running part's values) is a child of the run part it was asked for; any other is a
        child of the open stage, else of the turn. Kept with the turn (``_turn_questions``), so the close in a later process has the same parent."""
        held = self._waiting
        # The question's ``kind`` on its span is the word clients read for it (``question_kind``, ``waiting.TABLE``).
        kind = held.question_kind if held is not None else waiting_module.TABLE[waiting_module.KIND_AGENT].question_kind
        part = parent = None
        if (held is not None and held.owner == waiting_module.OWNER_PLAN and held.kind in waiting_module.CME_KINDS
                and isinstance(held.payload.get("part"), int)):
            part = held.payload["part"] + 1
            parent = tracing.part_span_id(self, tracing.SPAN_RESOLVE_PART, part)
        return {"kind": kind, "part": part,
                "parent": parent or tracing.current_part_id(self) or tracing.open_stage_id(self)
                or tracing.root_span_id(self._turn_key)}

    def complete_ask_user_entry(self, answer: str) -> None:
        """Fill the last unanswered ask_user entry with the user's answer.

        duration_ms is the user's think time. No-op when there is no
        unanswered ask_user entry.

        Closes the matching fw.question span. The span is rebuilt from the
        entry rather than held in memory, so the close is an idempotent upsert
        that also works when the answer arrives in a different process than
        the question.
        """
        for index in range(len(self._turn_outputs) - 1, -1, -1):
            entry = self._turn_outputs[index]
            # `is_ask_user`, not the bare name: a failed command that happens
            # to be called `ask_user` also matches name+unsuccessful, and this
            # loop would overwrite its error with the user's answer and mark it
            # successful. fix-ajv.17.
            if entry.is_ask_user and entry.command_response.success is False:
                entry.command_response.response = answer
                entry.command_response.success = True
                if entry.started_at is not None:
                    entry.duration_ms = int(
                        (datetime.now(timezone.utc) - entry.started_at).total_seconds()
                        * 1000
                    )
                self._close_ask_user_span(index, entry, answer)
                return

    def _close_ask_user_span(
        self, entry_index: int, entry: fastworkflow.CommandOutput, answer: str
    ) -> None:
        """Emit the closed fw.question span for a just-answered entry."""
        if not self._turn_key or tracing.get_sink(self) is None:
            return
        attempt = sum(
            1
            for output in self._turn_outputs[:entry_index]
            if output.is_ask_user
        )
        facts = self._turn_questions.get(str(attempt)) or {}
        span = tracing.Span(
            span_id=tracing.deterministic_span_id(
                self._turn_key, tracing.SPAN_QUESTION, attempt
            ),
            trace_id=self._turn_key,
            name=tracing.SPAN_QUESTION,
            kind=tracing.KIND_HUMAN_WAIT,
            parent_span_id=facts.get("parent") or tracing.root_span_id(self._turn_key),
            channel_id=self._channel_id,
            command_name="ask_user",
            start_ns=tracing.datetime_to_ns(entry.started_at) or 0,
            experiment_id=self._experiment_id,
            task_id=self._task_id,
            attempt=self._attempt,
            claim_epoch=self._claim_epoch,
            server_incarnation=self._server_incarnation,
        )
        # fix-4da9: every reply of the question in order, the final one last (`user_response` keeps holding it).
        replies = [r["reply"] for r in self._ask_user_rounds] + [answer]
        self._ask_user_rounds = []
        tracing.end_span(
            self,
            span,
            attributes={
                "kind": facts.get("kind") or "agent",
                "part": facts.get("part"),
                "asked": entry.command_parameters,
                "attempt": attempt,
                "user_response": answer,
                "user_responses": replies,
                "human_wait_ms": entry.duration_ms,
            },
        )

    def _note_agent_suspension(self, clarification: str) -> None:
        """Bookkeeping when the agent suspends on ask_user (Topology B).

        Appends the unanswered ask_user entry unless the last entry is already
        the same unanswered question (Topology-A's blocking path appends via
        workflow_agent), and stamps the suspension start for suspended_ms.
        """
        last = self._turn_outputs[-1] if self._turn_outputs else None
        already_appended = (
            last is not None
            and last.is_ask_user
            and last.command_response.success is False
            and last.command_parameters == clarification
        )
        if not already_appended:
            self.append_ask_user_entry(clarification)
        self._suspend_began_at = datetime.now(timezone.utc)

    def _note_agent_resume(self) -> None:
        """Fold the elapsed suspension into suspended_ms on resume entry."""
        if self._suspend_began_at is not None:
            self._turn_suspended_ms += int(
                (datetime.now(timezone.utc) - self._suspend_began_at).total_seconds()
                * 1000
            )
            self._suspend_began_at = None

    # ------------------------------------------------------------------
    # Queue injection (CLI driver only)
    # ------------------------------------------------------------------

    def set_transport_queues(
        self,
        user_message_queue: Optional[Queue] = None,
        command_output_queue: Optional[Queue] = None,
        command_trace_queue: Optional[Queue] = None,
        keep_alive: bool = False,
    ) -> None:
        """Wire ChatSession queues and keep_alive flag for REPL transport."""
        self._user_message_queue = user_message_queue
        self._command_output_queue = command_output_queue
        self._command_trace_queue = command_trace_queue
        self._keep_alive = keep_alive

    @property
    def user_message_queue(self) -> Optional[Queue]:
        return self._user_message_queue

    @property
    def command_output_queue(self) -> Optional[Queue]:
        return self._command_output_queue

    @property
    def command_trace_queue(self) -> Optional[Queue]:
        return self._command_trace_queue

    @property
    def keep_alive(self) -> bool:
        return self._keep_alive

    @keep_alive.setter
    def keep_alive(self, value: bool) -> None:
        self._keep_alive = value

    # ------------------------------------------------------------------
    # Core properties
    # ------------------------------------------------------------------

    @property
    def cme_workflow(self) -> fastworkflow.Workflow:
        return self._cme_workflow

    # The deterministic path's pending question (kinds ``intent`` and ``parameters``) is the turn's one waiting record
    # (``fastworkflow.core.waiting``, ``docs/pending_state_design.md``). The built-in commands reach it through the port in
    # their context. The sub-task review and a paused decision step are the same record (kinds ``review`` and
    # ``decision``); the review's own slot question is nested in its payload (``waiting.SLOT_KEY``, the plan CME's
    # ``SlotPort``). ``_assistant_round``: the round began with a "/" message.
    _waiting: Optional[waiting_module.Waiting] = None
    _assistant_round: bool = False

    @property
    def _awaiting_user(self) -> bool:
        """The turn is suspended on a question (the next message continues it), read from the waiting record: the agent's
        own question and every other question that rides on the agent's suspension (``Waiting.rides_suspension``). Not a
        stored flag; nothing sets it."""
        held = self._waiting
        return held is not None and held.rides_suspension

    def _put_record(self, record: waiting_module.Waiting) -> None:
        """The one place a record becomes the turn's (it replaces any other, so two are never out); it keeps the "/" round."""
        record.assistant = self._assistant_round
        self._waiting = record

    def _ask_agent_question(self, question: Any, message: Optional[str] = None) -> None:
        """The agent suspended on its own question (``ask_user``): the turn's ``agent`` record. A question that rides on the
        same suspension (a review, a decision step, a plan question, an approval) is already the record and stays; the
        CME's open command, left by a refused call of an agent session, gives way to it."""
        held = self._waiting
        if held is None or held.kind == waiting_module.KIND_AGENT or held.owner == waiting_module.OWNER_CME:
            payload = {} if message is None else {"message": message}
            self._put_record(waiting_module.Waiting(waiting_module.KIND_AGENT, question=str(question or ""), payload=payload))

    def _suspended_message(self) -> str:
        """The user message of the suspended turn (the agent record's, else the turn's)."""
        held = self._waiting
        message = held.payload.get("message") if held is not None and held.kind == waiting_module.KIND_AGENT else None
        return message or self._turn_user_message or ""

    def _put_approval_record(self, record) -> None:
        """The approval store's record of an action awaiting its answer is the turn's question (``approval_binding.gate``
        calls this when it asks). The store keeps the record; this points at it."""
        self._put_record(waiting_module.Waiting(
            waiting_module.KIND_APPROVAL, question=str(record.rendering or ""),
            payload={"record_id": record.id, "suspended_agent": bool(record.suspended_agent)}))

    def _store_record_ended(self, record) -> None:
        """The approval store ended *record* (accepted, declined, expired, invalidated; ``review_engine.transition``): the
        turn's question that points at it ends with it. The one place a store-backed record is dropped."""
        held = self._waiting
        if held is not None and held.store_backed and held.payload.get("record_id") == record.id:
            self._drop_store_record()

    def _turn_port(self) -> waiting_module.Port:
        """The port of the turn's waiting record (the plan path's questions are put and taken through it)."""
        return waiting_module.OwnerPort(self)

    def _install_waiting_ports(self) -> None:
        """Give the two built-in contexts their port (a workflow created again under one id keeps its context, so this
        runs after every ``Workflow.create`` of them)."""
        self._cme_workflow.context[waiting_module.PORT_KEY] = waiting_module.OwnerPort(self)
        plan_cme = getattr(self, "_plan_cme", None)
        if plan_cme is not None:
            plan_cme.context[waiting_module.PORT_KEY] = waiting_module.SlotPort(self)

    @property
    def assistant_round(self) -> bool:
        """The round was started by a "/" message: its bare replies stay deterministic in an agent session."""
        return self._assistant_round

    def start_round(self) -> None:
        self._assistant_round = True

    def end_round(self) -> None:
        """The one place the "/" round ends (the record out, if any, loses the mark with it)."""
        self._assistant_round = False
        if self._waiting is not None:
            self._waiting.assistant = False

    @property
    def run_as_agent(self) -> bool:
        return self._run_as_agent

    @property
    def no_agent_mode(self) -> bool:
        """True when this context detects the mode and the agent model (``LLM_AGENT``) is not specified."""
        return bool(self.detect_no_agent_mode) and not no_agent_mode.agent_model_specified()

    @property
    def app_workflow(self) -> Optional[fastworkflow.Workflow]:
        return self._app_workflow

    @property
    def workflow_tool_agent(self):
        return self._workflow_tool_agent

    @property
    def conversation_history(self) -> dspy.History:
        return self._conversation_history

    @property
    def awaiting_user(self) -> bool:
        """True when the agent suspended on ask_user and awaits the next process_turn."""
        return self._awaiting_user

    @property
    def last_completed_turn_key(self) -> Optional[str]:
        """turn_key of the newest completed turn that produced a memory entry.

        Feedback keys off this rather than off "the newest row for the
        conversation": a max-ordinal query attaches feedback to whatever
        happened to be written last, which on a suspended or cancelled turn is
        not the turn the user was looking at (ruling I3/C4).
        """
        return self._last_completed_turn_key

    @property
    def last_turn_added_memory(self) -> bool:
        """Whether the last finalize grew the durable conversation memory.

        The label-refresh schedule counts usable turns, so it needs to know
        what THIS turn contributed; a cancelled turn or an abandoned suspension
        wrote a row but added nothing to summarize (ruling I10).
        """
        return self._last_turn_added_memory

    @property
    def last_turn_record_stored(self) -> Optional[bool]:
        """Whether the last turn record reached durable storage (ruling I1).

        None when no sink is installed — there is no durable record to wait
        for, so a caller gating a history trim on durability must treat it as
        "nothing to defer for" rather than as a failure.
        """
        return self._last_turn_record_stored

    def _serialize_turn_accumulator(self) -> Optional[dict[str, Any]]:
        """Project the logical-turn accumulator, or None when no turn is open.

        Resume continues the same logical turn rather than starting a new one
        (_begin_turn is deliberately skipped), so without this the resumed turn
        takes a fresh key and reports only its post-resume commands.

        _turn_agent_result is distilled to the one fact the finalize path reads
        (`exhausted`) instead of being serialized whole: it is a dspy Prediction
        whose other fields nothing downstream consults, and storing an opaque
        object would fail the strict encoder for no gain.
        """
        if self._turn_key is None:
            return None

        agent_result = None
        if self._turn_agent_result is not None:
            agent_result = {
                "exhausted": bool(
                    getattr(self._turn_agent_result, "exhausted", False)
                )
            }

        return {
            "key": self._turn_key,
            "outputs": [o.model_dump(mode="json") for o in self._turn_outputs],
            "started_at": (
                self._turn_started_at.isoformat() if self._turn_started_at else None
            ),
            "user_message": self._turn_user_message,
            "refined_message": self._turn_refined_message,
            "suspended_ms": self._turn_suspended_ms,
            "suspend_began_at": (
                self._suspend_began_at.isoformat() if self._suspend_began_at else None
            ),
            "entry_workflow_name": self._turn_entry_workflow_name,
            "entry_context": self._turn_entry_context,
            "ask_user_rounds": list(self._ask_user_rounds),
            "agent_result": agent_result,
            # The turn's marks that later steps read: the review's state, the stops of parts not run here, and
            # whether nobody can answer. Absent from older blobs: the defaults (not applicable, none, attended).
            "subtask_review": self._turn_subtask_review,
            "not_run": json.loads(json.dumps(self._turn_not_run, default=str)),
            "unattended": self._turn_unattended,
            # The stage and part spans opened so far and the stage the turn waits in (reopened when it resumes), and
            # each question's span facts (its parent, kind and part), so a later process closes the same spans.
            "stages": self._trace_stages.to_state(),
            "questions": {key: dict(facts) for key, facts in self._turn_questions.items()},
        }

    def _waiting_state(self, held: Optional[waiting_module.Waiting], cme_workflow,
                       plan_cme=None) -> Optional[dict[str, Any]]:
        """The saved form of the turn's waiting record *held*, or None when none is out. A review record carries its
        slot question nested in its payload; that slot is a record of the plan CME (*plan_cme*), saved like the CME's own.

        The CME's scratch keys ``command`` (the text being processed) and ``command_name`` (the command whose parameters
        are asked) ride in the payload: wildcard.py reads ``command_name`` unconditionally while a parameter question
        is pending, and the extractor merges the user's answer into the loop. Without them a restored session either raises
        KeyError or silently discards every parameter collected so far. ``end_command_processing`` leaves ``command_name``
        behind, so the record, not that key, is what says a command is in flight.
        """
        if held is None or cme_workflow is None:
            # close() treats this as reachable, and has_open_command() runs after every turn rather than only
            # suspensions, so a missing record or CME workflow must read as "nothing in flight".
            return None
        state = held.to_state()
        if held.owner == waiting_module.OWNER_CME:
            state["payload"] = {**state["payload"], "command": cme_workflow.context.get("command"),
                                "command_name": cme_workflow.context.get("command_name")}
        if held.kind == waiting_module.KIND_REVIEW and state["payload"].get(waiting_module.SLOT_KEY) and plan_cme is not None:
            slot = state["payload"][waiting_module.SLOT_KEY]
            slot["payload"] = {**slot["payload"], "command": plan_cme.context.get("command"),
                               "command_name": plan_cme.context.get("command_name")}
        return state

    def has_open_command(self) -> bool:
        """True when a CME command is mid-extraction (the turn's waiting record is the deterministic path's question).

        Such a session is not awaiting_user, so nothing else marks it as holding
        state that must survive eviction.
        """
        held = self._waiting
        return held is not None and held.owner == waiting_module.OWNER_CME and held.kind in waiting_module.CME_KINDS

    # ------------------------------------------------------------------
    # Pending state and conversations (fix-newconv-pending)
    # ------------------------------------------------------------------
    #
    # Live pending state belongs to the conversation that created it: a paused ask_user question, an open
    # review, a CME continuation (parked) and a pending approval (cancelled). When the
    # context moves to another conversation, the live state is settled before anything else runs: approvals are
    # cancelled (they would run side effects on a bare "yes"), the rest is parked under its owner and comes back
    # when that conversation is bound again. stop_asking's tool removal is scoped the same way.

    def _live_pending_owner(self):
        """The conversation the live pending state belongs to (see _OWNER_UNSET)."""
        if self._pending_owner_override is not _OWNER_UNSET:
            return self._pending_owner_override
        return self._conversation_id

    def _has_parkable_pending(self) -> bool:
        """Live pending state that is parked on a conversation change: a question, a refusal, a review or a CME run."""
        return self._waiting is not None

    def _has_live_pending(self) -> bool:
        """True when anything pending is live: a parkable question or review, or a pending approval."""
        return self._has_parkable_pending() or bool(approval_binding.active_approvals(self._app_workflow))

    def has_pending_state(self) -> bool:
        """Public form of _has_live_pending, for the embedder's New conversation."""
        return self._has_live_pending()

    def has_parked_pending(self) -> bool:
        """True when some conversation's pending state is parked (it must be saved with the rest of the state)."""
        return bool(self._parked_pending)

    def _cancel_live_approvals(self, reason: str) -> int:
        """Cancel the pending approvals (an approval runs its side effect on a bare reply, so it never outlives its
        conversation). A suspended approval also abandons the agent's suspended call."""
        if self._app_workflow is None:
            return 0
        held, suspended = self._waiting, self._awaiting_user
        cancelled = approval_binding.cancel_conversation_approvals(self, self._app_workflow, reason=reason)
        if cancelled and held is not None and held.kind == waiting_module.KIND_APPROVAL and held.suspended_agent and suspended:
            self._reset_agent_suspension()
        return cancelled

    def _clear_cme_continuation(
        self, cme_workflow: Optional[fastworkflow.Workflow] = None,
    ) -> None:
        """Drop the CME command in flight, as end_command_processing does (its command_name is kept there, not here)."""
        if cme_workflow is None:
            cme_workflow = self._cme_workflow
        if cme_workflow is None:
            return
        context = cme_workflow.context
        context.pop("command", None)
        context.pop("command_name", None)
        waiting_module.port_of(context).clear()

    def _clear_live_pending(self) -> None:
        """Clear the live pending state (the suspended turn, its review, its CME run) without touching history."""
        self._reset_agent_suspension()
        self._turn_frame().subtask_plan = None
        self._plan_resolution = None
        self._suspend_began_at = None
        self._turn_suspended_ms = 0
        if self.has_open_command():
            self._clear_cme_continuation()
        plan_cme = getattr(self, "_plan_cme", None)
        if plan_cme is not None:
            self._clear_cme_continuation(plan_cme)

    def discard_live_pending(self) -> bool:
        """Drop the live pending state for good (ending a session): approvals, the suspended turn, its review and
        a CME run. Pending state parked for other conversations is left alone. True when anything was live."""
        had = self._has_live_pending()
        self.cancel_pending()
        self._clear_live_pending()
        return had

    def _pending_snapshot(self, owner) -> dict[str, Any]:
        """The live pending state as a parked snapshot, tagged with its owner."""
        payload = self.serialize_state(channel_id=str(self._channel_id or ""))
        snapshot: dict[str, Any] = {key: payload.get(key) for key in _PARKED_PENDING_KEYS}
        held = self._waiting
        if held is not None and held.store_backed and snapshot.get("waiting"):
            # One thing is parked: the turn's record carries the approval store's record it points at, which leaves the
            # store (a parked review must not gate the other conversation) and comes back with the record.
            snapshot["waiting"]["payload"][waiting_module.STORE_RECORD_KEY] = approval_binding.take_record(
                self._app_workflow, held.payload.get("record_id"))
        snapshot["conversation_id"] = owner
        snapshot["schema_version"] = SCHEMA_VERSION
        return snapshot

    def _park_and_clear_live_pending(self, owner) -> None:
        """Park the questions and reviews under their owner (never cancelled), then clear them from the live context.

        A snapshot that cannot be encoded is dropped with an error rather than applied to another conversation.
        """
        if self._has_parkable_pending():
            try:
                snapshot = self._pending_snapshot(owner)
            except Exception:  # noqa: BLE001 - losing one parked question must not route it to another conversation
                logger.error("pending state of conversation %s could not be parked; it is dropped", owner,
                             exc_info=True)
                snapshot = None
            if snapshot is not None:
                self._parked_pending.setdefault(_owner_key(owner), []).append(snapshot)
                logger.info("parked pending state of conversation %s", owner)
        self._clear_live_pending()

    def _settle_pending_for_conversation(self, new_conversation_id) -> None:
        """Settle the live pending state for a context that is moving to *new_conversation_id*.

        Nothing happens when the state already belongs to that conversation. Otherwise approvals are cancelled,
        questions and reviews are parked under their owner, and stop_asking's tool removal ends with its conversation.
        """
        owner = self._live_pending_owner()
        # Unowned state is parked whatever the conversation is. Any other state is adopted, not parked, by a context
        # that has no conversation bound yet: a bare embedder's turn mints its id after this check, as it did before
        # pending state was tagged.
        if owner != UNOWNED_PENDING and (owner == new_conversation_id or new_conversation_id is None):
            self._pending_owner_override = _OWNER_UNSET
            return
        self._pending_owner_override = _OWNER_UNSET
        if self._app_workflow is not None:
            self._cancel_live_approvals(reason="conversation changed")
        if self._has_parkable_pending():
            self._park_and_clear_live_pending(owner)  # a "/" round's flag is parked with it (fix-icce)
        # The flag stays with its round: it means nothing in the other conversation (the agent must be reachable there).
        self.end_round()
        self._enable_all_tools()

    def park_pending_for_new_conversation(self) -> None:
        """New conversation (the button): settle the live pending state at once, not at the next message.

        Approvals are cancelled and questions and reviews are parked under the current conversation. The conversation
        id itself is changed by the embedder (reserve_conversation_id), which parks the state through bind.
        """
        owner = self._live_pending_owner()
        self._pending_owner_override = _OWNER_UNSET
        if self._app_workflow is not None:
            self._cancel_live_approvals(reason="new conversation")
        self._park_and_clear_live_pending(owner)
        self.end_round()  # as in _settle_pending_for_conversation
        self._enable_all_tools()

    def _restore_parked_pending(self, conversation_id) -> None:
        """Bring back the pending state parked for *conversation_id*, the oldest one first.

        Unowned state is never restored here. A snapshot that cannot be applied stays parked.
        """
        key = _owner_key(conversation_id)
        items = self._parked_pending.get(key)
        if not items:
            return
        snapshot = items.pop(0)
        if not items:
            del self._parked_pending[key]
        if snapshot.get("schema_version") != SCHEMA_VERSION:
            self._parked_pending.setdefault(key, []).insert(0, snapshot)
            logger.error("parked pending state of conversation %s is from another schema; it stays parked", key)
            return
        if isinstance(parked := snapshot.get("waiting"), dict):
            approval_binding.restore_record(self._app_workflow, (parked.get("payload") or {}).pop(
                waiting_module.STORE_RECORD_KEY, None))
        state = {
            **snapshot,
            "approval": None,
            "conversation_history_turns": [],
            "action_log": list(self._action_log),
            "last_completed_turn_key": self._last_completed_turn_key,
        }
        self.apply_serialized_state(state)
        self._pending_owner_override = _OWNER_UNSET
        logger.info("restored parked pending state of conversation %s", key)

    def bound_conversation_id(self):
        """The conversation the context is bound to (None when it has none)."""
        return self._conversation_id

    def parked_conversation_ids(self) -> list[int]:
        """The conversation ids that have parked state. "none" and the unowned marker are not conversation ids."""
        return [int(key) for key in self._parked_pending if key.isdigit()]

    def drop_parked_pending(self, conversation_id) -> int:
        """Forget the pending state parked for *conversation_id* (fix-ayez): the conversation was deleted or archived.

        Only the parked entries under that id go. The live state is left alone, because it belongs to whichever
        conversation the context is bound to. Returns the number of snapshots dropped.
        """
        items = self._parked_pending.pop(_owner_key(conversation_id), None) or []
        if items:
            logger.info("dropped %d parked pending state(s) of conversation %s", len(items), conversation_id)
        return len(items)

    def serialize_state(self, *, channel_id: str) -> dict[str, Any]:
        """
        Export durable Topology-B state for cross-process resume.

        Requires session_key and bound app_workflow when persisting.
        """
        turn = self._turn_frame()
        react_blob = None
        if turn.agent is not None:
            react_blob = turn.agent.export_suspended()

        plan_cme = getattr(self, "_plan_cme", None)
        current_context_name = None
        if self._app_workflow and self._app_workflow._current_command_context is not None:
            current_context_name = self._app_workflow._current_command_context_name

        from fastworkflow.session.conversation_history_io import extract_turns_from_history

        payload = {
            "schema_version": SCHEMA_VERSION,
            "channel_id": channel_id,
            "session_key": self._session_key,
            "app_workflow_id_str": self._session_key or channel_id,
            "cme_workflow_id_str": (
                f"cme_{self._session_key}" if self._session_key else None
            ),
            "workflow_folderpath": (
                self._app_workflow.folderpath if self._app_workflow else None
            ),
            # Additive (ADR-EXP-025 section 7): the session's approval records and turn clock.
            "approval": self._approval_state_payload(),
            # Additive (bd fix-9a84): the calls this turn's commands refused, which a classifier check does not repeat.
            "refused_check_calls": withheld_checks.to_state(self._app_workflow),
            # The turn's pending resolution (which command each part gets, then its missing values; bd fix-o1lg).
            "plan_resolution": None if self._plan_resolution is None else self._plan_resolution.to_state(),
            # What each part's settling knew, kept for the learning rows written where the reviewed plan is run.
            "turn_part_facts": json.loads(json.dumps(self._turn_part_facts, default=str)) if self._turn_part_facts else None,
            "subtasks": list(turn.subtasks),
            "subtask_origins": list(turn.origins),
            "subtask_index": turn.subtask_index,
            "subtask_answers": list(turn.subtask_answers),
            "subtask_outputs": list(turn.subtask_outputs),
            "subtask_exhausted": turn.subtask_exhausted,
            # The turn's sub-task plan, so an accept after a restart (the review is the ``waiting`` record) runs the
            # accepted goals.
            "subtask_plan": None if turn.subtask_plan is None else turn.subtask_plan.model_dump(mode="json"),
            "next_step": self._next_step,
            "react": react_blob,
            "turn": self._serialize_turn_accumulator(),
            "waiting": self._waiting_state(self._waiting, self._cme_workflow, plan_cme),
            "current_command_context_name": current_context_name,
            "action_log": list(self._action_log),
            "conversation_history_turns": extract_turns_from_history(
                self.conversation_history
            ),
            "last_completed_turn_key": self._last_completed_turn_key,
            # The experiment labels ride the suspension blob for the same
            # reason channel_id does: a turn suspended on ask_user and resumed
            # in another process must land in the same attempt, and the labels
            # are the only thing that says which one. Absent on every state
            # written before fix-bn1, which `apply_serialized_state` reads as
            # "not part of an experiment".
            "experiment_id": self._experiment_id,
            "task_id": self._task_id,
            "attempt": self._attempt,
            "claim_epoch": self._claim_epoch,
            "server_incarnation": self._server_incarnation,
            # Additive (fix-newconv-pending): the conversation the live pending state belongs to, and the pending
            # state parked for the other conversations. Absent from older blobs (read as unowned, see apply).
            "conversation_id": _owner_encoded(self._live_pending_owner()),
            "parked_pending": {key: list(items) for key, items in self._parked_pending.items()},
        }
        # The policy verifier's memory of the conversation, only when a policy is
        # enabled: a session resumed in another process keeps what was read and
        # asked. Absent otherwise, so a state written without a policy is unchanged.
        from fastworkflow.policy.policy_runtime import policy_of

        if policy := policy_of(self._workflow_tool_agent):
            payload["policy_state"] = policy.export_state()
        # No default=str round-trip. This is the first serializer, so coercing
        # here is what made every downstream strictness check vacuous: an
        # unsupported value would already be a string by the time anything
        # looked. Raising instead lets the caller keep the runtime live.
        validate_state(payload)
        return payload

    def apply_serialized_state(self, state: dict[str, Any]) -> None:
        """Restore fields from serialize_state() onto this context.

        Raises IncompatibleSessionState if the blob was written at a schema
        version this build does not read, having applied nothing.
        """
        found = state.get("schema_version", 0)
        if found != SCHEMA_VERSION:
            raise IncompatibleSessionState(found)
        # Validated up here with the version check, not applied halfway down:
        # this method's contract is "raises having applied nothing", and a
        # malformed experiment triple must not be the one exception that leaves
        # a half-restored context behind.
        if state.get("experiment_id") is not None:
            self._validate_experiment_labels(
                state.get("experiment_id"), state.get("task_id"), state.get("attempt")
            )
            if bool(state.get("claim_epoch")) != bool(state.get("server_incarnation")):
                raise IncompatibleSessionState(found)

        # Additive (fix-newconv-pending): what was parked, kept whole until its conversation is bound again.
        if "parked_pending" in state:
            self._parked_pending = {
                str(key): [dict(item) for item in items or []]
                for key, items in (state.get("parked_pending") or {}).items()
            }
        # Absent from blobs written before approval binding: no records.
        if state.get("approval") and self._app_workflow is not None:
            approval_binding.store_for(self._app_workflow).load_state(state["approval"])
        # Absent from blobs written before bd fix-9a84: nothing refused.
        withheld_checks.load_state(self._app_workflow, state.get("refused_check_calls"))
        # The turn's pending resolution. Old saved sessions are not supported (owner ruling, bd fix-o1lg): the keys an
        # earlier build wrote (parameter_loop, plan_choice, skill_refusal_pending, ...) are ignored, nothing converted.
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        self._plan_resolution = resolution.PlanResolution.from_state(state.get("plan_resolution"))
        self._turn_part_facts = state.get("turn_part_facts") or None
        # Absent from blobs written before sub-task splitting; the defaults mean "not split".
        turn = self._turn_frame()
        turn.subtasks = list(state.get("subtasks") or [])
        # Absent before hand-off continuations: each entry is then its own origin.
        turn.origins = list(state.get("subtask_origins") or range(len(turn.subtasks)))
        turn.subtask_index = int(state.get("subtask_index") or 0)
        turn.subtask_answers = list(state.get("subtask_answers") or [])
        turn.subtask_outputs = list(state.get("subtask_outputs") or [])
        turn.subtask_exhausted = bool(state.get("subtask_exhausted"))
        plan = state.get("subtask_plan")
        if plan:
            from fastworkflow.review.review_proposals import SubTaskProposal

            turn.subtask_plan = SubTaskProposal.model_validate(plan)
        else:
            turn.subtask_plan = None
        self._next_step = int(state.get("next_step") or 0)

        self._action_log = list(state.get("action_log") or [])
        # Absent from blobs written before ruling I3 landed; a missing key just
        # means feedback has no turn to attach to until the next turn completes.
        self._last_completed_turn_key = state.get("last_completed_turn_key")
        # Absent from blobs written before fix-bn1, which reads as "not part of
        # an experiment". Restored through the same validating chokepoint the
        # live binding uses, so a hand-edited blob cannot smuggle a partial
        # triple past `[XR17]`.
        if state.get("experiment_id") is not None:
            self._bind_experiment_labels(
                state.get("experiment_id"),
                state.get("task_id"),
                state.get("attempt"),
            )
            if state.get("claim_epoch") is not None:
                self._claim_epoch = int(state["claim_epoch"])
                self._server_incarnation = state["server_incarnation"]

        if turns := state.get("conversation_history_turns") or []:
            from fastworkflow.session.conversation_history_io import restore_history_from_turns

            self._conversation_history = restore_history_from_turns(turns)

        # The turn's one waiting record comes back with its "/" round (``Waiting.assistant``), then the live pending state
        # belongs to the conversation the blob names (unowned when it names none). The binding that follows settles it
        # against the conversation the context is bound to (fix-newconv-pending).
        move = waiting_module.step(None, waiting_module.Event(waiting_module.RESTORE, state=state.get("waiting")))
        if move.record is not None and move.record.assistant:
            self.start_round()
        self._waiting = None
        plan_cme = getattr(self, "_plan_cme", None)
        if plan_cme is not None:
            self._clear_cme_continuation(plan_cme)
        self._apply_waiting(move.record)
        self._pending_owner_override = (
            _owner_from_state(state) if self._has_live_pending() else _OWNER_UNSET
        )
        if self._waiting is not None and self._waiting.kind == waiting_module.KIND_REVIEW:
            # The restored review keeps its free-text reader (set by the gate of the turn that opened it).
            self._give_review_reader()
        self._apply_turn_accumulator(state.get("turn"))

        if state.get("policy_state") is not None:
            from fastworkflow.policy.policy_runtime import policy_of

            self._ensure_agent_initialized()
            if policy := policy_of(self._workflow_tool_agent):
                policy.import_state(state["policy_state"])
        react_blob = state.get("react")
        if react_blob and self._awaiting_user:
            self._ensure_agent_initialized()
            if self._workflow_tool_agent is not None:
                self._workflow_tool_agent.import_suspended(react_blob)

        saved_context_name = state.get("current_command_context_name")
        if (
            saved_context_name
            and self._app_workflow
            and self._app_workflow._current_command_context is not None
            and self._app_workflow._current_command_context_name != saved_context_name
        ):
            logger.debug(
                "Command context name after rehydrate (%s) differs from saved (%s); "
                "navigation depth may not match until workflow-specific restore is added",
                self._app_workflow._current_command_context_name,
                saved_context_name,
            )

    def _apply_turn_accumulator(self, turn: Optional[dict[str, Any]]) -> None:
        """Restore the logical turn so resume continues it instead of starting one."""
        if not turn:
            return

        # Memory-stamp baseline (ruling I5). apply_serialized_state restores the
        # conversation history BEFORE this, so the restored length is the right
        # baseline: a resumed turn stamps only an entry it appends after resume.
        # Reconstructing rather than serializing keeps a cross-process resume
        # from stamping the PREVIOUS turn's summary onto this write-once row.
        self._turn_history_baseline = len(self.conversation_history.messages)

        self._turn_key = turn.get("key")
        # The ledger is per-process and not serialized: the pre-suspension
        # process kept its own, and those records went durable with its spans.
        # What this rebuilds is the accumulator for the commands the RESUMED
        # turn is about to run, so their outcomes can still be joined to their
        # execution records. Sink-gated exactly as _begin_turn gates it, so
        # observability-off costs nothing here either. fix-ajv.20.
        self._execution_recorder = (
            ExecutionRecorder() if tracing.get_sink(self) is not None else None
        )
        self._turn_outputs = [
            fastworkflow.CommandOutput.model_validate(o)
            for o in (turn.get("outputs") or [])
        ]
        self._turn_started_at = _parse_isoformat(turn.get("started_at"))
        self._turn_user_message = turn.get("user_message") or ""
        self._turn_refined_message = turn.get("refined_message")
        self._turn_suspended_ms = int(turn.get("suspended_ms") or 0)
        self._suspend_began_at = _parse_isoformat(turn.get("suspend_began_at"))
        self._turn_entry_workflow_name = turn.get("entry_workflow_name") or ""
        self._turn_entry_context = turn.get("entry_context") or ""
        self._ask_user_rounds = list(turn.get("ask_user_rounds") or [])
        self._turn_subtask_review = turn.get("subtask_review") or "not_applicable"
        self._turn_not_run = list(turn.get("not_run") or [])
        self._turn_unattended = bool(turn.get("unattended"))
        self._trace_stages = tracing.TurnStages.from_state(turn.get("stages"))
        self._turn_questions = {str(key): dict(facts) for key, facts in (turn.get("questions") or {}).items()
                                if isinstance(facts, dict)}

        if agent_result := turn.get("agent_result"):
            self._turn_agent_result = _RestoredAgentResult(
                exhausted=bool(agent_result.get("exhausted"))
            )

    def _apply_waiting(self, held: Optional[waiting_module.Waiting]) -> None:
        """Restore the turn's waiting record so the next message continues it. A review, an approval and the agent's own
        question come back as they were (a review's slot question is restored into it as the plan CME's
        own record, below); a question of the which-command or values kind goes through ``_apply_question``."""
        if held is None:
            return
        if held.kind not in waiting_module.CME_KINDS:
            slot = held.payload.pop(waiting_module.SLOT_KEY, None)
            if held.kind == waiting_module.KIND_REVIEW:
                held.payload[waiting_module.SLOT_KEY] = None
            self._waiting = held
            if slot is not None:
                self._apply_question(slot, cme_workflow=getattr(self, "_plan_cme", None),
                                     subject_workflow=self._plan_workflow)
            return
        self._apply_question(held)

    def _apply_question(
        self,
        held: waiting_module.Waiting,
        *,
        cme_workflow: Optional[fastworkflow.Workflow] = None,
        subject_workflow: Optional[fastworkflow.Workflow] = None,
    ) -> None:
        """Restore a which-command or values question (the CME's, the plan path's, or a review's slot).

        The record is plain data and comes back as it was saved; the CME's scratch keys ``command`` and ``command_name``
        are installed from its payload. A parameter loop's extractor rebuilds the command's ``Input`` from the loop
        through model_construct, because the open fields hold NOT_FOUND sentinels, which is precisely the state validation
        exists to reject.
        """
        if held.kind not in waiting_module.CME_KINDS:
            return
        if held.owner == waiting_module.OWNER_PLAN:
            self._turn_port().put(held)      # a plan question: no CME scratch to install
            return

        if cme_workflow is None:
            cme_workflow = self._cme_workflow
        if cme_workflow is None:
            return

        context = cme_workflow.context
        payload = dict(held.payload)
        command, command_name = payload.pop("command", None), payload.pop("command_name", None)
        held.payload = payload

        if command is not None:
            context["command"] = command
        if command_name is not None:
            context["command_name"] = command_name
        if held.kind == waiting_module.KIND_PARAMETERS:
            if command_name is None:
                return
            params_class = self._command_parameters_class(
                command_name, subject_workflow=subject_workflow,
            )
            if params_class is None:
                # Losing the partial parameters is bad, but resuming into a command
                # whose parameter class no longer exists is worse. Reset to intent
                # detection so the next message is routed rather than merged into a
                # command that cannot be completed.
                logger.warning(
                    f"Cannot restore the parameter loop for '{command_name}': its "
                    f"parameter class is gone. Resetting to intent detection."
                )
                context.pop("command", None)
                context.pop("command_name", None)
                return
        waiting_module.port_of(context).put(held)

    def _command_parameters_class(
        self,
        command_name: str,
        *,
        subject_workflow: Optional[fastworkflow.Workflow] = None,
    ):
        """The Input class for a command name, or None if it cannot be resolved."""
        if subject_workflow is None:
            subject_workflow = self._app_workflow
        if subject_workflow is None:
            return None
        from fastworkflow._workflows.command_metadata_extraction.parameter_extraction import parameters_class_of

        try:
            return parameters_class_of(subject_workflow.folderpath, command_name, pending=True)
        except Exception:
            return None

    def cancel_pending(self) -> bool:
        """
        Abort a pending ask_user clarification (Topology B).

        ask_user is non-blocking in Topology B (the clarification is returned as a
        CommandOutput), so a suspended trajectory never hangs — it simply waits in
        memory. Embedders call this to abandon it per their own session lifecycle
        (e.g. request timeout, user navigated away).

        Drops every kind of pending question silently: the agent's own, an approval or review, and the one
        the deterministic path (the CME) holds, which a reply would otherwise answer.

        Returns True if a pending clarification was cleared, False otherwise.
        """
        cancelled_approvals = self.cancel_pending_approvals()
        if not self._awaiting_user:
            if self._waiting is None:
                return cancelled_approvals > 0
            if self.has_open_command():
                self._clear_cme_continuation()
            plan_cme = getattr(self, "_plan_cme", None)
            if plan_cme is not None:
                self._clear_cme_continuation(plan_cme)
            self._waiting = None
            self.end_round()
            return True
        self._reset_agent_suspension()
        self._suspend_began_at = None
        self._turn_suspended_ms = 0
        return True

    def clear_conversation_history(self) -> None:
        self._conversation_history = dspy.History(messages=[])
        # No history means no turn for feedback to attach to. Leaving the key
        # behind would let feedback given after a rotate land on a turn of the
        # conversation that was just archived (ruling I3).
        self._last_completed_turn_key = None

    def bind_last_completed_turn_key(self, turn_key: Optional[str]) -> None:
        """Point feedback at a turn this context did not run.

        Activating a stored conversation replaces the in-memory history, so the
        turn feedback belongs to is that conversation's newest usable turn, not
        whatever this process happened to run last. The embedder reads the key
        from the store (``get_last_completed_turn_key``) and installs it here.
        """
        self._last_completed_turn_key = turn_key

    def append_conversation_turn(
        self,
        conversation_summary: str,
        conversation_traces: Optional[str] = None,
    ) -> None:
        """Append one turn to conversation history in the canonical 2-key shape.

        Two keys, the shape `conversation_history_io` restores. The third was
        `feedback`, and fix-9eg.16 removed the agent-memory table that was its
        only source, so it could only ever be None here -- while
        `_refine_user_query` renders every key of every remembered turn into the
        refiner's prompt, which put a literal `feedback: None` line in front of
        the model on in-session turns and nowhere on restored ones (fix-24da).
        """

        self._conversation_history.messages.append(
            {
                "conversation summary": conversation_summary,
                "conversation_traces": conversation_traces,
            }
        )

    def trim_conversation_history(self, max_turns: int) -> int:
        """Drop all but the newest ``max_turns`` turns; return how many were dropped.

        Turns are request-sized, so an unbounded history grows with every request
        on a hot channel. Only the newest few are ever read (see
        _refine_user_query). Callers that persist history must record a turn
        durably BEFORE trimming it out of memory.
        """
        messages = self._conversation_history.messages
        excess = len(messages) - max_turns
        if excess <= 0:
            return 0
        del messages[:excess]
        return excess

    def summarize_and_record_turn(
        self, message: str, actions: list, result_text: str
    ) -> tuple[str, Optional[str]]:
        """Summarize a completed agent turn and append it to conversation history.

        When there are executed actions, run LLM summarization; otherwise fall back
        to the raw message. Appends the turn via append_conversation_turn and returns
        (summary, traces) so callers can reuse them (e.g. to set an artifact).
        """
        conversation_summary = message
        conversation_traces = None
        if actions:
            conversation_summary, conversation_traces = self._extract_conversation_summary(
                message, actions, result_text
            )
        self.append_conversation_turn(conversation_summary, conversation_traces)
        return conversation_summary, conversation_traces

    def bind_app_workflow(self, workflow: fastworkflow.Workflow) -> None:
        """Bind the app workflow for NLU (Path 1) and execution (Path 2).

        A context whose caller chose no sink opens the workflow's own sink here
        (see ``_open_auto_sink``).
        """
        self._app_workflow = workflow
        self._cme_workflow.context["app_workflow"] = workflow
        if (store := approval_binding.store_for(workflow)) is not None:
            store.owner_ref = weakref.ref(self)     # the approval store's records end this turn's record with them
        if self.no_agent_mode:
            # Read by the CME's wildcard to say why a request the deterministic path cannot route was not planned.
            self._cme_workflow.context["no_agent_mode"] = True
        # getattr: a context built through ``__new__`` without ``__init__`` has
        # no flag, and is treated as having chosen its sink.
        if not getattr(self, "_trace_sink_supplied", True):
            self._open_auto_sink(workflow)

    def _on_app_context_change(self) -> None:
        """Context-change observer: refresh the ReAct agent's available_commands.

        A plain goal bound to its command keeps its narrowed listing through a context switch (fix-3rsq.plan-review.2.9):
        the listing is the bound command's, re-read from the workflow now. Only the turn's own agent (the turn frame).
        """
        from fastworkflow.agent.workflow_agent import _refresh_agent_available_commands

        bound = getattr(self, "_narrow_to", None)
        if bound is not None and self._app_workflow is not None:
            from fastworkflow.agent import run_listing

            inputs = getattr(self._workflow_tool_agent, "inputs", None)
            if isinstance(inputs, dict) and "available_commands" in inputs:
                inputs["available_commands"] = run_listing.bound_command_listing(self._app_workflow, bound)
                return
        _refresh_agent_available_commands(self)

    def _close_workflow_safely(self, workflow: Optional[fastworkflow.Workflow]) -> bool:
        if workflow is None:
            return True
        try:
            return workflow.close()
        except ValueError:
            # Child workflows should not occur; ignore if mis-invoked.
            logger.debug(
                "WorkflowExecutionContext.close: workflow %s is not a root session",
                getattr(workflow, "id", workflow),
            )
            return False

    def close(self) -> bool:
        """
        Release the cme_workflow speedict session store.

        Call when an embedder session ends; does not close the app workflow
        (caller owns that lifecycle).
        """
        listener = getattr(self, "_context_change_listener", None)
        if listener is not None and self._app_workflow is not None:
            self._app_workflow.remove_context_change_listener(listener)
            self._context_change_listener = None

        ok = True
        ok = self._close_workflow_safely(self._cme_workflow) and ok
        ok = self._close_workflow_safely(
            getattr(self, "_plan_cme", None),
        ) and ok
        ok = self._close_workflow_safely(
            getattr(self, "_plan_workflow", None),
        ) and ok
        return ok

    # ------------------------------------------------------------------
    # Active workflow stack (contextvar)
    # ------------------------------------------------------------------

    def get_active_workflow(self) -> Optional[fastworkflow.Workflow]:
        return active_workflow.get_active_workflow()

    def push_active_workflow(self, workflow: fastworkflow.Workflow) -> None:
        active_workflow.push_active_workflow(workflow)

    def pop_active_workflow(self) -> Optional[fastworkflow.Workflow]:
        return active_workflow.pop_active_workflow()

    def clear_workflow_stack(self) -> None:
        active_workflow.clear_workflow_stack()

    # ------------------------------------------------------------------
    # Public execution API
    # ------------------------------------------------------------------

    def process_turn(
        self, message: str, *, unattended: bool = False,
        approval_surface: "approval_binding.Surface | None" = None,
        approval_token: Optional[str] = None,
    ) -> "fastworkflow.TurnOutput":
        """
        Execute one user message synchronously and return the public TurnOutput.

        ``unattended=True`` runs the turn with no one to answer: the agent's
        ask_user tool is removed for the whole logical turn. It applies to the
        turn this message begins; a message answering a suspended turn
        continues that turn as it began.

        Shares dispatch with _execute_message(); additionally captures every
        command execution of the logical turn (including ask_user exchanges). The
        full internal TurnResult is built and projected onto the slim public
        TurnOutput (see docs/turn_result_design_final.md section 1a).
        """
        self._note_approval_inbound(approval_surface, approval_token, unattended)
        try:
            command_output = self._execute_message(message, unattended=unattended)
        except Exception as exc:
            approval_binding.clear_inbound(self._app_workflow)
            # A turn that raised is still a turn: record it as failed, with its
            # spans closed under it, before the error propagates. Without this
            # the turn had no record at all and read as lost.
            first_line = (str(exc).strip().splitlines() or [""])[0]
            try:
                self._build_turn_result(
                    None, failure_reason=f"{type(exc).__name__}: {first_line}"[:500])
            except Exception:  # noqa: BLE001 - never mask the turn's own error
                logger.warning("could not record the failed turn", exc_info=True)
            raise
        approval_binding.clear_inbound(self._app_workflow)
        turn_result = self._build_turn_result(command_output)
        return turn_result.turn_output

    @dspy_logger.observe_dspy_calls
    def _execute_message(
        self, message: str, unattended: bool = False
    ) -> fastworkflow.CommandOutput:
        """Shared message dispatch for _execute_message()/process_turn()."""
        # The stop request is dropped when this call ends, however it ends (``_stop_call``).
        with self._stop_call():
            return self._dispatch_message(message, unattended=unattended)

    def _dispatch_message(self, message: str, unattended: bool = False) -> fastworkflow.CommandOutput:
        """The message's dispatch, inside its call (``_execute_message``)."""
        self.assert_experiment_claim_current()
        if self._app_workflow is None:
            raise RuntimeError(
                "No app workflow bound; call bind_app_workflow() before executing a message"
            )

        # fix-newconv-pending: a message never answers pending state that belongs to another conversation. The live
        # state is parked (or its approvals cancelled) first, so this message begins a new turn.
        self._settle_pending_for_conversation(self._conversation_id)

        # ONE decision of what the message is and what happens to it (``waiting.step``): a reply to the question that is
        # out (its leading "/" removed, nothing else reads that "/") or a new request, and which stage takes it.
        move = self._route(message)
        message = move.text
        if move.begin:
            # A message during suspension is the resume answer — never a reset.
            self._begin_turn(message, unattended=unattended)
        else:
            # A reply continues its turn (same key) as a new run: nothing was stopped in this run yet. The stop
            # REQUEST is kept: one recorded for this turn's key before or during this call stops this run.
            self._reset_turn_stopped()

        # The trace host of the turn's own decisions (the plan path's ``fw.intent`` and ``fw.parameters``
        # spans are written several frames down, with no reference to this context, as the "/" path's are).
        with tracing.host_scope(self):
            if not move.begin:
                # A reply resumes the turn in the stage it waits in: that stage's span opens again (the same span).
                tracing.resume_stage(self)
            self.push_active_workflow(self._app_workflow)
            try:
                if move.action == waiting_module.ACT_MANAGE and (
                        managed := approval_binding.management_reply(self, self._app_workflow, move.text)) is not None:
                    return self._approval_text_output(managed)
                if move.action == waiting_module.ACT_APPROVAL:
                    return self._resume_approval_direct(message)
                if move.action in (waiting_module.ACT_RESUME_AGENT, waiting_module.ACT_START_AGENT):
                    # The plan and agent path check a split part's text or an agent's own text; the duplicate rule
                    # counts a value no more often than the user's own request writes it (``check.written_times``).
                    # The "/" path checks the user's own message and binds nothing.
                    with one_guard.user_written(self._turn_user_message):
                        if move.action == waiting_module.ACT_RESUME_AGENT:
                            return self._resume_agent_message(message)
                        return self._process_agent_message(message)
                return self._process_message(message)
            except CommandCancelledError as exc:
                self._reset_agent_suspension()
                return self._command_cancelled_output(str(exc))
            finally:
                self.pop_active_workflow()
                if self._app_workflow:
                    self._app_workflow.flush()

    def _build_turn_result(
        self, command_output: Optional[fastworkflow.CommandOutput],
        failure_reason: Optional[str] = None,
    ) -> TurnResult:
        """Assemble the TurnResult (and its public turn_output) for the message.

        The turn's ``answer`` is plain text — the agent's final answer (or the
        deterministic command's response text). Per-command structured results
        (success/artifacts) live on ``command_outputs``.

        ``failure_reason`` set means the turn raised instead of producing an
        output: it is recorded as FAILED with that reason.
        """
        answer = command_output.command_response.response if command_output else ""

        if failure_reason is not None:
            status = TurnStatus.FAILED
            completed_at: Optional[datetime] = datetime.now(timezone.utc)
        elif self._awaiting_user:
            status = TurnStatus.AWAITING_USER
            completed_at: Optional[datetime] = None
        else:
            status = TurnStatus.COMPLETED
            completed_at = datetime.now(timezone.utc)
            if self._turn_agent_result is not None:
                if getattr(self._turn_agent_result, "exhausted", False):
                    # The turn failed to complete (agent ran out of iterations).
                    # status carries the failure; failure_reason elaborates it.
                    # Orthogonal to TurnOutput.success (command success codes).
                    status = TurnStatus.FAILED
                    failure_reason = "max_iters_exhausted"
            elif self._turn_outputs:
                # Deterministic/assistant path: answer text is the last captured
                # output's first response text [A33]. A command-level failure is
                # surfaced by TurnOutput.success (all command_outputs succeeded),
                # not by status/failure_reason.
                answer = self._turn_outputs[-1].command_response.response

        # The approval token is never in an output: it reaches the host through
        # approval_binding.take_delivery, once, on the live response (ADR section 6.4).
        if status == TurnStatus.AWAITING_USER or self._last_output_awaits_user():
            self._describe_pending_prompt()
        turn_output = fastworkflow.TurnOutput(
            turn_key=self._turn_key or mint_turn_key(),
            status=status,
            failure_reason=failure_reason,
            answer=answer,
            command_outputs=list(self._turn_outputs),
        )

        # An awaiting_user emission leaves the memory columns NULL and the
        # terminal upsert fills them (§2.1). At suspension the newest history
        # entry is not yet the turn's contribution — the resumed half of the
        # exchange has not happened — so stamping here would record a partial
        # exchange as this turn's memory.
        conversation_summary, conversation_traces = (
            (None, None) if self._awaiting_user else self._turn_memory_entry()
        )

        turn_metadata: dict[str, Any] = {}
        if self._app_workflow is not None:
            turn_metadata["workflow_folderpath"] = self._app_workflow.folderpath

        turn_result = TurnResult(
            turn_output=turn_output,
            channel_id=self._channel_id,
            conversation_id=self._conversation_id,
            experiment_id=self._experiment_id,
            task_id=self._task_id,
            attempt=self._attempt,
            claim_epoch=self._claim_epoch,
            server_incarnation=self._server_incarnation,
            user_message=self._turn_user_message,
            refined_user_message=self._turn_refined_message,
            entry_workflow_name=self._turn_entry_workflow_name,
            entry_context=self._turn_entry_context,
            started_at=self._turn_started_at,
            completed_at=completed_at,
            suspended_ms=self._turn_suspended_ms,
            conversation_summary=conversation_summary,
            conversation_traces=conversation_traces,
            metadata=turn_metadata,
            execution_records=(
                self._execution_recorder.records()
                if self._execution_recorder is not None
                else ()
            ),
        )

        self._finalize_turn_trace(turn_result)
        return turn_result

    #: The artifact keys _describe_pending_prompt owns.
    _PROMPT_DESCRIPTION_KEYS = ("question_kind", "approval", "review", "parameter_request", COMMAND_CHOICE_ARTIFACT)

    @classmethod
    def _without_prompt_description(cls, output):
        """*output*, or for an ask_user entry a copy whose response lacks the prompt-description keys."""
        if not output.is_ask_user or not any(
                key in output.command_response.artifacts for key in cls._PROMPT_DESCRIPTION_KEYS):
            return output
        kept = {k: v for k, v in output.command_response.artifacts.items()
                if k not in cls._PROMPT_DESCRIPTION_KEYS}
        return output.model_copy(update={
            "command_response": output.command_response.model_copy(update={"artifacts": kept})})

    def _last_output_awaits_user(self) -> bool:
        """A user-originated "/" approval returns ``awaiting_output`` without suspending: its turn is
        COMPLETED, and only the output's ``awaiting_user`` artifact says it waits."""
        if not self._turn_outputs:
            return False
        return self._turn_outputs[-1].command_response.artifacts.get("awaiting_user") is True

    def _describe_pending_prompt(self) -> None:
        """Tag the pending prompt's entry (``artifacts``) with ``question_kind`` and its payload.

        Additive and best effort: it never raises into the turn (a failure tags "unknown"). The keys live
        only in the entry's artifacts, which the agent never reads (it sees the user's answer text), and
        are refreshed on every awaiting turn because a review edit re-prompts without a new entry.
        """
        try:
            target = self._turn_outputs[-1] if self._turn_outputs else None
            if target is None:
                return
            artifacts = target.command_response.artifacts
            if not (
                (target.is_ask_user and target.command_response.success is False)
                or artifacts.get("awaiting_user") is True
            ):
                return
        except Exception:  # noqa: BLE001 - never raises into the turn
            return
        payload_keys = ("approval", "review", "parameter_request", COMMAND_CHOICE_ARTIFACT)
        kind = "unknown"
        payload: dict[str, Any] = {}
        try:
            kind, payload = self._pending_prompt_kind(target)
        except Exception as exc:  # noqa: BLE001 - a lookup failure tags "unknown", with no payload
            logger.debug(f"pending prompt not described: {type(exc).__name__}: {exc}")
            kind, payload = "unknown", {}
        try:
            for key in payload_keys:
                artifacts.pop(key, None)
            artifacts.update(payload)
            artifacts["question_kind"] = kind
        except Exception:  # noqa: BLE001 - never raises into the turn
            pass

    @property
    def waiting(self):
        """The one question this turn is waiting on (``fastworkflow.core.waiting.Waiting``) or None: the turn's record itself."""
        return self._waiting

    def _pending_prompt_kind(self, target) -> tuple[str, dict[str, Any]]:
        """``(question_kind, payload)`` of the prompt *target* is; raises on any lookup failure. The kind is the record's
        (``waiting.TABLE``) and its payload is built by ``prompt_payloads``; the agent's own question, and the CME's open
        command beside an ``ask_user`` entry, are ``agent`` with none."""
        from fastworkflow.engine import prompt_payloads

        held = self._waiting
        if held is not None and held.owner != waiting_module.OWNER_CME:
            if (found := prompt_payloads.payload_of(self, held))[0]:
                return found
        return ("agent", {}) if target.is_ask_user else ("unknown", {})

    def _turn_memory_entry(self) -> tuple[Optional[str], Optional[str]]:
        """The conversation-history entry THIS turn appended, or (None, None).

        The turns table carries a row for every logical turn, but only some of
        those turns correspond to a conversation-history entry: a cancelled
        turn, an abandoned suspension, or an agent turn whose history never
        grew has nothing to contribute to memory. Stamping the newest entry
        unconditionally would attribute the previous turn's summary to this
        row, and the row is write-once — so the growth guard is what keeps the
        memory columns honest (§2.1, ruling I5).

        The history is read through the property because distillation replaces
        the object wholesale (and truncates it back to a pre-pass length, which
        is why the comparison is `>` rather than `!=`).
        """
        messages = self.conversation_history.messages
        if len(messages) <= self._turn_history_baseline:
            return None, None
        newest = messages[-1]
        if not isinstance(newest, dict):
            return None, None
        return (
            newest.get("conversation summary"),
            newest.get("conversation_traces"),
        )

    def _compute_context_mutations(self) -> Optional[dict]:
        """Shallow diff of the app workflow's context against the _begin_turn
        snapshot: {added, removed, changed} with repr-capped values, or None
        when nothing changed / no snapshot exists. Never raises — this feeds a
        span attribute and must not affect the turn."""
        snapshot = getattr(self, "_turn_context_snapshot", None)
        if snapshot is None or self._app_workflow is None:
            return None
        try:
            return self._context_mutations_diff(snapshot)
        except Exception:
            # App-authored context can hold anything (uncomparable keys,
            # exploding __eq__) — a diagnostic diff must never fail the turn.
            return None

    def _context_mutations_diff(self, snapshot: dict) -> Optional[dict]:
        current = dict(self._app_workflow.context)

        def brief(value: Any) -> str:
            try:
                return repr(value)[:200]
            except Exception:
                return f"<{type(value).__name__}>"

        mutations: dict = {}
        if added := {
            key: brief(value) for key, value in current.items() if key not in snapshot
        }:
            mutations["added"] = added
        # key=repr: context keys are app-authored and need not be mutually
        # comparable (a str key beside an int key would make plain sorted()
        # raise TypeError).
        if removed := sorted(
            (key for key in snapshot if key not in current), key=repr
        ):
            mutations["removed"] = removed
        changed = {}
        for key, old_value in snapshot.items():
            if key not in current:
                continue
            new_value = current[key]
            try:
                differs = new_value is not old_value and new_value != old_value
            except Exception:
                differs = True  # incomparable values: report, don't hide
            if differs:
                changed[key] = {"from": brief(old_value), "to": brief(new_value)}
        if changed:
            mutations["changed"] = changed
        return mutations or None

    # ------------------------------------------------------------------
    # The turn's stage and part spans (bd fix-qjne.34): the rebuilders
    # ------------------------------------------------------------------
    #
    # ``tracing.close_stages`` hands each stage or part span it closes to ``_trace_close_stage``, which writes that
    # span's attributes from the turn's saved state (the split record, the plan resolution, the draft, the review mark),
    # never from facts kept in memory, so a close in a later process writes the whole span. One rebuilder per span name.

    def _trace_close_stage(self, name: str, part: int, span: tracing.Span, status: str) -> None:
        closers = {tracing.SPAN_SPLIT: self._close_split_span, tracing.SPAN_RESOLVE: self._close_resolve_span,
                   tracing.SPAN_RESOLVE_PART: self._close_resolve_part_span,
                   tracing.SPAN_REVIEW: self._close_review_span, tracing.SPAN_RUN: self._close_run_span,
                   tracing.SPAN_RUN_PART: self._close_run_part_span, tracing.SPAN_ANSWER: self._close_answer_span}
        closers[name](span, part, status)

    def _close_split_span(self, span: tracing.Span, part: int, status: str) -> None:
        tracing.close_stage_span(self, tracing.SPAN_SPLIT, span, status=status, attributes={
            **tracing.split_stage_attributes(self._turn_split), **tracing.stage_segments(self, tracing.SPAN_SPLIT)})

    def _close_resolve_span(self, span: tracing.Span, part: int, status: str) -> None:
        record, plan = self._plan_resolution, self._turn_subtask_plan
        tracing.close_stage_span(self, tracing.SPAN_RESOLVE, span, status=status, attributes={
            "parts": len(record.parts) if record is not None else len(plan.items) if plan is not None else 1,
            "asked": len(record.asked) if record is not None else 0,
            # The which-command questions the resolution asked (``resolution.finish``: ``{part, command, alternatives}``).
            "command_questions": list(getattr(self, "_turn_command_questions", None) or []) or None,
            # Where the parts' values were settled (bd fix-tlny.9): the value questions put before the run (the fast
            # path's included; ``asked`` counts which-command questions only), and the bound steps the review shows
            # with an open value.
            "values_asked": record.values_asked if record is not None else 0,
            "values_in_review": sum(self._values_in_review(index) for index in range(len(record.parts)))
            if record is not None else 0,
            **tracing.stage_segments(self, tracing.SPAN_RESOLVE)})

    def _values_in_review(self, index: int) -> bool:
        """Whether part *index* (0-based) of the turn's resolution is a kept step the review shows with an open value (a
        missing or refused one, ``review_proposals.open_values`` of its rechecked facts): only on a turn that will be
        reviewed (``PlanResolution.reviewed``), read from the resolution and the draft as they stand (bd fix-tlny.9)."""
        from fastworkflow.review import review_proposals
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        record, plan = self._plan_resolution, self._turn_subtask_plan
        if (record is None or not record.reviewed or plan is None or index >= len(plan.items)
                or record.parts[index]["state"] == resolution.PART_DROPPED):
            return False
        facts = review_proposals.open_values(plan.items[index], no_agent=self.no_agent_mode)
        return facts is not None and bool(facts.missing or facts.invalid)

    def _close_resolve_part_span(self, span: tracing.Span, part: int, status: str) -> None:
        part_attributes = self._resolve_part_attributes(part, status)
        tracing.close_stage_span(
            self, tracing.SPAN_RESOLVE_PART, span, status=status, command_name=part_attributes["command"],
            attributes={**part_attributes, **tracing.stage_segments(self, tracing.SPAN_RESOLVE_PART, part)})

    def _close_review_span(self, span: tracing.Span, part: int, status: str) -> None:
        from fastworkflow.review import review_proposals

        record = self._review_record_for_span()
        plan = self._turn_subtask_plan
        accepted = plan is not None and self._turn_subtask_review == "reviewed"
        tracing.close_stage_span(self, tracing.SPAN_REVIEW, span, status=status, attributes={
            "outcome": self.review_outcome_on_span(self._subtask_review_mark()),
            # The replies the review read (its record's unresolved replies, and the one that ended it).
            "replies": (record.turns_seen + (0 if self._gate_review_out() else 1)) if record is not None else None,
            # The parts the review shows (the steps of its proposal; the run's parts when it is accepted).
            "parts": len(plan.items) if plan is not None else None,
            # Of the accepted proposal (bd fix-tlny.9): how many steps the user handed to the agent, and whether the
            # request was kept whole ("don't split"); None while the review is not accepted.
            "handed_to_agent": sum(1 for item in plan.items if item.handed_from) if accepted else None,
            "as_written": review_proposals.is_kept_whole(plan) if accepted else None,
            **tracing.stage_segments(self, tracing.SPAN_REVIEW)})

    def _review_record_for_span(self):
        """The approval store's record of the turn's review (the one out, else the last one), or None."""
        from fastworkflow.review import review_engine

        store = review_engine.store_for(self._app_workflow) if self._app_workflow is not None else None
        records = [record for record in (getattr(store, "records", None) or [])
                   if getattr(record, "kind", None) == review_engine.KIND_SUB_TASKS]
        return records[-1] if records else None

    def _close_run_span(self, span: tracing.Span, part: int, status: str) -> None:
        outcomes = [self._run_part_outcome(tracing.part_facts(self, tracing.SPAN_RUN_PART, number), status)
                    for number in tracing.part_numbers(self, tracing.SPAN_RUN_PART)]
        tracing.close_stage_span(self, tracing.SPAN_RUN, span, status=status, attributes={
            "parts": len(outcomes) or None, "ran": outcomes.count("ran"), "not_run": outcomes.count("not_run"),
            "refused": outcomes.count("refused"), **tracing.stage_segments(self, tracing.SPAN_RUN)})

    def _run_part_number(self, origin: int) -> int:
        """The number of the run part that runs origin *origin* (0-based, the plan the run has): the turn's own number
        for that part, which counts the parts dropped while the turn was resolved (``_note_dropped_run_parts``)."""
        return tracing.part_number(self, tracing.SPAN_RUN_PART, origin)

    def _enter_run_part(self, origin: int) -> None:
        """The run part of origin *origin* (0-based) begins: the parts dropped at resolve numbered before it are recorded
        first, then its span opens (``tracing.enter_part``) with what it is, read from the plan item it runs (none: a
        request the agent runs as it stands)."""
        from fastworkflow.review import review_proposals

        part = self._run_part_number(origin)
        self._open_dropped_run_parts(before=part)
        tracing.enter_part(self, tracing.SPAN_RUN_PART, part)
        item = self._bound_item(origin)
        tracing.note_part(self, tracing.SPAN_RUN_PART, part,
                          command=(item.means.name or None) if item is not None else None,
                          # the command a step handed to the agent was drafted for: by the user in the review, or a
                          # joined item's leaf with an open value (``expand_joined_parts``), bd fix-tlny.9; its bare name
                          handed_from=(review_proposals.handed_command(item) or None) if item is not None else None)

    def _note_dropped_run_parts(self, record) -> None:
        """The run numbers its parts as the turn's split did, and each part dropped while the turn was resolved (none,
        cancel, two unreadable replies) is a run part that was not run, with why (bd fix-qjne.34 decision g): every part
        of the turn appears under the run with an outcome. Its span opens when the run reaches it
        (``_open_dropped_run_parts``)."""
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        indexes = [index for index, part in enumerate(record.parts) if part["state"] == resolution.PART_DROPPED]
        for index, part in zip(indexes, resolution.dropped(record, self._turn_subtask_plan)):
            tracing.note_part(self, tracing.SPAN_RUN_PART, index + 1, dropped=True, outcome="not_run",
                              reason=f"dropped_at_resolve: {part['reason']}", answered_by="code",
                              command=part["command"])

    def _number_run_parts(self, count: int) -> None:
        """The run's part numbers, worked out once from the plan that runs (*count* parts, after the review, bd
        fix-mcym): the numbers of the parts dropped at resolve (``_note_dropped_run_parts``) stay theirs, and the plan's
        parts take the other numbers in order, so a step the review added never shares a number. Read by
        ``_run_part_number``, the mapping the binding records use."""
        dropped = {part for part in tracing.noted_parts(self, tracing.SPAN_RUN_PART)
                   if tracing.part_facts(self, tracing.SPAN_RUN_PART, part).get("dropped")}
        numbers, number = [], 0
        while dropped and len(numbers) < count:
            number += 1
            if number not in dropped:
                numbers.append(number)
        tracing.number_parts(self, tracing.SPAN_RUN_PART, numbers or None)

    def _open_dropped_run_parts(self, before: Optional[int] = None) -> None:
        """Record the run parts dropped at resolve (``_note_dropped_run_parts``) not yet recorded, numbered before
        *before* (every one when None), in order: each opens, and closes when the next part opens or the run ends."""
        opened = set(tracing.part_numbers(self, tracing.SPAN_RUN_PART))
        for part in tracing.noted_parts(self, tracing.SPAN_RUN_PART):
            if (part not in opened and (before is None or part < before)
                    and tracing.part_facts(self, tracing.SPAN_RUN_PART, part).get("dropped")):
                tracing.enter_part(self, tracing.SPAN_RUN_PART, part)

    @staticmethod
    def _run_part_outcome(facts: dict[str, Any], status: str) -> Optional[str]:
        """A run part's ``outcome`` from its noted facts (``_note_run_part``); the direct path's one part ran once its
        command did; None while a part has not finished."""
        return facts.get("outcome") or ("ran" if facts.get("direct") and status != tracing.STATUS_AWAITING_USER
                                        else None)

    def _close_run_part_span(self, span: tracing.Span, part: int, status: str) -> None:
        facts = tracing.part_facts(self, tracing.SPAN_RUN_PART, part)
        command = facts.get("command")
        if facts.get("direct"):     # the direct path's one part: the command its turn ran
            command = command or next((output.command_name for output in reversed(self._turn_outputs)
                                       if output.command_name and not output.framework and not output.is_ask_user), None)
        outcome = self._run_part_outcome(facts, status)
        answered_by = facts.get("answered_by")
        if facts.get("direct") and outcome == "ran":
            # The direct path's part (bd fix-zake): the command's own response, its failed output included, is the
            # answer and no model writes it; a part still waiting on a question has no answer yet (None, as a plan part).
            answered_by = "code"
        tracing.close_stage_span(
            self, tracing.SPAN_RUN_PART, span, status=status, command_name=command,
            attributes={"part": part, "command": command, "outcome": outcome,
                        "answered_by": answered_by, "reason": facts.get("reason"),
                        "decided_by": facts.get("decided_by"),
                        "agent_input": facts.get("agent_input"), "model": facts.get("model"),
                        "attempts": facts.get("attempts"), "final_answer": facts.get("final_answer"),
                        "exhausted": facts.get("exhausted"), "error_type": facts.get("error_type"),
                        "handed_from": facts.get("handed_from"),
                        **tracing.stage_segments(self, tracing.SPAN_RUN_PART, part)})

    def _note_run_part(self, origin: int, result) -> None:
        """The run part of origin *origin* (0-based) finished with *result*: whether it ran, was not run (a stop, and
        why), or was a bound command refused and answered by the agent instead, and who answered."""
        part = self._run_part_number(origin)
        stop = getattr(result, "not_run_here", None)
        refused = tracing.part_facts(self, tracing.SPAN_RUN_PART, part).get("refused")
        if isinstance(stop, dict):
            answerer = "code"
            tracing.note_part(self, tracing.SPAN_RUN_PART, part, outcome="not_run", reason=stop.get("reason"),
                              answered_by=answerer)
        elif origin in getattr(self, "_turn_not_done", {}):
            # A bound part whose command did not succeed and nothing else did (bd fix-eunu): code wrote the answer.
            answerer = "code"
            tracing.note_part(self, tracing.SPAN_RUN_PART, part, outcome="refused",
                              reason=self._turn_not_done[origin], answered_by=answerer)
        elif getattr(self, "_turn_stopped", False) and getattr(result, "final_answer", None) == STOPPED_NOT_RUN:
            # A part the stop kept from starting (``_run_entry``): recorded as not run, never as a run.
            answerer = "code"
            tracing.note_part(self, tracing.SPAN_RUN_PART, part, outcome="not_run",
                              reason="the turn was stopped at the user's request", answered_by=answerer)
        elif refused:
            answerer = "agent"
            tracing.note_part(self, tracing.SPAN_RUN_PART, part, outcome="refused", reason=refused,
                              answered_by=answerer)
        else:
            # A part bound to an execution command whose command ran answers with the command's own response, written
            # by code with no model step, in both modes.
            answerer = "code" if self.no_agent_mode or origin in getattr(self, "_turn_code_answered", ()) else "agent"
            tracing.note_part(self, tracing.SPAN_RUN_PART, part, outcome="ran", answered_by=answerer)
        getattr(self, "_turn_part_answerers", []).append(answerer)

    def _answered_by_code_alone(self) -> bool:
        """Every run part of the turn was answered by code (each bound to an execution command whose own response is
        its answer, or not run), so no model wrote any of the turn's answer text."""
        answerers = getattr(self, "_turn_part_answerers", None) or []
        return bool(answerers) and "code" in answerers and all(by == "code" for by in answerers) \
            and bool(getattr(self, "_turn_code_answered", None))

    def _close_answer_span(self, span: tracing.Span, part: int, status: str) -> None:
        facts = getattr(self, "_turn_answer_facts", None) or {}
        tracing.close_stage_span(self, tracing.SPAN_ANSWER, span, status=status, attributes={
            "written_by": facts.get("written_by"), "chars": facts.get("chars"),
            "summary_failed": facts.get("summary_failed"), **tracing.stage_segments(self, tracing.SPAN_ANSWER)})

    def _resolve_part_attributes(self, part: int, status: str) -> dict[str, Any]:
        """The ``fw.resolve.part`` attributes of part *part* (1-based): from the plan resolution and the draft on the plan
        path, from the turn's message and its command output on the direct ("/") path. ``outcome`` is ``asked`` while
        the turn waits on that part's question."""
        record, plan, held = self._plan_resolution, self._turn_subtask_plan, self._waiting
        index = part - 1
        facts = record.parts[index] if record is not None and index < len(record.parts) else {}
        item = plan.items[index] if plan is not None and index < len(plan.items) else None
        waiting_here = status == TurnStatus.AWAITING_USER.value and held is not None and held.kind in (
            waiting_module.CME_KINDS) and (held.owner == waiting_module.OWNER_CME or held.payload.get("part") == index)
        if item is not None:
            command, request = item.means.name or None, item.goal
        else:   # the direct path: the command the CME bound (``tracing.enter_direct_run``), else the one the turn ran
            command = tracing.part_facts(self, tracing.SPAN_RESOLVE_PART, part).get("command") or next(
                (output.command_name for output in reversed(self._turn_outputs) if output.command_name
                 and not output.framework and not output.is_ask_user), None)
            request = self._turn_user_message
        if facts.get("state") == "dropped":
            outcome = "dropped"
        elif waiting_here or (record is None and held is not None and held.owner == waiting_module.OWNER_CME
                              and held.kind in waiting_module.CME_KINDS):
            outcome = "asked"
        else:
            outcome = "bound" if command else ("ad_hoc" if item is not None else None)
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        # No review for this part: the gate's fast path took it, or it is the turn's one kept part and the user picked
        # its command (``resolution.single_part_chosen``, the turn's review mark ``fast_path``).
        no_review = bool(facts.get("fast_path")) or (
            resolution.single_part_chosen(record) and outcome != "dropped" if record is not None
            else self._turn_subtask_review == "fast_path")
        # Where the part's values were settled (bd fix-tlny.9): asked before the run, shown open in the review, or
        # complete (nothing was missing); None for a part with no command (ad hoc), a dropped part never asked, and the
        # direct ("/") path's part (its command's own questions are its ``fw.parameters``).
        if facts.get("values_asked"):
            values = "asked"
        elif not command or outcome == "dropped" or item is None:
            values = None
        else:
            values = "in_review" if self._values_in_review(index) else "complete"
        return {"part": part, "request": facts.get("text") or request, "outcome": outcome,
                "command": command, "fast_path": no_review, "values": values}

    def _finalize_turn_trace(self, turn_result: TurnResult) -> None:
        """Emit the fw.turn root span update/close, the turn record, and turn
        metrics at the finalize chokepoint. Never raises (tracing helpers and
        safe_* wrappers swallow sink failures).

        On AWAITING_USER the root span is updated in place (still open) and
        the record is emitted so the suspended turn is visible; the
        terminal finalize closes the same deterministic span id —
        including after a cross-process resume, where the in-memory span
        object is rebuilt from the restored accumulator.
        """
        turn_output = turn_result.turn_output
        status = turn_output.status

        root = self._turn_root_span
        if root is None and self._turn_key and tracing.get_sink(self) is not None:
            root = tracing.Span(
                span_id=tracing.root_span_id(self._turn_key),
                trace_id=self._turn_key,
                name=tracing.SPAN_TURN,
                channel_id=self._channel_id,
                context=self._turn_entry_context or None,
                start_ns=tracing.datetime_to_ns(self._turn_started_at) or 0,
                attributes={
                    "turn_key": self._turn_key,
                    "channel_id": self._channel_id,
                    "conversation_id": self._conversation_id,
                    "user_message": tracing.cap_attr_value(self._turn_user_message),
                },
                experiment_id=self._experiment_id,
                task_id=self._task_id,
                attempt=self._attempt,
                claim_epoch=self._claim_epoch,
                server_incarnation=self._server_incarnation,
            )
            self._turn_root_span = root

        awaiting = status == TurnStatus.AWAITING_USER
        # The open stage and its parts close first: with the turn's status while it waits (they open again when it
        # resumes), else ok.
        tracing.close_stages(self, status.value if awaiting else tracing.STATUS_OK, waiting=awaiting)
        self._settle_binding_followups()
        tracing.end_span(
            self,
            root,
            status=status.value,
            close=not awaiting,
            attributes={
                "status": status.value,
                "success": turn_output.success,
                "failure_reason": turn_output.failure_reason,
                "suspended_ms": turn_result.suspended_ms,
                "context_mutations": self._compute_context_mutations(),
                "subtask_bindings": list(getattr(self, "_turn_subtask_bindings", None) or []) or None,
                # How the turn ran (span contract 63): the direct ("/") path or the stages of a plan, and whether an
                # agent model was set. The review's outcome is on ``fw.review``, the plan ambiguity on ``fw.resolve``.
                "path": tracing.turn_path(self),
                "mode": "no_agent" if self.no_agent_mode else "agent",
            },
        )
        if not awaiting:
            self._turn_root_span = None
            self._turn_context_snapshot = None

        self._last_turn_record_stored = tracing.emit_turn_record(self, turn_result)
        self._last_turn_added_memory = (
            not awaiting and turn_result.conversation_summary is not None
        )
        if self._last_turn_added_memory:
            # Only a turn that contributed a memory entry can carry feedback:
            # the memory window filters on exactly that, so keying feedback to
            # any other row would file it where no reader joins it (I3/I4).
            self._last_completed_turn_key = turn_result.turn_output.turn_key

        if turn_result.completed_at is not None:
            metrics.safe_increment(
                self._metrics_sink, "fw_turns_total", status=status.value
            )
            if turn_result.started_at is not None:
                metrics.safe_observe(
                    self._metrics_sink,
                    "fw_turn_duration_seconds",
                    (
                        turn_result.completed_at - turn_result.started_at
                    ).total_seconds(),
                    status=status.value,
                )

    def finalize_turn_for_observability(
        self, command_output: Optional[fastworkflow.CommandOutput]
    ) -> None:
        """Run the finalize chokepoint for a turn driven outside process_turn.

        The CLI chassis (ChatSession loop) dispatches via _execute_message /
        process_action directly — its transport is the queues — so nothing
        else builds the TurnResult for its turns. This emits the root-span
        close, turn record, and metrics; the TurnResult itself is discarded.
        No-op when no logical turn is open, or mid-suspension (Topology A
        blocks through ask_user, so a completed _execute_message is a
        completed turn).
        """
        if self._turn_key is None or self._awaiting_user:
            return
        if tracing.get_sink(self) is None and isinstance(
            self._metrics_sink, metrics.NoOpMetricsSink
        ):
            # No sink and no metrics sink (a store that could not be opened,
            # or a host built without either): nothing consumes the
            # TurnResult, so skip building it — this path runs after EVERY
            # turn and must cost ~nothing when there is nowhere to send it.
            return
        self._build_turn_result(command_output)

    def process_action(self, action: fastworkflow.Action) -> fastworkflow.CommandOutput:
        self.assert_experiment_claim_current()
        if self._app_workflow is None:
            raise RuntimeError(
                "No app workflow bound; call bind_app_workflow() before process_action()"
            )
        if self._question_is_out():
            # The suspended turn is still waiting for its answer: it is neither ended nor
            # begun over, and its frames stay as they are.
            return fastworkflow.CommandOutput(
                command_response=fastworkflow.CommandResponse(
                    response=AWAITING_ANSWER_REFUSAL_MESSAGE, success=False),
                command_name=action.command_name or "",
            )

        # Each direct action is its own logical turn [A30]. A stop request is dropped when the call ends
        # (``_stop_call``); the refusal above is no run and leaves a request for the suspended turn as it is.
        with self._stop_call():
            self._begin_turn(action.command_name or "")

            self.push_active_workflow(self._app_workflow)
            try:
                return self._process_action(action)
            finally:
                self.pop_active_workflow()
                if self._app_workflow:
                    self._app_workflow.flush()

    def process_action_turn(
        self, action: fastworkflow.Action, *,
        approval_surface: "approval_binding.Surface | None" = None,
    ) -> "fastworkflow.TurnOutput":
        """
        Execute one direct action synchronously and return the public TurnOutput.

        Mirror of process_turn() for the direct-action path: same dispatch as
        process_action() (each direct action is its own logical turn),
        additionally building the full internal TurnResult and projecting it onto
        the slim public TurnOutput. This lets callers (e.g. the run_fastapi_mcp
        turn registry) store exactly one result type across both the message and
        action paths.
        """
        self._note_approval_inbound(approval_surface, None, False)
        try:
            command_output = self.process_action(action)
        finally:
            approval_binding.clear_inbound(self._app_workflow)
        if self._question_is_out():
            # The refusal: the suspended turn's record was emitted when it suspended and
            # stands; building the result again would emit it once more with the refusal.
            return fastworkflow.TurnOutput(
                turn_key=self._turn_key or mint_turn_key(),
                status=TurnStatus.AWAITING_USER,
                answer=command_output.command_response.response,
                command_outputs=list(self._turn_outputs),
            )
        turn_result = self._build_turn_result(command_output)
        return turn_result.turn_output

    # ------------------------------------------------------------------
    # Routing helpers
    # ------------------------------------------------------------------

    def _question_is_out(self) -> bool:
        """A question of any kind is waiting for its answer: the turn's waiting record."""
        return self._waiting is not None

    def _route(self, message: str) -> waiting_module.Move:
        """The one decision of what an incoming message is and which stage takes it (``waiting.step``): the move says whether
        a turn begins, the text the stages read (a reply has its leading "/" removed, the management messages
        ``/approvals``, ``/revoke_approval`` and ``/cancel_pending`` keep theirs) and, when nothing is out, that a "/"
        message opens the assistant round (applied here)."""
        text = message.strip()
        move = waiting_module.step(self._waiting, waiting_module.Event(waiting_module.MESSAGE, message), waiting_module.Facts(
            agent_path=self._run_as_agent, assistant_round=self._assistant_round,
            manage=text.startswith((approval_binding.MANAGE_LIST, approval_binding.MANAGE_REVOKE)),
            cancel_pending=text == approval_binding.CANCEL_COMMAND))
        if move.assistant:
            self.start_round()
        return move

    def _route_message(self, message: str) -> str:
        """The text the stages below read for *message* (``_route``); a "/" message with nothing out opens the round."""
        return self._route(message).text

    def _command_cancelled_output(self, reason: str) -> fastworkflow.CommandOutput:
        # sourcery skip: class-extract-method
        command_response = fastworkflow.CommandResponse(
            response=f"Command cancelled: {reason}",
            success=False,
        )
        command_output = fastworkflow.CommandOutput(
            command_response=command_response
        )
        if self._app_workflow:
            command_output.workflow_name = self._app_workflow.folderpath.split("/")[-1]
        self._maybe_enqueue_output(command_output)
        self._maybe_enqueue_trace_sentinel()
        return command_output

    def _maybe_enqueue_output(self, command_output: fastworkflow.CommandOutput) -> None:
        if (
            (not command_output.success or self._keep_alive)
            and self._command_output_queue is not None
        ):
            self._command_output_queue.put(command_output)

    def _maybe_enqueue_trace_sentinel(self) -> None:
        if self._command_trace_queue is not None:
            self._command_trace_queue.put(None)

    # ------------------------------------------------------------------
    # Agent mode
    # ------------------------------------------------------------------

    def _build_react_agent(self):
        """A workflow-tool ReAct agent for one run; its steps number from this context's next step."""
        from fastworkflow.agent.workflow_agent import initialize_workflow_tool_agent
        agent = initialize_workflow_tool_agent(self)
        agent.step_floor = lambda: self._next_step
        return agent

    def _initialize_agent_functionality(self) -> None:
        self._cme_workflow.context["run_as_agent"] = True
        if self._app_workflow:
            self._app_workflow.context["run_as_agent"] = True

        self._workflow_tool_agent = self._build_react_agent()
        self._arm_stop()

        # Re-scope the active ReAct agent's available_commands whenever the context changes,
        # driven by the workflow's context-change observer (the single switch chokepoint)
        # Registered once per WEC (agent init runs once). The listener reads the *active* agent
        # dynamically. No-ops when no agent is running. Bound method + remove on close()
        # (and WeakMethod storage on Workflow) avoid listener leaks.
        if self._app_workflow is not None:
            self._app_workflow.add_context_change_listener(self._on_app_context_change)
            self._context_change_listener = self._on_app_context_change

    def _ensure_agent_initialized(self) -> None:
        if self._workflow_tool_agent is None:
            self._initialize_agent_functionality()

    def _reset_agent_suspension(self) -> None:
        """Clear Topology-B ask_user suspend state (abort, finalize, or cancel_pending)."""
        # The resolution stays (as it did); the next turn begins without it. The question is no longer out: the agent's own question, the turn's open review, a
        # paused decision step and the plan's questions go with the suspension, whichever route ended it. An approval
        # ends with the approval store's record, and the CME's open command with its command.
        if self._waiting is not None and self._waiting.kind != waiting_module.KIND_APPROVAL and (
                self._waiting.owner != waiting_module.OWNER_CME):
            self._waiting = None
        turn = self._turn_frame()
        self._clear_subtask_state()
        turn_agent = turn.agent
        if turn_agent is not None and hasattr(turn_agent, "clear_suspension"):
            turn_agent.clear_suspension()

    def _clear_subtask_state(self) -> None:
        turn = self._turn_frame()
        turn.subtasks = []
        turn.origins = []
        turn.subtask_index = 0
        turn.subtask_answers = []
        turn.subtask_outputs = []
        turn.subtask_exhausted = False
        self._next_step = 0
        turn.evidence_floors = {}
        self._enable_all_tools()

    def _enable_all_tools(self) -> None:
        """Lift any tool restriction a reply left on the agent (see _apply_reply_intent).

        An unattended turn keeps ask_user off: its baseline has no one to ask.
        """
        if self._workflow_tool_agent is not None:
            self._workflow_tool_agent.disabled_tools = (
                frozenset({"ask_user"}) if self._turn_unattended else frozenset()
            )

    def _agent_dspy_context(self):
        """Return (lm, adapter) for agent-mode dspy.context blocks."""
        lm = dspy_utils.get_lm("LLM_AGENT")
        from fastworkflow.agent.chat_adapter import CommandsSystemPreludeAdapter

        return lm, CommandsSystemPreludeAdapter()

    def _call_agent_with_retry(self, agent_call, lm=None, *, trace_input=None,
                               resumed=False):
        """Run agent_call under an agent dspy.context, retrying on AdapterParseError.

        lm: optional LM override (e.g. distillation's teacher/student model). When
        omitted, the default agent context (LLM_AGENT) is used.

        This is the one choke point both the fresh forward and the resume pass
        through, so it is where the loop's facts are taken (the run part's,
        ``_note_agent_run``), and ``host_scope`` binds this context so
        ReAct's per-iteration fw.step spans — several frames down, with no
        reference to the WEC — reach the same sink.
        """
        from dspy.utils.exceptions import AdapterParseError

        # No-agent mode: no agent LM is built (an unset LLM_AGENT would raise), the run takes no model step
        # (``no_model``), and code alone runs what it can. A run that is given an LM still gets its own.
        agent_adapter = None
        # (getattr: stand-in hosts of this method in tests carry only the attributes it reached for before.)
        no_model = lm is None and getattr(self, "no_agent_mode", False) is True
        if no_model:
            if (agent := getattr(self, "_workflow_tool_agent", None)) is not None:
                agent.no_model = True
        else:
            default_lm, agent_adapter = self._agent_dspy_context()
            if lm is None:
                lm = default_lm
        max_retries = 2
        # The loop is recorded by what it ran for (bd fix-qjne.34 step 6): its facts go to the run part
        # (``tracing.note_part``).
        run = {"agent_input": trace_input, "model": getattr(lm, "model", None), "attempts": 0}
        attempts = 0
        try:
            with tracing.host_scope(self):
                for attempt in range(max_retries):
                    attempts = attempt + 1
                    try:
                        with (contextlib.nullcontext() if no_model
                              else dspy_utils.role_context("LLM_AGENT", lm, adapter=agent_adapter)):
                            result = agent_call()
                    except AdapterParseError:
                        if attempt == max_retries - 1:
                            raise
                        # A tool already ran: its side effects and its archived
                        # evidence rows exist under this turn's keys, which a
                        # retry would reuse. A resumed turn always qualifies,
                        # because resume writes the observation key first.
                        trajectory = getattr(
                            self._workflow_tool_agent, "trajectory", None) or {}
                        if any(str(key).startswith("observation_") for key in trajectory):
                            raise
                        continue
                    self._note_agent_run(run, _agent_result_attributes(result, attempts))
                    return result
        except BaseException as exc:
            self._note_agent_run(run, {"attempts": attempts, "error_type": type(exc).__name__})
            raise
        # Every retry raised AdapterParseError but the last re-raise was swallowed by the loop shape.
        self._note_agent_run(run, {"attempts": attempts})

    def _note_agent_run(self, run: dict[str, Any], facts: dict[str, Any]) -> None:
        """The agent loop's facts *run* with *facts* (``_call_agent_with_retry``), noted on the run part it ran for."""
        run.update(facts)
        tracing.note_part(self, tracing.SPAN_RUN_PART, None, agent_input=run.get("agent_input"),
                          model=run.get("model"), attempts=run.get("attempts"),
                          final_answer=run.get("final_answer"), exhausted=run.get("exhausted"),
                          error_type=run.get("error_type"))

    def _run_agent(self, message: str):
        """Fresh agent turn setup and ReAct forward call, with the turn's stage progress listened for (fix-kq49)."""
        from fastworkflow.core import turn_progress

        with turn_progress.bound(self):
            return self._run_agent_unlistened(message)

    def _run_agent_unlistened(self, message: str):
        """Fresh agent turn setup and ReAct forward call."""
        self.clear_action_log()
        self._arm_stop()

        if self._app_workflow:
            self._app_workflow.context["raw_user_message"] = message
        from fastworkflow.policy.policy_runtime import policy_of

        if policy := policy_of(self._workflow_tool_agent):
            policy.observe_turn(message)

        refined_user_query = self._refine_user_query(message, self.conversation_history)
        self._turn_refined_message = refined_user_query
        self._clear_subtask_state()

        from fastworkflow.core import turn_progress
        from fastworkflow.agent import workflow_agent

        turn_progress.emit(turn_progress.STAGE_SPLIT)
        # The split's request is the user's new message; the earlier turns go in as the splitter's separate
        # conversation input, never prepended to the request: the merge returns the request itself as the one job,
        # so a prepended summary became the sub-task's goal, and its names changed how the request merged
        # (fix-bydz). An unsplit request still runs on refined_user_query (_run_turn_subtasks).
        tracing.enter_stage(self, tracing.SPAN_SPLIT)
        with workflow_agent.recording_split() as split_record:
            subtasks = workflow_agent.split_into_subtasks(
                message,
                conversation=self._conversation_context(self.conversation_history),
                planner_lm=getattr(self, "_current_planner_lm", None),
                workflow_folderpath=self._app_workflow.folderpath if self._app_workflow else None,
                workflow=self._app_workflow,
            )
        self._turn_split = dict(split_record)
        if self._app_workflow is not None:
            # The review gate (fix-3rsq.plan-review.2.6; bd fix-o1lg S4/S5): None when the sub-tasks run now (the fast
            # path), else a suspended question or review, or the turn's result.
            asked = self._subtask_gate(subtasks)
            if asked is not None:
                return asked
        return self._run_turn_subtasks(subtasks, refined_user_query, message)

    def _run_turn_subtasks(self, subtasks: list[str], refined_user_query: str, message: str):
        """Run the turn's sub-tasks: several, one after another; or one, with the step-cap hand-off. A turn with a
        sub-task plan (accepted, or the draft) runs through _run_subtasks_from, which binds each goal to its means."""
        tracing.enter_stage(self, tracing.SPAN_RUN)
        plan = self._turn_subtask_plan
        planned = plan is not None and len(plan.items) == len(subtasks)
        if planned:
            self._record_planned_parts(plan, reviewed=self._turn_subtask_review == "reviewed")
            self._number_run_parts(len(plan.items))
        if planned and any(item.parts for item in plan.items):
            # A joined item (a split over the cap) that the review left as drafted runs its parts as jobs of their own.
            from fastworkflow.review import review_proposals
            # A leaf whose values are open is handed to the agent: nobody reviewed it and nothing asks (bd fix-tlny.5).
            subtasks, plan = review_proposals.expand_joined_parts(
                self._app_workflow, subtasks, plan, no_agent=self.no_agent_mode)
            self._turn_subtask_plan = plan
            # The expanded jobs are numbered by the one rule: the parts dropped at resolve keep theirs.
            self._number_run_parts(len(plan.items))
        if len(subtasks) > 1 or planned:
            self._subtasks = subtasks
            self._origins = list(range(len(subtasks)))
            return self._run_subtasks_from(0)

        # An unsplit request is one sub-task, so a run that hits the step cap is handed off the same way.
        self._subtasks = [refined_user_query]
        self._origins = [0]
        self._evidence_floors = {0: 0}
        self._enter_run_part(0)
        result = self._call_agent_for_query(refined_user_query, message, evidence_floor=0)
        if getattr(result, "exhausted", None) is not True:
            if getattr(result, "suspended", None) is not True:
                self._note_run_part(0, result)
            return result
        self._record_subtask_answer(result)
        self._hand_off(0)
        return self._run_subtasks_from(1)

    # ------------------------------------------------------------------
    # The sub-task review gate (fix-3rsq.plan-review.2.2, .2.3, .2.6, .2.8)
    # ------------------------------------------------------------------

    def _subtask_gate(self, subtasks: list[str]):
        """Decide how the turn's sub-tasks run, after split and merge, before any of them runs.

        Which command or plan each part gets is ONE decision (``resolution.part_intent``, bd fix-o1lg). Fast path (one
        sub-task that names a command, or an execution command the local model is confident of): no review, today's
        run; returns None. Otherwise every part is resolved first, in order (``resolution.step``: which command when
        the decision is ambiguous, or with no agent model when nothing serves it; then, only on a turn that will not be
        reviewed, a bound command's missing values, bd fix-tlny.5), each question suspending the turn; then ONE review of
        the whole turn, showing each bound step's open values, or the run when there is none (``_after_resolution``). Returns the suspended prediction of a question or of the review, or the turn's result.
        """
        from fastworkflow.review import review_proposals
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        tracing.enter_stage(self, tracing.SPAN_RESOLVE)
        workflow = self._app_workflow
        intent = resolution.part_intent(workflow, subtasks[0], part=1) if len(subtasks) == 1 else None
        if intent is not None and resolution.is_fast_path(intent, workflow):
            self._turn_subtask_review = "fast_path"
            # A single settled command is run bound, in both modes (``_run_plain_means``: the agent cannot run a
            # different one), so it is drafted as a one-item plan, not
            # left to the agent, as a command the user picked is (bd fix-ftdl.7.8).
            self._turn_subtask_plan = review_proposals.draft_round1_proposal(workflow, subtasks)
            # A value it lacks is asked for at the gate, by the part's values question, as a picked command's is (one
            # place asks a missing value): the part is resolved first and runs, with no review, when the reply
            # completes it. The learning row is then written where the plan runs (``_record_planned_parts``).
            if (question := self._fast_path_values_question(subtasks)) is not None:
                return dspy.Prediction(suspended=True, clarification=question, exhausted=False)
            resolution.record_part(workflow, subtasks[0], intent.command, resolution.how_settled(intent.decided_by),
                                   intent.evidence)
            return None
        # The draft binds only what the decision matched; an ambiguous part is asked about below, before the review.
        self._turn_subtask_plan = review_proposals.draft_round1_proposal(workflow, subtasks)
        self._turn_command_questions = []
        self._plan_resolution = resolution.start(workflow, subtasks)
        self._turn_subtask_plan, question = resolution.step(
            self._plan_resolution, self._turn_subtask_plan, self._resolution_turn())
        if question is not None:
            return dspy.Prediction(suspended=True, clarification=question, exhausted=False)
        return self._after_resolution()

    def _fast_path_values_question(self, subtasks: list[str]) -> Optional[str]:
        """The values question of the gate's fast-path part (one part that names a command, or an execution command the
        local model is sure of), or None when it lacks nothing or nobody asks. The part is resolved at its values stage, marked
        ``fast_path`` so that, once answered, it runs with no review like a part whose command the user picked."""
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        record = resolution.start(self._app_workflow, subtasks)
        record.stage = resolution.STAGE_VALUES
        record.reviewed = False     # the fast path is never reviewed: its values are asked here (bd fix-tlny.5)
        record.parts[0]["fast_path"] = True
        plan, question = resolution.step(record, self._turn_subtask_plan, self._resolution_turn())
        if question is None:
            return None
        self._plan_resolution, self._turn_subtask_plan, self._turn_command_questions = record, plan, []
        return question

    @staticmethod
    def _learning_how(record, part) -> Optional[str]:
        """How a resolved part's command was settled, for `intent_learning`: a pick at a question is the user's choice,
        else the link that decided it."""
        from fastworkflow.intent import intent_learning
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        if part.get("chosen"):
            return intent_learning.HOW_USER_CHOICE
        return resolution.how_settled(part.get("decided_by") or "")

    def _record_planned_parts(self, plan, *, reviewed: bool) -> None:
        """The resolution path's one writer for a planned turn (the fast path of a single part writes its own row in
        ``_subtask_gate``): called where the turn's plan is run, with the plan as it stands, once per turn. A part the
        user chose (a pick at a question) is that choice; a part of a REVIEWED turn is the review's
        confirmation of the command it showed for it (accepted), or the corrected command (switched, the drafted one
        kept as ``rejected_label``); any other part is the link's own answer, unconfirmed. A part with no command, or
        whose text the review changed, is not recorded. Never raises."""
        from fastworkflow.intent import intent_learning as learning
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        facts = getattr(self, "_turn_part_facts", None)
        self._turn_part_facts = None
        try:
            for item in plan.items if facts else ():
                fact, command = facts.get(item.goal), item.means.name
                if fact is None or not command:
                    continue
                how, rejected = fact["how"], None
                if how != learning.HOW_USER_CHOICE and reviewed:
                    switched = fact["drafted"] != command
                    how = learning.HOW_REVIEW_SWITCH if switched else learning.HOW_REVIEW_ACCEPT
                    rejected = fact["drafted"] if switched else None
                if how:
                    resolution.record_part(self._app_workflow, item.goal, command, how, fact["evidence"], rejected)
        except Exception as error:  # noqa: BLE001 - recording never fails a turn
            logger.debug(f"intent learning: the turn's parts were not recorded ({error})")

    def _resolution_turn(self):
        """What the resolution's stage logic needs from this turn (``resolution.Turn``)."""
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        return resolution.Turn(workflow=self._app_workflow, no_agent=self.no_agent_mode,
                               can_ask=waiting_module.can_ask(self),
                               port=self._turn_port(),
                               can_review=waiting_module.can_review(self))

    @property
    def _resolution_pending(self) -> bool:
        """Whether a plan-path question is out (which command, a bound plan's values, or a running part's values), so
        that the next message is its reply."""
        held = self._waiting
        return held is not None and held.owner == waiting_module.OWNER_PLAN and held.kind in waiting_module.CME_KINDS

    def _resume_plan_resolution(self, reply: str) -> fastworkflow.CommandOutput:
        """The reply to the plan path's question, asked before the review: it is read in code (``resolution.take_reply``)
        and the resolution carries on: the next question, or the review, or the run."""
        from fastworkflow.core import turn_progress
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        with turn_progress.bound(self):
            message = self._suspended_message()
            self._note_agent_resume()
            self.complete_ask_user_entry(reply)
            self._turn_subtask_plan, question = resolution.take_reply(
                self._plan_resolution, reply, self._turn_subtask_plan, self._resolution_turn())
            if question is not None:
                return self._settle_agent_result(
                    message, dspy.Prediction(suspended=True, clarification=question, exhausted=False))
            return self._settle_agent_result(message, self._after_resolution())

    def _after_resolution(self):
        """Every part is resolved: the dropped ones are left out, then ONE review of the whole turn, or the run.

        No review when the turn is one part whose command the user chose by answering which one, when nothing would run (no agent model, every part ad
        hoc) and when nobody can answer: ``resolution.will_review``, the test the resolution deferred the value
        questions of a reviewed turn by (bd fix-tlny.5), so a reviewed turn's open values are shown in the review. A
        review of a turn the split made several parts of carries the message that started the turn
        (``SubTaskProposal.request``: "don't split", bd fix-tlny.6). Returns the suspended review or the turn's result."""
        from fastworkflow.core import turn_progress
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        record = self._plan_resolution
        subtasks = [item.goal for item in self._turn_subtask_plan.items]    # the parts' texts, as drafted
        # Whether the turn is reviewed: the one test the resolution deferred its value questions by (bd fix-tlny.5),
        # worked out again here, before the dropped parts are left out (it reads the record and the draft by part).
        reviewed = resolution.will_review(record, self._turn_subtask_plan, self._resolution_turn())
        self._note_dropped_parts(record)
        self._note_dropped_run_parts(record)
        kept_parts = [part for part in record.parts if part["state"] != resolution.PART_DROPPED]
        draft, subtasks, self._turn_command_questions = resolution.finish(record, self._turn_subtask_plan, subtasks)
        # The resolve stage ends here, while the resolution and the draft its spans are written from are as they stand
        # (and its plan ambiguity is known).
        tracing.leave_stage(self, tracing.SPAN_RESOLVE)
        # What each kept part's settling knew, by its text, with the command the draft shows for it (the review may
        # accept or switch it): `_record_planned_parts` writes the rows where the plan is run.
        self._turn_part_facts = {
            part["text"]: {"how": (self._learning_how(record, part)), "evidence": part.get("evidence") or {},
                           "drafted": item.means.name or None}
            for part, item in zip(kept_parts, draft.items)}
        chosen = resolution.single_part_chosen(record)
        self._plan_resolution = None
        self._turn_subtask_plan = draft
        if not draft.items:
            self._turn_subtask_review = "declined"
            self._turn_subtask_plan = None
            # Nothing runs, and every part is a run part that was not run (it was dropped at resolve).
            tracing.enter_stage(self, tracing.SPAN_RUN)
            self._open_dropped_run_parts()
            # No agent model: each cancelled part is a stop the client reads (``fw_not_run``), and the answer says why.
            answer = "\n\n".join(no_agent_mode.explanation(entry) for entry in self._turn_not_run)
            return dspy.Prediction(final_answer=answer or EVERY_PART_CANCELLED, exhausted=False)
        refined = subtasks[0] if len(subtasks) == 1 and len(record.parts) > 1 else self._turn_refined_message

        def run():
            return self._run_turn_subtasks(subtasks, refined or subtasks[0], self._turn_user_message or subtasks[0])

        if chosen:
            self._turn_subtask_review = "fast_path"
            return run()
        turn_progress.emit(turn_progress.STAGE_REVIEW)
        if not reviewed:
            # Owner decision 2: no one can answer (or, in no-agent mode, nothing would run, so there is nothing to
            # approve), so the draft is recorded as not reviewed and the turn carries on as drafted.
            self._turn_subtask_review = "not_reviewed"
            logger.info("sub-task review not opened (no one to answer): %d sub-task(s) run as drafted, not reviewed",
                        len(draft.items))
            return run()
        if len(record.parts) > 1 and self._turn_user_message:
            # The split made several parts of the message that started the turn: the review offers to send it, as
            # written, to the agent as one step instead ("don't split", bd fix-tlny.6).
            draft = draft.model_copy(update={"request": self._turn_user_message})
            self._turn_subtask_plan = draft
        return self._open_review(draft)

    def _note_dropped_parts(self, record) -> None:
        """No agent model: each part cancelled while the turn was resolved is not run, and a client that drives the work
        reads it among the turn's stops (``fw_not_run``)."""
        from fastworkflow.review import review_proposals
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        if not self.no_agent_mode:
            return
        for part in resolution.dropped(record, self._turn_subtask_plan):
            self._turn_not_run.append(no_agent_mode.stop_entry(
                command=part["command"], suggested_plan="", means=part["means"], sub_task=None, reason=part["reason"],
                request=part["text"],
                # An ad hoc part lists the commands available here, the closest first.
                available_commands=(no_agent_mode.available_commands(self._app_workflow, part["command_scores"])
                                 if part["means"] == review_proposals.MEANS_FROM_SCRATCH else None)))

    def _open_review(self, draft):
        """Open the review of *draft* (the whole turn): the suspended review. Each step offered a starting plan
        (``review_proposals.starting_plan_offered``) is planned first (``_starting_plan``, bd fix-5puk)."""
        from fastworkflow.review import review_proposals

        tracing.enter_stage(self, tracing.SPAN_REVIEW)
        # Each step that goes to the agent gets its starting plan now, in both modes (bd fix-5puk): the review shows it
        # and the user may edit it. One planner call per such step, one after another, under the fw.review stage.
        draft = review_proposals.with_starting_plans(draft, self._starting_plan)
        self._turn_subtask_plan = draft
        self._give_review_reader()
        with review_proposals.draft_scope(draft):
            asked = self.run_framework_command(
                "review_subtasks", {"subtasks": review_proposals.DRAFT_ITEMS}, "review the sub-tasks",
                within_turn=True)
        if getattr(asked, "suspended", None) is not True:
            raise AssertionError("review_subtasks must suspend the turn on its review")
        return asked

    def _gate_review_out(self) -> bool:
        """Whether the sub-task gate's review is the turn's waiting record (not a stand-alone framework call's)."""
        held = self._waiting
        return held is not None and held.kind == waiting_module.KIND_REVIEW and bool(held.payload.get("gate"))

    #: The review's outcome on the ``fw.review`` span, in the design idioms' words, by the turn's own mark (bd fix-xmir):
    #: an accept is ``accepted``, as on the approval record of the same accept. The turn's mark itself, which the turn
    #: branches on and saves with the session, is unchanged.
    _REVIEW_OUTCOME_ON_SPAN = {"reviewed": "accepted"}

    @classmethod
    def review_outcome_on_span(cls, mark: str) -> str:
        """The ``fw.review`` span's ``outcome`` for the turn's review mark *mark*."""
        return cls._REVIEW_OUTCOME_ON_SPAN.get(mark, mark)

    def _subtask_review_mark(self) -> str:
        """The review's outcome as the turn holds it: ``open`` while the sub-task gate's review is out (the review record
        says so), else the outcome the turn recorded. The ``fw.review`` span's ``outcome`` is its span word
        (``review_outcome_on_span``)."""
        return "open" if self._gate_review_out() else self._turn_subtask_review

    def _drop_store_record(self) -> None:
        """The approval store ended the record the turn's question points at (accepted, declined, expired, cancelled): the
        question, and the slot question nested in a review, go."""
        plan_cme = getattr(self, "_plan_cme", None)
        if plan_cme is not None:
            self._clear_cme_continuation(plan_cme)
        self._waiting = None

    def _starting_plan(self, item) -> str:
        """The planner's starting plan for *item*, a step of the review that goes to the agent (bd fix-5puk): one planner
        call (``LLM_PLANNER``, never the agent) on the text the step's run gets (``review_proposals.run_text``: goal,
        inputs, desired outcome), with the closest commands as its template (none for a step handed to the agent or sent
        as written, which is not matched), ``plan_trigger="review"`` on its ``fw.plan`` span. The
        session attributes the planner writes are saved and put back (and a distillation capture is not given it), so the
        run starts from the state it had; the run then uses the plan shown (``_shown_plan``), with no planner call. ""
        when the planner made no plan or failed (a warning: the review opens, and the run plans the step itself). Also the
        review's hook for an edit (``review_engine._revised``)."""
        from fastworkflow.agent.workflow_agent import build_query_with_next_steps
        from fastworkflow.review import review_proposals

        query = review_proposals.run_text(item, review_proposals.resolve_inputs(item, {}))
        kept_by_user = bool(item.handed_from or item.as_written)
        template = "" if kept_by_user else closest_hint_text(item.closest)
        saved = getattr(self, "_initial_plan_text", "")
        # A distillation pass captures the plans the agent is given: a review's plan is shown, not run (the run that
        # follows captures the plan it runs, ``workflow_agent.query_with_shown_plan``).
        capture = vars(self).pop("_planning_steps_capture", None)
        self._initial_plan_text = ""
        try:
            build_query_with_next_steps(query, self, planner_lm=getattr(self, "_current_planner_lm", None),
                                        planner_user_query=query, plan_template=template or None,
                                        plan_trigger="review")
            return str(getattr(self, "_initial_plan_text", "") or "").strip()
        except Exception as error:  # noqa: BLE001 - a missing starting plan never stops the review
            logger.warning("starting plan of %r not made: %s: %s", item.goal, type(error).__name__, error)
            return ""
        finally:
            self._initial_plan_text = saved
            if capture is not None:
                self._planning_steps_capture = capture

    def _give_review_reader(self) -> None:
        """The free-text reader of this turn's sub-task review (fix-3rsq.plan-review.2.7): one model call on the
        planner's role, with the planner's LM when the turn has one. Set on the session's review store."""
        from fastworkflow.review import review_engine, review_proposals

        store = review_engine.store_for(self._app_workflow)
        if store is None:
            return
        # The planner's LM is read when a reply comes, not when the review opens: the turn's planner LM is the one in place then.
        store.edit_reader = review_proposals.model_edit_reader(
            planner_lm=lambda: getattr(self, "_current_planner_lm", None))
        store.plan_cme = getattr(self, "_plan_cme", None)
        store.plan_workflow = getattr(self, "_plan_workflow", None)

    def _accept_subtask_review(self):
        """The gate's review was accepted: the accepted proposal is stored for the hand-off (fix-3rsq.plan-review.2.9
        reads ``_turn_subtask_plan``), and the turn runs the accepted goals as today.
        A proposal kept whole ("don't split", bd fix-tlny.6) runs the request as written as the turn's one part, with the
        split's learning facts, not-run entries and run-part numbers discarded."""
        from fastworkflow.review import review_proposals

        accepted = review_proposals.accepted_subtask_proposal(self._app_workflow)
        if accepted is None:
            raise RuntimeError("the accepted sub-task review is not on the session")
        self._turn_subtask_plan = accepted
        self._turn_subtask_review = "reviewed"
        if review_proposals.is_kept_whole(accepted) and accepted.request:
            # "don't split" (bd fix-tlny.6): the request as written runs THROUGH its one-item plan (so it is not matched
            # again, and the agent's writes are asked at call time as any ad hoc step's). The split is discarded with
            # everything it brought: no learning row, no part dropped at resolve (nothing ran before the review), and
            # the run's one part is part 1.
            self._turn_part_facts = None
            self._turn_not_run = []
            tracing.number_parts(self, tracing.SPAN_RUN_PART, None)
            tracing.forget_unopened_parts(self, tracing.SPAN_RUN_PART)
            return self._run_turn_subtasks([accepted.request], accepted.request, self._turn_user_message)
        subtasks = [item.goal for item in accepted.items]
        return self._run_turn_subtasks(subtasks, subtasks[0] if len(subtasks) == 1 else self._turn_refined_message,
                                       self._turn_user_message)

    def _end_subtask_review_unrun(self, state: str):
        """The gate's review was declined or expired: nothing runs, and the turn says so."""
        from fastworkflow.review import review_engine

        declined = state == review_engine.DECLINED
        self._turn_subtask_review = "declined" if declined else "expired"
        self._turn_subtask_plan = None
        text = SUBTASK_REVIEW_DECLINED if declined else SUBTASK_REVIEW_EXPIRED
        return self._settle_agent_result(self._turn_user_message, dspy.Prediction(final_answer=text, exhausted=False))

    def _closest_hint(self, intent) -> str:
        """The line a part no command serves for sure gives its planner and agent (bd fix-i438.4, option A): the closest
        commands, from the reviewed item when the turn has one (it leaves out the ones the user answered "none of these"
        to), else from the part's decision. "" when there are none."""
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        item = self._running_part_item()
        names = list(item.closest) if item is not None else resolution.closest_commands(intent)
        return closest_hint_text(names)

    def _plan_trigger(self, bound_command: Optional[str]) -> Optional[str]:
        """Why the part's plan is made, for its ``fw.plan`` span: ``handoff`` (a continuation of a run that hit the step
        cap), else None (``initial``)."""
        turn = self._turn_frame()
        index = turn.subtask_index
        if 0 < index < len(turn.origins) and turn.origins.index(turn.origins[index]) != index:
            return "handoff"
        return None

    def _call_agent_for_query(self, query: str, planner_user_query: str, *,
                              first_step: int | None = None,
                              template_text: str | None = None,
                              evidence_floor: int | None = None,
                              bound_command: str | None = None,
                              shown_plan: tuple[str, str] | None = None):
        """Plan one query with the planner, then run the ReAct agent on it.

        ``template_text`` is the text the part's one decision is read for (``resolution.part_intent``, memoised for the
        turn); it defaults to the query itself. ``evidence_floor`` is the first step index whose archived outputs count
        as this run's for the finish check (a hand-off continuation counts the runs of its sub-task before it); it
        defaults to ``first_step``.

        A part no command serves for sure gets its closest commands as a hint for its planner and its agent. A step of
        the turn's plan that is ad hoc (``from_scratch``) takes its closest commands from the reviewed item. One the user
        handed to the agent in the review (``handed_from``) or sent as written (``as_written``) is not matched at all:
        no closest-commands hint; the text planner plans it and the agent runs it with the full listing (where it may
        still call the removed command on its own judgement).

        ``shown_plan`` ``(plan text, plan_source)``: the starting plan the review showed for this ad hoc step's first run
        (``_shown_plan``, bd fix-5puk, owner decision D1). It is the run's plan as shown: no planner call
        (``workflow_agent.query_with_shown_plan``); the closest-commands hint and the listing are as for any ad hoc
        step, and in no-agent mode it is the not-run entry's ``suggested_plan``.
        """
        from fastworkflow.agent.workflow_agent import (
            build_query_with_next_steps, query_with_shown_plan, sub_task_commands_text)
        from fastworkflow.review import review_proposals

        # The part's one decision (``resolution.part_intent``) is memoised for the turn, so the gate's draft and this run
        # read the same answer and the remote model is not asked again. A step of the turn's plan reads no decision at
        # all: its closest commands are its item's (bd fix-ndkh; the memo does not outlive the call that made it when
        # the reply that accepts the review runs in another thread or process, so a read here decided again).
        plan_template = ""
        closest_hint = ""
        # The running step of the turn's plan when it is ad hoc (None for a turn with no plan and for a bound step).
        item = self._running_part_item() if bound_command is None else None
        if item is not None and item.means.kind != review_proposals.MEANS_FROM_SCRATCH:
            item = None
        handed = item is not None and bool(item.handed_from or item.as_written)
        if handed or bound_command is not None:
            # Handed to the agent (or sent as written) in the review: nothing is matched for it. A bound command names
            # its own plan below.
            pass
        elif self._app_workflow is not None and item is not None:
            # An ad hoc step of the turn's plan: its closest commands are the item's (``_closest_hint`` reads them from
            # it), so no decision is read for it.
            closest_hint = closest_hint_text(list(item.closest))
        elif self._app_workflow is not None:
            from fastworkflow._workflows.plan_metadata_extraction import resolution

            intent = resolution.part_intent(self._app_workflow, template_text or query,
                                            part=self._running_run_part_number())
            if intent.outcome != resolution.MATCH:
                # No command serves the part for sure: its closest commands.
                closest_hint = self._closest_hint(intent)
        if bound_command is not None:
            # The bound means of a plain goal: the plan names its command, so the finish check holds the goal to it.
            plan_template = f"This sub-task is done with the command {bound_command}."
        elif closest_hint:
            # No command serves the part for sure: the planner is told the closest ones (bd fix-i438.4, option A).
            plan_template = closest_hint
        if shown_plan is not None and item is not None and bound_command is None:
            # The review showed this step its starting plan (bd fix-5puk, D1): it runs as shown, with no model call.
            command_info_and_refined_message_with_todolist = query_with_shown_plan(query, self, *shown_plan)
        else:
            # Initial turn planning uses every prior turn summary, not the previous
            # turn's full agent trajectory (mid-turn replans still use trajectory).
            command_info_and_refined_message_with_todolist = build_query_with_next_steps(
                query,
                self,
                with_agent_inputs_and_trajectory=False,
                planner_lm=getattr(self, "_current_planner_lm", None),
                planner_user_query=planner_user_query,
                plan_template=plan_template or None,
                plan_trigger=self._plan_trigger(bound_command),
            )
        if closest_hint and bound_command is None:
            # ... and so is the agent.
            command_info_and_refined_message_with_todolist = (
                f"{command_info_and_refined_message_with_todolist}\n\n{closest_hint}")
        if self.no_agent_mode:
            # No agent model: nothing here may run the free agent. The planner's text plan (a planner model call,
            # made above) is the suggestion, or the starting plan the review showed (the user's when edited, bd
            # fix-5puk: no second planner call); none when the planner made none.
            # An ad hoc part was asked about before the review (``resolution.step``) when somebody could answer; here it
            # ends as not run.
            origin = self._origins[self._subtask_index] if getattr(self, "_origins", None) else 0
            part_item = self._bound_item(origin)
            means = part_item.means.kind if part_item is not None else "from_scratch"
            handed_command = review_proposals.handed_command(item) if item is not None else ""
            if bound_command is not None:
                reason = f"the agent model that would carry out {bound_command} from its inputs is not set (LLM_AGENT)"
            elif handed_command:
                # Handed to the agent in the review (bd fix-tlny.3): the command it had is named, not run.
                reason = (f"it was handed to the agent in the review (it was {handed_command}), and no agent model is "
                          "set to run it here (LLM_AGENT)")
            elif item is not None and item.as_written:
                # The request kept whole in the review ("don't split", bd fix-tlny.6).
                reason = "it was kept whole in the review, and no agent model is set to run it here (LLM_AGENT)"
            else:
                reason = ("no command fits it, so it needs free planning, which is not run "
                          "without an agent model (LLM_AGENT)")
            return self._not_run_part(
                command=bound_command, means=means,
                # An ad hoc part lists the commands available here, the closest first.
                plans_for=self._part_command_scores() if bound_command is None else None,
                reason=reason,
                suggested_plan=str(getattr(self, "_initial_plan_text", "") or "").strip())
        if bound_command is not None:
            from fastworkflow.agent import run_listing

            available_commands = run_listing.bound_command_listing(self._app_workflow, bound_command)
        else:
            available_commands = sub_task_commands_text(self, query)
        step_kwargs = {} if first_step is None else {"first_step": first_step}
        self._attach_finish_check(
            evidence_floor if evidence_floor is not None else (first_step or 0),
            final=self._last_subtask_running())

        return self._call_agent_with_retry(
            lambda: self._workflow_tool_agent(
                user_query=command_info_and_refined_message_with_todolist,
                available_commands=available_commands,
                **step_kwargs,
            ),
            trace_input=command_info_and_refined_message_with_todolist,
        )

    def _last_subtask_running(self) -> bool:
        """Whether the sub-task running now is the turn's last (always, for an unsplit turn)."""
        subtasks = getattr(self, "_subtasks", None) or []
        return getattr(self, "_subtask_index", 0) >= len(subtasks) - 1

    def _attach_finish_check(self, floor: int, *, values: bool = False, final: bool = True,
                             dispatch: Optional[Callable[[], tuple]] = None) -> None:
        """Give the agent this run's finish check, or none when the run has no plan.

        The plan is the one ``build_query_with_next_steps`` just made for this
        run, or the starting plan the review showed (the user's when edited, bd fix-5puk). Set before every run, so a check never outlives the run it was made for.
        *values*: a step's concrete argument values must match (a bound command's run).
        *dispatch* (a bound command's run, bd fix-ptmn): read at the finish, ``(refused, succeeded)``: the plan steps
        code's own dispatch ran and was refused or failed, with what it answered, and the commands that ran
        successfully in the run (``finish_check.review_finish``).
        """
        agent = self._workflow_tool_agent
        if agent is None:
            return
        agent.finish_reviewer = None
        # *final*: this run ends the turn (the last sub-task). The
        # policy's finish check reads the answer against the whole request, so it
        # only runs there (fastworkflow.policy.policy_runtime).
        agent.policy_final_run = final
        from fastworkflow.observation_offloading import finish_check

        plan_text = str(getattr(self, "_initial_plan_text", "") or "")
        if not plan_text.strip() or self._app_workflow is None:
            return

        def review(trajectory, iters_left: int):
            from fastworkflow.agent.workflow_agent import core_command_names

            refused, succeeded = dispatch() if dispatch is not None else ({}, ())
            # The archive keeps the command text as sent; the action log says
            # which command each text resolved to (an alias, a misspelling).
            return finish_check.review_finish(
                refused=refused, succeeded=succeeded,
                plan_text=plan_text, floor=floor, iters_left=iters_left,
                commands=self._workflow_command_names(),
                core_commands=core_command_names(),
                resolved=finish_check.resolved_command_names(
                    getattr(self, "_action_log", None) or ()),
                values=values)

        agent.finish_reviewer = review

    # ------------------------------------------------------------------
    # A part that is not run here (no-agent mode)
    # ------------------------------------------------------------------

    def _part_request_text(self) -> str:
        """The request text of the part that is running: its own text in a split turn, else the turn's message. What
        a not-run entry carries as ``request`` and what the plan-choice question quotes."""
        turn = self._turn_frame()
        split = len(set(turn.origins)) > 1
        origin = turn.origins[turn.subtask_index] if split and 0 <= turn.subtask_index < len(turn.origins) else 0
        return str(self._original_text(origin) if split else self._turn_user_message or "")

    def _part_command_scores(self) -> dict[str, float]:
        """The running part's command scores (``Intent.command_scores``, from the turn's memoised decision
        ``resolution.part_intent``): what orders the closest commands of an ad hoc part's ``available_commands``. Empty
        when there is no workflow or text, or the decision cannot be read."""
        from fastworkflow._workflows.plan_metadata_extraction import resolution

        text = self._part_request_text()
        if self._app_workflow is None or not text:
            return {}
        try:
            return resolution.part_intent(self._app_workflow, text, part=self._running_run_part_number()).command_scores()
        except Exception:  # noqa: BLE001 - the order of a listing never fails the part
            logger.debug("no command scores for an ad hoc part", exc_info=True)
            return {}

    def _running_run_part_number(self) -> int:
        """The number of the run part that runs now (``_run_part_number`` of the running origin; 1 for a turn of one
        part): what a decision read at the run for that part carries as ``part`` (bd fix-8hiv)."""
        turn = self._turn_frame()
        origin = turn.origins[turn.subtask_index] if 0 <= turn.subtask_index < len(turn.origins) else 0
        return self._run_part_number(origin)

    def _not_run_part(self, *, command: Optional[str], reason: str, means: str, suggested_plan: str = "",
                      plans_for: Optional[dict[str, float]] = None):
        """The sub-task's result for a part that is not run here (no-agent mode): an ad hoc part, or a bound
        command that could not start, with the planner's text plan when one was made. Recorded for the turn's
        ``fw_not_run`` list.

        *plans_for* marks an ad hoc part (its command scores, possibly empty): the entry then lists the execution
        commands available here (``available_commands``), and the answer text says so. A later ad hoc part of the turn
        with the same commands lists only its own closest ones and points to the part that lists them all."""
        plans = (no_agent_mode.available_commands(self._app_workflow, plans_for)
                 if plans_for is not None and command is None else None)
        request = self._part_request_text() if plans is not None else None
        entry = no_agent_mode.stop_entry(
            command=command, suggested_plan=suggested_plan, means=means, sub_task=self._executing_sub_task(),
            reason=reason,
            available_commands=plans, request=request)
        logger.info("sub-task not run without an agent model (%s): %s", means, reason)
        listed_in = next((earlier.get("sub_task") for earlier in self._turn_not_run
                          if plans and earlier.get("sub_task") is not None
                          and {p["name"] for p in earlier.get("available_commands") or []} == {p["name"] for p in plans}
                          and earlier.get("sub_task") != entry["sub_task"]), None)
        self._turn_not_run.append(entry)
        return dspy.Prediction(final_answer=no_agent_mode.explanation(entry, listed_in), exhausted=False,
                               not_run_here=entry)

    # ------------------------------------------------------------------
    # The framework's own commands (review_subtasks)
    # ------------------------------------------------------------------

    def _framework_command_output(self, qualified_name: str, params: dict, step_text: str):
        """Run the framework's own execution command *qualified_name* once, by name, through the executor's path that
        accepts framework commands (``CommandExecutor.perform_action``), with its work spans not recorded
        (``trace_quiet``); its output."""
        from fastworkflow.agent.workflow_agent import framework_call_scope
        from fastworkflow.engine.command_executor import CommandExecutor

        with framework_call_scope():
            return CommandExecutor.perform_action(self._app_workflow, fastworkflow.Action(
                command_name=qualified_name, command=step_text, parameters=dict(params)))

    def run_framework_command(self, qualified_name: str, params: Any, step_text: str, *,
                              unattended: bool = False, within_turn: bool = False):
        """The framework's own entry point for a framework execution command (fix-3rsq.plan-review.1, design 6.2).

        Runs *qualified_name* (review_subtasks) as one turn, by name, without the agent's explicit-name resolution (which
        refuses framework commands). Returns the command's output, or the awaiting output when the review asks the user
        (its replies come as ordinary messages on this session). The review it opens records the call
        (``FRAMEWORK_CALL_KEY``): on accept the command runs once more under the accepted record, and its typed output
        (the accepted proposal) is its run (``_resume_framework_review``).

        ``within_turn``: the call runs inside a turn already begun (the sub-task gate): that turn's state, its
        unattended flag and its approval surface are kept, and a suspension returns the suspended prediction for the
        caller to settle, not the awaiting output (fix-3rsq.plan-review.2.8). Without it the call begins a turn of its
        own, with *unattended* (attended by default, as the review always was).
        """
        from fastworkflow.engine.suspension import AskUserSuspend

        params = _parameters_dict(params)
        self._ensure_agent_initialized()
        # A stand-alone call is a per-message call of its own (``_stop_call``); within a turn, the turn's call is.
        with (contextlib.nullcontext() if within_turn else self._stop_call()):
            if not within_turn:
                self._begin_turn(step_text, unattended=unattended)
                self._note_approval_inbound(None, None, False)
            self.push_active_workflow(self._app_workflow)
            try:
                output = self._framework_command_output(qualified_name, params, step_text)
            except AskUserSuspend as asked:
                held = self._waiting
                if held is None or held.kind != waiting_module.KIND_REVIEW:
                    raise AssertionError(f"{qualified_name} suspended on something other than its review") from None
                held.payload["gate"] = bool(within_turn)     # opened by ``review_engine.open_review``; the gate's, or not
                held.payload[FRAMEWORK_CALL_KEY] = {"command": qualified_name, "params": params, "text": step_text}
                if within_turn:
                    return dspy.Prediction(suspended=True, clarification=asked.clarification_request)
                return self._awaiting_user_output(asked.clarification_request)
            finally:
                self.pop_active_workflow()
            self.append_turn_output(output)
            return output

    def _resume_framework_review(self, user_answer: str) -> fastworkflow.CommandOutput:
        """The reply to a review the framework's own command opened (``run_framework_command``): the approval store
        resolves it. An edit or an unclear reply shows the review again; a decline or an expiry ends it (the gate's: the
        turn runs nothing); an accept runs the command once more under the accepted record, whose output is its run, and
        then the gate's turn runs its accepted sub-tasks. No agent is resumed: none was suspended."""
        from fastworkflow.agent.workflow_agent import framework_call_scope
        from fastworkflow.review import review_engine

        held = self._waiting
        call, gate_review = dict(held.payload[FRAMEWORK_CALL_KEY]), self._gate_review_out()
        original_message = self._suspended_message()
        record = approval_binding.store_for(self._app_workflow).get(held.payload["record_id"])
        with framework_call_scope():
            resolution = approval_binding.resolve_reply(self, self._app_workflow, user_answer)
        if not resolution.done:
            self._ask_user_rounds.append({"reply": user_answer})
            return self._awaiting_user_output(resolution.text)
        self._note_agent_resume()
        self.complete_ask_user_entry(user_answer)
        if resolution.value is None:
            if gate_review:
                # Declined or expired: the gate's review ends, and nothing runs (fix-3rsq.plan-review.2.6).
                return self._end_subtask_review_unrun(record.state)
            self._reset_agent_suspension()
            output = fastworkflow.CommandOutput(
                command_response=fastworkflow.CommandResponse(response=resolution.text, success=False),
                command_name=call["command"])
            self.append_turn_output(output)
            return output
        # Accepted: the command runs once more, under the accepted record, and that run (review_proposal returning the
        # accepted proposal inside it) is the review's one output of the turn.
        self.push_active_workflow(self._app_workflow)
        try:
            with review_engine.approved_review(record.id):
                output = self._framework_command_output(call["command"], call["params"], call["text"])
        finally:
            self.pop_active_workflow()
        self.append_turn_output(output)
        if gate_review:
            # The gate's review was accepted: the turn runs its sub-tasks (fix-3rsq.plan-review.2.6).
            return self._settle_agent_result(self._turn_user_message or original_message,
                                             self._accept_subtask_review())
        self._reset_agent_suspension()
        return output

    def _put_review_record(self, record) -> None:
        """A review was opened on the approval store (``review_engine.open_review`` calls this): it is the turn's waiting
        record, pointing at the store's record (the store keeps it). ``gate`` is set by ``run_framework_command``
        when the sub-task gate of the turn opened it (its accept runs the turn's sub-tasks), not a stand-alone call."""
        self._put_record(waiting_module.Waiting(
            waiting_module.KIND_REVIEW, question=str(record.rendering or ""),
            payload={"record_id": record.id, waiting_module.SLOT_KEY: None, "gate": False,
                     "suspended_agent": bool(record.suspended_agent)}))

    def _archived_command_runs(self, *, from_step: Optional[int] = None,
                               to_step: Optional[int] = None) -> list[dict[str, Any]]:
        """The command runs archived for this turn, in run order (``offload_command_runs``);
        only steps ``from_step``..``to_step`` (inclusive) when given, filtered in SQL."""
        from fastworkflow.observation_offloading.state import (
            archive_for_path, observability_db_path, scope_for_host)

        return archive_for_path(observability_db_path(self)).command_runs(
            scope_for_host(self), from_step=from_step, to_step=to_step)

    def _workflow_command_names(self) -> list[str]:
        """The app workflow's command names a step may name: the routed commands and the framework's execution
        commands. Empty when the names cannot be read: the steps are then read with what is known."""
        if self._app_workflow is None:
            return []
        folderpath = self._app_workflow.folderpath
        names: list[str] = []
        try:
            routing = fastworkflow.RoutingRegistry.get_definition(folderpath)
            names += list(routing.routing_definition_map)
            # Framework execution commands (review_proposal) are not agent-visible, but a step may name them.
            names += [name for name, meta in routing.command_directory.map_command_2_metadata.items()
                      if meta.framework]
        except Exception:  # noqa: BLE001 - read the steps with what is known
            pass
        return names

    def _current_record(self) -> tuple[str, str]:
        """``(clause, context name)`` of the record the workflow is on now (``""`` at the root)."""
        from fastworkflow.core.context_identity import context_clause_for, context_identity

        active = self.get_active_workflow() or self._app_workflow
        if active is None:
            return "", ""
        return context_clause_for(active), context_identity(active)[0]

    def _run_subtasks_from(self, start: int):
        """Run sub-tasks start.. one after another; the combined answer, or a suspension.

        Each sub-task's ReAct steps continue numbering from the previous one so
        archive aliases stay unique across the turn. A run that hits the step cap
        is continued by a fresh executor, inserted as the next entry (see _hand_off).
        """
        tracing.enter_stage(self, tracing.SPAN_RUN)
        k = start
        # A while loop: a hand-off inserts an entry after the current one, so the end moves.
        while k < len(self._subtasks):
            self._subtask_index = k
            origin = self._origins[k]
            # A hand-off continuation keeps the stop/abort decision of the run before it.
            if k == 0 or self._origins[k - 1] != origin:
                self._enable_all_tools()
            query = self._subtasks[k]
            floors = getattr(self, "_evidence_floors", None)
            if not isinstance(floors, dict):
                floors = self._evidence_floors = {}
            floors.setdefault(origin, self._next_step)
            first = k == 0 or self._origins[k - 1] != origin
            outputs_before = len(self._turn_outputs)
            self._enter_run_part(origin)
            result = self._run_entry(k, origin, query, first=first, floor=floors[origin])
            if getattr(result, "suspended", None) is True:
                return result
            self._record_subtask_answer(result, self._typed_output_since(outputs_before))
            if getattr(result, "exhausted", None) is True and not self._hand_off(k):
                self._note_partial_read(origin)
            k += 1

        self._open_dropped_run_parts()
        combined = self._combined_answer()
        # Read now: the turn frame is gone by the time the answer is finalized.
        self._turn_parts_of_answer = (combined, self._answer_parts(combined))
        return dspy.Prediction(final_answer=combined, exhausted=self._subtask_exhausted)

    def _a_command_succeeded_since(self, start: int) -> bool:
        """Whether a command of the workflow (any name; not a core command of the framework, such as listing the
        commands, and not the router's own output) succeeded among the turn's outputs from *start* on (bd fix-eunu)."""
        from fastworkflow.agent.workflow_agent import core_command_names

        try:
            core = {name.rsplit("/", 1)[-1] for name in core_command_names()}
        except Exception:  # noqa: BLE001 - unread: every successful output counts
            core = set()
        core.add("wildcard")
        return any(output.command_response.success and str(output.command_name or "").rsplit("/", 1)[-1] not in core
                   for output in self._turn_outputs[start:])

    def _agent_ran_since(self, name: str, start: int, *, dispatched: Any = None) -> Optional[dict]:
        """The values of the first successful run of command *name* among the turn's outputs from *start* on (the
        agent's own run of a bound part's command), *dispatched* (code's own dispatch's output) left out; None when
        there is none."""
        return next((_parameters_dict(output.command_parameters) for output in self._turn_outputs[start:]
                     if output is not dispatched and output.command_name == name
                     and output.command_response.success), None)

    def _settle_binding_followups(self) -> None:
        """Fill ``agent_ran`` on the binding records of bound parts whose agent run waited for the user's yes (bd
        fix-71h4): the values of the agent's first successful run of the command since the part began. A record whose
        agent run has not happened yet stays pending (the turn may still be waiting). Never raises."""
        from fastworkflow.review import review_proposals

        pending = []
        for record, name, start in getattr(self, "_turn_binding_followups", None) or []:
            try:
                values = next((_parameters_dict(output.command_parameters) for output in self._turn_outputs[start:]
                               if output.command_name == name and output.command_response.success), None)
            except Exception:  # noqa: BLE001 - only a recorded fact; the turn's result stands without it
                values = None
            if values is None:
                pending.append((record, name, start))
            else:
                record["agent_ran"] = review_proposals.as_input_texts(values)
                # The agent's run happened after the yes: the deviation said it had not run the command.
                not_ran = _AGENT_DID_NOT_RUN_IT
                if isinstance(record.get("deviation"), str) and not_ran in record["deviation"]:
                    record["deviation"] = record["deviation"].replace(not_ran, _AGENT_RAN_IT)
        self._turn_binding_followups = pending

    def _bound_item(self, origin: int):
        """The reviewed sub-task (SubTask: goal, inputs, outcome, means) that origin *origin* runs, or None when the turn
        has no plan for it (a turn that was not split under a plan, or a fast-path turn)."""
        plan = self._turn_subtask_plan
        if plan is None or not 0 <= origin < len(plan.items):
            return None
        return plan.items[origin]

    def _running_part_item(self):
        """The plan item (SubTask) of the turn's part that is running now, or None when no part of a sub-task plan runs."""
        turn = self._turn_frame()
        if not 0 <= turn.subtask_index < len(turn.origins):
            return None
        return self._bound_item(turn.origins[turn.subtask_index])

    def _answers_by_number(self) -> dict[int, str]:
        """Each sub-task that has run, by its 1-based number, with the answer its run gave (the last of its runs).

        The hand-off's 'from sub-task N' inputs take these: the run's typed Output (JSON) when it produced one, else the
        text its run returned (the command's answer for a bound command, the agent's final answer otherwise)."""
        answers: dict[int, str] = {}
        typed = list(self._subtask_outputs)
        typed += [""] * (len(self._subtask_answers) - len(typed))
        for origin, answer, output in zip(self._origins, self._subtask_answers, typed):
            answers[origin + 1] = output or answer
        return answers

    def _typed_output_since(self, start: int) -> str:
        """The typed Output of the last successful command run since turn output *start*, as JSON; "" when none."""
        for command_output in reversed(self._turn_outputs[start:]):
            response = command_output.command_response
            if response.success and response.output is not None:
                dump = getattr(response.output, "model_dump_json", None)
                return dump() if callable(dump) else json.dumps(response.output, default=str)
        return ""

    def _run_entry(self, k: int, origin: int, query: str, *, first: bool, floor: int):
        """Run entry *k* of the turn: the bound means of its goal when the turn has a plan, else the agent as today.

        A plain means runs its command with its inputs (``_run_plain_means``), its first entry only, when it was drafted
        for it or no agent model is set; otherwise it and a from-scratch goal run the agent with the goal's text (its
        inputs and desired outcome in it); a plain means narrows the executor's listing to its command, and the plan of
        the run names that command, so the finish check holds the goal to it. Nothing here marks a goal complete: the
        finish check does (arch 19.0 inv. 3).
        """
        from fastworkflow.review import review_proposals

        if getattr(self, "_turn_stopped", False) or self._stop_now():
            # The turn was stopped (bd fix-sd2t): this part is not started, whatever it is bound to, and no model
            # plans it.
            return dspy.Prediction(final_answer=STOPPED_NOT_RUN, exhausted=False)
        item = self._bound_item(origin)
        if item is None:
            return self._call_agent_for_query(query, query, first_step=self._next_step,
                                              template_text=self._original_text(origin), evidence_floor=floor)
        resolved = review_proposals.resolve_inputs(item, self._answers_by_number())
        if resolved.missing:
            numbers = ", ".join(str(number) for number in resolved.missing)
            return dspy.Prediction(final_answer=f"This sub-task needs the output of sub-task {numbers}, which has not run.",
                                   exhausted=False)
        if first:
            query = review_proposals.run_text(item, resolved)
        else:
            query = self._continued_text(query, item, resolved)
        if first and item.means.kind == review_proposals.MEANS_PLAIN and (
                review_proposals.drafting_on() or self.no_agent_mode):
            return self._run_plain_means(item, query, origin, floor=floor)
        bound = item.means.name if item.means.kind == review_proposals.MEANS_PLAIN else None
        self._narrow_to = bound
        try:
            return self._call_agent_for_query(
                query, query, first_step=self._next_step, template_text=self._original_text(origin),
                evidence_floor=floor, bound_command=bound, shown_plan=self._shown_plan(item) if first else None)
        finally:
            self._narrow_to = None

    @staticmethod
    def _shown_plan(item) -> Optional[tuple[str, str]]:
        """The starting plan the review showed for *item* and who wrote it, as ``(plan text, plan_source)`` (bd fix-5puk):
        the user's (``user``) when they edited it, else the planner's (``review``). None when the step is not offered one
        (``review_proposals.starting_plan_offered``: bound, reading an earlier step, a joined item as drafted), was never
        planned for the review (no ``plan_key``: don't split runs at once), or the planner made none: the run plans it
        as before."""
        from fastworkflow.agent.workflow_agent import PLAN_SOURCE_REVIEW, PLAN_SOURCE_USER
        from fastworkflow.review import review_proposals

        if not review_proposals.starting_plan_offered(item) or not item.plan_key:
            return None
        text = review_proposals.starting_plan_text(item).strip()
        if not text:
            return None
        by = review_proposals.starting_plan_by(item)
        return text, PLAN_SOURCE_USER if by == "you" else PLAN_SOURCE_REVIEW

    @staticmethod
    def _continued_text(text: str, item, resolved) -> str:
        """A hand-off continuation's text with the sub-task's inputs and outcome in its first line."""
        from fastworkflow.review import review_proposals

        head, separator, tail = text.partition("\n")
        full = review_proposals.run_text(item, resolved)
        suffix = full[len(item.goal):]
        return f"{head}{suffix}{separator}{tail}" if suffix else text

    def _run_plain_means(self, item, query: str, origin: int, *, floor: int):
        """A sub-task bound to an execution command runs that command with its reviewed inputs (fix-48np.1 F1; one
        dispatch for both modes).

        Code runs it as the run's one step (``engine.bound_command_step.BoundCommandStep``, on the turn frame's agent
        loop: the agent's own command tool, so the CME parameter path and its validation, the approval gate, the
        look-up-only refusal and the repeat guard), going to the command's context first when code finds a no-value
        path. When it ran, its own response is the part's answer (with ``no_agent_mode.ran_note``), in both modes: no
        agent step and no model call. The agent writes no command text for it.

        When a required input is unbound (review_proposals.reviewed_values), the agent handles the sub-task as before
        (F2). When the CME refuses the values, the command fails, or code cannot run the step, the agent takes over
        with the refusal in its trajectory (F2); with no agent model the part ends as not run, carrying the command's
        own message. Either is recorded as a deviation (review_proposals.binding_record)."""
        from fastworkflow import ModuleType
        from fastworkflow.agent import run_listing
        from fastworkflow.engine import bound_command_step
        from fastworkflow.review import review_proposals

        name = item.means.name
        params_class = fastworkflow.RoutingRegistry.get_definition(self._app_workflow.folderpath).get_command_class(
            name, ModuleType.COMMAND_PARAMETERS_CLASS)
        required = [field for field, info in (params_class.model_fields.items() if params_class else ())
                    if info.is_required()]
        resolved = review_proposals.resolve_inputs(item, self._answers_by_number())
        with intent_loop.on_owner_record(self._app_workflow, name):   # a run-time draft checks on the record it runs on
            reviewed = review_proposals.reviewed_values(
                self._app_workflow, item, resolved, required, earlier=list(self._turn_subtask_plan.items[:origin]),
                answers=self._answers_by_number(), part=self._run_part_number(origin))
        self._narrow_to = name
        try:
            if reviewed.unbound and self.no_agent_mode:
                self._turn_subtask_bindings.append(review_proposals.binding_record(
                    origin + 1, item, reviewed, None,
                    f"unbound {', '.join(reviewed.unbound)}, not run: no agent model is set",
                    part=self._run_part_number(origin)))
                return self._not_run_part(
                    command=name, means=review_proposals.MEANS_PLAIN,
                    reason=f"its required value(s) {', '.join(reviewed.unbound)} are not given, and no agent model "
                           "is set to find them (LLM_AGENT)",
                    suggested_plan=no_agent_mode.numbered(
                        [f"Find the value(s) {', '.join(reviewed.unbound)} and run {name} with them."]))
            if reviewed.unbound:
                outputs_before = len(self._turn_outputs)
                result = self._call_agent_for_query(
                    query, query, first_step=self._next_step, template_text=self._original_text(origin),
                    evidence_floor=floor, bound_command=name)
                # Code did not run it (a required value is unbound): the deviation says what the agent then did, from
                # its own first successful run of the command (``agent_ran``), as for a dispatch that did not succeed
                # (bd fix-fp7d); a run still waiting for the user's yes is read by ``_settle_binding_followups``.
                agent_ran = self._agent_ran_since(name, outputs_before)
                record = review_proposals.binding_record(
                    origin + 1, item, reviewed, None,
                    f"unbound {', '.join(reviewed.unbound)}, "
                    f"{_AGENT_RAN_IT if agent_ran is not None else _AGENT_DID_NOT_RUN_IT}",
                    agent_ran=agent_ran, part=self._run_part_number(origin))
                self._turn_subtask_bindings.append(record)
                if agent_ran is None and getattr(result, "suspended", None) is True:
                    self._turn_binding_followups.append((record, name, outputs_before))
                return result
            plan_text = f"1. {bound_command_step.command_text(name, reviewed.values)}"
            outputs_before = len(self._turn_outputs)
            # What the command's own validators make of the reviewed values, worked out before the run changes any
            # state (no model call): a shown value that runs as their rewrite is recorded as one, not as a deviation.
            rewrites = review_proposals.validator_rewrites(self._app_workflow, item, reviewed.values)
            unwritable = bound_command_step.unwritable(reviewed.values)
            step = None if unwritable is not None else bound_command_step.BoundCommandStep(
                name, reviewed.values, workflow=lambda: self.get_active_workflow() or self._app_workflow,
                runs=lambda index: self._archived_command_runs(from_step=index, to_step=index),
                outputs=lambda: self._turn_outputs, outputs_start=outputs_before,
                checked_text=review_proposals.checked_text(item))

            if step is not None:
                # When code's dispatch does not succeed and the agent takes over, its steps read what code ran and what
                # it answered, with the values the user wrote or accepted apart from the ones the framework chose
                # (bd fix-0zlz); the finish check below keeps the plan and its refused-step rule (bd fix-ptmn).
                reviewed_turn = self._turn_subtask_review == "reviewed"

                def take_over(code_step, item=item, reviewed=reviewed):
                    provenance = review_proposals.value_provenance(
                        item, reviewed.values, reviewed=reviewed_turn, shown=reviewed.shown)
                    return bound_command_step.take_over_text(
                        item.goal, item.outcome, provenance, code_step.command, code_step.refusal or "",
                        reached_command=code_step.dispatched is not None)

                step.take_over = take_over

            def dispatch_facts():
                # Read when the agent finishes (bd fix-ptmn): code's own dispatch of step 1 was refused or failed
                # (what it answered), and the commands that ran successfully in this part since.
                if step is None or step.stop != "step 1 failed" or not step.refusal:
                    return {}, ()
                return {1: step.refusal}, [output.command_name for output in self._turn_outputs[outputs_before:]
                                           if output.command_response.success]

            # The plan the finish check holds the agent to, when it takes over after a refusal.
            self._initial_plan_text = plan_text
            self._attach_finish_check(floor, values=True, dispatch=dispatch_facts)
            agent = self._workflow_tool_agent
            listing = run_listing.bound_command_listing(self._app_workflow, name)

            def run_bound():
                agent.code_steps = step
                return agent(user_query=f"{query}\n\nExecute these next steps:\n{plan_text}",
                             available_commands=listing, first_step=self._next_step)

            result = self._call_agent_with_retry(run_bound, trace_input=plan_text)
            # What ran is read from code's own dispatch only (bd fix-noiw), never from the agent's later calls: the
            # command ran with the reviewed values (succeeded, or failed with its own message), or it never reached
            # the command (refused by the dispatch's checks, the approval gate or the policy, or not dispatched).
            ran, failed = _bound_dispatch_outcome(step.dispatched if step is not None else None,
                                                  has_input=params_class is not None)
            stop = (step.stop if step is not None else unwritable) or "not run"
            if self.no_agent_mode and getattr(result, "suspended", None) is not True:
                # No agent takes over: the part ran bound, or it ends as not run.
                self._turn_subtask_bindings.append(review_proposals.binding_record(
                    origin + 1, item, reviewed, ran,
                    None if ran is not None else f"code did not run it ({stop}), not run: no agent model is set",
                    rewrites=rewrites, failed=failed, part=self._run_part_number(origin)))
                if ran is None or failed is not None:
                    # The command's own refusal (``fastworkflow.Refused``) or failure text is the answer to "why": the `/`
                    # path shows it, so the not-run entry carries it too.
                    own = next((output.command_response.response for output in self._turn_outputs[outputs_before:]
                                if output.command_name == name and not output.command_response.success
                                and str(output.command_response.response or "").strip()), None)
                    why = f"{stop}: {str(own).strip()}" if own else stop
                    return self._not_run_part(
                        command=name, means=review_proposals.MEANS_PLAIN,
                        reason=f"code could not run it ({why}), and no agent model is set to take over (LLM_AGENT)",
                        suggested_plan=plan_text)
                if step is not None and step.own_answer is not None:
                    return dspy.Prediction(final_answer=step.own_answer, exhausted=False)
                text = next(output.command_response.response for output in self._turn_outputs[outputs_before:]
                            if output.command_name == name and output.command_response.success)
                # The part ran bound, so the answer says which command it ran (the client sees only the text).
                return dspy.Prediction(final_answer=no_agent_mode.ran_note(text, name), exhausted=False)
            # When code's run did not succeed, the agent took the part over: the values of its own first successful
            # run of the command are their own fact (``agent_ran``), never what the review's values ran as.
            agent_ran = None
            if ran is None or failed is not None:
                agent_ran = self._agent_ran_since(name, outputs_before,
                                                  dispatched=step.dispatched if step is not None else None)
            # The deviation says what the agent did with the command, from the same fact as ``agent_ran``: it ran it
            # successfully, or it did not (it did something else, or its run failed or was refused or is still waiting
            # for the user's yes; a later yes is read by ``_settle_binding_followups``, which rewrites the text).
            deviation = None if ran is not None else _code_did_not_run(stop, agent_ran_it=agent_ran is not None)
            if ran is None and getattr(agent, "_stopped_last_run", False):
                # The user's stop ended the run before the step: nobody ran it.
                deviation = "code did not run it: the turn was stopped at the user's request"
            record = review_proposals.binding_record(
                origin + 1, item, reviewed, ran, deviation, rewrites=rewrites, failed=failed, agent_ran=agent_ran,
                part=self._run_part_number(origin))
            self._turn_subtask_bindings.append(record)
            if agent_ran is None and (ran is None or failed is not None) and getattr(result, "suspended", None) is True:
                # The agent's own run of the command waits for the user's yes (bd fix-71h4: values the review did not
                # show are asked): its values are read when the turn ends (``_settle_binding_followups``).
                self._turn_binding_followups.append((record, name, outputs_before))
            # The command ran: its own response is the answer (the agent loop took no model step); else the agent's.
            if step is not None and step.own_answer is not None and step.finished:
                self._turn_code_answered.add(origin)
            if (step is not None and step.refusal is not None and not step.finished
                    and getattr(result, "suspended", None) is not True and not getattr(result, "exhausted", False)
                    and not getattr(agent, "_stopped_last_run", False)
                    and not self._a_command_succeeded_since(outputs_before)):
                # Code's dispatch did not succeed and no command succeeded after it in this part (bd fix-eunu): the
                # answer is code's (what ran, that it did not succeed, the command's message), never the agent's text,
                # which could only state facts no command output gave.
                reached = step.dispatched is not None
                self._turn_not_done[origin] = (f"{name} {'refused the call or failed' if reached else 'was refused'}"
                                               " and no command succeeded after it")
                self._turn_code_answered.add(origin)
                return dspy.Prediction(
                    final_answer=bound_command_step.not_done_answer(name, step.command, step.refusal,
                                                                    reached_command=reached),
                    exhausted=False)
            return result
        finally:
            self._narrow_to = None

    def _original_text(self, origin: int) -> str:
        """The sub-task text an origin was split out as (its first entry, before any hand-off)."""
        return self._subtasks[self._origins.index(origin)]

    def _note_partial_read(self, origin: int) -> None:
        """A part that ran out of steps with no continuation left ends its answer with a code-written note for each
        paged read of its commands that stopped with rows unread and a reported total (``no_agent_mode.step_limit_note``),
        so a count or "none found" in the answer is not taken for the whole list. A part that did not run out of
        steps, or a read with no total, adds nothing."""
        from fastworkflow.observation_offloading.facts import PAGING_PARAMETERS, page_read

        try:
            floor = (getattr(self, "_evidence_floors", None) or {}).get(origin, 0)
            runs = self._archived_command_runs(from_step=floor)
        except Exception as error:  # noqa: BLE001 - the note is additive, never a reason to fail the turn
            logger.debug(f"partial-read note skipped ({error})")
            return
        reads: dict[tuple[str, str], dict[str, Any]] = {}
        for run in runs:
            page = page_read(run, PAGING_PARAMETERS)
            if page is None:
                continue
            name, start, count, total = page
            rest = {key: value for key, value in (run.get("input") or {}).items() if key != name}
            read = reads.setdefault((run["command"], json.dumps(rest, sort_keys=True, default=str)),
                                    {"pages": {}, "rows": {}})
            read["pages"][start], read["total"] = count, total
            listed = next((v for v in run["output"].values() if isinstance(v, (list, tuple))), [])
            read["rows"][start] = list(listed)
        notes = []
        for (command, _), read in reads.items():
            rows_read = sum(read["pages"].values())
            if rows_read < read["total"]:
                rows = [row for _, page_rows in sorted(read["rows"].items()) for row in page_rows]
                notes.append(no_agent_mode.step_limit_note(command, {
                    "pages": len(read["pages"]), "rows_read": rows_read, "total": read["total"], "rows": rows}))
        if notes and self._subtask_answers:
            self._subtask_answers[-1] = f"{self._subtask_answers[-1]}\n\n" + "\n".join(notes)

    def _hand_off(self, k: int) -> bool:
        """Queue a fresh-executor continuation of sub-task k, which hit the step cap; False when none is left.

        The progress check reads the agent's current trajectory, so it runs before
        the next run replaces that trajectory. At most MAX_HANDOFFS continuations per sub-task.
        """
        turn = self._turn_frame()
        origin = turn.origins[k]
        if turn.origins.count(origin) > MAX_HANDOFFS:
            # No continuation left: the capped answer stands as partial and the turn is exhausted.
            turn.subtask_exhausted = True
            return False
        from fastworkflow.agent.workflow_agent import run_progress_check

        done = run_progress_check(self, "step_limit", done_only=True).strip()
        opened = _opened_part(getattr(turn.agent, "trajectory", None) or {})
        logger.info("sub-task %d hit the step limit; handing off to a fresh executor (hand-off %d)",
                    origin + 1, turn.origins.count(origin))
        turn.subtasks.insert(k + 1, (
            f"{self._original_text(origin)}\n\n"
            "Already done in this sub-task (do not repeat it; observation ids such as O12 can be looked up):\n"
            f"{done}"
            + (f"\n\n{opened}" if opened else "")))
        turn.origins.insert(k + 1, origin)
        # This capped run's answer is kept: _combined_answer joins it with the continuation's.
        return True

    def _combined_answer(self) -> str:
        """Answers grouped under their original sub-task; a single-origin turn is its answers with no heading.

        A sub-task that was handed off has one answer per run, kept in order and labelled as parts.
        """
        answers: dict[int, list[str]] = {}
        for origin, answer in zip(self._origins, self._subtask_answers):
            if answer:
                answers.setdefault(origin, []).append(answer)
        joined = {origin: _join_parts(parts) for origin, parts in answers.items()}
        if len(joined) == 1:
            body = next(iter(joined.values()))
        else:
            body = "\n\n".join(
                f"### {origin + 1}. {_heading_title(self._original_text(origin))}\n{text}"
                for origin, text in joined.items()
            )
        return body

    def _answer_parts(self, answer: str) -> list[dict[str, Any]]:
        """The parts of a split turn as data, beside the combined answer text (which they never change).

        One entry per sub-task in order, the answered ones and the ones that gave no answer (those have no heading):
        ``number`` (1-based, the answer's ``### N.`` number and ``CommandOutput.sub_task``), ``text`` (the sub-task's
        request, uncut), ``title`` (the heading's text), ``answered``, and ``start``/``end``, the offsets (in characters) of the
        part's answer in *answer*, the text after its heading; ``None`` for a part with no answer; and, only for a part
        continued after a step-cap hand-off, ``runs``: ``{index, of, start, end}`` for each run's answer, the text after
        its ``Part i of n:`` label (same offsets). Offsets rather than
        the answers, so a long answer is not stored twice (an artifact over the store's inline limit is offloaded).

        ``[]`` for a turn of fewer than two sub-tasks, and when *answer* is not the combined text these parts were
        read from (it was cleaned or replaced since): the offsets would point at the wrong text."""
        origins = list(dict.fromkeys(self._origins))
        if len(origins) < 2:
            return []
        answers: dict[int, list[str]] = {}
        for origin, part in zip(self._origins, self._subtask_answers):
            if part:
                answers.setdefault(origin, []).append(part)
        joined = {origin: _join_parts(texts) for origin, texts in answers.items()}
        if self._combined_answer() != answer:
            return []
        spans: dict[int, tuple[int, int]] = {}
        if len(joined) == 1:
            origin, text = next(iter(joined.items()))
            spans[origin] = (0, len(text))
        else:
            position = 0
            for origin, text in joined.items():
                position += len(f"### {origin + 1}. {_heading_title(self._original_text(origin))}\n")
                spans[origin] = (position, position + len(text))
                position += len(text) + 2
        not_run_numbers = {stop.get("sub_task") for stop in self._turn_not_run if isinstance(stop, dict)}
        entries = []
        for origin in origins:
            entry = {"number": origin + 1, "text": self._original_text(origin),
                     "title": _heading_title(self._original_text(origin)), "answered": origin in spans,
                     "start": spans[origin][0] if origin in spans else None,
                     "end": spans[origin][1] if origin in spans else None}
            if origin + 1 in not_run_numbers:
                # No-agent mode: the text under this part's heading is the code-written explanation of a stop
                # (``fw_not_run``), not an answer a command produced. ``answered`` still means "has text".
                entry["not_run"] = True
            if origin in spans and (runs := _part_runs(answers[origin])):
                # A part continued after a step-cap hand-off: where each run's answer is, beside the "Part i of n:"
                # labels in its text. Absent for a part that was not continued.
                entry["runs"] = [{**run, "start": run["start"] + spans[origin][0], "end": run["end"] + spans[origin][0]}
                                 for run in runs]
            entries.append(entry)
        return entries

    def _tag_turn_parts(self, answer: str) -> None:
        """Carry the parts of a split turn (``_answer_parts``) to the client: in the artifacts of the turn's last command
        output, the entry ``TurnOutput.command_outputs`` ends with (as ``_describe_pending_prompt`` tags a prompt's
        entry). The final answer's own response is not in ``command_outputs``, and ``TurnOutput`` gains no field. The answer
        text is untouched. Best effort: a turn with no command output carries nothing, and a client reads the headings."""
        try:
            recorded = getattr(self, "_turn_parts_of_answer", None)
            if self._turn_outputs and recorded is not None and recorded[0] == answer and recorded[1]:
                self._turn_outputs[-1].command_response.artifacts[TURN_PARTS_ARTIFACT] = recorded[1]
        except Exception as exc:  # noqa: BLE001 - never raises into the turn
            logger.debug(f"turn parts not recorded: {type(exc).__name__}: {exc}")

    def _tag_not_run(self) -> None:
        """Carry the turn's stops (no-agent mode: a part not run here) to the client:
        the list ``fw_not_run`` in the artifacts of the turn's last command output, as ``_tag_turn_parts`` does for
        the parts. A turn that ran no command has none, so a command output of its own carries them. Best effort."""
        entries = list(self._turn_not_run)
        if not entries:
            return
        try:
            if not self._turn_outputs:
                self.append_turn_output(fastworkflow.CommandOutput(
                    command_response=fastworkflow.CommandResponse(
                        response="\n".join(no_agent_mode.explanation(entry) for entry in entries)),
                    command_name=entries[0].get("command") or "",
                    workflow_name=self._app_workflow.folderpath.split("/")[-1] if self._app_workflow else "",
                    # Plumbing, not a result: the chat page leaves it out of its cards and results panel.
                    framework=True,
                ))
            self._turn_outputs[-1].command_response.artifacts[NOT_RUN_ARTIFACT] = entries
        except Exception as exc:  # noqa: BLE001 - never raises into the turn
            logger.warning(f"turn stops not recorded: {type(exc).__name__}: {exc}")

    def _record_subtask_answer(self, result, typed: str = "") -> None:
        turn = self._turn_frame()
        self._note_run_part(turn.origins[turn.subtask_index] if 0 <= turn.subtask_index < len(turn.origins) else 0,
                            result)
        outputs = self._subtask_outputs
        # Padded first: a blob written before the typed outputs were kept has answers and no outputs.
        outputs.extend([""] * (len(self._subtask_answers) - len(outputs)))
        self._subtask_answers.append(result.final_answer)
        outputs.append(typed)
        trajectory = getattr(self._workflow_tool_agent, "trajectory", None) or {}
        steps = [int(key.rsplit("_", 1)[1]) for key in trajectory
                 if key.rsplit("_", 1)[-1].isdigit()]
        if steps:
            self._next_step = max(self._next_step, max(steps) + 1)

    def _call_agent_resume(self, observation: str, *, completes_step: bool = False):
        """Resume the turn agent's suspended run with *observation*. *completes_step*: the observation is the run of the
        command the step waited on (an approved command), not a user's answer (``fastWorkflowReAct.resume``)."""
        def resume():
            # A plain answer is resumed as it always was; the flag is passed only for an approved run.
            if completes_step:
                return self._workflow_tool_agent.resume(observation, completes_step=True)
            return self._workflow_tool_agent.resume(observation)

        return self._call_agent_with_retry(resume, trace_input=observation, resumed=True)

    def _awaiting_user_output(self, clarification: str) -> fastworkflow.CommandOutput:
        command_response = fastworkflow.CommandResponse(response=clarification)
        command_response.artifacts["awaiting_user"] = True
        command_output = fastworkflow.CommandOutput(
            command_response=command_response
        )
        if self._app_workflow:
            command_output.workflow_name = self._app_workflow.folderpath.split("/")[-1]
        self._maybe_enqueue_output(command_output)
        self._maybe_enqueue_trace_sentinel()
        return command_output

    def _finalize_agent_output(
        self, original_message: str, agent_result
    ) -> fastworkflow.CommandOutput:
        result_text = (
            agent_result.final_answer
            if hasattr(agent_result, "final_answer")
            else str(agent_result)
        )
        if "[[" in result_text:
            # A DSPy field marker ("[[ ## completed ## ]]") a reply carried into its text.
            from fastworkflow.utils.answer_text import clean_answer
            result_text = clean_answer(result_text)

        command_response = fastworkflow.CommandResponse(response=result_text)

        # The answer stage (bd fix-qjne.34 step 7): the turn's answer is written and the conversation summarized under
        # fw.answer (the run before it closes), so the summary's model call is the answer's, not the turn's.
        tracing.enter_stage(self, tracing.SPAN_ANSWER)
        # The text the turn's parts were read from (``_tag_turn_parts`` compares with it); a stopped turn's answer
        # goes on after it, so the parts' offsets stay right.
        parts_text = result_text
        stopped = getattr(self, "_turn_stopped", False)
        if stopped:
            # A stopped turn (bd fix-sd2t): what ran is listed once for the whole turn, and the same text is the
            # conversation summary, so nothing asks a model after the stop.
            block = self._commands_run_block()
            if block:
                result_text = f"{result_text}\n\n{block}"
                command_response.response = result_text
            conversation_summary, traces = self._record_stopped_turn(
                original_message, self._action_log, result_text, block)
        else:
            conversation_summary, traces = self.summarize_and_record_turn(
                original_message, self._action_log, result_text
            )
        self._turn_answer_facts = {
            "written_by": "code" if (self.no_agent_mode or stopped or self._answered_by_code_alone())
            else "agent",
            "chars": len(result_text),
            "summary_failed": "summary_fallback_error_type" in (traces or ""),
        }
        if self._action_log:
            command_response.artifacts["conversation_summary"] = conversation_summary

        # Topic 5: the synthesized agent answer carries only its own artifacts (e.g.
        # conversation_summary), so structured outputs from tool calls during the turn
        # would be dropped on the user-facing path. Merge every artifact-bearing turn
        # response into this single CommandResponse.artifacts dict; on key collision,
        # suffix the incoming key with "_<increment>" (1, 2, ...). The framework does
        # not interpret artifact keys — clients read whatever they need.
        # An ask_user entry's prompt-description keys (_describe_pending_prompt) describe its own, now
        # answered, prompt: they are withheld from the answer. Any other artifact still flows.
        if artifact_responses := fastworkflow.core.turn.collect_artifact_responses(
            [self._without_prompt_description(o) for o in self._turn_outputs]
        ):
            fastworkflow.core.turn.merge_artifact_responses_into(
                command_response, artifact_responses
            )
        self._tag_turn_parts(parts_text)
        self._tag_not_run()

        command_output = fastworkflow.CommandOutput(
            command_response=command_response
        )
        if self._app_workflow:
            command_output.workflow_name = self._app_workflow.folderpath.split("/")[-1]

        self._maybe_enqueue_output(command_output)
        self._maybe_enqueue_trace_sentinel()

        return command_output

    def _process_agent_message(self, message: str) -> fastworkflow.CommandOutput:
        self._ensure_agent_initialized()

        # Insights-distillation mode (CLI / Topology A only): run the teacher/student
        # comparison, which drives its own agent passes and returns the student's
        # CommandOutput. Guarded on user_message_queue so it can never run over a
        # Topology-B suspended trajectory.
        if self._generate_insights and self.user_message_queue is not None:
            from fastworkflow.evaluation.distillation import distill_message
            result = distill_message(self, message)
            self._distillation_insights_count += result.insights_extracted
            self._maybe_enqueue_output(result.command_output)
            self._maybe_enqueue_trace_sentinel()
            return result.command_output

        agent_result = self._run_agent(message)
        return self._settle_agent_result(message, agent_result)

    def _settle_agent_result(self, message: str, agent_result) -> fastworkflow.CommandOutput:
        """The turn's output for one agent run: its suspension (the turn awaits the user), or its answer."""
        self._turn_agent_result = agent_result
        if getattr(agent_result, "suspended", None) is True:
            self._ask_agent_question(agent_result.clarification, message)
            self._note_agent_suspension(agent_result.clarification)
            return self._awaiting_user_output(agent_result.clarification)
        self._reset_agent_suspension()
        return self._finalize_agent_output(message, agent_result)

    def _approval_state_payload(self) -> Optional[dict]:
        store = approval_binding.store_for(self._app_workflow)
        if store is None or not store.records and not store.turn_seq:
            return None
        return store.to_state()

    def _note_approval_inbound(self, surface, token: Optional[str], unattended: bool) -> None:
        """Record the surface, token and turn kind the approval gate reads for this message."""
        store = approval_binding.store_for(self._app_workflow)
        if store is None:
            return
        store.surface = surface or approval_binding.CHANNEL_SURFACE
        store.inbound_token = token
        store.channel = str(self._channel_id or "")
        store.task = str(self._session_key or self._channel_id or "")

    def _resume_approval_direct(self, message: str) -> fastworkflow.CommandOutput:
        """The reply to an approval raised outside the agent's loop (an MCP tool call), or a
        /cancel_pending for a suspended one: the record resolves here, and its outcome is this
        turn's output."""
        held = self._waiting
        was_suspended = held is not None and held.suspended_agent
        resolution = approval_binding.resolve_reply(self, self._app_workflow, message)
        if not resolution.done:
            # A reply that was not understood: the question is asked again, and the next message answers it.
            if held is not None and held.store_backed:
                held.payload[waiting_module.ASKED_AGAIN] = True
            asked_again = self._awaiting_user_output(resolution.text)
            if not was_suspended:
                # A question raised outside the agent's loop (a "/" command) has no ask_user entry to carry its description:
                # the re-ask is an output of the turn like the first ask was, so it is tagged like it (``question_kind``,
                # ``approval``).
                self.append_turn_output(asked_again)
            return asked_again
        # A user-typed "/" command that was held for this approval left its assistant-mode flag set (the
        # held branch of invoke_command returns before it clears it). The approval is answered: the next
        # plain message belongs to the agent again.
        self.end_round()
        if was_suspended:
            self._reset_agent_suspension()
        output = resolution.output
        if output is None:
            output = fastworkflow.CommandOutput(
                command_response=fastworkflow.CommandResponse(response=resolution.text))
        self.append_turn_output(output)
        return output

    def _approval_text_output(self, text: str) -> fastworkflow.CommandOutput:
        """A plain text output for the user's approval management messages (never agent-visible)."""
        output = fastworkflow.CommandOutput(command_response=fastworkflow.CommandResponse(response=text))
        if self._app_workflow is not None:
            output.workflow_name = self._app_workflow.folderpath.split("/")[-1]
        self.append_turn_output(output)
        return output

    def cancel_pending_approvals(self) -> int:
        """Invalidate every awaiting approval on this session (session end, eviction, /cancel_pending).

        A suspended approval also abandons the agent's suspended tool call, so a later message is
        never taken as its answer. Returns how many records were cancelled.
        """
        if self._app_workflow is None:
            return 0
        held, suspended = self._waiting, self._awaiting_user
        cancelled = approval_binding.cancel_all(self, self._app_workflow, reason="cancelled")
        if cancelled:
            # A held "/" approval was dropped: its assistant-mode flag goes with it (see _resume_approval_direct).
            self.end_round()
        if held is not None and held.suspended_agent and suspended:
            self._reset_agent_suspension()
        return cancelled

    def _hold_resumed_approval_run(self, output: fastworkflow.CommandOutput) -> None:
        """Hold the run an approval reply executed under the step it suspended (fix-3rsq.approval-finish-check).

        The approved call runs through approval_binding._execute_stored (perform_action), not the
        agent's execute path, so nothing holds its run for the step's archive row. Without that row
        the finish check reads the step as not run and sends the agent back to run it again. The
        step is the suspended agent's in-flight execute step (the turn's agent). Never raises.
        """
        from fastworkflow.agent.workflow_agent import _held_context, _hold_command_run

        try:
            agent = self._workflow_tool_agent
            alias = current_execute_alias(agent)
            if alias is None:
                return
            clause, name = _held_context(self, output, *self._current_record())
            _hold_command_run(self, output, clause, name, alias=alias)
        except Exception:  # noqa: BLE001 - holding a record must not fail the approved command
            logger.debug("could not hold the approved run for its archive row", exc_info=True)

    def _resume_agent_message(self, user_answer: str) -> fastworkflow.CommandOutput:
        self._ensure_agent_initialized()
        self._arm_stop()
        held = self._waiting
        reader = held.reader if held is not None else waiting_module.READER_AGENT      # the kind table (``waiting.step``)
        if reader == waiting_module.READER_RESOLUTION:
            return self._resume_plan_resolution(user_answer)
        if held is not None and held.kind == waiting_module.KIND_REVIEW and held.payload.get(FRAMEWORK_CALL_KEY):
            # A review the framework's own command opened (the sub-task gate's): no agent is suspended on it.
            return self._resume_framework_review(user_answer)
        # Catch awaiting_user/_suspended desync before any LLM work: resume()
        # consumes _suspended at entry, so a second request (or a restore that
        # lost the react blob) must not become a bare 500.
        agent = self._workflow_tool_agent
        if agent is None or agent.export_suspended() is None:
            raise NoSuspendedAgentStateError(
                "No suspended ReAct state to resume"
            )
        # What the reply is about, read before it changes anything: the turn's message, the question and the store's
        # record (a reply that ends it ends the turn's record with it).
        original_message, question = self._suspended_message(), held.question if held else ""
        awaiting = (approval_binding.store_for(self._app_workflow).get(held.payload["record_id"])
                    if reader == waiting_module.READER_APPROVAL else None)
        approval_resumed = awaiting is not None
        if approval_resumed:
            # The suspended tool call is an approval (ADR-EXP-025): the reply resolves it, and
            # the resolution is the observation. Nothing else reads the reply.
            context_before = getattr(self.get_active_workflow() or self._app_workflow, "_current_command_context", None)
            resolution = approval_binding.resolve_reply(self, self._app_workflow, user_answer)
            if not resolution.done:
                self._ask_user_rounds.append({"reply": user_answer})
                return self._awaiting_user_output(resolution.text)
            self._note_agent_resume()
            self.complete_ask_user_entry(user_answer)
            observation = resolution.text
            if resolution.output is not None:
                self.append_turn_output(resolution.output)
            if resolution.ran:
                # The approved command ran: the step's observation, action-log record, policy memory, repeat-guard
                # memory and held run are those of any command the agent runs (bd fix-75nj), through the same code.
                from fastworkflow.agent.workflow_agent import settle_approved_run

                observation = settle_approved_run(self, resolution.output, fallback_command=awaiting.raw_command,
                                                  context_before=context_before)
            elif resolution.output is not None:
                self._hold_resumed_approval_run(resolution.output)
            # The agent's step budget is NOT restarted (bd fix-75nj): the step that waited for the approval counts as
            # one finished step (``fastWorkflowReAct.resume``), so a run that keeps calling approved commands still ends
            # at its max_iters. (An ask_user answer below restarts it, as the ask_user tool does.)
        else:
            self._note_agent_resume()

            from fastworkflow.agent.workflow_agent import _post_ask_user_response

            self._workflow_tool_agent.iteration_counter = -1
            observation = _post_ask_user_response(question, user_answer, self)
        # An approval's observation is the approved command's own run: the step completes as one
        # that returned normally, so its completion hook archives the run held above.
        agent_result = self._call_agent_resume(observation, completes_step=approval_resumed)
        if self._subtasks and getattr(agent_result, "suspended", None) is not True:
            self._record_subtask_answer(agent_result)
            if getattr(agent_result, "exhausted", None) is True:
                self._hand_off(self._subtask_index)
            agent_result = self._run_subtasks_from(self._subtask_index + 1)
        self._turn_agent_result = agent_result
        if getattr(agent_result, "suspended", None) is True:
            self._ask_agent_question(agent_result.clarification, original_message)
            self._note_agent_suspension(agent_result.clarification)
            return self._awaiting_user_output(agent_result.clarification)

        self._reset_agent_suspension()
        return self._finalize_agent_output(original_message, agent_result)

    # ------------------------------------------------------------------
    # Shared capture for the direct action's fw.command span
    # ------------------------------------------------------------------
    #
    # _process_action opens fw.command (a direct action dispatches through no other span) and owes §12.1.1's shared
    # capture. Everything below is additive recording: no fastWorkflow control flow reads a recorded context type or a
    # consequence class, which arch §17.3 requires. The projection itself is `tracing`'s, written once for every
    # site that records a dispatch (a step's dispatch in workflow_agent.py too); these methods supply the app-workflow
    # fallback that the free functions cannot know about.

    def _context_before(
        self, span, workflow: Optional[fastworkflow.Workflow] = None
    ) -> Optional[str]:
        """The active context type before a command runs, or None.

        Gated on a span having actually opened, matching the existing
        attribute-prep rule at this seam: with observability off this must cost
        nothing.
        """
        return tracing.context_before(span, workflow or self._app_workflow)

    def _capture_attributes(
        self,
        span,
        command_output: fastworkflow.CommandOutput,
        context_before: Optional[str],
        workflow: Optional[fastworkflow.Workflow] = None,
        command_name: Optional[str] = None,
    ) -> dict:
        """Call-id, context type before/after and consequence for one command.

        The call id is read off the CommandOutput rather than minted here: the
        dispatcher that ran the command already stamped it, and minting a second
        one would produce two ids for one execution and join neither.

        ``command_name`` overrides what the CommandOutput reports, because on the
        direct-action path it reports nothing: ``CommandExecutor.perform_action``
        stamps ``workflow_name`` and ``context`` on its result but never
        ``command_name``, so a direct action's outcome carries "" and the
        consequence lookup would find no declaration for any command. The Action
        names what was dispatched, and that is the authoritative identity for
        that path. Passed in rather than fixed on the CommandOutput because
        writing it there would change a public shape, which this slice may not
        do — the empty ``command_name`` on direct-action outcomes is a separate
        defect.
        """
        return tracing.capture_attributes(
            span,
            command_output,
            context_before,
            workflow or self._app_workflow,
            command_name=command_name,
        )

    # ------------------------------------------------------------------
    # Deterministic / assistant mode
    # ------------------------------------------------------------------

    @staticmethod
    def _failed_output_of_raising_command(exc: BaseException) -> Optional[fastworkflow.CommandOutput]:
        """The failed output of a command whose own code raised on the "/" path, or None when *exc* is not that (a control
        signal, an error of the framework itself). Its message names the command and the error, with ``error_type`` and
        ``error_message``; the
        traceback is logged, never put in the message. The turn is COMPLETED; this part's output says it failed."""
        if not isinstance(exc, Exception) or not getattr(exc, "_fw_raised_by_command", False):
            return None
        command_name = getattr(exc, "_fw_command_name", None) or "the command"
        logger.error("command %r raised %s: %s; the turn goes on with the command's failed output",
                     command_name, type(exc).__name__, exc, exc_info=exc)
        output = fastworkflow.CommandOutput(
            command_response=fastworkflow.CommandResponse(
                response=f"Execution error in {command_name}: {exc!r}"[:500], success=False,
                artifacts={"error_type": type(exc).__name__, "error_message": str(exc)[:1000],
                           "traceback": "".join(traceback.format_exception(exc))[:4000]}),
            command_name=command_name)
        output.workflow_name = getattr(exc, "_fw_workflow_name", None) or ""
        output.context = getattr(exc, "_fw_context", None) or ""
        return output

    def _open_direct_resolve(self) -> None:
        """The direct ("/") path has one part (bd fix-qjne.34): the CME's decisions are written under fw.resolve >
        fw.resolve.part 1 (``tracing.direct_part_id``), and its command spans keep their parents (not pushed)."""
        tracing.enter_stage(self, tracing.SPAN_RESOLVE, push=False)
        tracing.open_direct_part(self, tracing.SPAN_RESOLVE_PART)

    def _open_direct_run(self, command_name: str) -> None:
        """A direct action's run: ``fw.run > fw.run.part`` 1, its command named by the caller (not pushed: the
        command's span names the part as its parent, ``tracing.direct_part_id``)."""
        tracing.enter_stage(self, tracing.SPAN_RUN, push=False)
        tracing.open_direct_part(self, tracing.SPAN_RUN_PART)
        tracing.note_part(self, tracing.SPAN_RUN_PART, 1, direct=True, decided_by="caller", command=command_name)

    def _process_message(self, message: str) -> fastworkflow.CommandOutput:
        if self._command_trace_queue is not None:
            self._command_trace_queue.put(
                fastworkflow.CommandTraceEvent(
                    direction=fastworkflow.CommandTraceEventDirection.AGENT_TO_WORKFLOW,
                    raw_command=message,
                    command_name=None,
                    parameters=None,
                    response_text=None,
                    success=None,
                    timestamp_ms=int(time.time() * 1000),
                    turn_key=self._turn_key,
                )
            )

        # The direct path's stages (bd fix-qjne.34): its one part is resolved under fw.resolve, and its command runs under
        # fw.run (``tracing.enter_direct_run``, where the CME hands the bound command over). The command's own span
        # (fw.command, ``CommandExecutor.invoke_command``) is the dispatch's record; this path opens none of its own.
        self._open_direct_resolve()

        invoke_started_at = datetime.now(timezone.utc)
        try:
            command_output = self._CommandExecutor.invoke_command(self, message)
        except BaseException as exc:
            if (failed := self._failed_output_of_raising_command(exc)) is not None:
                # One success rule (both paths): a turn that ran to its end is COMPLETED, and the part's own output says
                # it failed. The traceback went to the log and the dispatch span (``command_executor.invoke_command``).
                command_output = failed
                self.end_round()
            else:
                raise
        command_output.started_at = invoke_started_at
        command_output.duration_ms = int(
            (datetime.now(timezone.utc) - invoke_started_at).total_seconds() * 1000
        )
        self.append_turn_output(command_output)

        response_text = command_output.command_response.response or ""

        params = command_output.command_parameters or {}
        if hasattr(params, "model_dump"):
            params_dict = params.model_dump()
        elif hasattr(params, "dict"):
            params_dict = params.dict()
        else:
            params_dict = params

        if self._command_trace_queue is not None:
            self._command_trace_queue.put(
                fastworkflow.CommandTraceEvent(
                    direction=fastworkflow.CommandTraceEventDirection.WORKFLOW_TO_AGENT,
                    raw_command=None,
                    command_name=command_output.command_name or "",
                    parameters=params_dict,
                    response_text=response_text,
                    success=bool(command_output.success),
                    timestamp_ms=int(time.time() * 1000),
                    turn_key=self._turn_key,
                )
            )

        record = {
            "command": message,
            "command_name": command_output.command_name or "",
            "parameters": params_dict,
            "response": response_text,
        }

        # "conversation summary" has to identify the turn on its own: it is the
        # only field generate_topic_and_summary and get_conversation_summaries
        # read, and _refine_user_query feeds the last 5 of them to the LLM that
        # refines the next query. The user-visible message leads, matching the
        # agent path, so history reads the same whichever mode produced a turn;
        # on the '/'-prefixed path it is also '/<command_name> <args>', so it
        # names the command and keeps the arguments the resolved command_name
        # would drop. Each part is sliced before joining and newlines are
        # collapsed (the refine prompt is one "key: value" line per field), so
        # the field stays under ~400 chars and never materializes a large
        # command or response. parameters are deliberately absent -- they carry
        # the request payload, which stays in conversation_traces below.
        self.append_conversation_turn(
            " ".join(f"{message[:200]} -> {response_text[:200]}".split()),
            json.dumps(record),
        )

        self._maybe_enqueue_output(command_output)
        self._maybe_enqueue_trace_sentinel()

        return command_output

    def _process_action(self, action: fastworkflow.Action) -> fastworkflow.CommandOutput:
        workflow = self.get_active_workflow() or self._app_workflow

        params = action.parameters or {}
        if hasattr(params, "model_dump"):
            params_dict = params.model_dump()
        elif hasattr(params, "dict"):
            params_dict = params.dict()
        else:
            params_dict = params

        raw_command = f"{action.command_name} {json.dumps(params_dict)}"
        if self._command_trace_queue is not None:
            self._command_trace_queue.put(
                fastworkflow.CommandTraceEvent(
                    direction=fastworkflow.CommandTraceEventDirection.AGENT_TO_WORKFLOW,
                    raw_command=raw_command,
                    command_name=None,
                    parameters=None,
                    response_text=None,
                    success=None,
                    timestamp_ms=int(time.time() * 1000),
                    turn_key=self._turn_key,
                )
            )

        # A direct action (an MCP tool call, a client's action) has no resolution: the caller named the command, so the
        # turn is ``fw.run > fw.run.part`` (``decided_by`` caller) with the command's span under it (bd fix-qjne.34).
        # Outside the trace-queue guard [R28]. CommandExecutor.perform_action opens no span of its own, so this is where
        # §12.1.1's shared capture lands for this row of the matrix.
        self._open_direct_run(action.command_name)
        span = tracing.start_span(
            self,
            tracing.SPAN_COMMAND,
            kind=tracing.KIND_TOOL,
            command_name=action.command_name,
            parent_span_id=tracing.direct_part_id(self),
            attributes={"raw_command": raw_command, "parameters": params_dict, tracing.ATTR_PARENT_CALL_ID: None,
                        tracing.ATTR_CHILD_CALLS: [], "resolved_by": "caller", "parameters_read_by": "caller",
                        "parameters_valid": None},
        )
        context_before = self._context_before(span, workflow)

        action_started_at = datetime.now(timezone.utc)
        siblings = tracing.SiblingLedger()
        noted: dict = {}
        try:
            # The command's calls through call_response_generator are counted on its span (bd fix-9mb7).
            # perform_action notes ``parameters_valid`` where the caller's values pass validation (bd fix-w2h4).
            with tracing.sibling_scope(span is not None) as siblings, \
                    tracing.facts_for(tracing.SPAN_COMMAND) as noted:
                command_output = self._CommandExecutor.perform_action(workflow, action)
        except BaseException as exc:
            # One arm, not two: a separate `except CommandCancelledError` left
            # AskUserSuspend — the other control signal — falling through to the
            # BaseException arm below and closing as STATUS_ERROR. fix-ajv.19.
            tracing.end_span(
                self,
                span,
                status=tracing.status_for_dispatch_exception(exc),
                attributes={"error_type": type(exc).__name__,
                            **({} if tracing.is_control_signal(exc) else {"success": False}),
                            # whether the caller's values passed validation before the call raised (bd fix-w2h4)
                            "parameters_valid": bool(noted.get("parameters_valid")),
                            **tracing.sibling_attributes(siblings)},
            )
            raise
        command_output.started_at = action_started_at
        command_output.duration_ms = int(
            (datetime.now(timezone.utc) - action_started_at).total_seconds() * 1000
        )
        self.append_turn_output(command_output)

        response_text = command_output.command_response.response or ""

        tracing.end_span(
            self,
            span,
            status=(
                tracing.STATUS_OK if command_output.success else tracing.STATUS_ERROR
            ),
            command_name=command_output.command_name or None,
            context=command_output.context or None,
            attributes={
                "response_text": response_text,
                "success": bool(command_output.success),
                # perform_action validated the caller's values before it ran the command (bd fix-w2h4)
                "parameters_valid": True,
                **tracing.sibling_attributes(siblings),
                **self._capture_attributes(
                    span,
                    command_output,
                    context_before,
                    workflow,
                    command_name=action.command_name,
                ),
            },
        )
        record_execution(
            self._execution_recorder,
            command_call_id=command_output.command_call_id,
            parent_call_id=None,
            span_id=span.span_id if span is not None else None,
        )

        if self._command_trace_queue is not None:
            self._command_trace_queue.put(
                fastworkflow.CommandTraceEvent(
                    direction=fastworkflow.CommandTraceEventDirection.WORKFLOW_TO_AGENT,
                    raw_command=None,
                    command_name=command_output.command_name,
                    parameters=params_dict,
                    response_text=response_text,
                    success=bool(command_output.success),
                    timestamp_ms=int(time.time() * 1000),
                    turn_key=self._turn_key,
                )
            )

        record = {
            "command": "process_action",
            "command_name": action.command_name,
            "parameters": params_dict,
            "response": response_text,
        }

        # Same bound and one-line normalization as the deterministic path in
        # _process_message, for the same consumers. A direct action carries no
        # user text, so the command name is the only identity available; it is
        # sliced too, so the bound holds without relying on the caller sending a
        # short name. parameters stay out for the same reason as above.
        self.append_conversation_turn(
            " ".join(
                f"{action.command_name[:200]} -> {response_text[:200]}".split()
            ),
            json.dumps(record),
        )

        self._maybe_enqueue_output(command_output)
        self._maybe_enqueue_trace_sentinel()

        return command_output

    @staticmethod
    def _conversation_context(conversation_history: dspy.History) -> str:
        """The last five turns' summaries, one ``key: value`` line each; "" with no earlier turn."""
        messages = []
        for conv_dict in conversation_history.messages[-5:]:
            messages.extend(
                f"{k}: {v}"
                for k, v in conv_dict.items()
                if k != "conversation_traces"
            )
        return "\n".join(messages)

    def _refine_user_query(
        self, user_query: str, conversation_history: dspy.History
    ) -> str:
        if not conversation_history.messages:
            return user_query
        context = self._conversation_context(conversation_history)
        return f"{context}\nnew_user_query: {user_query}" if context else f"new_user_query: {user_query}"

    def _extract_conversation_summary(
        self,
        user_query: str,
        workflow_actions: list[dict[str, str]],
        final_agent_response: str,
    ) -> tuple[str, str]:
        conversation_traces = {
            "user_query": user_query,
            "agent_workflow_interactions": workflow_actions,
            "final_agent_response": final_agent_response,
        }

        class ConversationSummarySignature(dspy.Signature):
            """
            A summary of conversation
            Omit descriptions of action sequences
            Capture relevant facts and parameter values from user query, workflow actions and agent response
            """

            user_query: str = dspy.InputField()
            workflow_actions: list[dict[str, str]] = dspy.InputField()
            final_agent_response: str = dspy.InputField()
            conversation_summary: str = dspy.OutputField(
                desc="A multiline paragraph summary"
            )

        from fastworkflow.session.conversation_summary import bounded_summary_inputs

        inputs = bounded_summary_inputs(user_query, workflow_actions, final_agent_response)
        try:
            planner_lm = dspy_utils.get_lm("LLM_PLANNER")
            with dspy_utils.role_context("LLM_PLANNER", planner_lm), tracing.model_purpose("conversation_summary"):
                prediction = dspy.ChainOfThought(ConversationSummarySignature)(**inputs)
            from fastworkflow.utils.field_markers import strip_field_markers

            # A model can write a DSPy field marker into the field; the summary is stored and read by later turns.
            summary = strip_field_markers(prediction.conversation_summary).strip()
        except Exception as exc:
            # Conversation memory is ancillary: failure must not discard the
            # executor's completed answer. Preserve raw evidence in traces.
            logger.warning("Conversation summary failed; using bounded fallback (%s)",
                           type(exc).__name__)
            conversation_traces["summary_fallback_error_type"] = type(exc).__name__
            summary = ("Conversation summary unavailable. User request excerpt: "
                       + inputs["user_query"] + "\nAgent response excerpt: "
                       + inputs["final_agent_response"])
        return summary, json.dumps(conversation_traces)
