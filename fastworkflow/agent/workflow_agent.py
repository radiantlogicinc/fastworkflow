"""
Agent integration module for fastWorkflow.
Provides workflow tool agent functionality for intelligent tool selection.
"""

import contextlib
import contextvars
import dataclasses
import difflib
import functools
import hashlib
import json
import os
import re
import time
import traceback
from datetime import datetime, timezone

import litellm  # noqa: F401  (must precede dspy; see fastworkflow/utils/dspy_utils.py)
import dspy
from dspy.adapters.types.tool import Tool
from dspy.experimental import Choice, TypeSafe

import fastworkflow
from fastworkflow.observability import tracing
from fastworkflow.review import approval_binding
from fastworkflow.intent import intent_loop
from fastworkflow.core import turn_progress
from fastworkflow.utils import subtask_pool
from fastworkflow.parameters.command_arguments import CommandFormatError
from fastworkflow.parameters.rules import without_extra_escape_layer
from fastworkflow.agent.split_merge import (
    JoinedSubtask, Reduction, definite_descriptions, merge_subtasks, reduce_to_cap, request_subjects, subjects_in,
    unnamed_subjects, with_referent, without_repeated_clauses)
from fastworkflow.utils.field_markers import strip_field_markers
from fastworkflow.utils.logging import logger
from fastworkflow.policy.policy_runtime import policy_of
from fastworkflow.engine.workflow_execution_context import CommandCancelledError
from fastworkflow.utils import dspy_utils
from fastworkflow.core.command_metadata_api import CommandMetadataAPI
from fastworkflow.engine.command_executor import AlreadyInContextError, CommandNotFoundError
from fastworkflow.core.context_navigation import (
    command_on_path, enters_current_context, render_already_in_context,
    scope_command_names, unavailable_command_message)
from fastworkflow.core.context_navigation import home_contexts as context_homes
from fastworkflow.engine.suspension import AskUserSuspend
from fastworkflow.agent.chat_adapter import CommandsSystemPreludeAdapter
from fastworkflow.utils.dspy_logger import watch_cut_off_replies
from fastworkflow.agent.tool_agent import build_tool_agent
from fastworkflow.observation_offloading.search import search_memory as search_observation
from fastworkflow.observation_offloading.labels import annotated_observation
from fastworkflow.observation_offloading.archive import command_run_record
from fastworkflow.observation_offloading.state import (
    archive_for_path,
    current_execute_alias,
    note_command_run,
    note_folded_command,
    observability_db_path,
    scope_for_host,
)
from fastworkflow.core.context_identity import context_clause_for, context_identity

_FINAL_ANSWER_DESC = "The answer from the evidence gathered: one line for each part of the request, giving what was found with its names and uids, or saying plainly that it was not found or not reached. Never claim work the trajectory does not show, and do not say the task is complete."

class WorkflowAgentSignature(dspy.Signature):
    """
    Carefully review the user request, then execute the next steps using available tools for building the final answer.
    Address every part of the request before finishing.
    A command output offloaded to memory is not lost: every observation of this turn is normally restored in full
    when the final answer is written. If the answer's evidence limit is reached, the oldest observations are not
    restored and the answer names them. If you need a value from an offloaded observation to choose your next
    step, run its command again; never re-run commands just to collect rows for the final answer.
    """
    user_query = dspy.InputField(desc="The natural language user query.")
    final_answer = dspy.OutputField(desc=_FINAL_ANSWER_DESC)

def run_progress_check(chat_session_obj, trigger: str, *, done_only: bool = False) -> str:
    """What's done and what remains, from the agent's current view of its trajectory.

    done_only: return just the "what's done" summary, without the remaining steps.
    """
    return build_query_with_next_steps(
        "",
        chat_session_obj, with_agent_inputs_and_trajectory=True,
        planner_lm=getattr(chat_session_obj, '_current_planner_lm', None),
        trace_trigger=trigger,
        done_only=done_only,
    )


def _append_action_record(chat_session_obj, record: dict) -> None:
    """Append to session-scoped action log (WEC or ChatSession delegating to core).

    Duck-typed like _append_turn_output; no-ops gracefully if neither exposes the
    action log. The cwd action.jsonl fallback has been retired — the
    in-process log is the only sink, and the observability DB is the post-mortem
    record.
    """
    if hasattr(chat_session_obj, "append_action_log"):
        chat_session_obj.append_action_log(record)
        return
    core = getattr(chat_session_obj, "_core", None)
    if core is not None and hasattr(core, "append_action_log"):
        core.append_action_log(record)


def _held_context(chat_session_obj, command_output, ran_in_clause, ran_in_name):
    """The (clause, name) a command's held run is recorded under: the context it was called from, or the enclosing
    record the parent walk executed it on."""
    ran_on_clause = getattr(command_output, "ran_in_context_clause", None)
    if ran_on_clause is not None:
        return ran_on_clause, getattr(command_output, "ran_in_context_name", None) or ""
    return ran_in_clause, ran_in_name


def _hold_command_run(chat_session_obj, command_output, context_clause,
                      context_name=None, alias=None) -> None:
    """Hold this command's run for the in-flight execute step's archive row.

    Its name, success, context, parameters and ``Signature.Output``
    (``CommandResponse.output``) are stored beside the step's text when the
    step is archived; the observation the agent reads is not touched. Outside
    an agent execute step there is no row to store it in, and nothing is held.
    *alias* names the step the run is held under; None reads the in-flight step.
    Never raises: this record must not be able to fail a command.
    """
    try:
        name = command_output.command_name
        if not name:
            return
        if alias is None:
            alias = current_execute_alias(getattr(chat_session_obj, "workflow_tool_agent", None))
        if alias is None:
            return
        note_command_run(scope_for_host(chat_session_obj), alias, command_run_record(
            command_name=name,
            success=bool(command_output.success),
            context_clause=context_clause,
            context_name=context_name,
            parameters=command_output.command_parameters,
            output=command_output.command_response.output,
        ))
    except Exception:  # noqa: BLE001
        logger.debug("could not hold the command run for its archive row", exc_info=True)


def command_run_response(command_output) -> str:
    """The response text a command run gives the agent: its response, or a line saying it produced none.

    Shared by the step that ran the command (_execute_workflow_query) and the step a
    nested run finishes for after a suspension (WorkflowExecutionContext).
    """
    if command_output.command_response.response:
        return command_output.command_response.response
    return "Command executed successfully but produced no output."


def _parameters_dict(params) -> dict | None:
    """A command's parameters as a dict: a typed Input is dumped, a dict is kept."""
    if params is None:
        return None
    if hasattr(params, "model_dump"):
        return params.model_dump()
    if isinstance(params, dict):
        return params
    return None


def action_record(command: str, command_output, response_text: str) -> dict:
    """The action-log record of one command run: the text the agent sent, the command it
    ran as, its parameters and the response it gave.

    Written by the step that ran the command, and by the step a nested run completes after
    a suspension, so the two records read alike.
    """
    return {
        "command": command,
        "command_name": command_output.command_name,
        "parameters": _parameters_dict(command_output.command_parameters),
        "response": response_text,
    }


def run_observation(alias: str | None, ran_in_clause: str, response: str, *,
                    folded_note: str = "", context_changed: bool,
                    now_clause: str | None) -> str:
    """The observation a command run gives the agent: its response, the note on arguments
    folded into its command, and the handle line naming the step it ran in (with where it
    left the agent, when the run moved it).

    Shared by the step that ran the command and by the step a nested run completes after a
    suspension, so both observations read alike.
    """
    text = response + folded_note
    if alias is None:
        return text
    return annotated_observation(alias, ran_in_clause, text, context_changed=context_changed,
                                 now_in=now_clause if context_changed else None)


def record_command_run(chat_session_obj, command: str, command_output, *, guard, ran_in, ran_in_clause,
                       ran_in_name, internal: bool = False, alias: str | None = None) -> str:
    """The bookkeeping of one command run for the agent, after it returned; returns the response text it gives.

    The repeat guard's memory (same command text, same context, same response as this run's previous call blocks it
    next step), the trace queue's WORKFLOW_TO_AGENT event, the action-log record and the policy's memory of what ran
    (not for a call that did not run: a policy block, a refused write, or a call the approval gate answered with what
    already ran), and the run held for its step's archive row. Shared by the step that ran the command
    (``_execute_workflow_query``) and the step an approval reply completes (``settle_approved_run``), so the two read
    alike. *alias* names the step the run is held under; None reads the in-flight step.
    """
    name = command_output.command_name
    # Live path: typed Pydantic instance. After cold-rehydrate of turn outputs, command_parameters is the dumped
    # dict [A10]. Accept both.
    params_dict = _parameters_dict(command_output.command_parameters)
    response_text = command_run_response(command_output)
    token = (command.split() or [""])[0].lstrip("/").split("/")[-1].lower()

    if guard is not None:
        key = (ran_in, " ".join(command.split()))
        if guard.last_results.get(key) == response_text:
            guard.pending = ((name or token).split("/")[-1], _REPEAT_REASON, key[1])
        guard.last_results[key] = response_text

    if chat_session_obj.command_trace_queue is not None:
        chat_session_obj.command_trace_queue.put(fastworkflow.CommandTraceEvent(
            direction=fastworkflow.CommandTraceEventDirection.WORKFLOW_TO_AGENT,
            raw_command=None,
            command_name=name,
            parameters=params_dict,
            response_text=response_text,
            success=bool(command_output.success),
            timestamp_ms=int(time.time() * 1000),
            turn_key=tracing.get_turn_key(chat_session_obj),
        ))

    # Append executed action to the session action log for external consumers
    # (agent mode only): distillation compares teacher/student passes off it and
    # final-answer synthesis summarizes it.
    # A command the policy blocked, a refused write, or a call the approval gate answered with what already ran
    # (bd fix-75nj) never ran, so it is not an executed action; what ran is also what the policy remembers
    # (fastworkflow.policy.policy_runtime).
    artifacts = getattr(command_output.command_response, "artifacts", None) or {}
    if not (artifacts.get("policy_blocked") or artifacts.get("write_refused") or artifacts.get("already_ran")):
        _append_action_record(chat_session_obj, action_record(command, command_output, response_text))
        if not internal and (policy := policy_of(chat_session_obj.workflow_tool_agent)):
            policy.record_command(
                name or (command.split() or [""])[0],
                params_dict,
                response_text,
                bool(command_output.success),
            )
    held_clause, held_name = _held_context(chat_session_obj, command_output, ran_in_clause, ran_in_name)
    _hold_command_run(chat_session_obj, command_output, held_clause, held_name, alias=alias)
    return response_text


def settle_approved_run(chat_session_obj, command_output, *, fallback_command: str, context_before) -> str:
    """The observation of the step an approval reply completes: the approved command's run, recorded and worded as
    any command run of the agent's (bd fix-75nj). Reads what the suspended ``execute_workflow_query`` call left in the
    run state (its command text and folded note, ``suspended_call``); a run restored in another process has none, and
    the approval record's command text stands in."""
    agent = getattr(chat_session_obj, "workflow_tool_agent", None)
    run_state = getattr(agent, "run_state", None)
    call = run_state.pop("suspended_call", None) if isinstance(run_state, dict) else None
    call = call if isinstance(call, dict) else {}
    command = call.get("command") or fallback_command
    workflow = chat_session_obj.get_active_workflow()
    try:
        clause = call.get("clause") if call.get("clause") is not None else context_clause_for(workflow)
        ran_in_name = context_identity(workflow)[0]
    except Exception:  # noqa: BLE001 - a label hook must not stop the bookkeeping
        clause, ran_in_name = call.get("clause") or "", None
    ran_in = call.get("ran_in", getattr(workflow, "_current_command_context_name", None))
    alias = current_execute_alias(agent)
    response = record_command_run(chat_session_obj, command, command_output, guard=_repeat_guard(chat_session_obj),
                                  ran_in=ran_in, ran_in_clause=clause, ran_in_name=ran_in_name, alias=alias)
    if command_output.ran_in_context_clause is not None:
        clause = command_output.ran_in_context_clause
    context_changed = getattr(workflow, "_current_command_context", None) is not context_before
    return run_observation(alias, clause, response, folded_note=call.get("folded_note") or "",
                           context_changed=context_changed,
                           now_clause=context_clause_for(workflow) if context_changed else None)


def _append_turn_output(chat_session_obj, command_output) -> None:
    """Append a CommandOutput to the turn accumulator (WEC or ChatSession delegating to core).

    Duck-typed like _append_action_record; no-ops gracefully if the accumulator
    methods are not available yet.
    """
    if hasattr(chat_session_obj, "append_turn_output"):
        chat_session_obj.append_turn_output(command_output)
        return
    core = getattr(chat_session_obj, "_core", None)
    if core is not None and hasattr(core, "append_turn_output"):
        core.append_turn_output(command_output)


def _append_ask_user_entry(chat_session_obj, question: str):
    """Append an unanswered ask_user entry to the turn accumulator (duck-typed).

    Only called on the Topology-A blocking path (_ask_user_tool). Topology-B
    suspension (AskUserSuspend) does NOT call this — the WEC core appends the
    unanswered entry itself at suspend time, so this split avoids double-appends.
    No-ops gracefully if the accumulator methods are not available yet.
    """
    if hasattr(chat_session_obj, "append_ask_user_entry"):
        return chat_session_obj.append_ask_user_entry(question)
    core = getattr(chat_session_obj, "_core", None)
    if core is not None and hasattr(core, "append_ask_user_entry"):
        return core.append_ask_user_entry(question)
    return None


def _complete_ask_user_entry(chat_session_obj, answer: str) -> None:
    """Record the user's answer on the pending ask_user entry (duck-typed).

    No-ops gracefully if the accumulator methods are not available yet.
    """
    if hasattr(chat_session_obj, "complete_ask_user_entry"):
        chat_session_obj.complete_ask_user_entry(answer)
        return
    core = getattr(chat_session_obj, "_core", None)
    if core is not None and hasattr(core, "complete_ask_user_entry"):
        core.complete_ask_user_entry(answer)


def _what_can_i_do(chat_session_obj: fastworkflow.ChatSession) -> str:
    """
    Returns a list of available commands, including their names and parameters.
    """
    return _executor_commands_text(chat_session_obj.get_active_workflow())


def _executor_commands_text(current_workflow, exclude: frozenset[str] = frozenset()) -> str:
    """The active context's commands in full (minus *exclude*), then one line per other context."""
    commands = CommandMetadataAPI.get_command_display_text(
        subject_workflow_path=current_workflow.folderpath,
        cme_workflow_path=fastworkflow.get_internal_workflow_path("command_metadata_extraction"),
        active_context_name=current_workflow._current_command_context_name,
        exclude=exclude,
    )
    other_contexts = CommandMetadataAPI.get_other_contexts_text(
        subject_workflow_path=current_workflow.folderpath,
        active_context_name=current_workflow._current_command_context_name,
        navigation_workflow=current_workflow,
        exclude=exclude,
    )
    return f"{commands}\n\n{other_contexts}" if other_contexts else commands

def _refresh_agent_available_commands(host, exclude: frozenset[str] = frozenset()) -> None:
    """Re-scope the active ReAct agent's ``available_commands`` to the CURRENT context.

    Invoked by the workflow's context-change observer (registered in WEC agent init), so it
    fires only on an actual context switch. This is the EXECUTOR's scoped view
    (_what_can_i_do); it never touches the planner's full map. No-ops if there is no active
    agent or it was invoked without available_commands.

    ``host`` is duck-typed for ChatSession and WorkflowExecutionContext: resolve the agent
    via the public ``workflow_tool_agent`` property first, then ``_workflow_tool_agent``.
    Resolve the workflow via ``get_active_workflow()`` with an ``app_workflow`` /
    ``_app_workflow`` fallback so a missing contextvar stack does not skip the refresh.
    """
    agent = getattr(host, "workflow_tool_agent", None)
    if agent is None:
        agent = getattr(host, "_workflow_tool_agent", None)
    inputs = getattr(agent, "inputs", None)
    if not (isinstance(inputs, dict) and "available_commands" in inputs):
        return

    current_workflow = None
    getter = getattr(host, "get_active_workflow", None)
    if callable(getter):
        current_workflow = getter()
    if current_workflow is None:
        current_workflow = getattr(host, "app_workflow", None)
    if current_workflow is None:
        current_workflow = getattr(host, "_app_workflow", None)
    if current_workflow is None:
        return

    inputs["available_commands"] = _executor_commands_text(
        current_workflow, exclude)


_REPEAT_REASON = "it just returned the same result again"


class _RepeatGuard:
    """One executor run's repeat memory; lives in the agent's ``run_state``.

    ``pending`` is set by a repeat in the step now running and becomes
    ``blocked_command`` (name, reason, command text) at the end of that step, so it
    governs exactly the next step. Only that same command text is blocked: the
    command with other arguments (its next page) still runs. The SECOND block of one
    command text in a run lasts for the rest of the run (``run_blocked``): an agent that
    sends it again as soon as the one-step block ends is not let alternate repeat and block
    until its budget is spent (bd fix-i438.3; the rule of fix-n9z7 for ask_user).
    """

    def __init__(self) -> None:
        self.last_results: dict[tuple[str, str], str] = {}
        self.pending: tuple[str, str, str] | None = None
        self.blocked_command: tuple[str, str, str] | None = None
        #: How many times each command text has been blocked in this run.
        self.blocks: dict[str, int] = {}
        #: Command text -> (name, reason): blocked for the rest of the run.
        self.run_blocked: dict[str, tuple[str, str]] = {}


def _repeat_guard(chat_session_obj) -> _RepeatGuard | None:
    run_state = getattr(getattr(chat_session_obj, "workflow_tool_agent", None), "run_state", None)
    if not isinstance(run_state, dict):       # no run (or an agent stand-in with no run state)
        return None
    return run_state.setdefault("repeat", _RepeatGuard())


def _set_blocked_command(chat_session_obj, guard: _RepeatGuard, block: tuple[str, str, str] | None) -> None:
    guard.blocked_command = block


def _end_repeat_step(chat_session_obj) -> None:
    """End-of-step hook: a repeat in the step that just ran blocks the NEXT step only."""
    guard = _repeat_guard(chat_session_obj)
    if guard is None:
        return
    upcoming, guard.pending = guard.pending, None
    if upcoming is not None:
        name, reason, text = upcoming
        guard.blocks[text] = guard.blocks.get(text, 0) + 1
        if guard.blocks[text] >= 2:
            guard.run_blocked[text] = (name, reason)
    if upcoming != guard.blocked_command:
        _set_blocked_command(chat_session_obj, guard, upcoming)


def _clear_blocked_command(chat_session_obj) -> None:
    """Drop the block now: ask_user suspends the run, so the end-of-step hook would not run."""
    guard = _repeat_guard(chat_session_obj)
    if guard is not None and guard.blocked_command is not None:
        _set_blocked_command(chat_session_obj, guard, None)


def _display_context_name(context: str) -> str:
    return "global" if context == "*" else context


def _command_name_matches(token: str, name: str) -> bool:
    """Whether an agent's command token names *name* (qualified or short form)."""
    return token.lower() == (name if "/" in token else name.split("/")[-1]).lower()


def core_command_names() -> frozenset[str]:
    """The framework's core command names, as the routing registry lists them (qualified
    by context): the IntentDetection and ErrorCorrection contexts of the internal
    command_metadata_extraction workflow.

    Read from the routing registry on every call rather than memoised: the registry
    can be cleared and rebuilt, and a stale answer would outlive it.
    """
    cme = fastworkflow.RoutingRegistry.get_definition(
        fastworkflow.get_internal_workflow_path("command_metadata_extraction"))
    return frozenset(name
                     for context in ("IntentDetection", "ErrorCorrection")
                     for name in cme.get_command_names(context))


#: Set while the framework itself runs its own command (``WorkflowExecutionContext.run_framework_command``): its work
#: spans are not recorded (``trace_quiet``). The agent's own calls never run in this scope, and a framework command is
#: refused to them.
_framework_call_var: contextvars.ContextVar[bool] = contextvars.ContextVar("fw_framework_call", default=False)


@contextlib.contextmanager
def framework_call_scope():
    token = _framework_call_var.set(True)
    try:
        yield
    finally:
        _framework_call_var.reset(token)


def in_framework_call() -> bool:
    """Whether the framework's own command runs now (``framework_call_scope``)."""
    return _framework_call_var.get()


def _explicit_agent_command(command: str, workflow) -> str:
    """Resolve the agent tool's command token against its current command surface.

    This tool takes command names, not natural-language intents. Never let a
    command name that is unavailable here fall through to fuzzy/cache/classifier
    substitution: name the contexts that do have it, and the commands that
    reach one of them from here, instead. A token that names no command in any
    context of the workflow is not a command name, so it goes to the assistant
    NLU unchanged. Parameter extraction still runs as before.
    """
    parts = command.strip().split(maxsplit=1)
    token = parts[0].lstrip("/") if parts else ""
    app = fastworkflow.RoutingRegistry.get_definition(workflow.folderpath)
    current_context = workflow._current_command_context_name
    available = set(app.get_command_names(current_context)) | core_command_names()
    matches = [name for name in available if _command_name_matches(token, name)]
    if not matches and (on_path := command_on_path(workflow, token)) is not None:
        # 3.9, "Calls by exact name": a command of an enclosing record or of the global
        # scope runs here, bound to that record (the CME walk binds it). Nearest scope wins.
        scope, hits = on_path
        if len(hits) != 1:
            raise CommandNotFoundError(
                f"Command {token!r} is ambiguous in context "
                f"{_display_context_name(scope.context_name)!r}; it matches "
                f"{', '.join(repr(m) for m in sorted(hits))}. Use the qualified name.")
        name = hits[0]
        short = name.split("/")[-1]
        # The same collapse rule as the current scope, within the scope the name was found in.
        scope_names = scope_command_names(workflow.folderpath, scope.context_name)
        if sum(other.split("/")[-1].lower() == short.lower() for other in scope_names) != 1:
            raise CommandNotFoundError(f"Ambiguous command name {short!r} in context "
                                       f"{_display_context_name(scope.context_name)!r}")
        # A qualified token is kept qualified: a nearer scope may hold a command with the
        # same short name, and the CME walk must find the one the token names.
        named = name if "/" in token else short
        return named + (" " + parts[1] if len(parts) > 1 else "")
    if not matches:
        home_contexts = context_homes(workflow, token)
        if not home_contexts:
            return command
        if enters_current_context(workflow, token, current_context):
            raise AlreadyInContextError(
                render_already_in_context(token, current_context, workflow))
        raise CommandNotFoundError(unavailable_command_message(
            workflow, token, current_context, home_contexts))
    if len(matches) != 1:
        raise CommandNotFoundError(
            f"Command {token!r} is ambiguous in context "
            f"{_display_context_name(current_context)!r}; it matches "
            f"{', '.join(repr(m) for m in sorted(matches))}. Use the qualified name.")
    # The CME exact-prefix matcher consumes short names. Do not permit a
    # qualified token to collapse onto a different command with the same tail.
    short = matches[0].split("/")[-1]
    if sum(name.split("/")[-1].lower() == short.lower() for name in available) != 1:
        raise CommandNotFoundError(f"Ambiguous command name {short!r} in current context")
    return short + (" " + parts[1] if len(parts) > 1 else "")


def _commands_in(command: str, names: set[str]) -> list[str]:
    """The lines of *command* that start with a known command name (short, lowercased)."""
    found = []
    for line in (raw.strip() for raw in command.splitlines()):
        token = re.split(r"[\s<]", line, maxsplit=1)[0].lstrip("/")
        if line and token.split("/")[-1].lower() in names:
            found.append(line)
    return found


# Keys a model nests a command's parameters under, and keys it puts the command
# name under when ``command`` itself is missing (fix-5jss).
_NESTED_ARG_KEYS = ("args", "arguments", "params", "parameters", "kwargs")
_COMMAND_NAME_KEYS = ("command_name", "cmd", "action", "function", "tool")
_COMMAND_NAME_TOKEN = re.compile(r"[A-Za-z_][\w./-]*")
_COMMAND_TOOL_NAME = "execute_workflow_query"
_XML_TAG = re.compile(r"</?[A-Za-z_][\w.-]*>")


def _arg_text(value) -> str:
    """A tool argument as command text: strings as they are, everything else JSON."""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False)


def _key_value_text(key: str, value: str) -> str:
    """``key=value``, quoted only where a parser would otherwise cut the value.

    The key=value parser strips a trailing ``,``/``;`` and a trailing ``(note)``.
    A code-run step's chain ends at the first ``(`` or ``;`` outside quotes
    (``finish_check.step_chain``), so a value that contains either is quoted, not
    only one that ends with them. A `` word=`` inside a value ends it whatever
    the quoting, so ``=`` (or a comma inside the value) is no reason to quote.
    """
    if "(" in value or ";" in value or value[-1] in ",":
        quote = '"' if '"' not in value else "'"
        if quote not in value:
            return f"{key}={quote}{value}{quote}"
    return f"{key}={value}"


def fold_tool_kwargs(command, extra: dict,
                     fields: frozenset[str] | None = None) -> tuple[str, list[str]]:
    """Fold keyword arguments the model passed beside ``command`` into the command text.

    The command tool takes one ``command`` string, but small models often pass a
    command's parameters as tool arguments of their own
    (``{"command": "find_item", "name": "Ann Lee"}``), and the tool's arg check
    refused every such call with a traceback the model then repeated (fix-5jss).
    Each extra argument is appended as `` key=value`` (as ``<key>value</key>``
    when the command text already uses XML tags), so the usual parsers bind it
    or the usual refusals say why not:

    - a dict under ``args``/``arguments``/``params``/``parameters``/``kwargs`` is
      unpacked into its keys; any other value there is a bare positional value;
    - with no command text, the name may come from ``command_name``, ``cmd``,
      ``action``, ``function`` or ``tool`` when that value is one token;
    - lists and dicts become JSON text; ``None`` and empty strings carry no value;
    - given the command's parameter *fields*, a lone argument whose key is none
      of them is sent as a bare value (``uid=ab12`` for a ``item_uid`` field
      becomes ``ab12``), for the positional parser and its guards.

    Returns the folded command, and one note per argument that carried no value
    so that nothing is dropped unrecorded.
    """
    text = command.strip() if isinstance(command, str) else _arg_text(command) if command else ""
    pairs: list[tuple[str | None, object]] = []
    for key, value in extra.items():
        if key in _NESTED_ARG_KEYS and isinstance(value, dict):
            pairs.extend(value.items())
        elif key in _NESTED_ARG_KEYS:
            pairs.append((None, value))
        else:
            pairs.append((key, value))
    if not text:
        for i, (key, value) in enumerate(pairs):
            if (key in _COMMAND_NAME_KEYS and isinstance(value, str)
                    and _COMMAND_NAME_TOKEN.fullmatch(value.strip())):
                text = value.strip()
                del pairs[i]
                break
    if fields is not None and len(pairs) == 1 and pairs[0][0] not in fields:
        pairs = [(None, pairs[0][1])]
    xml = bool(_XML_TAG.search(text))
    parts = [text] if text else []
    empty: list[str] = []
    for key, value in pairs:
        value_text = "" if value is None else _arg_text(value)
        if not value_text:
            empty.append(f"{key or 'args'} had no value")
        elif key is None:
            parts.append(value_text)
        elif xml:
            parts.append(f"<{key}>{value_text}</{key}>")
        else:
            parts.append(_key_value_text(key, value_text))
    return " ".join(parts), empty


def _parameter_fields(command: str, workflow) -> frozenset[str] | None:
    """The parameter field names of the command *command* starts with, if it is one
    command of the current context; None when that is not certain."""
    token = (command.split() or [""])[0].lstrip("/")
    if workflow is None or not _COMMAND_NAME_TOKEN.fullmatch(token):
        return None
    try:
        app = fastworkflow.RoutingRegistry.get_definition(workflow.folderpath)
        context = workflow._current_command_context_name
        names = [name for name in app.get_command_names(context) if _command_name_matches(token, name)]
        if len(names) != 1:
            return None
        parameters = app.get_command_class(names[0], fastworkflow.ModuleType.COMMAND_PARAMETERS_CLASS)
    except Exception:  # noqa: BLE001 - a lookup aid, never a reason to fail the call
        return None
    return frozenset(parameters.model_fields) if parameters is not None else frozenset()


def _execute_workflow_query(command: str, chat_session_obj: fastworkflow.ChatSession,
                            *, internal: bool = False) -> str:
    """
    Executes the command and returns either a response, or a clarification request.
    Use the "what_can_i_do" tool to get details on available commands, including their names and parameters. Fyi, values in the 'examples' field are fake and for illustration purposes only.
    Commands must be formatted using plain text for command name followed by XML tags enclosing parameter values (if any) as follows: command_name <param1_name>param1_value</param1_name> <param2_name>param2_value</param2_name> ...
    Don't use this tool to respond to a clarification requests in PARAMETER EXTRACTION ERROR state

    ``internal`` marks the framework's own calls (the abort that ends an error
    state): the repeat guard neither refuses nor records them, since a refused
    abort leaves the session stuck in a stale parameter round (fix-hia1.13).
    """
    # Refuse a bundle of several commands before anything runs: intent detection
    # would execute only the first one and silently drop the rest.
    active = chat_session_obj.get_active_workflow()
    if active is not None:
        app = fastworkflow.RoutingRegistry.get_definition(active.folderpath)
        known = {name.split("/")[-1].lower()
                 for names in app.contexts.values() for name in names}
        known |= {name.split("/")[-1].lower() for name in core_command_names()}
        known.discard("wildcard")
        commands = _commands_in(command, known)
        if len(commands) >= 2:
            return (f"You sent {len(commands)} commands in one call; nothing ran. "
                    f"Send one command per call: {commands[0]} first.")

    # A command blocked for this step (it just repeated its own result) is refused unrun.
    guard = _repeat_guard(chat_session_obj)
    token = (command.split() or [""])[0].lstrip("/").split("/")[-1].lower()
    if internal:
        guard = None
    if guard is not None and (held := guard.run_blocked.get(" ".join(command.split()))) is not None:
        return (f"{held[0]} with these arguments is unavailable for the rest of this run: {held[1]}, "
                "again after a step's pause. Use what it returned, do a step that is left, or finish.")
    if guard is not None and guard.blocked_command and " ".join(command.split()) == guard.blocked_command[2]:
        return (f"{guard.blocked_command[0]} with these arguments is unavailable for this step: "
                f"{guard.blocked_command[1]}. Use what it returned, or do something else.")
    ran_in = active._current_command_context_name if active is not None else None
    try:
        ran_in_clause = context_clause_for(active) if active is not None else ""
        ran_in_name = context_identity(active)[0]
    except Exception:  # noqa: BLE001 - a label hook must not stop the command
        ran_in_clause = ran_in_name = None

    # Emit trace event before execution
    if chat_session_obj.command_trace_queue is not None:
        chat_session_obj.command_trace_queue.put(fastworkflow.CommandTraceEvent(
        direction=fastworkflow.CommandTraceEventDirection.AGENT_TO_WORKFLOW,
        raw_command=command,
        command_name=None,
        parameters=None,
        response_text=None,
        success=None,
        timestamp_ms=int(time.time() * 1000),
        turn_key=tracing.get_turn_key(chat_session_obj),
        ))

    # The dispatch is recorded on the step that made it (bd fix-qjne.34: the step's fw.step span, ``tracing.note``;
    # nothing when no step is open) — deliberately OUTSIDE the trace-queue guard: the sink is reached via the
    # WEC/ChatSession core, not the transport-queue contract, so queue-less embedders still trace [R28]. §12.1.1's
    # shared capture (arch §12.0 deltas 1-2/4) is `tracing`'s projection; the context type is re-read after execution,
    # so a context the command MOVED is still recorded as a transition.
    tracing.note(tracing.SPAN_STEP, raw_command=command)
    workflow = tracing.active_workflow(chat_session_obj)
    context_before = tracing.context_type(workflow)

    # Directly invoke the command without going through queues
    # This allows the agent to synchronously call workflow tools
    from fastworkflow.engine.command_executor import CommandExecutor, _annotation
    started = datetime.now(timezone.utc)
    try:
        resolved_command = _explicit_agent_command(command, chat_session_obj.get_active_workflow())
        command_output = CommandExecutor.invoke_command(chat_session_obj, resolved_command)
    except BaseException as e:
        # BaseException, not CommandCancelledError. This arm used to name only
        # that one exception, and the comment beside it even observed that
        # AskUserSuspend "subclasses BaseException, so `except Exception` below
        # never catches it either" — and then nothing caught it here at all. So
        # an agent-mode ask_user unwound straight through this frame to the
        # react loop and the tool-call span then opened above (today the dispatch
        # is recorded on the step's fw.step) was NEVER closed: it leaked onto the
        # parenting stack, every later span in the turn nested under it, and it
        # never got an end time or a status. fix-ajv.21.
        if tracing.is_control_signal(e):
            raise
        if not isinstance(e, Exception):
            # Any other BaseException (KeyboardInterrupt, SystemExit): do not build a failure CommandOutput
            # for it — that is reserved for real command failures, and this
            # frame must not dress an interpreter-level signal as one.
            raise
        if isinstance(e, CommandNotFoundError):
            # Routing guidance, not a command failure: no command ran, and the
            # caller hands the agent the message as its observation. Recording
            # it as a failed CommandOutput put a traceback artifact in the
            # turn's answer and marked the turn unsuccessful.
            raise
        # Capture the failed tool call as a CommandOutput(success=False).
        # This block must never mask the original exception.
        try:
            try:
                error_message = str(e)[:1000]
            except Exception:
                error_message = repr(e)[:1000]
            # Routing has almost always completed by the time a command raises,
            # and command_executor stamps what it had resolved onto the
            # exception. These stay empty only when the failure really did
            # pre-empt routing, or when invoke_command was replaced wholesale
            # (tests/test_turn_result_capture.py does), hence the annotation
            # defaults rather than a declared attribute. fix-ajv.16 FW-2.
            failure_output = fastworkflow.CommandOutput(
                command_name=_annotation(e, "_fw_command_name") or "",
                workflow_name=_annotation(e, "_fw_workflow_name") or "",
                context=_annotation(e, "_fw_context") or "",
                command_call_id=_annotation(e, "_fw_call_id"),
                # Explicitly False, not left to the name: this is the output
                # whose routed name could collide with `ask_user`. fix-ajv.17.
                ask_user_entry=False,
                command_response=
                    fastworkflow.CommandResponse(
                        response=f"Execution error: {e!r}"[:500],
                        success=False,
                        artifacts={
                            "error_type": type(e).__name__,
                            "error_message": error_message,
                            "traceback": traceback.format_exc()[:4000],
                        },
                    ),
                started_at=started,
                duration_ms=int(
                    (datetime.now(timezone.utc) - started).total_seconds() * 1000
                ),
            )
            _append_turn_output(chat_session_obj, failure_output)
        except Exception:
            pass  # capture failed — swallow, never mask the original exception
        tracing.note(tracing.SPAN_STEP, success=False)
        raise

    command_output.started_at = started
    command_output.duration_ms = int(
        (datetime.now(timezone.utc) - started).total_seconds() * 1000
    )
    _append_turn_output(chat_session_obj, command_output)

    tracing.note(tracing.SPAN_STEP, response_text=command_run_response(command_output),
                 success=bool(command_output.success),
                 command_call_id=getattr(command_output, "command_call_id", None), context_before=context_before,
                 context_after=tracing.context_type(workflow))
    response_text = record_command_run(chat_session_obj, command, command_output, guard=guard, ran_in=ran_in,
                                       ran_in_clause=ran_in_clause, ran_in_name=ran_in_name, internal=internal)
    if command_output.ran_in_context_clause is not None:
        # The observation the agent reads names the record the command ran on (read back
        # by execute_workflow_query, which holds the step's run state).
        run_state = getattr(getattr(chat_session_obj, "workflow_tool_agent", None), "run_state", None)
        if isinstance(run_state, dict):
            run_state["ran_on_clause"] = command_output.ran_in_context_clause

    # Check workflow context to determine if we're in an error state that needs specialized handling
    cme_workflow = chat_session_obj.cme_workflow
    waiting_for = intent_loop.waiting_for(cme_workflow.context)

    # Intent ambiguity / misunderstanding: the NLU's reply already lists the
    # candidate commands (ambiguity) or this context's commands (misunderstanding),
    # so the agent chooses from it. Abort first so its next command is routed
    # fresh rather than read as an answer to the clarification prompt.
    if waiting_for == intent_loop.WAITING_INTENT:
        abort_confirmation = _execute_workflow_query(
            'abort', chat_session_obj=chat_session_obj, internal=True)
        return f'{response_text}\n{abort_confirmation}'
    # Handle parameter extraction errors with abort
    if waiting_for == intent_loop.WAITING_PARAMETERS:
        abort_confirmation = _execute_workflow_query(
            'abort', chat_session_obj=chat_session_obj, internal=True)
        # Thread the active planner LM so replanning uses the same planner LM
        # as the current turn (critical for distillation: otherwise
        # replans silently fall back to LLM_PLANNER instead of the teacher/student LM).
        planner_lm = getattr(chat_session_obj, '_current_planner_lm', None)
        return build_query_with_next_steps(
            f'{response_text}\n{abort_confirmation}',
            chat_session_obj, with_agent_inputs_and_trajectory=True,
            planner_lm=planner_lm,
            trace_trigger="parameter_extraction_error",
        )

    # Clean up the context flag after command execution
    workflow = chat_session_obj.get_active_workflow()
    if "is_user_command" in workflow.context:
        del workflow.context["is_user_command"]

    return response_text


def _apply_reply_intent(agent, intent: str) -> None:
    """Take ask_user away after a reply that stops the asking; leave only finish after an abort.

    "wait" and "answer" change nothing: a hesitation keeps ask_user for the question asked again.
    """
    if intent == "stop_asking":
        agent.disabled_tools = agent.disabled_tools | {"ask_user"}
    elif intent == "abort":
        agent.disabled_tools = set(agent.tools) - {"finish"}


def _post_ask_user_response(
    clarification_request: str,
    user_response: str,
    chat_session_obj,
) -> str:
    """
    Steps 2-4 after the user answers an ask_user clarification (Topology-A parity).

    Appends the dialog to the session action log, sets raw_user_message, and replans.
    On a "wait" reply (the user is checking, not answering) it does not replan: it returns
    an instruction to ask the same question again, which the ReAct loop reads as the observation.
    Returns the observation string for the ReAct loop.
    """
    _append_action_record(
        chat_session_obj,
        {
            "agent_query": clarification_request,
            "user_response": user_response,
        },
    )
    # Complete the pending unanswered ask_user entry with the user's answer.
    # Both topologies route resumes through here.
    _complete_ask_user_entry(chat_session_obj, user_response)
    if policy := policy_of(chat_session_obj.workflow_tool_agent):
        policy.observe_reply(clarification_request, user_response)

    workflow = chat_session_obj.get_active_workflow()
    if workflow:
        workflow.context["raw_user_message"] = user_response

    intent = classify_user_reply(user_response, clarification_request)
    remember_reply(getattr(chat_session_obj, "workflow_tool_agent", None), clarification_request, user_response, intent)
    _apply_reply_intent(chat_session_obj.workflow_tool_agent, intent)
    if intent == "wait":
        # A hesitation is not an answer: no replan, and the ReAct loop asks the same question again.
        return (
            "The user asked for a moment and has not answered yet. Reply briefly that you will wait, "
            f"and ask the same question again with ask_user: {clarification_request}"
        )
    if intent == "not_known":
        # No answer is coming: the reply is not a request to plan from (a plan read from it asked the same
        # question again), and the question is not put to the user again.
        return not_known_observation(clarification_request, user_response)
    planner_lm = getattr(chat_session_obj, '_current_planner_lm', None)
    return build_query_with_next_steps(
        user_response,
        chat_session_obj,
        with_agent_inputs_and_trajectory=True,
        planner_lm=planner_lm,
        trace_trigger="ask_user_response",
    )


# ---- the same question is not asked twice in one agent run (bd fix-n9z7) ---------------------------------------
# The ask_user tool checks a question against the questions the run already asked (the agent's ask_memory) before
# it is sent. An exact repeat (case, spacing and punctuation ignored) is not sent unless the last reply to it was a
# "wait"; the agent is told what the user replied. The first block of a question takes ask_user away for the next step
# only, the second for the rest of the run. Only a removal the guard made is lifted.

_ASK_HOLD_NEXT, _ASK_HOLD_STEP, _ASK_HOLD_RUN = "next", "step", "run"


def question_key(text: str) -> str:
    """A question's text with case, spacing and punctuation ignored: the key two asks are "the same question" by."""
    return " ".join(re.sub(r"[^\w\s]", " ", str(text).casefold()).split())


def _ask_memory(agent) -> dict:
    memory = getattr(agent, "ask_memory", None)
    if not isinstance(memory, dict):
        memory = agent.ask_memory = {}
    return memory


def remember_reply(agent, clarification_request: str, user_response: str, intent: str) -> None:
    """Record the reply to a question the run asked, and how it was read."""
    if agent is None:
        return
    entry = _ask_memory(agent).setdefault(question_key(clarification_request), {"blocks": 0})
    entry.update(reply=user_response, intent=intent)


def repeated_question_observation(clarification_request: str, reply: str) -> str:
    """What the agent is told when it asks again a question the run already asked."""
    return (
        f"You already asked the user this in this run: {clarification_request} They replied: {reply} "
        "Do not ask it again. Use what they said, find what is missing with the workflow's commands (what_can_i_do "
        "lists them), or answer with what you have and say what is not known."
    )


def block_repeated_question(agent, clarification_request: str) -> str | None:
    """The observation for an ask that repeats a question of this run, or None when it may be sent.

    A question asked before is sent again only when the last reply to it was a "wait" (the framework itself tells the
    agent to ask again). A block takes ask_user away: the first time for the next step, the second time for the rest
    of the run.
    """
    if agent is None:
        return None
    entry = _ask_memory(agent).get(question_key(clarification_request))
    if entry is None or entry.get("intent") in (None, "wait"):
        return None
    entry["blocks"] = entry.get("blocks", 0) + 1
    if entry["blocks"] >= 2:
        if "ask_user" not in agent.disabled_tools or agent.ask_user_hold in (_ASK_HOLD_NEXT, _ASK_HOLD_STEP):
            agent.disabled_tools = agent.disabled_tools | {"ask_user"}
            agent.ask_user_hold = _ASK_HOLD_RUN
    elif getattr(agent, "ask_user_hold", None) is None and "ask_user" not in agent.disabled_tools:
        agent.ask_user_hold = _ASK_HOLD_NEXT
    logger.info(f"ask_user: a repeat of an asked question was not sent (block {entry['blocks']}): "
                f"{clarification_request!r}")
    return repeated_question_observation(clarification_request, entry.get("reply", ""))


def end_ask_user_hold_step(agent) -> None:
    """End-of-step hook: a first block takes ask_user away for the step after it, then gives it back."""
    hold = getattr(agent, "ask_user_hold", None)
    if hold == _ASK_HOLD_NEXT:
        agent.disabled_tools = agent.disabled_tools | {"ask_user"}
        agent.ask_user_hold = _ASK_HOLD_STEP
    elif hold == _ASK_HOLD_STEP:
        agent.disabled_tools = agent.disabled_tools - {"ask_user"}
        agent.ask_user_hold = None


def not_known_observation(clarification_request: str, user_response: str) -> str:
    """What the agent is told after a reply read as "not_known": the user cannot give what was asked."""
    return (
        f"The user does not know this and cannot give it. You asked: {clarification_request} "
        f"They replied: {user_response} Do not ask the user for it again. Find it with the workflow's commands "
        "(what_can_i_do lists them), or answer with what you have and say what is not known."
    )


def _ask_user_tool(clarification_request: str, chat_session_obj: fastworkflow.ChatSession) -> str:
    """
    If the missing_information_guidance_tool does not help and only as the last resort, request clarification for missing information from the human user. 
    The clarification_request must be plain text without any formatting.
    Note that using the wrong command name can produce missing information errors. Double-check with the missing_information_guidance_tool to verify that the correct command name is being used 
    """
    user_queue = chat_session_obj.user_message_queue
    output_queue = chat_session_obj.command_output_queue
    if user_queue is None:
        raise CommandCancelledError("ask_user requires a user_message_queue (not available in this context)")

    active = chat_session_obj.get_active_workflow()
    workflow_name = active.folderpath.split('/')[-1] if active else ""
    command_output = fastworkflow.CommandOutput(
        command_response=fastworkflow.CommandResponse(response=clarification_request),
        workflow_name=workflow_name,
    )
    if output_queue is not None:
        output_queue.put(command_output)
        # Preserve the transport contract: the output must be visible before the
        # trace sentinel releases the CLI to read it. In v3.0 the queued payload
        # becomes a partial TurnOutput, but the pairing and ordering stay the same.
        trace_queue = chat_session_obj.command_trace_queue
        if trace_queue is not None:
            trace_queue.put(None)

    # Topology A: append the unanswered ask_user entry before blocking.
    # (Topology B appends it inside the WEC core at AskUserSuspend time.)
    _append_ask_user_entry(chat_session_obj, clarification_request)

    # Topology A (blocking): a persistent worker thread runs the agent and a human
    # is expected to answer, so we block indefinitely. (Topology B has no queue and
    # suspends via AskUserSuspend instead — see the ask_user tool closure.)
    user_query = user_queue.get()

    return _post_ask_user_response(
        clarification_request, user_query, chat_session_obj
    )

def initialize_workflow_tool_agent(chat_session: fastworkflow.ChatSession, max_iters: int = 25,
                                   on_step_complete=None):
    """
    Initialize and return a DSPy ReAct agent that exposes individual MCP tools.
    Each tool expects a single query string for its specific tool.

    Args:
        chat_session: fastworkflow.ChatSession instance
        max_iters: Maximum iterations for the ReAct agent
        on_step_complete: Optional callback(step_idx, trajectory) -> bool for
            step-by-step interception (distillation). Return False to stop early.

    Returns:
        DSPy ReAct agent configured with workflow tools
    """
    chat_session_obj = chat_session
    if not chat_session_obj:
        raise ValueError("chat session cannot be null")

    AgentSignature = WorkflowAgentSignature

    # **_ignored on the zero-argument tools: a small model often passes one
    # anyway, and that should not cost it a traceback for an observation.
    # Wrapped below with an empty args schema, so the model is shown none.
    def what_can_i_do(**_ignored) -> str:
        """
        Returns a list of available commands, including their names and parameters
        """
        return _what_can_i_do(chat_session_obj=chat_session_obj)

    def run_execute_workflow_query(command: str) -> str:
        # The agent's own call: agent-originated for the
        # approval gate (ADR-EXP-025 section 5). Suspendable, so an ask suspends this tool call.
        with approval_binding.origin_scope(approval_binding.Origin.AGENT):
            return _run_execute_workflow_query_unscoped(command)

    def _run_execute_workflow_query_unscoped(command: str) -> str:
        # Check if this command originated from user input (iteration_counter == 0)
        # Set flag in workflow context so the Input's model validators can access it
        is_user_command = chat_session_obj.workflow_tool_agent.iteration_counter <= 0 
        run_state = getattr(chat_session_obj.workflow_tool_agent, "run_state", None)
        by_code = isinstance(run_state, dict) and bool(run_state.get("by_code"))
        by_code_text = run_state.get("by_code_text") if by_code else None
        workflow = chat_session_obj.get_active_workflow()
        if workflow:
            workflow.context["is_user_command"] = is_user_command
            workflow.context["by_code"] = by_code
            if isinstance(by_code_text, str) and by_code_text.strip():
                # the part's checked text: the validators' ``command_text`` and the command's text for this step
                workflow.context["by_code_text"] = by_code_text

        try:
            # Retry logic for workflow execution
            max_retries = 2
            for attempt in range(max_retries):
                try:
                    return _execute_workflow_query(command, chat_session_obj=chat_session_obj)
                except AlreadyInContextError as e:
                    return reenter_from_parent(command, e)
                except CommandNotFoundError as e:
                    # Deterministic and recoverable: the message says where to go.
                    return str(e)
                except Exception as e:
                    if attempt == max_retries - 1:  # Last attempt
                        message = f"Terminate immediately! Exception processing {command}: {str(e)}"
                        logger.critical(message)                    
                        return message
                    # Continue to next attempt
                    logger.warning(f"Attempt {attempt + 1} failed for command '{command}': {str(e)}")
        finally:
            active = chat_session_obj.get_active_workflow()
            for wf in (workflow, active):
                if wf is not None:
                    wf.context.pop("by_code", None)
                    wf.context.pop("by_code_text", None)
            if isinstance(run_state, dict):
                run_state.pop("by_code", None)
                run_state.pop("by_code_text", None)

    def reenter_from_parent(command: str, refusal: AlreadyInContextError) -> str:
        """Open another instance of the context the agent is in: go_up, then the command.

        A weak model told "go_up first" retries the same command in place many
        times over. Re-opening the SAME instance is refused as before, since
        going up and back in would only repeat it.
        """
        workflow = chat_session_obj.get_active_workflow()
        name, _, instance = context_clause_for(workflow).partition(" ")
        uid = instance.split(" ")[0]
        if uid and uid in command:
            return str(refusal)
        _execute_workflow_query("go_up", chat_session_obj=chat_session_obj)
        try:
            return (f"(Left the current {name} with go_up first.)\n"
                    + _execute_workflow_query(command, chat_session_obj=chat_session_obj))
        except CommandNotFoundError as again:
            return str(again)

    # ``command`` defaults and ``**extra`` collects anything else, so a call with
    # parameters as tool arguments is folded instead of refused (fix-5jss). The
    # Tool below still shows the model the one ``command`` argument.
    def execute_workflow_query(command: str = "", **extra) -> str:
        """
        Takes just a single argument called 'command'.
        Executes the command and returns either a response, or a clarification request.
        Use the "what_can_i_do" tool to get details on available commands, including their names and parameters. Fyi, values in the 'examples' field are fake and for illustration purposes only.
        Commands must be formatted using plain text for command name followed by XML tags enclosing parameter values (if any) as follows: command_name <param1_name>param1_value</param1_name> <param2_name>param2_value</param2_name> ...
        Don't use this tool to respond to a clarification requests in PARAMETER EXTRACTION ERROR state
        """
        # A text the model escaped once too often (every quote escaped) is read with that layer undone, once, here:
        # the folding, the repeat guard, the action log, the value readers and the guards then read one text
        # (bd fix-1x9s).
        if isinstance(command, str):
            command = without_extra_escape_layer(command)
        folded_note = ""
        if extra or not isinstance(command, str):
            name = command if isinstance(command, str) else ""
            for key in _COMMAND_NAME_KEYS:
                name = name or (extra[key] if isinstance(extra.get(key), str) else "")
            command, empty = fold_tool_kwargs(
                command, extra, _parameter_fields(name, chat_session_obj.get_active_workflow()))
            # Read by the ReAct loop into the step span's `folded_command`.
            run_state = getattr(chat_session_obj.workflow_tool_agent, "run_state", None)
            if isinstance(run_state, dict):
                run_state["folded_command"] = command
            # Parameters with no command name: refused here, since intent
            # detection would guess a command from ``key=value`` text.
            if not _COMMAND_NAME_TOKEN.fullmatch((command.split() or [""])[0].lstrip("/")):
                return (f"No command name was given, so nothing ran. Put the command name "
                        f"first in the command string, then its parameters: "
                        f"<command_name> {command}".rstrip())
            # The step's archive row keeps this text as its command: the finish
            # check reads what ran, not the bare ``command`` the model sent.
            folded_alias = current_execute_alias(chat_session_obj.workflow_tool_agent)
            if folded_alias is not None:
                note_folded_command(scope_for_host(chat_session_obj), folded_alias, command)
            folded_note =(f"\n(Ran as: {command} -- parameters go inside the command string."
                           + (f" Not used: {'; '.join(empty)}." if empty else "") + ")")
        # A call that names no workflow command is refused before dispatch (fix-wfxt). Blank text
        # has no command for intent detection to route, and the tool's own name is not a command.
        named = (command.split() or [""])[0].lstrip("/")
        if not named:
            return ("No command was given, so nothing ran. Name a workflow command first, then its "
                    "parameters after it, e.g. <command_name> <param>value</param>.")
        if named.lower() == _COMMAND_TOOL_NAME:
            return (f"{_COMMAND_TOOL_NAME} is this tool, not a workflow command, so nothing ran. "
                    "Name a workflow command first, then its parameters after it.")
        # The context this command RUNS IN, taken before dispatch: a command that
        # moves the context is evidence about the context it ran in.
        alias = current_execute_alias(chat_session_obj.workflow_tool_agent)
        workflow = chat_session_obj.get_active_workflow()
        clause = context_clause_for(workflow)
        context_before = getattr(workflow, "_current_command_context", None)
        # What a nested run this command starts needs to finish this step after a suspension:
        # the command as the action log holds it, and the note on its folded arguments.
        run_state = getattr(chat_session_obj.workflow_tool_agent, "run_state", None)
        if isinstance(run_state, dict):
            run_state["execute_call"] = {"command": command, "folded_note": folded_note, "clause": clause,
                                         "ran_in": getattr(workflow, "_current_command_context_name", None)}
            run_state.pop("ran_on_clause", None)
            run_state.pop("suspended_call", None)
        try:
            response = run_execute_workflow_query(command)
        except AskUserSuspend:
            # The call waits for an approval: the step the reply completes reads it (``settle_approved_run``).
            if isinstance(run_state, dict) and run_state.get("execute_call") is not None:
                run_state["suspended_call"] = run_state["execute_call"]
            raise
        finally:
            if isinstance(run_state, dict):
                run_state.pop("execute_call", None)
        if isinstance(run_state, dict):
            ran_on_clause = run_state.pop("ran_on_clause", None)
            if ran_on_clause is not None:
                clause = ran_on_clause
        workflow_after = chat_session_obj.get_active_workflow()
        context_changed = getattr(workflow_after, "_current_command_context", None) is not context_before
        # Name where the command left the agent: a weak model otherwise reads
        # the context the command ran in as the one it is now in.
        return run_observation(
            alias, clause, response, folded_note=folded_note, context_changed=context_changed,
            now_clause=context_clause_for(workflow_after) if context_changed else None)

    def ask_user(clarification_request: str) -> str:
        """
        Only as the last resort, request clarification for missing information from the human user. Ask at most once about the same thing.
        The clarification_request must be plain text without any formatting.
        Questions to the user must use domain words only; never include command names, context names, or record uids.
        When asking for a name that may contain 'and' or several words, ask the user to wrap the full name in single
        or double quotes.
        Note that using the wrong command name can produce missing information errors. Double-check with the what_can_i_do tool to verify that the correct command name is being used
        """
        # A question this run already asked is not sent again (bd fix-n9z7); checked first, so a blocked ask gets
        # none of an ask's effects (the iteration counter below is not reset for it).
        if (blocked := block_repeated_question(chat_session_obj.workflow_tool_agent, clarification_request)) is not None:
            return blocked
        _clear_blocked_command(chat_session_obj)
        # reset iteration counter, everytime we ask the user
        # reset to -1, because we are dual purposing (iteration_counter <= 0) to check
        # if command passed to execute_workflow_query() originated either:
        # externally or inside agent loop immediately after an ask_user()_call 
        chat_session_obj.workflow_tool_agent.iteration_counter = -1
        if chat_session_obj.user_message_queue is not None:
            return _ask_user_tool(clarification_request, chat_session_obj=chat_session_obj)
        raise AskUserSuspend(clarification_request)

    def search_memory(question: str, alias: str) -> str:
        """
        Answers a question about ONE earlier execute_workflow_query observation.
        alias is the O-number printed on that observation's first line ("Observation O8 (...)") or in its offload label, e.g. O8.
        Goal is to locate values needed to choose the next step: a uid, a count, one field, whether an item is present.
        Offloaded observations are restored for the final answer, so do not search just to collect rows to report.
        question must be clear, relevant and complete sentence
        """
        return search_observation(
            question, alias,
            scope=scope_for_host(chat_session_obj),
            selected_archive=archive_for_path(observability_db_path(chat_session_obj)),
        )

    tools = [
        Tool(what_can_i_do, args={}),
        Tool(execute_workflow_query, args={"command": {"type": "string"}}),
        ask_user,
        # search_memory disabled 2026-10-09: in live runs it retrieved nothing useful; kept for later.
        # search_memory,
    ]

    agent = build_tool_agent(
        chat_session_obj,
        AgentSignature,
        tools,
        max_iters=max_iters,
        on_step_complete=on_step_complete,
    )
    def on_step_end() -> None:
        _end_repeat_step(chat_session_obj)
        end_ask_user_hold_step(agent)

    agent.on_step_end = on_step_end
    # The policy verifier (the workflow's _policy/table.py); nothing without one.
    from fastworkflow.policy.policy_loader import attach_policy

    attach_policy(agent, chat_session_obj)
    return agent


def _previous_turn_summaries_for_planner(chat_session_obj: fastworkflow.ChatSession) -> str:
    """Every completed turn summary for the initial planner (not mid-turn replans)."""
    history = getattr(chat_session_obj, "conversation_history", None)
    messages = getattr(history, "messages", None) if history is not None else None
    if not messages:
        return ""
    lines: list[str] = []
    for turn_number, message in enumerate(messages, start=1):
        if not isinstance(message, dict):
            continue
        summary = message.get("conversation summary") or message.get("conversation_summary")
        if summary:
            lines.append(f"Turn {turn_number}: {summary}")
    return "\n".join(lines)


#: More sub-tasks than this is a list too long to fan out: run the request whole.
MAX_SUBTASKS = 10

#: Output cap (tokens) of one splitter call; ``LLM_SPLIT_MAX_TOKENS`` overrides it. Without a cap
#: the splitter's reasoning can loop for 100k+ characters, past the LM timeout. A capped answer
#: that does not parse gets DSPy's JSON retry (capped too), whose reply is the split when complete. A reply cut off at
#: the cap is never used as the split, even when it parses: with no complete reply ``_split`` retries once, then leaves the
#: request whole (fix-rj86). Set from the largest stored splitter output that
#: did not loop: 17.6k characters, about 4,700 tokens at the fewest characters per token measured
#: on long splitter outputs (3.77; fix-ajir.1).
SPLIT_MAX_TOKENS = 4700


def split_max_tokens() -> int:
    """The splitter's output cap in tokens: ``LLM_SPLIT_MAX_TOKENS``, else ``SPLIT_MAX_TOKENS``."""
    return int(fastworkflow.get_env_var("LLM_SPLIT_MAX_TOKENS", int, default=SPLIT_MAX_TOKENS))


def _split_lm(planner_lm, temperature: float, retry: bool = False):
    """The planner LM as the splitter uses it: ``temperature``, output capped at ``split_max_tokens()``.

    The retry's other temperature is what makes it a new answer. On a planner whose temperature is
    left out (a model that takes only its default, ``dspy_utils.drops_rejected_params``) it would
    change nothing, so the retry skips the response cache instead (fix-z62t).
    """
    if retry and dspy_utils.drops_rejected_params(planner_lm):
        return planner_lm.copy(temperature=temperature, max_tokens=split_max_tokens(), cache=False)
    return planner_lm.copy(temperature=temperature, max_tokens=split_max_tokens())


#: Causes of a failed split already logged at WARNING, as ``(planner model, root error type)``: a misconfigured
#: planner fails every turn the same way, and is logged once per process rather than once per turn.
_SPLIT_FAILURES_WARNED: set[tuple[str, str]] = set()


def _log_split_failure(planner_lm, error: Exception) -> None:
    """Log a split that failed, with its cause: at WARNING the first time this cause is seen, else at DEBUG.

    The cause is the error at the root of the chain: DSPy wraps every provider error in its own type.
    """
    root, seen = error, {id(error)}
    while (inner := root.__cause__ or root.__context__) is not None and id(inner) not in seen:
        root = inner
        seen.add(id(root))
    model = str(getattr(planner_lm, "model", "") or "")
    cause = (model, f"{type(root).__module__}.{type(root).__qualname__}")
    message = f"could not split the request with {model or 'the planner'}; running it whole"
    if cause in _SPLIT_FAILURES_WARNED:
        logger.debug(f"{message} ({type(root).__name__}: {root})")
        return
    _SPLIT_FAILURES_WARNED.add(cause)
    logger.warning(f"{message}. Every split that fails this way runs whole; later ones are logged at DEBUG "
                   f"({type(root).__name__}: {root})", exc_info=error)


_NUMBERED_LINE = re.compile(r"^\s*\d+[.)]\s+(.*\S)\s*$")
#: A numbered-list marker anywhere in a line ("2. ", "3) "), not part of a number such as "3.5".
_INLINE_MARKER = re.compile(r"(?<!\S)(\d{1,2})[.)]\s+")
#: Typographic hyphens a model writes into names it was asked to copy exactly.
_HYPHENS = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-"})


def _split_items(reply: str) -> list[str]:
    """The sub-tasks a splitter reply lists: one per numbered line, and one per item of a numbered list
    written inline on a line ("1. A 2. B 3. C", possibly after reasoning a model wrote in the same field).

    An inline list is the last run that starts at "1." and counts up without a gap; text before it is not a
    sub-task. A stray opening brace or bracket left by the reply's JSON is cut from the end of each item,
    and a DSPy field marker (``[[ ## completed ## ]]``) from anywhere in the reply.
    """
    items: list[str] = []
    reply = strip_field_markers(reply)
    for line in reply.splitlines():
        markers = list(_INLINE_MARKER.finditer(line))
        parts: list[str] = []
        for index in range(len(markers) - 1, -1, -1):
            if markers[index].group(1) != "1":
                continue
            run = [markers[index]]
            for marker in markers[index + 1:]:
                if int(marker.group(1)) != len(run) + 1:
                    break
                run.append(marker)
            if len(run) > 1:
                ends = [marker.start() for marker in run[1:]] + [len(line)]
                parts = [line[marker.end():end] for marker, end in zip(run, ends)]
                break
        if not parts and (match := _NUMBERED_LINE.match(line)):
            parts = [match.group(1)]
        items.extend(re.sub(r"\s*[{\[]+\s*$", "", part.strip()).strip() for part in parts)
    return [item for item in items if item]


#: The built-in splitter's rules: ``SplitIntoSubtasks``'s instructions up to their examples. A workflow that declares
#: ``split_examples`` in ``_commands/_workflow.py`` gets these alone as the instructions, and its examples as demos
#: (``_split_signature``, ``split_demos``; bd fix-qjne.26 stage 3).
SPLIT_RULES = """\
Split the user's request into the separate requests it bundles together.
A sub-task is a request the user could have sent on its own, with its own answer. It is NOT a step: never break one request into the steps needed to carry it out.
- job_types lists kinds of job a request in this workflow may contain, and how each one splits. Use it only to decide how to split: every sub-task is made from the user's own words, never from job_types text, and a job type the user did not ask for is not a sub-task.
- Sentences that only give background (why the user needs it, what is happening to a group) or announce what follows are not sub-tasks.
- Copy the user's own words, and every name exactly as written. A name that contains "and" is one name: keep it whole. Change only what a sub-task needs to make sense on its own: replace words that point to another part of the request ("it", "both", "each of them", "the same treatment", "that group", he/she) with what they refer to, using names.
- When the same work is asked for several named items, make one sub-task per item. What is asked about one item stays together in that item's sub-task.
- Work asked for a group as a whole (every member of a group, a whole list) is one sub-task.
- An item together with the things it refers to is one sub-task, even when the request says it in two sentences.
- Never add, drop or reinterpret any work the user asked for.
- A request that asks for one thing is returned unchanged, as a single sub-task."""

#: The built-in splitter's generic examples, after ``SPLIT_RULES`` in ``SplitIntoSubtasks``'s instructions. A
#: workflow's ``split_examples`` replace them; without those the instructions are the two, as they always were.
SPLIT_GENERIC_EXAMPLES = """\
Example 1
user_query: The job on item Alpha and the job on item Beta both fail: check each item and the thing it feeds. Three people need a new account: Pat Doe, Lee Kim and Sam Roe. Go through the whole Group North list too, every member's record. The case 'Queue stalls at night' is still open, so work it and hand it to one of the owners it names. Max Ong is moving teams, so a new locker for Max Ong.
subtasks:
1. The job on item Alpha fails: check item Alpha and the thing it feeds.
2. The job on item Beta fails: check item Beta and the thing it feeds.
3. Pat Doe needs a new account.
4. Lee Kim needs a new account.
5. Sam Roe needs a new account.
6. Go through the whole Group North list, every member's record.
7. The case 'Queue stalls at night' is still open: work it and hand it to one of the owners it names.
8. Max Ong is moving teams: a new locker for Max Ong.

Example 2
user_query: Show me Pat Doe's record, its owner and the items attached to it.
subtasks:
1. Show me Pat Doe's record, its owner and the items attached to it.

Example 3
user_query: Find item Alpha and tell me who uses it, then list the cases it has.
subtasks:
1. Find item Alpha and tell me who uses it.
2. List the cases item Alpha has."""


class SplitIntoSubtasks(dspy.Signature):
    __doc__ = f"{SPLIT_RULES}\n\n{SPLIT_GENERIC_EXAMPLES}"

    job_types: str = dspy.InputField(desc="kinds of job a request may contain, and how each one splits")
    user_query: str = dspy.InputField()
    subtasks: str = dspy.OutputField(desc="the sub-tasks as a numbered list, one per line")


def warm_workflow(workflow_folderpath: str) -> None:
    """At startup: say once, without ``JEV_API_KEY``, which classifier checks of the workflow's fields are inactive
    (``_warn_missing_jev_key``). Never raises."""
    if _jev_lm() is None:   # the classifier checks of execution commands' fields need the key (2.46)
        try:
            _warn_missing_jev_key(workflow_folderpath)
        except Exception as error:  # noqa: BLE001 - warm-up must not stop startup
            logger.debug(f"workflow warm-up: no classifier check listing for {workflow_folderpath}: {error}")


#: The workflow's own settings file, ``_commands/_workflow.py``: its ``class Context`` holds the workflow-level
#: request-reading settings (see ``split_settings``). The whole workflow is a context with this one settings file.
WORKFLOW_FILE = "_workflow.py"
#: The removed spelling of those settings: a ``_split.py`` file anywhere in ``_commands/`` fails the load.
REMOVED_SPLIT_FILE = "_split.py"
#: The workflow-level settings, the only public members ``class Context`` of ``_workflow.py`` may have.
WORKFLOW_SETTINGS = ("split_examples", "identifier_patterns", "subject_hints")


@dataclasses.dataclass(frozen=True)
class SplitExample:
    """One splitter example: the request (``user_query``, "" when the example states none) and the sub-tasks it
    splits into, in order."""

    user_query: str
    subtasks: tuple[str, ...]


#: The most examples a workflow's ``split_examples`` may declare. Each example is one demo of the splitter call (each
#: demo repeats the call's job list, "(none)" since bd fix-5tmy); 12 is twice the six examples that did the work
#: measured in bd fix-qjne.26.
MAX_SPLIT_EXAMPLES = 12


@dataclasses.dataclass(frozen=True)
class SplitSettings:
    """What a workflow's ``_commands/_workflow.py`` (its ``class Context``) sets for the split stage; the defaults
    when absent."""

    #: The workflow's own examples (``split_examples``), given to the splitter as demos in place of the generic
    #: examples of its instructions; () when it declares none.
    examples: tuple[SplitExample, ...] = ()
    #: The workflow's identifier formats (``identifier_patterns``).
    identifier_patterns: tuple[re.Pattern, ...] = ()
    #: What the workflow counts as a record, for the referent step (``resolve_referents``), or None.
    subject_hints: str | None = None


def split_settings_from_module(module, path: str) -> SplitSettings:
    """The ``SplitSettings`` the ``class Context`` of a workflow settings file (already imported) declares.

    The file must define ``class Context``; its public members (own or inherited) must be workflow settings
    (``WORKFLOW_SETTINGS``), each optional. Raises CommandFormatError for a malformed one (see
    ``split_settings``).
    """
    context = module.__dict__.get("Context")
    if not isinstance(context, type):
        stray = [name for name in WORKFLOW_SETTINGS if name in module.__dict__]
        raise CommandFormatError(
            f"{path}: defines no class Context: write the workflow's settings ({', '.join(WORKFLOW_SETTINGS)}) as "
            f"class attributes of class Context{f' (it sets {stray[0]} outside a class)' if stray else ''}")
    if stray := [name for name in WORKFLOW_SETTINGS if name in module.__dict__]:
        raise CommandFormatError(
            f"{path}: {stray[0]} is set outside class Context, where it is not read: move it into class Context")
    if hasattr(context, "split_guidance"):
        raise CommandFormatError(
            f"{path}: split_guidance is removed: write split_examples = [(\"<request>\", [\"<part 1>\", \"<part 2>\"]), "
            "...], the workflow's own examples of requests and the parts they split into")
    if hasattr(context, "Signature"):
        raise CommandFormatError(
            f"{path}: a Signature (a replacement splitter prompt) is removed: write split_examples = "
            "[(\"<request>\", [\"<part 1>\", \"<part 2>\"]), ...] for the workflow's own examples; the framework's "
            "splitting rules are not replaceable")
    from fastworkflow.core.command_context_model import CONTEXT_HOOKS

    for name in sorted(name for name in dir(context) if not name.startswith("_") and name not in WORKFLOW_SETTINGS):
        if name in CONTEXT_HOOKS:
            raise CommandFormatError(
                f"{path}: Context.{name} is a context hook, but the workflow is not a record context and has no "
                f"parent: class Context of {WORKFLOW_FILE} holds only the workflow's settings, "
                f"{', '.join(WORKFLOW_SETTINGS)}")
        close = difflib.get_close_matches(name, WORKFLOW_SETTINGS, n=1)
        raise CommandFormatError(
            f"{path}: Context.{name} is not a workflow setting{f'; did you mean {close[0]!r}?' if close else '.'} "
            f"The settings are {', '.join(WORKFLOW_SETTINGS)}; a helper starts with _")
    examples = _declared_split_examples(getattr(context, "split_examples", None), path)
    patterns = getattr(context, "identifier_patterns", ())
    if isinstance(patterns, (str, re.Pattern)) or not isinstance(patterns, (list, tuple)):
        raise CommandFormatError(f"{path}: identifier_patterns must be a list of compiled patterns (re.compile)")
    for pattern in patterns:
        if not isinstance(pattern, re.Pattern):
            raise CommandFormatError(f"{path}: identifier_patterns holds {pattern!r}; write re.compile({pattern!r})")
    hints = getattr(context, "subject_hints", None)
    if hints is not None and not isinstance(hints, str):
        raise CommandFormatError(f"{path}: subject_hints must be a str")
    return SplitSettings(examples=examples, identifier_patterns=tuple(patterns), subject_hints=hints)


def _declared_split_examples(declared, path: str) -> tuple[SplitExample, ...]:
    """The ``split_examples`` of a workflow settings file as ``SplitExample``s; () when it declares none. Raises
    CommandFormatError naming the file and the example for a malformed one (see ``split_settings``)."""
    if declared is None:
        return ()
    shape = 'a non-empty list of (request, parts) pairs, such as [("<request>", ["<part 1>", "<part 2>"])]'
    if not isinstance(declared, list) or not declared:
        raise CommandFormatError(f"{path}: split_examples must be {shape}")
    if len(declared) > MAX_SPLIT_EXAMPLES:
        raise CommandFormatError(
            f"{path}: split_examples holds {len(declared)} examples, more than {MAX_SPLIT_EXAMPLES}: each one repeats "
            "the workflow's job list in every splitter call; keep the ones that show this workflow's own rules")
    examples = []
    for number, item in enumerate(declared, start=1):
        where = f"{path}: split_examples example {number}"
        if not (isinstance(item, tuple) and len(item) == 2):
            raise CommandFormatError(f"{where} must be a (request, parts) pair; split_examples must be {shape}")
        request, parts = item
        if not (isinstance(request, str) and request.strip()):
            raise CommandFormatError(f"{where}: the request must be a non-empty str")
        if not (isinstance(parts, list) and parts and all(isinstance(part, str) and part.strip() for part in parts)):
            raise CommandFormatError(f"{where}: the parts must be a list of at least one non-empty str")
        if len(parts) > MAX_SUBTASKS:
            raise CommandFormatError(
                f"{where}: {len(parts)} parts, more than the {MAX_SUBTASKS} a split may have")
        for part in parts:
            if "\n" in part.strip() or _NUMBERED_LINE.match(part):
                raise CommandFormatError(
                    f"{where}: the part {part.strip()[:60]!r} must be one line without a list number (the framework "
                    "numbers the parts)")
        examples.append(SplitExample(request.strip(), tuple(part.strip() for part in parts)))
    return tuple(examples)


@functools.lru_cache(maxsize=None)
def split_settings(workflow_folderpath: str) -> SplitSettings:
    """The workflow's split settings, from the ``class Context`` of its optional ``_commands/_workflow.py``; the
    defaults without one.

    The whole workflow is a context with its own settings file, ``_commands/_workflow.py`` (beside the global
    commands; its leading ``_`` keeps it from being read as a command or a training input). Its
    ``class Context`` holds the workflow-level request-reading settings as class attributes, each optional; any other
    public member fails the load (a context hook such as ``get_parent`` too: the workflow is not a record context and
    has no parent), and so does a file that defines no ``class Context``:

    - ``split_examples``: the workflow's own examples, as plain data: a non-empty list of at most
      ``MAX_SPLIT_EXAMPLES`` ``(request, parts)`` pairs, the request a non-empty str and the parts a list of one to
      ``MAX_SUBTASKS`` non-empty one-line str without a list number. They REPLACE the generic examples of the built-in
      instructions: the splitter reads ``SPLIT_RULES`` as its instructions and each example as a demo before the real
      request, with the same job list (``split_demos``; bd fix-qjne.26 stage 3). The splitter's rules are the
      framework's and are not replaceable: ``split_guidance`` (a str added to the instructions) and a ``Signature``
      (a replacement prompt) are removed spellings, and a ``Context`` that defines either fails the load naming
      ``split_examples``.
    - ``identifier_patterns``: a list of compiled regular expressions (``re.compile``), the
      workflow's identifier formats (``identifier_patterns``).
    - ``subject_hints``: a str telling the referent step what the workflow counts as a record
      (``resolve_referents``).

    ``_commands/_workflow.py``, where these settings were once written as module attributes, is a removed spelling: a
    workflow that has one fails the load, naming ``_workflow.py``; it is never read.

    The file is imported as a command file is (``python_utils.get_module`` under the workflow's
    package, so package-relative imports work). It is the whole workflow configuration, so a file
    that cannot be imported (an invalid pattern raises in ``re.compile``) fails the load: the error is logged
    and CommandFormatError raised naming the file.
    """
    from fastworkflow.utils import python_utils

    removed = os.path.join(workflow_folderpath, "_commands", REMOVED_SPLIT_FILE)
    if os.path.isfile(removed):
        raise CommandFormatError(_removed_split_file_message(removed))
    path = os.path.join(workflow_folderpath, "_commands", WORKFLOW_FILE)
    if not os.path.isfile(path):
        return SplitSettings()
    try:
        module = python_utils.get_module(path, workflow_folderpath)
    except Exception as exc:  # noqa: BLE001 - reported as the file's error
        logger.error(f"could not import the workflow settings {path}", exc_info=True)
        raise CommandFormatError(f"{path}: could not import the workflow settings: {exc}") from exc
    return split_settings_from_module(module, path)


def _removed_split_file_message(path: str) -> str:
    return (f"{path}: {REMOVED_SPLIT_FILE} is removed: move its settings (split_examples, identifier_patterns, "
            f"subject_hints) to class Context in _commands/{WORKFLOW_FILE}, as class attributes")


def split_file_problems(workflow_folderpath: str) -> list[str]:
    """The mistakes of the workflow settings that do not stop them loading, one ``<file>: <reason>`` each (bd fix-qjne.16).

    - A ``_workflow.py`` anywhere but directly in ``_commands/`` (``_commands/Book/_workflow.py``) is never read: the
      settings come only from ``_commands/_workflow.py``. A ``_split.py`` below ``_commands/`` is the removed spelling
      (the one directly in ``_commands/`` fails the load, ``split_settings``).
    - An ``identifier_patterns`` entry anchored to the whole text can never match inside a message, and the patterns
      are searched inside it: it starts with ``^`` or ``\\A``, or ends with an unescaped ``$`` or ``\\Z``, and was
      not compiled with ``re.MULTILINE`` (with it ``^`` and ``$`` match at a line boundary inside a message).
    """
    root = os.path.join(os.path.abspath(workflow_folderpath), "_commands")
    problems = []
    for folder, directories, files in os.walk(root):
        directories[:] = sorted(d for d in directories if d != "__pycache__")
        if os.path.abspath(folder) == root:
            continue
        for name in (WORKFLOW_FILE, REMOVED_SPLIT_FILE):
            if name in files:
                label = os.path.relpath(os.path.join(folder, name), os.path.dirname(root)).replace(os.sep, "/")
                problems.append(_removed_split_file_message(label) if name == REMOVED_SPLIT_FILE else
                                f"{label}: the workflow settings are read only from _commands/{WORKFLOW_FILE}; this "
                                f"file is ignored here: move its settings there")
    if os.path.isfile(os.path.join(root, WORKFLOW_FILE)):
        try:
            patterns = split_settings(os.path.abspath(workflow_folderpath)).identifier_patterns
        except Exception:  # noqa: BLE001 - a file that does not load is reported by its own load problem
            patterns = ()
        problems.extend(
            f"_commands/{WORKFLOW_FILE}: identifier_patterns holds {pattern.pattern!r}, anchored to the whole text, so "
            "it can never match inside a message: identifier_patterns are searched inside the message; remove the "
            "^ and $ anchors, use \\b for word boundaries"
            for pattern in patterns if _anchored_to_whole_text(pattern))
    return problems


def _anchored_to_whole_text(pattern: re.Pattern) -> bool:
    """Whether *pattern* can only match the whole text: see ``split_file_problems``. Conservative: only a leading
    ``^`` / ``\\A`` or a trailing unescaped ``$`` / ``\\Z`` of a pattern without ``re.MULTILINE`` counts."""
    source = pattern.pattern
    if not isinstance(source, str) or pattern.flags & re.MULTILINE:
        return False
    if source.startswith(("^", "\\A")):
        return True
    for end, escaped in (("$", False), ("Z", True)):
        if source.endswith(end):
            backslashes = len(source[:-1]) - len(source[:-1].rstrip("\\"))
            # an odd run of backslashes before the end escapes it (``\$`` is a dollar; ``\Z`` is the anchor)
            if (backslashes % 2 == 1) == escaped:
                return True
    return False


def identifier_patterns(workflow_folderpath: str) -> tuple[re.Pattern, ...]:
    """The workflow's identifier patterns (``identifier_patterns`` of its optional ``_commands/_workflow.py``).

    Each match in a request is a subject for the split merge (``split_merge.merge_subtasks``),
    like a quoted name: the framework knows no workflow's identifier formats.
    """
    return split_settings(workflow_folderpath).identifier_patterns


@functools.lru_cache(maxsize=None)
def _split_signature(workflow_folderpath: str) -> type[dspy.Signature]:
    """``SplitIntoSubtasks``, with the workflow's ``_commands/_workflow.py`` applied: with its ``split_examples``, the
    built-in rules alone (``SPLIT_RULES``; the examples are demos, ``split_demos``), else unchanged."""
    if split_settings(workflow_folderpath).examples:
        return SplitIntoSubtasks.with_instructions(SPLIT_RULES)
    return SplitIntoSubtasks


def split_demos(workflow_folderpath: str | None, job_types: str) -> list[dspy.Example]:
    """The workflow's ``split_examples`` as the splitter's demos, in order (none without them): each carries the
    request as ``user_query``, *job_types* (the job list of the call, the same text the real request is given: "(none)"
    from ``_split``, bd fix-5tmy) and the
    parts as the numbered list a splitter reply is read as (``subtasks``). No reasoning text is given."""
    examples = split_settings(workflow_folderpath).examples if workflow_folderpath else ()
    return [dspy.Example(job_types=job_types, user_query=example.user_query,
                         subtasks="\n".join(f"{n}. {part}" for n, part in enumerate(example.subtasks, start=1)))
            .with_inputs("job_types", "user_query") for example in examples]


#: ``prompt_source`` on the ``fw.split`` span: the splitter's own instructions, or the built-in rules with a
#: workflow's ``split_examples`` as demos in place of the generic examples.
SPLIT_PROMPT_BUILT_IN = "built_in"
SPLIT_PROMPT_BUILT_IN_AND_WORKFLOW = "built_in+workflow"


def split_prompt(workflow_folderpath: str | None) -> dict[str, str]:
    """Which splitter prompt is in force for the workflow (bd fix-qjne.26 stage 0): ``{"digest", "source"}``.

    ``digest`` is the first 12 hex characters of the SHA-256 of the splitter signature's instructions and of each
    field's name and description, in order (the turn's optional ``conversation`` field is not part of it), then of
    each declared example's request and parts (``split_examples``; not the job list its demo carries, which is the
    call's), so two splits with the same digest were asked with the same prompt text. ``source`` is
    ``SPLIT_PROMPT_BUILT_IN_AND_WORKFLOW`` when the workflow's ``_commands/_workflow.py`` declares ``split_examples``
    (the built-in rules and its examples), else ``SPLIT_PROMPT_BUILT_IN`` (also for None). A workflow settings file that does not load raises as
    ``split_settings`` does."""
    signature = _split_signature(workflow_folderpath) if workflow_folderpath else SplitIntoSubtasks
    settings = split_settings(workflow_folderpath) if workflow_folderpath else SplitSettings()
    parts = [signature.instructions or ""]
    for name, field in signature.fields.items():
        parts.append(f"{name}: {(field.json_schema_extra or {}).get('desc', '')}")
    for example in settings.examples:
        parts.append(f"example: {example.user_query}")
        parts.extend(f"{n}. {part}" for n, part in enumerate(example.subtasks, start=1))
    digest = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:12]
    source = SPLIT_PROMPT_BUILT_IN_AND_WORKFLOW if settings.examples else SPLIT_PROMPT_BUILT_IN
    return {"digest": digest, "source": source}


#: What the splitter is given as its job list (``job_types``; bd fix-5tmy). Given the workflow's commands, the splitter
#: wrote steps in the list's own ``- name: description`` shape instead of the user's words (a replay of four library
#: requests: 14 such steps of 41 with the list, 0 of 50 without; the recorded runs without it: 0 of 275), so it gets
#: none. The one-job gate keeps the list (``_job_types_for``).
SPLITTER_JOB_TYPES = "(none)"


def _job_types_for(workflow) -> str:
    """The job list the one-job gate is given (``job_types``; the splitter gets ``SPLITTER_JOB_TYPES``, bd fix-5tmy):
    one ``- name: description`` line per application command a request can ask for where *workflow* stands
    (``no_agent_mode.available_commands``: the request's scope path, the framework's core and review commands left out,
    by name), the description being the command's ``Signature`` docstring on one line. "(none)" with no workflow or no
    such command.

    Above a cap the lines are ``- name`` only (bd fix-ourv), so the gate's prompt does not grow with every docstring of
    a large workflow: described while there are fewer commands than ``intent_detector.MATCHER_MAX_OPTIONS``, the most
    options (the commands plus ``none``) one call of the same remote decision model is offered with their
    descriptions, so the gate is never given more described commands than one matcher call is. The cap counts commands,
    not characters, so how long the docstrings are never decides it."""
    from fastworkflow.core import no_agent_mode
    from fastworkflow.intent.intent_detector import MATCHER_MAX_OPTIONS

    if workflow is None or not getattr(workflow, "folderpath", None):
        return "(none)"
    commands = no_agent_mode.available_commands(workflow)
    described = len(commands) < MATCHER_MAX_OPTIONS
    return "\n".join(f"- {c['name']}: {c['description']}" if described and c.get("description") else f"- {c['name']}"
                     for c in commands) or "(none)"


#: The remote matcher shows at most this many of a command's ``plain_utterances`` (its first ones) after its
#: description, to bound the prompt.
MATCHER_EXAMPLES = 9


#: The planner's instructions (the planner signatures use them as their docstring unchanged).
PLANNER_INSTRUCTIONS = """
    Carefully review the user_query and generate a next steps sequence based only on available commands.
    Walk the graph of commands based on the 'available_from' hints to build the most appropriate command sequence.
    Use names and values exactly as written in the user_query; never abbreviate or reword them.

    IMPORTANT: 9 times out of 10 information can be found via available commands. However, when generating the plan:
    - If required information is missing and cannot be found via commands, explicitly specify in the plan that the user needs to be consulted
    - If confirmation is needed before proceeding, explicitly specify in the plan that user confirmation is required
    """


def planner_commands_text(current_workflow) -> str:
    """The planner's listing: every context's commands."""
    return CommandMetadataAPI.get_all_contexts_command_display_text(
        subject_workflow_path=current_workflow.folderpath,
        cme_workflow_path=fastworkflow.get_internal_workflow_path("command_metadata_extraction"),
        active_context_name=current_workflow._current_command_context_name,
        navigation_workflow=current_workflow,
    )


def planner_listing_text(current_workflow, sub_task: str) -> str:
    """The planner's listing for *sub_task* (run_listing.run_listing_text). Production (no experiment arm, the default
    FULL): ``planner_commands_text``, byte for byte. The experiment selector ``THRESHOLD`` gives it while it is at most
    ``run_listing.FULL_LISTING_MAX_CHARS``, else the trained-head shortlist; ``COMMAND_SHORTLIST`` gives the shortlist."""
    from fastworkflow.agent import run_listing

    arm = run_listing.effective_listing_arm(current_workflow)
    if arm == run_listing.FULL:
        return planner_commands_text(current_workflow)
    return run_listing.run_listing_text(current_workflow, sub_task, arm=arm)


def sub_task_commands_text(chat_session_obj, sub_task: str) -> str:
    """The ``available_commands`` of a sub-task's run (run_listing.run_listing_text). Production (no experiment arm,
    the default FULL): ``_what_can_i_do``, byte for byte. The experiment selector ``THRESHOLD`` gives it while it is at
    most ``run_listing.FULL_LISTING_MAX_CHARS``, else the trained-head shortlist; ``COMMAND_SHORTLIST`` gives the
    shortlist."""
    from fastworkflow.agent import run_listing

    arm = run_listing.effective_listing_arm(chat_session_obj.get_active_workflow())
    full = _what_can_i_do(chat_session_obj)
    if arm == run_listing.FULL:
        return full
    return run_listing.run_listing_text(chat_session_obj.get_active_workflow(), sub_task, arm=arm,
                                        full=full)


#: A section header of the planner's listing: the active context's, the one a command enters, or the
#: scope of a command callable here by its name (3.9, Catalogs: an enclosing context, or the global scope).
_LISTING_SECTION = re.compile(
    r"^Commands available (?:in the current context\b"
    r"|after entering the (?P<context>\S+) context\b"
    r"|here from (?:the (?P<here>\S+) context|(?P<scope>the global scope))\b)")
#: A command's own line in the planner's listing (its block starts here).
_LISTING_COMMAND = re.compile(r"^- ([A-Za-z_][A-Za-z0-9_]*)\s*$")


@functools.lru_cache(maxsize=None)
def _jev_lm():
    """The Jev (dspy.experimental TypeSafe) LM, or None without a JEV_API_KEY."""
    # default="" (not None): get_env_var warns about a variable that is missing and has no default,
    # and the missing key is the INFO line of 3.9, not a warning.
    key = fastworkflow.get_env_var("JEV_API_KEY", default="")
    if not key:
        return None
    lm = TypeSafe(api_key=key, cache=dspy_utils.lm_cache_enabled())
    lm.fastworkflow_role = "JEV"    # its model-call spans say whose call it is (``dspy_logger``), as a role's LM does
    return lm


@functools.lru_cache(maxsize=None)
def _warn_missing_jev_key(workflow_folderpath: str) -> None:
    """The INFO line of design 3.9, once per workflow folder per process, when ``JEV_API_KEY`` is not set and a field of
    the workflow's commands carries a classifier check (``classifier_confirms``): those checks are inactive."""
    from fastworkflow.observation_offloading.facts import workflow_signatures
    from fastworkflow.parameters.command_arguments import option_command

    fields = []
    for name, signature in sorted(workflow_signatures(workflow_folderpath).items()):
        model = getattr(signature, "Input", None)
        if isinstance(model, type):
            fields += [f"{name}.{p.name}" for p in option_command(model, name).params if p.verify]
    if fields:
        logger.info(f"{workflow_folderpath}: JEV_API_KEY is not set: the classifier checks of "
                    f"{', '.join(fields)} are inactive.")


def _choice_value_and_probability(choice) -> tuple[str, float]:
    value = str(choice.value)
    return value, float((choice.probabilities or {}).get(value, choice.confidence))


def _template_text(steps: tuple[str, ...]) -> str:
    lines = "\n".join(f"- {step}" for step in steps)
    return (f"A job like this is usually done as:\n{lines}\n"
            "Adapt this to the request: drop steps it does not need and add steps it asks for.")


#: A reply's non-answer intent applies only at or above this Jev probability.
REPLY_INTENT_THRESHOLD = 0.5
REPLY_INTENTS = (
    ("answer", "The reply gives a value or direction for the work to go on, or asks a question back about the "
               "request (which one, what are the options): the agent answers it and asks again."),
    ("stop_asking", "The reply explicitly asks the agent to stop asking questions: 'stop asking', 'just do it', "
                    "'don't ask me again', 'never mind'. A question back or a hesitation is never this."),
    ("abort", "The reply asks to stop, cancel or abort the work."),
    ("wait", "The reply asks for a moment or says the user is checking, or hesitates ('hmm', 'let me "
             "think', 'one sec'); it gives no value and asks nothing."),
    ("not_known", "The reply says the user does not know, or cannot give, what was asked ('no idea', 'I don't know "
                  "the full name', 'I can't tell you that'); it gives no value, and asking again will not get one."),
)

#: The explicit requests to stop being asked. stop_asking needs one of these in the reply as well as Jev's
#: choice (see classify_user_reply): a question back or a hesitation never stops the asking. The patterns are
#: general families (a verb of stopping + asking/questions/pestering; "no more questions"; "don't ask me
#: (about) that/this/it (again)"; "did not ask me about that again"), not the wording of any one test set.
_STOP_ASKING_REQUEST = re.compile(
    r"\b(?:stop\s+(?:(?:with\s+)?the\s+)?(?:asking|questions?)"
    r"|(?:quit|stop)\s+(?:with\s+the\s+)?(?:asking|questions?|pestering|bugging|hassling|badgering|nagging)"
    r"|no\s+(?:more|further)\s+questions?"
    r"|(?:don'?t|do\s+not|never)\s+ask(?:\s+me)?(?:\s+(?:about\s+)?(?:that|this|it))?"
    r"(?:\s+(?:again|anymore|any\s+more))?"
    r"|(?:did\s+not|didn'?t|would\s+not|wouldn'?t|won'?t)\s+ask\s+me(?:\s+about\s+(?:that|this|it))?"
    r"(?:\s+(?:again|anymore|any\s+more))?"
    r"|just\s+do\s+it|no\s+need\s+to\s+ask|never\s*mind)\b",
    re.IGNORECASE,
)


class ClassifyReply(dspy.Signature):
    """Decide what a user's reply to the agent's clarification request does.

    Four readings are easy to confuse. A question back ("which one do you mean?", "what are the
    options?") is "answer": the agent answers it and asks again, so it is not a request to stop asking.
    A hesitation ("hmm", "let me think") is "wait": the user will answer in a moment. A reply that says
    the user does not know or cannot give it ("no idea", "I don't know the full name") is "not_known":
    no answer is coming. Only an explicit request to stop being asked ("stop asking", "just do it",
    "don't ask me again", "never mind") is "stop_asking".
    """

    question: str = dspy.InputField(desc="the clarification request the agent asked the user")
    reply: str = dspy.InputField(desc="the user's reply")
    intent: Choice[REPLY_INTENTS] = dspy.OutputField(
        desc="What does the reply do? A question back is answer; a hesitation is wait; a reply that the user "
             "does not know it is not_known; stop_asking only for an explicit request to stop being asked.")


def _reply_wait_enabled() -> bool:
    """False when FW_JEV_REPLY_WAIT is set to off, 0 or false (case-insensitive)."""
    value = str(fastworkflow.get_env_var("FW_JEV_REPLY_WAIT", default="on"))
    return value.strip().lower() not in {"off", "0", "false"}


def _classify_reply_predictor():
    """The predictor for ClassifyReply; with FW_JEV_REPLY_WAIT off, "wait" is not an offered option."""
    if _reply_wait_enabled():
        return dspy.Predict(ClassifyReply)
    options = tuple(option for option in REPLY_INTENTS if option[0] != "wait")
    return dspy.Predict(ClassifyReply.with_updated_fields("intent", type_=Choice[options]))


def classify_user_reply(reply: str, question: str) -> str:
    """The reply's intent: "abort", "stop_asking", "wait", "not_known", or "answer" (the default).

    "not_known" is a reply that the user does not know or cannot give what was asked: no answer is coming, so
    the question is not asked again (`_post_ask_user_response`). Like every non-answer intent it is Jev's reading
    alone, at REPLY_INTENT_THRESHOLD; no phrase list decides it.

    "wait" is a hesitation ("hold on", "one sec"): the user has not answered yet. Any non-answer
    intent needs Jev to be confident at REPLY_INTENT_THRESHOLD. With FW_JEV_REPLY_WAIT off, "wait"
    is not offered to Jev at all, so the result is one of the other three.

    "stop_asking" is also vetoed by a deterministic guard: it stands only when the reply holds an
    explicit request to stop being asked (_STOP_ASKING_REQUEST). A question back or a hesitation that
    Jev reads as stop_asking becomes "answer", so ask_user stays available for the turn. A stop phrase
    that also carries an answer value still stands as stop_asking: the value check that would have
    caught it was dropped (fix-jd9o.12, owner decision). Measured on a fresh set, that check vetoed 5
    of 10 real stops, while without it about 1 in 130 value replies that also say "stop asking" is
    taken as a stop. A stop only ends asking for that turn, so the trade favours the real stops.

    Never raises: without a Jev key, or on a failure, the reply is taken as an answer. That is the
    same rule on both paths: stop_asking needs Jev's reading and an explicit request, and without a
    key there is no reading, so the reply is an answer.
    """
    jev_lm = _jev_lm()
    if jev_lm is None:
        return "answer"
    try:
        predictor = _classify_reply_predictor()
        with dspy_utils.role_context("JEV", jev_lm):
            choice = predictor(question=question, reply=reply).intent
        value, probability = _choice_value_and_probability(choice)
        logger.info(f"reply intent for {reply!r}: {value} (confidence {probability:.2f})")
        if value == "stop_asking" and not _STOP_ASKING_REQUEST.search(reply):
            logger.info(f"reply intent {value!r} vetoed: the reply holds no explicit request to stop asking")
            return "answer"
        if value != "answer" and probability >= REPLY_INTENT_THRESHOLD:
            return value
        return "answer"
    except Exception as error:  # noqa: BLE001 - the reply is then taken as an answer; never fail the turn
        from fastworkflow.intent import remote_outage

        remote_outage.report(error, "reply intent")
        return "answer"


def command_match_signature(options: tuple):
    """The signature of the model matcher engine's one call (``intent_detector.MatcherEngine``): which of
    *options* (``(name, description)`` pairs, ``none`` among them) a message asks for, given the commands
    listed by scope. Defined here, where ``Choice`` annotations are evaluated, not kept as text."""

    class MatchCommand(dspy.Signature):
        """Decide which command a message to a workflow asks for."""

        message: str = dspy.InputField(desc="the message sent to the workflow")
        commands: str = dspy.InputField(
            desc="the available commands grouped by scope, the scope the user is in first, one per line as "
                 "'- name: description', some followed by example messages for that command (e.g. ...)")
        command: Choice[options] = dspy.OutputField(
            desc="Which command does the message ask for? 'none' if none of them fits.")

    return MatchCommand


#: Phrases that point at other parts of the request instead of naming them; a sub-task with one is broken.
_UNRESOLVED_REFERENCE = re.compile(
    r"\b(?:each of them|both of them|all of them)\b", re.IGNORECASE)


#: A brace placeholder the model left in a sub-task ("{HIGHER_RISK_PERSON} carries more risk"): an identifier, or
#: words, in braces. "{}", "{ }" and JSON-ish text ('{"a": 1}', '{1}') do not match: they start with no letter.
_BRACE_PLACEHOLDER = re.compile(r"\{[A-Za-z][A-Za-z0-9_ ]*\}")

#: The same in square brackets ("[Person 1 name] starts on the roster") and a numbered label that opens a sub-task
#: ("Control 1: who is in it"); both are the model's stand-ins for a record, not text of the request.
_SQUARE_PLACEHOLDER = re.compile(r"\[[A-Za-z][A-Za-z0-9_ ]*\]")
_NUMBERED_OPENER = re.compile(r"^\s*[A-Za-z]+(?: [A-Za-z]+)? \d+\s*:")


def _invented_placeholders(text: str, user_query: str) -> list[str]:
    """The placeholders of ``text`` ({NAME}, [Person 1 name], an "X N:" opener) whose exact text is not in the
    user's request (a request may hold them)."""
    found = _BRACE_PLACEHOLDER.findall(text) + _SQUARE_PLACEHOLDER.findall(text)
    opener = _NUMBERED_OPENER.match(text)
    if opener:
        found.append(opener.group(0).strip())
    return [p for p in found if p not in user_query]


def _visibly_broken(subtasks: list[str], user_query: str = "") -> bool:
    """Two identical sub-tasks, one that still refers to the rest of the request ("each of them"), or one with
    a brace placeholder the request does not contain."""
    return (len(set(subtasks)) < len(subtasks)
            or any(_UNRESOLVED_REFERENCE.search(t) or _invented_placeholders(t, user_query) for t in subtasks))


def _whole_if_placeholder(user_query: str, subtasks: list[str], rules: list[str] | None = None) -> list[str]:
    """The request whole when a chosen sub-task still holds a placeholder the request does not (it would be
    shown, approved, and then fail downstream as a name)."""
    if any(_invented_placeholders(t, user_query) for t in subtasks):
        logger.warning("a sub-task still holds an unresolved placeholder; leaving the request whole")
        if rules is not None:
            rules.append("whole_if_placeholder")
        return [user_query]
    return subtasks


def _breakage(user_query: str, subtasks: list[str], workflow_folderpath: str | None) -> tuple[int, int]:
    """How broken a visibly broken split is, for choosing between two: (the request's records named by more
    than one sub-task, each extra naming once; the sub-tasks with a leftover reference).

    A record in two sub-tasks is a job split twice, or a summary sub-task repeating jobs the others hold
    ("Quarterly review of A, B and C: each of them ...", next to A's, B's and C's own), or a job the model
    invented for a record another sub-task already covers; the merge then runs those jobs twice.
    """
    references = sum(bool(_UNRESOLVED_REFERENCE.search(t)) for t in subtasks)
    try:
        identifiers = identifier_patterns(workflow_folderpath) if workflow_folderpath else ()
        known = request_subjects(user_query, identifiers)
        in_request = subjects_in(user_query, known, identifiers)
        named = [s for t in subtasks for s in subjects_in(t, known, identifiers) if s in in_request]
    except Exception:  # noqa: BLE001 - only a tie-break; never fail the turn
        logger.warning("could not count the records the split names twice", exc_info=True)
        named = []
    return len(named) - len(set(named)), references


#: The splitter's ``conversation`` input (added only when the turn has earlier turns, so a first turn's prompt is
#: unchanged): the earlier turns' summaries, for words of the new request that point back to them.
SPLIT_CONVERSATION_DESC = ("earlier turns of the conversation, for resolving words of user_query that point back to "
                           "them ('its loans' after a turn about Dune). Background only: nothing in it is a "
                           "sub-task, and a sub-task takes from it only the name such a word refers to")


#: The turn's recorder of its split (bd fix-hfqv, recording only): ``recording_split`` sets it, ``split_into_subtasks``
#: fills it. A caller that did not set one records nothing, and a replaced ``split_into_subtasks`` fills nothing.
_split_recorder: contextvars.ContextVar[dict | None] = contextvars.ContextVar("fw_split_recorder", default=None)


@contextlib.contextmanager
def recording_split():
    """A dict that ``split_into_subtasks`` fills when the model was asked to split the request inside the block, with
    ``request``, ``raw`` (the model's sub-tasks of the attempt used, before any code rule), ``merged`` (the list the
    turn runs with), ``changed_by`` (the code steps that changed it, in order; absent when none) and ``attempts``
    (model calls made), ``failed`` when the split gave no answer (``SPLIT_FAILED_CUT_OFF``, ``SPLIT_FAILED_ERROR``),
    ``prompt_digest`` and ``prompt_source`` (``split_prompt``) when the splitter's prompt was built, and ``gate`` (the
    one-job gate's verdict, ``_one_job_gate``) when the gate was asked. A request the gate kept whole has ``raw`` empty,
    ``merged`` the request, ``attempts`` 0 and no prompt keys. It stays empty when no split was asked for."""
    record: dict = {}
    token = _split_recorder.set(record)
    try:
        yield record
    finally:
        _split_recorder.reset(token)


#: The one-job gate in front of the splitter (bd fix-qjne.26): the remote decision model is asked whether the request
#: is one job, and a confident "one" runs it as one part with no splitter call. ``FW_SPLIT_GATE_THRESHOLD`` (workflow env)
#: is the bar, read in one place (``split_gate_threshold``); ``off`` turns the gate off. Measured on 167 labelled requests
#: of one large workflow, three asks each: at 0.9, 83% of the single-part requests skipped the splitter and no
#: multi-part one did. The default is 0.85: on that workflow's benchmark (168 tasks, two arms) it skipped no multi-part
#: request (highest score on one 0.69), and the requests scoring between 0.85 and 0.9 were all single-part, including
#: the over-splits that cost lines. It was chosen on the tasks it was tested on, from one workflow: a workflow that sees
#: a multi-part request kept whole should raise it.
SPLIT_GATE_THRESHOLD_SETTING = "FW_SPLIT_GATE_THRESHOLD"
DEFAULT_SPLIT_GATE_THRESHOLD = 0.85
SPLIT_GATE_OFF = "off"

_ONE_OR_SEVERAL = (
    ("one", "The request asks for one job: one thing to look up or do, or several details about one named "
            "thing that one kind of job covers, or one action over several records handled together."),
    ("several", "The request asks for two or more separate jobs: different named things that each need their "
                "own work, or different kinds of work, done one after another."),
)


class OneOrSeveralJobs(dspy.Signature):
    """Decide whether a request sent to a workflow asks for one job or for several separate jobs."""

    request: str = dspy.InputField(desc="the request sent to the workflow")
    job_types: str = dspy.InputField(desc="kinds of job a request may contain, and how each one splits")
    jobs: Choice[_ONE_OR_SEVERAL] = dspy.OutputField(
        desc="Does the request ask for one job or for several separate jobs? "
             "Several details or records that one kind of job covers are one job.")


def split_gate_threshold() -> float | None:
    """The one-job gate's bar: ``FW_SPLIT_GATE_THRESHOLD``, a number above 0 and at most 1 (default 0.85; any other
    value warns once and is the default), or None when it is ``off``."""
    from fastworkflow.train.intent_model_layout import parse_threshold

    raw = fastworkflow.get_env_var(SPLIT_GATE_THRESHOLD_SETTING, default="")
    if str(raw if raw is not None else "").strip().lower() == SPLIT_GATE_OFF:
        return None
    return parse_threshold(raw, DEFAULT_SPLIT_GATE_THRESHOLD, SPLIT_GATE_THRESHOLD_SETTING)


def _one_job_gate(user_query: str, job_types: str) -> dict | None:
    """The one-job gate's verdict, ``{score, label, threshold, skipped}`` (``score`` is the probability of "one",
    ``skipped`` whether the splitter is skipped), or None when it was not asked: no remote decision model, the gate
    ``off``, or a failed call (reported through ``remote_outage``; the splitter then runs). The request and the workflow's
    job list (``_job_types_for``; the splitter is given none, bd fix-5tmy) are the inputs."""
    jev_lm = _jev_lm()
    if jev_lm is None:
        return None
    threshold = split_gate_threshold()
    if threshold is None:
        return None
    # The gate's own span, in the split stage (bd fix-qjne.34): its model call is the span's child.
    host = tracing.current_host()
    span = tracing.start_span(host, tracing.SPAN_SPLIT_GATE, attributes={"threshold": threshold})
    try:
        with dspy_utils.role_context("JEV", jev_lm):
            choice = dspy.Predict(OneOrSeveralJobs)(request=user_query, job_types=job_types).jobs
        label, probability = _choice_value_and_probability(choice)
        score = probability if label == "one" else float((choice.probabilities or {}).get("one", 1.0 - probability))
    except Exception as error:  # noqa: BLE001 - the gate is an optimisation; the splitter runs
        from fastworkflow.intent import remote_outage

        remote_outage.report(error, "split gate")
        tracing.end_span(host, span, status=tracing.STATUS_ERROR,
                         attributes={"score": None, "label": None, "skipped": False})
        return None
    skipped = label == "one" and score >= threshold
    tracing.end_span(host, span, attributes={"score": score, "label": label, "skipped": skipped})
    logger.info(f"split gate: {label} (p(one) {score:.2f}, bar {threshold}); "
                f"{'the request is one part, no split' if skipped else 'the splitter runs'}")
    return {"score": score, "label": label, "threshold": threshold, "skipped": skipped}


def split_into_subtasks(user_query: str, planner_lm=None,
                        workflow_folderpath: str | None = None, conversation: str = "", workflow=None) -> list[str]:
    """The request as independent sub-tasks, in order (``_split``); the split is also recorded for the turn's span when a
    ``recording_split`` block is open. *workflow* (where the request is sent) gives the one-job gate its job list
    (``_job_types_for``)."""
    state: dict = {}
    result = _split(user_query, planner_lm, workflow_folderpath, conversation, state, workflow=workflow)
    record = _split_recorder.get()
    if record is not None and (state.get("attempts") or state.get("gate")):
        record.update(request=user_query, raw=list(state.get("raw", [])), merged=[str(t) for t in result],
                      attempts=state.get("attempts", 0))
        if state.get("gate"):
            record["gate"] = dict(state["gate"])
        if state.get("rules"):
            record["changed_by"] = list(state["rules"])
        if state.get("doubts"):
            record["doubts"] = list(state["doubts"])
        if state.get("failed"):
            record["failed"] = state["failed"]
        if state.get("prompt"):
            record["prompt_digest"] = state["prompt"]["digest"]
            record["prompt_source"] = state["prompt"]["source"]
    return result


#: ``failed`` on the ``fw.split`` span (and on the ``fw.split.splitter`` span of the attempt): why the split gave no answer and the request ran as one part. Every
#: answer stopped at the output cap (the retry without the reasoning field included), or the model call raised.
SPLIT_FAILED_CUT_OFF = "cut_off"
SPLIT_FAILED_ERROR = "error"


def _split(user_query: str, planner_lm, workflow_folderpath: str | None, conversation: str,
           state: dict, workflow=None) -> list[str]:
    """The request as independent sub-tasks, in order; ``[user_query]`` when it is not split.
    ``state`` is filled for the recording: ``attempts``, ``raw``, ``rules`` and ``prompt`` (``split_prompt``).

    ``user_query`` is the user's new request only: it is what the merge treats as the request (its ground truth,
    and the text it returns when everything merges back into one job). ``conversation`` (optional) is the
    earlier turns' summaries, given to the splitter as a separate input (``SPLIT_CONVERSATION_DESC``) so it can
    resolve references to them; the merge reads it only so that a name taken from it is not an invention, and
    never returns it (fix-bydz).

    One call on the planner LM: the split is about the request, not about how to carry it out. The one-job gate before
    it reads the commands a request can ask for where *workflow* stands (``_job_types_for``); the splitter itself is
    given no job list (``SPLITTER_JOB_TYPES``, bd fix-5tmy), so it splits on the request's own words.
    Any failure, an empty answer, or more than MAX_SUBTASKS sub-tasks leaves the
    request whole. A reply cut off at ``split_max_tokens()`` is never parsed into a split, even
    when it parses (a field header written mid-reasoning, e.g. the output template
    echoed back, parses as "{subtasks}"). A complete reply is the answer whichever adapter produced it: the library's
    own fallback inside the same call (its JSON retry of a cut-off first reply) is used when its reply was complete.
    Only a call with no complete reply that parsed gets the one retry, without the free
    reasoning field (where the model loops), and a second cut-off reply leaves the
    request whole, recorded as a failed split (``state["failed"]``) and logged. A non-empty sub-tasks field with no numbered item (``it``) is
    visibly broken too and gets the same one retry. When both replies are visibly broken, the
    one that names fewer of the request's records in two sub-tasks is used (``_breakage``).
    The model's split then goes through ``split_merge.merge_subtasks`` (code only), which joins parts that are not independent jobs and returns the
    request whole when one job is left.
    """
    if planner_lm is None:
        planner_lm = dspy_utils.get_lm("LLM_PLANNER")
    job_types = _job_types_for(workflow)
    # The one-job gate: a confident "one" from the remote decision model is the request as one part, as a split the
    # model left whole returns it, and the splitter is not called (``state["attempts"]`` stays unset: 0 calls).
    gate = _one_job_gate(user_query, job_types)
    if gate is not None:
        state["gate"] = gate
        if gate["skipped"]:
            return [user_query]
    # Temperature 0 makes the first attempt less random, not repeatable: the same request can still split
    # differently from one run to the next (the provider is not deterministic at 0). A split that is
    # visibly broken or cut off at the cap is retried once at 0.7, which also misses the LM cache.
    # A split whose only flaw is a leftover reference ("each of them") is still
    # better than none, so it is kept when the retry does not fix it; when both
    # attempts are like that, the less broken one (``_breakage``; the first on a tie).
    # A model that refuses a temperature (Bedrock Claude Haiku 5.5 takes only 1) is called again
    # without it (``dspy_utils.call_dropping_rejected_params``); its retry skips the cache (``_split_lm``).
    usable: list[list[str]] = []
    raws: dict[tuple, list[str]] = {}
    rules: list[str] = state.setdefault("rules", [])
    cut_off = False
    for attempt, temperature in enumerate((0.0, 0.7)):
        state["attempts"] = attempt + 1
        replies: list = []
        # A reply that stopped at the output cap is the model looping in its free reasoning text: the one retry then
        # asks for the sub-tasks without the reasoning field (``dspy.Predict``), the same signature and instructions.
        reasoned = not cut_off

        def split(lm) -> str:
            with dspy_utils.role_context("LLM_PLANNER", lm, adapter=CommandsSystemPreludeAdapter()):
                signature = _split_signature(workflow_folderpath) if workflow_folderpath else SplitIntoSubtasks
                state["prompt"] = split_prompt(workflow_folderpath)
                inputs = {"job_types": SPLITTER_JOB_TYPES, "user_query": user_query}
                if conversation:
                    signature = signature.insert(
                        1, "conversation", dspy.InputField(desc=SPLIT_CONVERSATION_DESC), type_=str)
                    inputs["conversation"] = conversation
                module = dspy.ChainOfThought(signature) if reasoned else dspy.Predict(signature)
                demos = split_demos(workflow_folderpath, SPLITTER_JOB_TYPES)
                for predictor in module.predictors() if demos else ():
                    predictor.demos = demos
                return module(**inputs).subtasks or ""

        # One span per model attempt, in the split stage (bd fix-qjne.34): its model call is the span's child.
        host = tracing.current_host()
        splitter = tracing.start_span(host, tracing.SPAN_SPLIT_SPLITTER, attributes={"attempt": attempt + 1})
        try:
            with watch_cut_off_replies() as replies:
                text = dspy_utils.call_dropping_rejected_params(
                    _split_lm(planner_lm, temperature, retry=attempt > 0), split)
        except Exception as error:  # noqa: BLE001 - splitting is an optimisation; never fail the turn
            if any(replies):
                logger.warning(f"the split was cut off at {split_max_tokens()} tokens and did not parse")
                tracing.end_span(host, splitter, attributes={"raw": None, "failed": SPLIT_FAILED_CUT_OFF})
                cut_off = True
                continue
            tracing.end_span(host, splitter, status=tracing.STATUS_ERROR,
                             attributes={"raw": None, "failed": SPLIT_FAILED_ERROR})
            _log_split_failure(planner_lm, error)
            state["failed"] = SPLIT_FAILED_ERROR
            return [user_query]
        if replies and replies[-1]:
            # The reply that parsed stopped at the cap: whatever parsed is not the model's answer. The parsed reply is
            # always the call's last one, so a complete fallback reply (the library's JSON retry of a cut-off first
            # reply, inside the same call) is the answer and is used.
            logger.warning(f"the split was cut off at {split_max_tokens()} tokens; not using it")
            tracing.end_span(host, splitter, attributes={"raw": None, "failed": SPLIT_FAILED_CUT_OFF})
            cut_off = True
            continue
        cut_off = False
        subtasks = [without_repeated_clauses(item.translate(_HYPHENS)) for item in _split_items(text)]
        state["raw"] = list(subtasks)
        tracing.end_span(host, splitter, attributes={"raw": list(subtasks), "failed": None})
        # Disabled after benchmark pass 4 (fix-kdag never fired in 840 runs):
        # if not subtasks and text.strip():
        #     # A non-empty sub-tasks field with no numbered item ("it") is a visibly broken reply: retried once.
        #     logger.warning("the split listed no numbered sub-task; retrying once")
        #     continue
        if len(subtasks) > MAX_SUBTASKS:
            # The number of items is never a reason to run the request whole: the list is brought down to the cap
            # (copies dropped, then parts joined). Only a split that listed nothing, or a reduction that failed, is whole.
            reduction = _reduced_to_cap(user_query, subtasks, workflow_folderpath, conversation)
            if reduction is None:
                return [user_query]
            rules.append("reduced_to_cap")
            if reduction.merged:
                return _whole_if_placeholder(
                    user_query, _with_referents(user_query, reduction.items, workflow_folderpath), rules)
            subtasks = reduction.items
        if not subtasks:
            return [user_query]
        if not _visibly_broken(subtasks, user_query):
            return _whole_if_placeholder(
                user_query, _merged(user_query, subtasks, workflow_folderpath, conversation, rules, state.setdefault("doubts", [])), rules)
        # A sub-task the model listed twice is one job: the list without its copies is a candidate too.
        unique = list(dict.fromkeys(subtasks))
        if len(unique) >= 2:
            usable.append(unique)
            raws[tuple(unique)] = list(state["raw"])
    if not usable:
        if cut_off:
            # every answer stopped at the cap: the request runs as one part, and the turn says so (span and log)
            state["failed"] = SPLIT_FAILED_CUT_OFF
            logger.warning(f"the split failed: every answer stopped at {split_max_tokens()} tokens; the request runs "
                           "as one part")
        return [user_query]
    best = min(usable, key=lambda subtasks: _breakage(user_query, subtasks, workflow_folderpath))
    state["raw"] = raws[tuple(best)]
    state["doubts"] = []   # only the doubts of the split that is kept
    return _whole_if_placeholder(user_query, _merged(user_query, best, workflow_folderpath, conversation, rules, state.setdefault("doubts", [])), rules)


def _with_referents(user_query: str, items: list[str], workflow_folderpath: str | None) -> list[str]:
    """``resolve_referents`` on the sub-tasks that are not joined. A joined one (``JoinedSubtask``) keeps its text and parts."""
    if len(items) < 2:
        return items
    plain = [item for item in items if not isinstance(item, JoinedSubtask)]
    resolved = iter(resolve_referents(user_query, plain, workflow_folderpath))
    return [item if isinstance(item, JoinedSubtask) else next(resolved) for item in items]


def _reduced_to_cap(user_query: str, subtasks: list[str], workflow_folderpath: str | None,
                    conversation: str) -> Reduction | None:
    """``split_merge.reduce_to_cap`` on a split of more than MAX_SUBTASKS items, with Jev's checks when there is
    a key (near copies, same request); None if it fails. Nothing is labelled.

    Jev calls: at most ``REDUCTION_JEV_CALLS`` here, plus at most two per remaining sub-task in ``resolve_referents``.
    """
    try:
        identifiers = identifier_patterns(workflow_folderpath) if workflow_folderpath else ()
        reduction = reduce_to_cap(
            user_query, subtasks, MAX_SUBTASKS, identifiers, context=conversation,
            same_job=_same_request_check(user_query),
            near_copy=_same_request_check(user_query, NEAR_COPY_THRESHOLD),
            label=None)
        logger.info(f"the split listed {len(subtasks)} sub-tasks, over {MAX_SUBTASKS}: reduced to "
                    f"{len(reduction.items)} ({reduction.jev_calls} Jev calls)")
        return reduction
    except Exception:  # noqa: BLE001 - never fail the turn
        logger.warning("could not reduce a split over the cap", exc_info=True)
        return None


def _merged(user_query: str, subtasks: list[str], workflow_folderpath: str | None = None,
            conversation: str = "", rules: list[str] | None = None,
            doubts: list[dict] | None = None) -> list[str]:
    """``split_merge.merge_subtasks`` on the model's split; the split unchanged if the merge fails. *doubts* collects
    the rewrites the merge did not make because they would have dropped a name the part carried (``merge_subtasks``).

    With a Jev key, rule 3's joins (a sub-task naming no subject, or the same subjects as the one before it)
    are Jev's call (``_same_request_check``); without one, the lexical rule joins them as before.
    One sub-task is one job, returned as the request the user wrote: the model's rewrite of a single job can
    drop the words that qualify it (a leading record phrase), and nothing else restores them.
    """
    if sum(1 for item in subtasks if item and item.strip()) < 2:
        return [user_query]
    applied: list[str] = []
    # The merge's own span, in the split stage (bd fix-qjne.34): its model calls (rule 3's checks) are its children.
    host = tracing.current_host()
    span = tracing.start_span(host, tracing.SPAN_SPLIT_MERGE)
    try:
        identifiers = identifier_patterns(workflow_folderpath) if workflow_folderpath else ()
        merged = merge_subtasks(user_query, subtasks, identifiers, same_job=_same_request_check(user_query),
                                context=conversation, applied=applied, doubts=doubts)
    except Exception:  # noqa: BLE001 - the merge is a clean-up; never fail the turn
        logger.warning("could not merge the split; keeping it as the model gave it", exc_info=True)
        tracing.end_span(host, span, status=tracing.STATUS_ERROR,
                         attributes={"merged": None, "rules": list(applied) or None, "doubts": None})
        return subtasks
    tracing.end_span(host, span, attributes={"merged": [str(text) for text in merged], "rules": list(applied) or None,
                                             "doubts": list(doubts) if doubts else None})
    if rules is not None:
        rules.extend(applied)
    return resolve_referents(user_query, merged, workflow_folderpath) if len(merged) > 1 else merged


#: Rule 3 of the merge joins two adjacent sub-tasks (no subject, or the same subjects) only when Jev says they are
#: one request at or above this probability; below it they stay two jobs. Calibrated on the fix-bydz diagnosis
#: requests (library example and planning tutorial, Nemotron splits): Jev gave independent jobs 0.00-0.01 and steps
#: of one job 0.27-0.99, so the bar is low and only a confident "separate" keeps two parts apart.
SAME_REQUEST_THRESHOLD = 0.2

#: A near copy (over the cap) is dropped only when Jev says it is one request with at least this probability.
NEAR_COPY_THRESHOLD = 0.9

_SAME_REQUEST_OPTIONS = (
    ("separate", "Two separate requests: each part asks for something of its own and gets its own answer, "
                 "and either could be asked alone."),
    ("one", "One request: the later part is a step of the earlier one; it continues it, or acts on or "
            "narrows what the earlier part finds (find a record, then open it)."),
)


class SameRequest(dspy.Signature):
    """Decide whether two parts cut from a user's request are separate requests or steps of one request."""

    request: str = dspy.InputField(desc="the user's whole request")
    earlier: str = dspy.InputField(desc="a part cut from the request")
    later: str = dspy.InputField(desc="the part cut from the request right after it")
    relation: Choice[_SAME_REQUEST_OPTIONS] = dspy.OutputField(
        desc="Are the two parts separate requests, each needing its own answer, or one request whose "
             "later part is a step of the earlier one?")


def _same_request_check(user_query: str, threshold: float = SAME_REQUEST_THRESHOLD):
    """The merge's rule 3 decision (``split_merge.SameJob``) on Jev, or None without a Jev key.

    ``(earlier, later) -> True`` when Jev says the two parts are one request with probability at least
    ``SAME_REQUEST_THRESHOLD``, False when it says otherwise, None (the lexical rule) when the call fails.
    """
    jev_lm = _jev_lm()
    if jev_lm is None:
        return None

    def same_job(earlier: str, later: str) -> bool | None:
        try:
            with dspy_utils.role_context("JEV", jev_lm):
                choice = dspy.Predict(SameRequest)(request=user_query, earlier=earlier, later=later).relation
            value, probability = _choice_value_and_probability(choice)
            one = probability if value == "one" else float((choice.probabilities or {}).get("one", 1 - probability))
        except Exception:  # noqa: BLE001 - the lexical rule decides; never fail the turn
            logger.warning("could not ask whether two sub-tasks are one request", exc_info=True)
            return None
        logger.info(f"same request? {earlier!r} / {later!r}: {value} (one: {one:.2f})")
        return one >= threshold

    return same_job


#: A sub-task's referent is written in only at or above this Jev probability.
REFERENT_THRESHOLD = 0.5


def resolve_referents(user_query: str, subtasks: list[str], workflow_folderpath: str | None) -> list[str]:
    """Each sub-task with the request's record it acts on but does not name written in (one Jev call each).

    A cut sub-task can lose the record its words point back to: "Tag the customer `x`" after "Ann Lee
    leaves", "Confirm whether Raj Patel is among its holders". For a sub-task that leaves some of
    the request's subjects unnamed, Jev chooses which of them, if any, it is about
    (``split_merge.unnamed_subjects``), told what the workflow counts as a record by its optional
    ``subject_hints`` in ``_commands/_workflow.py``; ``split_merge.with_referent`` writes the choice in. Without a Jev
    key, or on any failure, the sub-tasks are returned unchanged.

    When a record is chosen and the sub-task holds definite descriptions ("the customer", see
    ``split_merge.definite_descriptions``), a second Jev call chooses which of them, if any, stands
    for it, and the record is written in right after it ("Tag the customer Ann Lee `x`"). Code cannot
    tell "the customer `x`" (a person, `x` a tag put on her) from "the report 'x'" (`x` its title)
    without knowing the workflow's kinds of record; the model, given the hints, can.
    """
    jev_lm = _jev_lm()
    if jev_lm is None:
        return subtasks
    turn_progress.emit(turn_progress.STAGE_REFERENTS)
    identifiers = identifier_patterns(workflow_folderpath) if workflow_folderpath else ()
    notes = (split_settings(workflow_folderpath).subject_hints if workflow_folderpath else None) or "(none)"

    def resolved(number: int, text: str) -> str:
        # One span per sub-task, in the split stage (bd fix-qjne.34): its model calls are the span's children.
        host = tracing.current_host()
        span = tracing.start_span(host, tracing.SPAN_SPLIT_REFERENT, attributes={"part": number})
        subject = description = None
        try:
            candidates = unnamed_subjects(user_query, text, identifiers)
            subject = _choose_referent(user_query, text, candidates, notes, jev_lm) if candidates else None
            descriptions = definite_descriptions(text) if subject else []
            description = _choose_description(user_query, text, subject, descriptions, notes, jev_lm) \
                if descriptions else None
            return with_referent(text, subject, description) if subject else text
        except Exception:  # noqa: BLE001 - resolving a referent is a clean-up; never fail the turn
            logger.warning("could not resolve the sub-task's referent", exc_info=True)
            return text
        finally:
            tracing.end_span(host, span, attributes={"subject": subject, "description": description})

    # Each sub-task is resolved from the request and its own original text, never from another's resolved text, so the
    # calls are independent: they wait on Jev together (subtask_pool), and the results keep the sub-tasks' order.
    return subtask_pool.map_in_order([functools.partial(resolved, number, text)
                                      for number, text in enumerate(subtasks, 1)])


def _choose_referent(user_query: str, text: str, candidates: list[str], notes: str, jev_lm) -> str | None:
    options = tuple((name, f"The sub-task acts on or asks about {name} without naming it.") for name in candidates) + (
        ("none", "The sub-task names every record it is about, or is about none of these."),)

    class ChooseReferent(dspy.Signature):
        """Decide which record of the request a sub-task is about without naming it."""

        request: str = dspy.InputField(desc="the user's whole request")
        subtask: str = dspy.InputField(desc="one sub-task cut from the request, run on its own")
        notes: str = dspy.InputField(desc="what this workflow counts as a record, and what it does not")
        record: Choice[options] = dspy.OutputField(
            desc="Which record named in the request, but not in the sub-task, is the sub-task about "
                 "(through words like 'it', 'its', 'that team', 'the customer')? 'none' if it names "
                 "every record it is about.")

    with dspy_utils.role_context("JEV", jev_lm):
        choice = dspy.Predict(ChooseReferent)(request=user_query, subtask=text, notes=notes).record
    value, probability = _choice_value_and_probability(choice)
    logger.info(f"referent for {text!r}: {value} (confidence {probability:.2f})")
    return value if value in candidates and probability >= REFERENT_THRESHOLD else None


def _choose_description(user_query: str, text: str, subject: str, descriptions: list[str], notes: str,
                        jev_lm) -> str | None:
    """Which of the sub-task's definite descriptions ("the customer") stands for ``subject``, if any."""
    options = tuple((phrase, f"'{phrase}' in the sub-task means {subject}.") for phrase in descriptions) + (
        ("none", f"None of these phrases means {subject}; each means something else."),)

    class ChooseDescription(dspy.Signature):
        """Decide which phrase of a sub-task stands for a record the sub-task does not name."""

        request: str = dspy.InputField(desc="the user's whole request")
        subtask: str = dspy.InputField(desc="one sub-task cut from the request, run on its own")
        record: str = dspy.InputField(desc="the record of the request the sub-task is about without naming it")
        notes: str = dspy.InputField(desc="what this workflow counts as a record, and what it does not")
        phrase: Choice[options] = dspy.OutputField(
            desc="Which 'the ...' phrase of the sub-task means the record (as 'the customer' can mean "
                 "a customer named earlier)? 'none' if each phrase means something else, such as a tag, a "
                 "request, another record or a record the work is to find.")

    with dspy_utils.role_context("JEV", jev_lm):
        choice = dspy.Predict(ChooseDescription)(request=user_query, subtask=text, record=subject,
                                                 notes=notes).phrase
    value, probability = _choice_value_and_probability(choice)
    logger.info(f"description of {subject!r} in {text!r}: {value} (confidence {probability:.2f})")
    return value if value in descriptions and probability >= REFERENT_THRESHOLD else None


def build_query_with_next_steps(user_query: str,
    chat_session_obj: fastworkflow.ChatSession, with_agent_inputs_and_trajectory: bool = False,
    planner_lm = None,
    trace_trigger: str | None = None,
    planner_user_query: str | None = None,
    plan_template: str | None = None,
    done_only: bool = False,
    plan_trigger: str | None = None) -> str:
    """
    Generate a todo list.
    Return a string that combine the user query and todo list

    Args:
        user_query: The user's natural language query
        chat_session_obj: The active chat session
        with_agent_inputs_and_trajectory: Whether to include agent trajectory for replanning
        planner_lm: Optional planner LM to use (if None, uses LLM_PLANNER from env)
        trace_trigger: What re-triggered planning mid-turn (e.g.
            "ask_user_response", "parameter_extraction_error"). None means the
            part's first plan; set, it is the fw.plan span's ``trigger``.
        planner_user_query: Current-turn text for the planner LLM only. When prior
            turns are supplied via ``previous_turn_summaries``, pass the raw user
            message here so ``user_query`` (often a refined string that already
            embeds recent summaries) is not duplicated in the planner prompt.
        plan_template: Optional text for the planner only (the bound command, or the closest commands), appended to
            the request in the planner prompt (not in the returned string). Used on the turn's initial plan, not on a
            replan.
        done_only: With a trajectory, return only the "what's done" summary.
        plan_trigger: Why a first plan is made, for its span only (``handoff``: a run that hit the step cap is
            continued; ``review``: the review's starting plan of a step that goes to the agent, bd fix-5puk).
    """
    current_workflow = chat_session_obj.get_active_workflow()
    base_docstring = PLANNER_INSTRUCTIONS
    # The plain-text planner.
    class TaskPlannerTextSignature(dspy.Signature):
        __doc__ = base_docstring
        user_query: str = dspy.InputField()
        next_steps: str = dspy.OutputField(desc="task descriptions as a numbered list of short sentences separated by line breaks")

    class TaskPlannerTextWithTrajectoryAndAgentInputsSignature(dspy.Signature):
        __doc__ = base_docstring
        agent_inputs: dict = dspy.InputField()
        agent_trajectory: dict = dspy.InputField()
        user_response: str = dspy.InputField(desc="the user's latest response, empty for a progress check")
        whats_done: str = dspy.OutputField(desc="concise summary of what the agent_trajectory has accomplished so far, including key values found")
        next_steps: str = dspy.OutputField(desc="the remaining tasks of the original plan, revised for what is done, as a numbered list of short sentences separated by line breaks")

    class TaskPlannerTextWithPreviousTurnSummariesSignature(dspy.Signature):
        __doc__ = base_docstring
        user_query: str = dspy.InputField()
        previous_turn_summaries: str = dspy.InputField(
            desc="Summaries of every completed turn before this one, oldest first"
        )
        next_steps: str = dspy.OutputField(desc="task descriptions as a numbered list of short sentences separated by line breaks")

    available_commands = planner_listing_text(current_workflow, user_query)

    # Use provided planner_lm if available (distillation mode), else build from env
    if planner_lm is None:
        planner_lm = dspy_utils.get_lm("LLM_PLANNER")
    agent_adapter = CommandsSystemPreludeAdapter()

    # One fw.plan per plan, a child of the part it plans for (bd fix-qjne.34): `trigger` is what planned again mid-turn
    # (trace_trigger), else the caller's reason for a first plan (*plan_trigger*: handoff, review), else initial. The
    # steps that follow carry its id (``tracing.note_plan``).
    span = tracing.start_span(
        chat_session_obj,
        tracing.SPAN_PLAN,
        kind=tracing.KIND_LLM,
        attributes={
            "model": getattr(planner_lm, "model", None),
            "trigger": trace_trigger or plan_trigger or "initial",
        },
    )

    def with_template(text: str) -> str:
        return f"{text}\n\n{plan_template}" if plan_template else text

    initial_plan = trace_trigger is None and not with_agent_inputs_and_trajectory
    previous_turn_summaries = _previous_turn_summaries_for_planner(chat_session_obj) if initial_plan else ""
    request_text = (planner_user_query if previous_turn_summaries and planner_user_query is not None
                    else user_query)

    def plan_with():
        if with_agent_inputs_and_trajectory:
            workflow_tool_agent = chat_session_obj.workflow_tool_agent
            task_planner_func = dspy.ChainOfThought(TaskPlannerTextWithTrajectoryAndAgentInputsSignature)
            agent_inputs, agent_trajectory = workflow_tool_agent.planner_view()
            cleaned_agent_inputs = {k: v for k, v in agent_inputs.items() if k != "available_commands"}
            return task_planner_func(
                agent_inputs = cleaned_agent_inputs,
                agent_trajectory = agent_trajectory,
                user_response = user_query,
                available_commands=available_commands) # Note that this is not part of the signature. It is extra metadata that will be picked up by the CommandsSystemPreludeAdapter
        if previous_turn_summaries:
            task_planner_func = dspy.ChainOfThought(
                TaskPlannerTextWithPreviousTurnSummariesSignature
            )
            return task_planner_func(
                user_query=with_template(request_text),
                previous_turn_summaries=previous_turn_summaries,
                available_commands=available_commands,
            )
        task_planner_func = dspy.ChainOfThought(TaskPlannerTextSignature)
        return task_planner_func(
            user_query=with_template(user_query),
            available_commands=available_commands) # Note that this is not part of the signature. It is extra metadata that will be picked up by the CommandsSystemPreludeAdapter

    try:
        with dspy_utils.role_context("LLM_PLANNER", planner_lm, adapter=agent_adapter):
            prediction = plan_with()
            plan_text = strip_field_markers(prediction.next_steps).strip()
            plan_source = PLAN_SOURCE_PLANNER if plan_text else "none"
    except BaseException:
        tracing.end_span(chat_session_obj, span, status=tracing.STATUS_ERROR)
        raise
    tracing.end_span(
        chat_session_obj,
        span,
        attributes={
            "plan": plan_text,
            "plan_source": plan_source,
        },
    )
    tracing.note_plan(chat_session_obj, span)

    if not with_agent_inputs_and_trajectory:
        # The run's initial plan, with its line breaks, for the finish check.
        chat_session_obj._initial_plan_text = plan_text

    # A mid-turn replan with nothing remaining still reports what's done and says to finish.
    if not plan_text and not with_agent_inputs_and_trajectory:
        return user_query

    generated_plan = plan_text.split()
    _capture_plan(chat_session_obj, user_query, plan_text, getattr(prediction, 'reasoning', ''))

    steps_formatted = " ".join(generated_plan)
    if with_agent_inputs_and_trajectory:
        whats_done = getattr(prediction, "whats_done", "") or ""
        if done_only:
            return whats_done
        sections = [f"User Query:\n{user_query}"] if user_query else []
        sections.append(f"What's done:\n{whats_done}")
        sections.append(
            f"What remains (execute these next steps):\n{steps_formatted}"
            if steps_formatted else
            "Nothing left to do. Call finish now."
        )
        return "\n\n".join(sections)
    return next_steps_query(user_query, plan_text)


def next_steps_query(user_query: str, plan_text: str) -> str:
    """The text the agent is given for a run's first plan: *user_query* with *plan_text*'s steps after "Execute these next
    steps:", the plan's words joined by single spaces (as every first plan has been sent); *user_query* alone when there
    is no plan. ``build_query_with_next_steps`` returns it for a plan the planner made, and ``query_with_shown_plan`` for
    the starting plan the review showed (bd fix-5puk)."""
    steps_formatted = " ".join((plan_text or "").split())
    if not steps_formatted:
        return user_query
    return f"{user_query}\n\nExecute these next steps:\n{steps_formatted}"


def _capture_plan(chat_session_obj, user_query: str, plan_text: str, reasoning: str = "") -> None:
    """Record a plan the agent is given for distillation, when a capture list is on the session (set only during a
    ``DistillationSession`` planning pass): the plans of a pass, in the order the agent got them."""
    planning_capture = getattr(chat_session_obj, '_planning_steps_capture', None)
    if planning_capture is not None:
        from fastworkflow.evaluation.distillation import PlanningStep
        planning_capture.append(PlanningStep(
            step_number=len(planning_capture),
            user_query=user_query,
            generated_plan=plan_text.split(),
            reasoning=reasoning or "",
        ))


#: ``fw.plan`` ``plan_source`` of a run's first plan that is the starting plan the review showed (bd fix-5puk): the
#: planner's, unedited (``review``), or the user's own (``user``).
PLAN_SOURCE_REVIEW = "review"
PLAN_SOURCE_USER = "user"
#: ``fw.plan`` ``plan_source`` of a plan the planner model wrote at the run (bd fix-xmir; was ``text``, which named it
#: against the removed structured planner); ``none`` when it wrote no plan.
PLAN_SOURCE_PLANNER = "planner"


def query_with_shown_plan(user_query: str, chat_session_obj, plan_text: str, plan_source: str) -> str:
    """The run's first plan when the review showed the step its starting plan (bd fix-5puk, owner decision D1: what the
    review showed is what runs): no planner, no template and no typed planning call. *plan_text* becomes the run's
    initial plan (``_initial_plan_text``, so the finish check reads it), an ``fw.plan`` span records it with trigger
    ``initial`` and *plan_source* (``PLAN_SOURCE_REVIEW`` or ``PLAN_SOURCE_USER``) and no model, the steps that follow
    carry its id (``tracing.note_plan``), a distillation capture gets it, and the agent's text is
    ``next_steps_query(user_query, plan_text)``."""
    span = tracing.start_span(chat_session_obj, tracing.SPAN_PLAN, kind=tracing.KIND_INTERNAL,
                              attributes={"model": None, "trigger": "initial"})
    # The attributes every fw.plan producer writes (one contract).
    tracing.end_span(chat_session_obj, span, attributes={"plan": plan_text, "plan_source": plan_source})
    tracing.note_plan(chat_session_obj, span)
    chat_session_obj._initial_plan_text = plan_text
    _capture_plan(chat_session_obj, user_query, plan_text)
    return next_steps_query(user_query, plan_text)
