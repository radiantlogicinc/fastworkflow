"""The one step code runs for a part bound to an execution command.

``WorkflowExecutionContext._run_plain_means`` runs a reviewed part bound to an execution command with its reviewed
values. ``BoundCommandStep`` is the step source the turn frame's agent loop takes for that run
(``fastWorkflowReAct.code_steps``): it gives the moves to the command's home record first when
``context_navigation.code_path`` finds a no-value path, then the command itself, each as an ordinary
``execute_workflow_query`` step of the trajectory (so the CME parameter path and its validation, the approval gate,
the look-up-only refusal, the repeat guard, the step spans, the archive and the turn outputs are those of any command
the agent runs). The values were settled before the run (drafted and checked at the gate, shown in the review and
accepted, or given by the user at a value question), so the step is code's (``by_code``) and its dispatch validates
them (the guards that read the values, the type and pattern checks, the ``Input``'s validators with their rewrites)
and no model judges them again: no classifier verdict, no reset of a ``classifier_decides`` value to its default, no
"was this value given" check, no second fill (``InputForParamExtraction.validate_parameters``). When the command ran, its own response is the part's answer (``own_answer``) and the loop takes no
model step (``fastWorkflowReAct._finish_run``). When it did not (a failure, a refusal, no path), ``stop`` says why and
the agent goes on from there with the refusal in its trajectory, or, with no agent model, the part ends as not run.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional

from fastworkflow.parameters import rules
from fastworkflow.utils.logging import logger


def _value_text(value: Any) -> str:
    """*value* as a command step writes it (``finish_check.quote_step_value``; a bool as ``true``/``false``)."""
    from fastworkflow.observation_offloading.finish_check import quote_step_value

    if isinstance(value, bool):
        return "true" if value else "false"
    return quote_step_value(value)


def command_text(name: str, values: Mapping[str, Any]) -> str:
    """The command text that runs *name* (its leaf name) with *values*: ``<command> k=v ...``; a None value is left out."""
    leaf = name.rsplit("/", 1)[-1]
    parts = [f"{key}={_value_text(value)}" for key, value in values.items() if value is not None]
    return f"{leaf} {' '.join(parts)}" if parts else leaf


def unwritable(values: Mapping[str, Any]) -> Optional[str]:
    """Why *values* cannot be sent as a command text, or None.

    A value that is entirely a template token (``rules.placeholder_like``) is no value, and one that holds both quote
    characters cannot be written so that the key=value parser reads it back whole. Such a part is not dispatched:
    the agent (or, with no agent model, the not-run entry) takes it."""
    for key, value in values.items():
        text = "" if value is None else str(value)
        if rules.placeholder_like(text):
            return f"the value of {key} is a placeholder"
        if '"' in text and "'" in text:
            return f"the value of {key} cannot be written as a command"
    return None


def _names(fields: list) -> str:
    """Field names as a sentence lists them: ``a``, ``both a and b``, ``a, b and c``."""
    if len(fields) == 2:
        return f"both {fields[0]} and {fields[1]}"
    return fields[0] if len(fields) == 1 else f"{', '.join(fields[:-1])} and {fields[-1]}"


def take_over_text(goal: str, outcome: str, provenance: Any, call: str, message: str, *,
                   reached_command: bool) -> str:
    """What the agent is given when it takes over a bound step whose code dispatch did not succeed (bd fix-0zlz).

    It never tells the agent to run *call* (the typed line code dispatched) again. It says the call was run and did
    not succeed, with what it answered (*message*); lists under "inputs" the values the request writes for one field or
    the user accepted (``provenance.given``, a ``review_proposals.ValueProvenance``); says of a value the request writes
    fewer times than the call used it which fields used it (``shared``); lists the values worked out from the request
    and not written in it (``inferred``); and asks the agent to run the command again with the values the message is
    about changed. *reached_command*: the command ran and gave the message, else the call was refused before it ran."""
    parts = []
    if provenance.given:
        parts.append("inputs: " + ", ".join(f"{name}={value}" for name, value in provenance.given.items()))
    if outcome:
        parts.append(f"desired outcome: {outcome}")
    head = f"{goal} ({'; '.join(parts)})" if parts else goal
    leaf = call.split()[0] if call.split() else call
    how = ("The command ran and did not succeed (it refused the call or failed)" if reached_command
           else "The call was refused before the command ran")
    message = message.strip()
    lines = [head, "",
             "This call was already run by code for this sub-task and did not succeed:",
             f"    {call}",
             f"{how}. Its message: {message or '(none)'}"]
    for value, times, fields in provenance.shared:
        written = "once" if times == 1 else f"{times} times"
        lines.append(f'"{value}" is written {written} in the request; the call used it for {_names(fields)}.')
    if provenance.inferred:
        lines.append("Values worked out from the request, not written in it: "
                     + ", ".join(f"{name}={_value_text(value)}" for name, value in provenance.inferred.items()))
    if message:
        lines.append("One or more of the values above may be why it did not succeed; the command's message says "
                     "what it takes.")
    lines.append(f"Do not run the same call again. Run {leaf} again with the values the message is about changed and "
                 f"the others kept; use another command only if {leaf} cannot do this.")
    return "\n".join(lines)


def not_done_answer(name: str, call: str, message: str, *, reached_command: bool) -> str:
    """The code-written answer of a bound part whose code dispatch did not succeed and in which no command succeeded
    after it (bd fix-eunu): what was run, that it did not succeed, and the command's own message. No model text: with
    no command output to stand on, any fact the agent's answer stated would be one no command gave."""
    from fastworkflow.utils.display_names import with_raw

    what = ("The command refused the call or failed" if reached_command
            else "The call was refused before the command ran")
    lines = [f"This was not done: {with_raw(name)} did not succeed, and no other command succeeded for it.",
             f"It was run as: {call}",
             f"{what}. Its message: {message.strip() or '(none)'}"]
    return "\n".join(lines)


class BoundCommandStep:
    """The steps code runs for a part bound to execution command *name* (qualified) with *values*.

    ``next()`` gives each ``(thought, command)``: the no-value moves to a context where the command runs, then the
    command. ``ran(step_index, observation)`` is told how each went. ``stop`` is None while steps remain, ``done``
    when the command ran, ``step 1 failed`` or ``no path for step 1`` otherwise, ``stopped`` when the loop was
    stopped. ``own_answer`` is the command's own response (with ``no_agent_mode.ran_note``) once it ran.
    """

    def __init__(self, name: str, values: Mapping[str, Any], *, workflow: Callable[[], Any],
                 runs: Callable[[int], list], outputs: Callable[[], list], outputs_start: int,
                 checked_text: Optional[str] = None):
        self.name = name
        self.command = command_text(name, values)
        #: The text the gate checked the part's values against (``review_proposals.checked_text``). The command's
        #: ``Input`` validators read it as ``command_text`` when the step is dispatched, and the command gets it as its
        #: command text, so the run checks the values against the text the gate and the review did; the typed line
        #: (``command``) is only what is dispatched and parsed. None: the typed line (as an agent's own call).
        self.checked_text = checked_text
        #: Builds the text the agent is given when it takes over after code's dispatch did not succeed
        #: (``take_over_query``, bd fix-0zlz): called with this step, returns the text or None (keep the run's text).
        self.take_over: Optional[Callable[["BoundCommandStep"], Optional[str]]] = None
        self.workflow, self.runs, self.outputs, self.outputs_start = workflow, runs, outputs, outputs_start
        self.stop: Optional[str] = None
        self.count = 0
        self.own_answer: Optional[str] = None
        #: The command's own response, as it gave it (None until it ran).
        self.response: Optional[str] = None
        #: The bound command's output of code's own dispatch (success or failure), or None when that dispatch gave
        #: none (refused before it reached the command, or not dispatched): what the binding record says ran
        #: (bd fix-noiw). An output of the agent's own later call is never this one.
        self.dispatched: Any = None
        #: What code's own dispatch of the command answered when it did not succeed (refused before the command ran,
        #: or the command failed): the failed output's response, else the step's observation. None until then, and
        #: when the dispatch succeeded or never happened (bd fix-ptmn: the finish check reports it as it is).
        self.refusal: Optional[str] = None
        self._dispatch_start: Optional[int] = None
        self._moves: Optional[list[str]] = None
        self._sent = False
        self._move = False

    @property
    def finished(self) -> bool:
        """Whether the command ran: no model step is needed."""
        return self.stop == "done"

    def next(self) -> Optional[tuple[str, str]]:
        """The next ``(thought, command)`` code runs, or None: the command ran, or code stopped."""
        if self.stop is not None:
            return None
        if self._moves is None:
            self._moves = self._path() or []
        if self._moves:
            self._move = True
            return "Run by code to reach the context of step 1.", self._moves.pop(0)
        if self._sent:
            self.stop = "done"
            return None
        self._sent, self._move = True, False
        self._dispatch_start = self._outputs_count()
        return "Step 1 of the plan, run by code.", self.command

    def ran(self, step_index: int, observation: Any) -> None:
        """How the step ``next()`` gave went: a failure stops code; the command's success gives the answer."""
        self.count += 1
        if not self._move:
            self.dispatched = self._dispatched_output()
        if not self._succeeded(step_index, observation):
            refused = "is not available in the current context" in str(observation or "")
            self.stop = "no path for step 1" if refused and not self._move else "step 1 failed"
            if not self._move:
                self.refusal = self._refusal_text(observation)
            return
        if self._move:
            return
        from fastworkflow.core import no_agent_mode

        self.response = self._own_response()
        if self.response is None:
            # Nothing of this command's own succeeded (the step answered for another command): not its answer.
            self.stop = "step 1 failed"
            return
        self.own_answer = no_agent_mode.ran_note(self.response, self.name)

    def take_over_query(self) -> Optional[str]:
        """The text the agent's model steps get in place of the run's own (which told it to run this step) once code's
        dispatch of the command did not succeed (bd fix-0zlz), or None: the command ran, code stopped for the user's
        stop, or no builder was given."""
        if self.take_over is None or self.stop not in ("step 1 failed", "no path for step 1") or self.refusal is None:
            return None
        try:
            return self.take_over(self)
        except Exception as error:  # noqa: BLE001 - the run's own text stands
            logger.warning("take-over text not built: %s: %s", type(error).__name__, error)
            return None

    def _outputs_count(self) -> Optional[int]:
        try:
            return len(list(self.outputs()))
        except Exception:  # noqa: BLE001 - outputs that cannot be read: the dispatch's output is not known
            return None

    def _dispatched_output(self) -> Any:
        """The last output of the bound command that code's dispatch gave (the outputs added since it was sent), or
        None."""
        if self._dispatch_start is None:
            return None
        try:
            outputs = list(self.outputs())[self._dispatch_start:]
        except Exception:  # noqa: BLE001 - outputs that cannot be read: the dispatch's output is not known
            return None
        return next((output for output in reversed(outputs) if output.command_name == self.name), None)

    def _refusal_text(self, observation: Any) -> str:
        """What code's dispatch answered when it did not succeed: the response of the last failed output it gave (the
        command's own, or the parameter stage's refusal before the command ran), else the observation."""
        outputs: list = []
        if self._dispatch_start is not None:
            try:
                outputs = list(self.outputs())[self._dispatch_start:]
            except Exception:  # noqa: BLE001 - outputs that cannot be read: the observation says it
                outputs = []
        failed = next((str(output.command_response.response or "").strip() for output in reversed(outputs)
                       if not output.command_response.success
                       and str(output.command_response.response or "").strip()), "")
        return failed or str(observation or "").strip()

    def _own_response(self) -> Optional[str]:
        """The response of the last successful run of the bound command since the part started, or None."""
        try:
            outputs = list(self.outputs())[self.outputs_start:]
        except Exception:  # noqa: BLE001 - outputs that cannot be read give no answer: the agent writes it
            return None
        for output in reversed(outputs):
            if output.command_name == self.name and output.command_response.success:
                return str(output.command_response.response or "")
        return None

    def _succeeded(self, step_index: int, observation: Any) -> bool:
        """No failure marker and every command run of the step succeeded; the reply for entering the context the
        workflow is already in ran nothing and counts as done."""
        from fastworkflow.core.context_navigation import ALREADY_IN_CONTEXT
        from fastworkflow.observation_offloading.finish_check import run_failed

        text = str(observation or "")
        if run_failed(text):
            return False
        try:
            runs = self.runs(step_index)
        except Exception:  # noqa: BLE001 - runs that cannot be read are not known to succeed
            return False
        return all(run.get("success") for run in runs) if runs else ALREADY_IN_CONTEXT in text

    def _path(self) -> Optional[list[str]]:
        """The no-value moves to a context where the command runs; [] when it runs here or no path is found (the
        command then runs here and its refusal says why)."""
        from fastworkflow.agent.workflow_agent import _explicit_agent_command
        from fastworkflow.core.context_navigation import code_path
        from fastworkflow.engine.command_executor import AlreadyInContextError, CommandNotFoundError

        workflow = self.workflow()
        try:
            _explicit_agent_command(self.command, workflow)
        except AlreadyInContextError:
            return []
        except CommandNotFoundError:
            return code_path(workflow, self.command.split()[0])
        except Exception as error:  # noqa: BLE001 - the step runs, and the tool says what is wrong
            logger.debug("bound command path not computed: %s", error)
            return []
        return []
