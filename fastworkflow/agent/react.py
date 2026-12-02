import json
import logging
import re
import time
from typing import TYPE_CHECKING, Any, Callable, Literal

from litellm import ContextWindowExceededError
from litellm import exceptions as litellm_exceptions

import litellm  # noqa: F401  (must precede dspy; see fastworkflow/utils/dspy_utils.py)
import dspy
from dspy.utils.exceptions import AdapterParseError
from dspy.adapters.types.tool import Tool
from dspy.primitives.module import Module
from dspy.signatures.signature import ensure_signature

from fastworkflow.observability import tracing
from fastworkflow.utils.dspy_logger import DSPyForward
from fastworkflow.engine.suspension import (
    STOPPED_ANSWER,
    STOPPED_NOT_RUN,
    AskUserSuspend,
    NoSuspendedAgentStateError,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from dspy.signatures.signature import Signature


class fastWorkflowReAct(Module):
    # Called after each completed tool step (not on suspension); class default for agents built via __new__.
    on_step_end: Callable[[], None] | None = None
    # Asked when the agent picks ``finish``, up to ``FINISH_REVIEWS_PER_RUN`` times per run:
    # ``(trajectory, iters_left)`` -> a note that replaces the finish observation and sends the agent back to
    # the loop, or None to finish. Set by the caller per run (the finish check).
    finish_reviewer: Callable[[dict[str, Any], int], str | None] | None = None
    # The steps code runs before the loop (``planning_phases.CodeSteps``), for the next
    # forward() only: set by the caller per run, taken (and cleared) by forward().
    code_steps: Any = None
    # No-agent mode (fastworkflow.core.no_agent_mode): set by the caller before each run. The run takes no model
    # step: code runs the steps it can, and the run then ends (``_finish_run``) with an empty answer, leaving
    # ``last_code.stop`` for the caller to read.
    no_model: bool = False
    # The conversation's policy (``fastworkflow.policy.policy_runtime.AgentPolicy``), set by
    # ``policy_loader.attach_policy`` when the workflow has _policy/table.py; None
    # otherwise, and then nothing below changes behaviour.
    policy: Any = None
    # False while this run is not the last of its user turn (a sub-task or skill
    # phase with more to come): the finish policy is skipped, since a later run
    # carries the rest of the request. Set by the caller per run.
    policy_final_run: bool = True
    # A stop the user asked for (bd fix-sd2t): asked at each step boundary of ``_run_loop``; True ends the run with
    # the code-written stopped answer and no further model call. Set by the caller on the turn frame's agent only
    # (``WorkflowExecutionContext._stop_now``); None on every other agent, and on agents built via __new__.
    should_stop: Callable[[], bool] | None = None

    def __init__(self, signature: type["Signature"], tools: list[Callable], max_iters: int = 10,
                 on_step_complete: Callable[[int, dict], bool] | None = None):
        """
        ReAct stands for "Reasoning and Acting," a popular paradigm for building tool-using agents.
        In this approach, the language model is iteratively provided with a list of tools and has
        to reason about the current situation. The model decides whether to call a tool to gather more
        information or to finish the task based on its reasoning process. The DSPy version of ReAct is
        generalized to work over any signature, thanks to signature polymorphism.

        Args:
            signature: The signature of the module, which defines the input and output of the react module.
            tools (list[Callable]): A list of functions, callable objects, or `dspy.Tool` instances.
            max_iters (Optional[int]): The maximum number of iterations to run. Defaults to 10.

        Example:

        ```python
        def get_weather(city: str) -> str:
            return f"The weather in {city} is sunny."

        react = dspy.ReAct(signature="question->answer", tools=[get_weather])
        pred = react(question="What is the weather in Tokyo?")
        ```
        """
        super().__init__()
        self.signature = signature = ensure_signature(signature)
        self.max_iters = max_iters
        self.iteration_counter = 0
        tools = [t if isinstance(t, Tool) else Tool(t) for t in tools]
        tools = {tool.name: tool for tool in tools}

        inputs = ", ".join([f"`{k}`" for k in signature.input_fields.keys()])
        outputs = ", ".join([f"`{k}`" for k in signature.output_fields.keys()])
        instr = [f"{signature.instructions}\n"] if signature.instructions else []

        instr.extend(
            [
                f"You are an Agent. In each episode, you will be given the fields {inputs} as input. And you can see your past trajectory so far.",
                f"Your goal is to use one or more of the supplied tools to collect any necessary information for producing {outputs}.\n",
                "To do this, you will interleave next_thought, next_tool_name, and next_tool_args in each turn, and also when finishing the task.",
                "After each tool call, you receive a resulting observation, which gets appended to your trajectory.\n",
                "When writing next_thought, you may reason about the current situation and plan for future steps.",
                "When selecting the next_tool_name and its next_tool_args, the tool must be one of:\n",
            ]
        )

        # ``**_``: arguments the model passes to finish are ignored, so finish
        # never fails and the finish reviewer always runs (fix-njhf).
        tools["finish"] = Tool(
            func=lambda **_: "Completed.",
            name="finish",
            desc=f"Marks the task as complete. That is, signals that all information for producing the outputs, i.e. {outputs}, are now available to be extracted.",
            args={},
        )

        fallback_signature = dspy.Signature(
            {**signature.input_fields, **signature.output_fields},
            signature.instructions,
        ).append("trajectory", dspy.InputField(), type_=str)

        self.tools = tools
        self._instructions_head = instr
        self._disabled_tools: frozenset[str] = frozenset()
        self.react = dspy.Predict(self._react_signature())
        self.extract = dspy.ChainOfThought(fallback_signature)

        self.inputs = {}
        self.trajectory: dict[str, Any] = {}
        # Caller-owned state for one executor run; reset in forward().
        self.run_state: dict[str, Any] = {}
        # The questions this run asked the user (workflow_agent's repeat guard, bd fix-n9z7), keyed by the
        # question's normalised text: {"reply", "intent", "blocks"}; and the guard's hold on ask_user (None, "next",
        # "step" or "run"). Reset in forward(); kept with a suspension, as disabled_tools is.
        self.ask_memory: dict[str, dict[str, Any]] = {}
        self.ask_user_hold: str | None = None
        self._on_step_complete = on_step_complete
        # Caller hooks, None on a plain agent. step_floor is the lowest index the next step may
        # take; on_iteration is asked after each counted step and returning False ends the run.
        self.step_floor: Callable[[], int] | None = None
        self.on_iteration: Callable[[], bool] | None = None
        self._suspended: dict[str, Any] | None = None
        # The CodeSteps the last run was given, kept for the phase run that reads its count
        # after a resume. In-process only, like the code of a suspended step.
        self.last_code: Any = None
        # True when the most recent _run_loop ended because max_iters was
        # reached without the agent selecting the `finish` tool.
        self._exhausted_last_run = False
        # True when the most recent _run_loop ended because ``should_stop`` said so. Everything after the loop
        # reads this latch, never the live flag, so a stop that arrives after a run finished keeps its answer.
        self._stopped_last_run = False
        # How many times the context-window fallback has fired in this process.
        # Only read as a delta around one call (to tell an extract
        # that overflowed from one that did not).
        self._truncation_count = 0
        # Steps the fallback has dropped from the model's view of self.trajectory
        # in the current turn. The canonical trajectory is never trimmed.
        self._dropped_steps = 0

    _disabled_tools: frozenset[str] = frozenset()  # class default: agents built via __new__ (tests) have none

    @property
    def disabled_tools(self) -> frozenset[str]:
        """Tools the agent may not use now: not listed to the model, refused if called.

        Assign a collection to change it; the ReAct signature is rebuilt to match.
        """
        return self._disabled_tools

    @disabled_tools.setter
    def disabled_tools(self, names) -> None:
        self._disabled_tools = frozenset(names)
        self.react.signature = self._react_signature()

    def _react_signature(self):
        """The ReAct signature, listing the tools that are not disabled."""
        enabled = {name: tool for name, tool in self.tools.items() if name not in self._disabled_tools}
        instr = [
            *self._instructions_head,
            *(f"({idx + 1}) {tool}" for idx, tool in enumerate(enabled.values())),
            "When providing `next_tool_args`, the value inside the field must be in JSON format",
        ]
        # Build the ReAct signature with trajectory input.
        # available_commands is injected into system message by CommandsSystemPreludeAdapter
        # (see fastworkflow/agent/chat_adapter.py) and is NOT included in the trajectory
        # formatting to avoid token bloat across iterations.
        return (
            dspy.Signature({**self.signature.input_fields}, "\n".join(instr))
            .append("trajectory", dspy.InputField(), type_=str)
            .append("next_thought", dspy.OutputField(), type_=str)
            .append("next_tool_name", dspy.OutputField(), type_=Literal[tuple(enabled.keys())])
            .append("next_tool_args", dspy.OutputField(), type_=dict[str, Any])
        )

    def clear_suspension(self) -> None:
        """Drop any in-memory suspended ReAct state (used on abort/finalize)."""
        self._suspended = None

    def export_suspended(self) -> dict[str, Any] | None:
        """Return a JSON-serializable copy of suspended ReAct state, or None."""
        if self._suspended is None:
            return None
        return {
            "trajectory": dict(self._suspended["trajectory"]),
            "idx": self._suspended["idx"],
            "input_args": dict(self._suspended["input_args"]),
            "max_iters": self._suspended["max_iters"],
            "clarification": self._suspended.get("clarification"),
            "iteration_counter": self.iteration_counter,
            "dropped_steps": self._dropped_steps,
            "disabled_tools": sorted(self._disabled_tools),
            "ask_memory": {key: dict(entry) for key, entry in getattr(self, "ask_memory", {}).items()},
            "ask_user_hold": getattr(self, "ask_user_hold", None),
        }

    def import_suspended(self, data: dict[str, Any]) -> None:
        """Restore suspended ReAct state from export_suspended() output."""
        self._suspended = {
            "trajectory": dict(data["trajectory"]),
            "idx": data["idx"],
            "input_args": dict(data["input_args"]),
            "max_iters": data["max_iters"],
            "clarification": data.get("clarification"),
        }
        self.iteration_counter = data.get("iteration_counter", 0)
        self._dropped_steps = data.get("dropped_steps", 0)
        self.disabled_tools = data.get("disabled_tools", [])
        self.ask_memory = {key: dict(entry) for key, entry in (data.get("ask_memory") or {}).items()}
        self.ask_user_hold = data.get("ask_user_hold")

    def planner_view(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """The request and trajectory a mid-turn replan plans from.

        Each comes from this agent when set, else from the suspended stash: a
        process that only imported a suspension has neither until ``resume()``.
        """
        inputs = self.inputs
        trajectory = self.trajectory
        stash = self._suspended
        if stash is not None:
            if not inputs:
                inputs = dict(stash["input_args"])
            if not trajectory:
                trajectory = dict(stash["trajectory"])
        return inputs, trajectory

    def _format_trajectory(self, trajectory: dict[str, Any]):
        adapter = dspy.settings.adapter or dspy.ChatAdapter()
        trajectory_signature = dspy.Signature(f"{', '.join(trajectory.keys())} -> x")
        return adapter.format_user_message_content(trajectory_signature, trajectory)

    def prompt_overhead_bytes(self, input_args: dict[str, Any]) -> int:
        """UTF-8 bytes of the executor prompt that is not the trajectory.

        The messages ``self.react`` sends for ``input_args`` with an empty
        trajectory: instructions, inputs, command list and demos.
        """
        adapter = dspy.settings.adapter or dspy.ChatAdapter()
        messages = adapter.format(
            self.react.signature,
            demos=getattr(self.react, "demos", []),
            inputs={**input_args, "trajectory": ""},
        )
        return sum(len(str(m.get("content", "")).encode("utf-8")) for m in messages)

    @DSPyForward.intercept
    def forward(self, **input_args):
        self.inputs = input_args
        self.clear_suspension()

        self.trajectory = {}
        self.run_state = {}
        self.ask_memory = {}
        self.ask_user_hold = None
        self.iteration_counter = 0
        self._dropped_steps = 0
        self._stopped_last_run = False

        max_iters = input_args.pop("max_iters", self.max_iters)
        idx = input_args.pop("first_step", 0)
        exception_count = 0
        source, self.code_steps = self.code_steps, None
        self.last_code = source

        if source is not None:
            # Code runs the leading steps it can (see _run_loop); the loop goes on after them.
            suspended = self._run_loop(self.trajectory, idx, input_args, max_iters,
                                       exception_count, code=source)
            if suspended is not None:
                return suspended
            idx = self._next_idx(max(_step_indexes(self.trajectory), default=idx - 1))
        return self._finish_run(source, idx, input_args, max_iters, exception_count)

    def _finish_run(self, source, idx: int, input_args: dict[str, Any], max_iters: int,
                    exception_count: int):
        """The run's end once code has run its leading steps (*source*; None when it ran none).

        Returns the suspended Prediction when the loop suspends, else the run's prediction.
        """
        if self.no_model:
            # No agent model: code has run what it can (or nothing), and no model step follows.
            self._exhausted_last_run = False
            return dspy.Prediction(
                trajectory=self.trajectory, exhausted=False,
                **{name: "" for name in self.signature.output_fields})
        go_on = source is None or source.stop != "stopped"
        if go_on and source is not None and source.answers and source.only_prose_left:
            # Code ran every command step and only prose for the answer is left: the answer is written from the
            # trajectory with no tools (one call, nothing can be run, no loop; bd fix-i438.3).
            self._exhausted_last_run = False
            input_args.update(getattr(source, "done_inputs", None) or {})
            extract = self._final_extract(input_args)
            return dspy.Prediction(trajectory=self.trajectory, exhausted=False, **extract)
        if go_on and source is not None and source.finished and not source.answers:
            # Every step ran by code and the run's answer is not shown: it ends here with
            # an empty answer and no model call.
            self._exhausted_last_run = False
            return dspy.Prediction(
                trajectory=self.trajectory, exhausted=False,
                **{name: "" for name in self.signature.output_fields})
        if go_on:
            # The loop goes on from code's last step. A run code finished whose answer is
            # shown still takes a model step: it weighs the outputs and finishes (the
            # finish check reads that), or runs a command the plan lacked. Its inputs may
            # say every step has run (``source.done_inputs``).
            if source is not None and source.finished:
                input_args.update(getattr(source, "done_inputs", None) or {})
            page_hint = getattr(source, "page_hint", "") if source is not None else ""
            if page_hint and "user_query" in input_args:
                # Code stopped on a full-list step at its page cap: the agent reads on from the
                # next page, with the pages code read kept (CodeSteps._page_cap).
                input_args["user_query"] = f"{input_args['user_query']}\n\n{page_hint}"
            suspended = self._run_loop(
                self.trajectory, idx, input_args, max_iters, exception_count
            )
            if suspended is not None:
                return suspended

        extract = self._final_extract(input_args)
        return dspy.Prediction(
            trajectory=self.trajectory, exhausted=self._exhausted_last_run, **extract
        )

    def _stop_requested(self) -> bool:
        """Whether the caller asks this run to stop now (``should_stop``). Never in no-agent mode, where code runs
        the bounded steps it can and no model step follows."""
        should_stop = getattr(self, "should_stop", None)
        return should_stop is not None and not self.no_model and bool(should_stop())

    def _stopped_extract(self) -> dict[str, str]:
        """The answer of a run that was stopped, in the shape an extract has: the answer field holds
        ``STOPPED_ANSWER`` and every other output field is empty. No model call."""
        names = list(self.signature.output_fields)
        answer = next((key for key in _ANSWER_KEYS if key in names), names[0] if names else "final_answer")
        return {**{name: "" for name in names}, answer: STOPPED_ANSWER}

    def _final_extract(self, input_args: dict[str, Any]):
        """The run's answer: the stopped line when the loop was stopped (no model call, nothing shown to the policy),
        else the one the finish policy already checked, else extracted now."""
        if getattr(self, "_stopped_last_run", False):
            return self._stopped_extract()
        run_state = getattr(self, "run_state", None)
        checked = run_state.pop("policy_extract", None) if isinstance(run_state, dict) else None
        extract = checked if checked is not None else self._extract_prediction(
            self.trajectory, **input_args)
        policy = self.policy
        if policy is not None and policy.enabled:
            policy.observe_answer(_answer_text(extract))
        return extract

    def _policy_finish(self, trajectory: dict[str, Any], input_args: dict[str, Any]):
        """``(decision, answer)`` for a finish the agent just chose, or ``(None, "")``.

        The answer is extracted here, so the policy can check what it claims
        against what ran; when no row objects, that extraction is kept
        (``run_state["policy_extract"]``) and becomes the run's answer, so a
        passing check costs no extra model call.
        """
        policy = self.policy
        if policy is None or not policy.enabled or not self.policy_final_run:
            return None, ""
        try:
            extract = self._extract_prediction(trajectory, **input_args)
        except Exception as error:  # noqa: BLE001 - the check never fails a run
            logger.warning("finish policy skipped: %s: %s", type(error).__name__, error)
            return None, ""
        answer = _answer_text(extract)
        decision = policy.before_finish(answer)
        if decision is None:
            if not isinstance(getattr(self, "run_state", None), dict):
                self.run_state = {}
            self.run_state["policy_extract"] = extract
        return decision, answer

    def resume(self, observation: str, *, completes_step: bool = False):
        """Resume a suspended run after the user answered an ask_user clarification.

        With *completes_step* the observation is instead the run of a nested command the
        step was waiting on, and the step completes as one that returned normally does: its
        completion hook archives the runs it holds, its verdict can end the run, it counts
        toward the turn-wide budget, and the code that ran it is told of it.
        """
        if self._suspended is None:
            raise NoSuspendedAgentStateError(
                "No suspended ReAct state to resume"
            )

        stash = self._suspended
        self.trajectory = stash["trajectory"]
        idx = stash["idx"]
        input_args = stash["input_args"]
        max_iters = stash["max_iters"]
        code = stash.get("code")
        self.last_code = code
        self._stopped_last_run = False

        # Keep self.inputs pointing at the active run's arg dict so any mid-run refresh
        # (e.g. available_commands re-scoping after a context switch) mutates the same
        # dict this loop unpacks on each step.
        self.inputs = input_args

        self.trajectory[f"observation_{idx}"] = observation
        keep_going = True
        if completes_step:
            # The end-of-step hook (the repeat guard's) is not run: this step's own command has
            # not returned, so it set nothing for that hook to end. The held runs are archived
            # with the step (compaction is what takes them).
            on_step_complete = getattr(self, "_on_step_complete", None)
            if on_step_complete:
                keep_going = bool(on_step_complete(idx, self.trajectory))
        if code is not None:
            if keep_going:
                code.ran(idx, observation)
            else:
                code.stop = "stopped"
        idx = self._next_idx(idx)
        self.iteration_counter += 1
        self._suspended = None

        on_iteration = getattr(self, "on_iteration", None)
        if completes_step and on_iteration is not None and not on_iteration():
            # The turn-wide budget for nested commands is spent (as _run_loop reads it).
            logger.warning("Nested step budget spent")
            self._exhausted_last_run = True
        elif keep_going:
            if code is not None:
                suspended = self._run_loop(self.trajectory, idx, input_args, max_iters, 0,
                                           code=code)
                if suspended is not None:
                    return suspended
                idx = self._next_idx(max(_step_indexes(self.trajectory), default=idx - 1))
            return self._finish_run(code, idx, input_args, max_iters, 0)

        extract = self._final_extract(input_args)
        return dspy.Prediction(
            trajectory=self.trajectory, exhausted=self._exhausted_last_run, **extract
        )

    def _run_loop(
        self,
        trajectory: dict[str, Any],
        idx: int,
        input_args: dict[str, Any],
        max_iters: int,
        exception_count: int,
        code: Any = None,
    ):
        """
        Run the ReAct tool loop until finish, max_iters, or AskUserSuspend.

        Returns a suspended Prediction, or None when the loop completed normally.
        Sets ``self._exhausted_last_run`` when the loop ends because max_iters
        was reached without the agent selecting the `finish` tool.

        With *code* (``planning_phases.CodeSteps``) the steps are code's, not the model's:
        each ``(thought, command)`` it gives runs as an ``execute_workflow_query`` step,
        written, traced (``run_by`` code) and hooked like any other, and is reported back to
        it (``code.ran``). They do not count toward ``iteration_counter``. The loop ends
        when *code* gives no more (``code.stop`` "stopped" when ``on_step_complete`` did).
        """
        self._exhausted_last_run = False
        self._stopped_last_run = False
        # Host for the fw.step spans, bound by the caller around the whole
        # agent run. None outside an observed turn, where every helper no-ops.
        host = tracing.current_host()
        while True:
            # A stop the user asked for (bd fix-sd2t), read at the step boundary: before code gives its next step,
            # before the step span opens and before any model call. Also reached after a model call that timed out
            # or did not parse (that path continues) and on a retry that re-enters this loop.
            if self._stop_requested():
                self._end_stopped(code)
                break
            planned = code.next() if code is not None else None
            if code is not None and planned is None:
                break
            # Opened before the reasoning call so a step that fails to pick a
            # tool is still a recorded step rather than a gap in the trace.
            # One fw.step per step, whoever ran it (bd fix-qjne.34): code (`planned`) or the agent model, whose call is
            # then the step's child; the command it dispatches is recorded on it (``tracing.note``).
            step_span = tracing.start_span(
                host,
                tracing.SPAN_STEP,
                attributes=tracing.step_record(step_index=idx, run_by="code" if planned is not None else "agent",
                                               plan_span_id=tracing.current_plan_id(host)),
            )
            repaired_tool_name = None
            reopened = False
            try:
                pred = (dspy.Prediction(next_thought=planned[0], next_tool_name=_COMMAND_TOOL,
                                        next_tool_args={"command": planned[1]})
                        if planned is not None else
                        self._call_with_potential_trajectory_truncation(
                            self.react, trajectory, **input_args))
                if pred is None:
                    raise ValueError("Tool returned is None")
            # A reply no adapter could parse, or a call that timed out, is a bad
            # step, not a failed turn: it is recovered from like an invalid tool
            # choice, so one bad completion cannot throw away every step taken.
            except (ValueError, AdapterParseError, litellm_exceptions.Timeout) as err:
                repaired = _command_named_as_tool(
                    err, self.tools, input_args.get("available_commands")
                )
                if repaired is not None:
                    repaired_tool_name = repaired.pop("repaired_tool_name")
                    pred = dspy.Prediction(**repaired)
                else:
                    invalid_tool_obs = (
                        f"Agent failed to select a valid tool: {_fmt_exc(err)}"
                    )
                    trajectory[f"observation_{idx}"] = invalid_tool_obs
                    idx = self._next_idx(idx)
                    recovery_thought = (
                        "To execute a command, I should use one of the available tools"
                    )
                    recovery_obs = (
                        "Use the appropriate tool with proper arguments (correctly formatted)"
                    )
                    trajectory[f"thought_{idx}"] = recovery_thought
                    trajectory[f"observation_{idx}"] = recovery_obs
                    idx = self._next_idx(idx)
                    exception_count += 1
                    tracing.end_span(
                        host,
                        step_span,
                        status=tracing.STATUS_ERROR,
                        attributes={
                            "observation": invalid_tool_obs,
                            "recovered": exception_count <= 2,
                        },
                    )
                    if exception_count > 2:
                        break
                    continue
            except BaseException as err:
                # Anything else from the reasoning call — provider errors,
                # control signals. The caller's retry loop
                # re-enters this method, and a step span left on the stack
                # would parent the ENTIRE retried attempt under a phantom
                # span that is never emitted. Close it, then propagate.
                tracing.end_span(
                    host,
                    step_span,
                    status=tracing.STATUS_ERROR,
                    attributes={"error_type": type(err).__name__},
                )
                raise

            trajectory[f"thought_{idx}"] = pred.next_thought
            trajectory[f"tool_name_{idx}"] = pred.next_tool_name
            trajectory[f"tool_args_{idx}"] = pred.next_tool_args
            step_status = tracing.STATUS_OK
            step_attributes = {
                "step_index": idx,
                "kind": _STEP_KINDS.get(pred.next_tool_name, "tool"),
                "thought": pred.next_thought,
                "tool_name": pred.next_tool_name,
                "tool_args": pred.next_tool_args,
            }
            if repaired_tool_name is not None:
                step_attributes["repaired_tool_name"] = repaired_tool_name
            run_state = getattr(self, "run_state", None)
            if isinstance(run_state, dict):
                run_state["by_code"] = planned is not None

            # The policy (fastworkflow.policy.policy_runtime), when one is enabled. A
            # decision is delivered as the step's observation: the agent reads
            # it like any result and keeps going.
            policy = self.policy if self.policy is not None and self.policy.enabled else None
            decision = None
            dispatch_scope = tracing.facts_for(tracing.SPAN_STEP)
            dispatch = dispatch_scope.__enter__()
            # The stop arrived while the step's action was being picked: the action is not run, and the step ends
            # on its normal path below (observation written, span closed), as a disabled tool's does.
            step_stopped = False
            try:
                if step_stopped := self._stop_requested():
                    observation = STOPPED_NOT_RUN
                elif pred.next_tool_name in self.disabled_tools:
                    observation = f"{pred.next_tool_name} is not available now."
                elif (policy is not None and planned is None
                      and pred.next_tool_name not in (_COMMAND_TOOL, "finish")
                      and (decision := policy.before_tool(
                          pred.next_tool_name, pred.next_tool_args)) is not None):
                    # Checked before it runs: a question to the user, once sent,
                    # cannot be taken back.
                    observation = decision.rewrite
                elif policy is not None and planned is None and pred.next_tool_name == _COMMAND_TOOL:
                    # Commands are checked at the executor (policy.guard), where
                    # they exist in canonical form; only the model's own steps.
                    policy.dispatching, policy.last_block = True, None
                    try:
                        observation = self.tools[pred.next_tool_name](**pred.next_tool_args)
                    finally:
                        policy.dispatching = False
                    decision, policy.last_block = policy.last_block, None
                else:
                    observation = self.tools[pred.next_tool_name](**pred.next_tool_args)
                if pred.next_tool_name == "finish" and not step_stopped:
                    note = self._review_finish(trajectory, max_iters)
                    if note:
                        observation = note
                        # No span attribute of its own (that would be a span
                        # contract change): the step's observation is the note,
                        # and the finish_check offload event says why.
                        reopened = True
                    elif policy is not None and code is None:
                        trajectory[f"observation_{idx}"] = observation
                        decision, answer = self._policy_finish(trajectory, input_args)
                        if decision is not None:
                            observation = decision.rewrite
                            reopened = True
                            step_attributes["answer"] = answer
                if decision is not None:
                    step_attributes.update({
                        "policy_mode": policy.point.mode.value,
                        "policy_outcome": decision.outcome.value,
                        "policy_source": decision.source_policy,
                        "policy_table_version": decision.table_version,
                        "policy_intent": policy.describe_intent(),
                        "policy_requests": policy.describe_requests(),
                        "policy_judgement": (
                            policy.last_judgement.reason
                            if pred.next_tool_name == "ask_user"
                            and policy.last_judgement is not None else None),
                    })
                trajectory[f"observation_{idx}"] = observation
                step_attributes["observation"] = _as_text(observation)
                step_attributes.update(_dispatch_attributes(dispatch))
                # The command text a tool built from arguments passed beside
                # ``command`` (fix-5jss); `tool_args` keeps what the model sent.
                run_state = getattr(self, "run_state", None)
                folded = run_state.pop("folded_command", None) if isinstance(run_state, dict) else None
                if folded is not None:
                    step_attributes["folded_command"] = folded
            except AskUserSuspend as err:
                # The code that ran the step stays in-process: a restored run has none, and
                # its step is the model's.
                self._suspended = {
                    "trajectory": trajectory,
                    "idx": idx,
                    "input_args": input_args,
                    "max_iters": max_iters,
                    "clarification": err.clarification_request,
                    "code": code,
                }
                # The step really did end here — the human wait that follows is
                # fw.ask_user's to record, and this span must not stay open
                # across a suspension that may resume in another process.
                step_attributes["clarification"] = err.clarification_request
                step_attributes.update(_dispatch_attributes(dispatch))
                tracing.end_span(
                    host,
                    step_span,
                    status=tracing.STATUS_AWAITING_USER,
                    attributes=step_attributes,
                )
                return dspy.Prediction(
                    suspended=True,
                    clarification=err.clarification_request,
                    exhausted=False,
                )
            except Exception as err:
                error_observation = (
                    f"Execution error in {pred.next_tool_name}: {_fmt_exc(err)}"
                )
                trajectory[f"observation_{idx}"] = error_observation
                step_attributes["observation"] = error_observation
                step_attributes["tool_error"] = type(err).__name__
                step_attributes.update(_dispatch_attributes(dispatch))
                step_status = tracing.STATUS_ERROR
            except BaseException as err:
                # Control signals from a tool (e.g. CommandCancelledError) end
                # the run — close the step span so a cancelled turn keeps its
                # last step record instead of leaking an open span.
                tracing.end_span(
                    host,
                    step_span,
                    status=tracing.status_for_dispatch_exception(err),
                    attributes={**step_attributes, "error_type": type(err).__name__},
                )
                raise
            finally:
                dispatch_scope.__exit__(None, None, None)

            tracing.end_span(
                host, step_span, status=step_status, attributes=step_attributes
            )
            observed = trajectory.get(f"observation_{idx}")
            if self.on_step_end is not None:
                self.on_step_end()

            # Step-completion callback for distillation: lets external code inspect
            # each completed step and stop execution early (e.g. on trajectory
            # divergence). Placed AFTER the AskUserSuspend catch so it can never
            # swallow a suspension, and it does not touch _suspended state.
            # getattr guard: resume() may run on an instance built via __new__
            # (test helpers) that never set this attribute.
            on_step_complete = getattr(self, "_on_step_complete", None)
            if on_step_complete and not on_step_complete(idx, trajectory):
                if code is not None:
                    code.stop = "stopped"
                break
            if step_stopped:
                # Beside the hook's break and not through it (distillation owns that attribute).
                self._end_stopped(code)
                break
            if code is not None:
                code.ran(idx, observed)
                idx = self._next_idx(idx)
                continue

            if pred.next_tool_name == "finish" and not reopened:
                break

            idx = self._next_idx(idx)
            # Still counted: execute_workflow_query reads iteration_counter <= 0
            # as "this command came from the user".
            self.iteration_counter += 1
            on_iteration = getattr(self, "on_iteration", None)
            keep_going = on_iteration() if on_iteration is not None else True
            if not keep_going:
                # The turn-wide budget for nested commands is spent (run_planning_command).
                # Not a step cap: no hand-off follows, the frame returns to its parent.
                logger.warning("Nested step budget spent")
                self._exhausted_last_run = True
                break
            # The cap is a hand-off signal: the caller summarises progress and
            # runs a fresh executor to continue the same sub-task.
            if self.iteration_counter >= max_iters:
                logger.warning("Max iterations reached")
                self._exhausted_last_run = True
                break

        return None

    def _end_stopped(self, code: Any) -> None:
        """Latch that this loop ends for a stop: not exhausted, so no hand-off follows; code runs no further step."""
        self._stopped_last_run = True
        self._exhausted_last_run = False
        if code is not None:
            code.stop = "stopped"
        logger.info("Agent run stopped at the user's request")

    def _next_idx(self, idx: int) -> int:
        """The index of the step after step *idx*: never below the caller's step_floor."""
        step_floor = getattr(self, "step_floor", None)
        if step_floor is None:
            return idx + 1
        return max(idx + 1, step_floor())

    def _review_finish(self, trajectory: dict[str, Any], max_iters: int) -> str | None:
        """The finish reviewer's note, for the first ``FINISH_REVIEWS_PER_RUN`` finishes of a run; None past
        the cap, or on any failure."""
        reviewer = getattr(self, "finish_reviewer", None)
        if reviewer is None:
            return None
        run_state = getattr(self, "run_state", None)
        if not isinstance(run_state, dict):
            run_state = self.run_state = {}
        reviews = run_state.get("finish_reviews", 0)
        if reviews >= FINISH_REVIEWS_PER_RUN:
            return None
        run_state["finish_reviews"] = reviews + 1
        iters_left = max_iters - self.iteration_counter - 1
        try:
            note = reviewer(trajectory, iters_left)
        except Exception as error:  # noqa: BLE001 - a review never fails the run
            logger.warning("finish review skipped: %s: %s", type(error).__name__, error)
            return None
        return str(note) if note else None

    def _rehydrate_for_extract(self, trajectory):
        """``(trajectory_for_the_extractor, report, budget, scope)``.

        It returns a COPY in which offload labels carry the stored evidence
        behind them (see ``fastworkflow.observation_offloading.answer_rehydration``). The loop's own
        trajectory is then never the object passed on, so neither rehydration nor
        a truncation of the rehydrated copy can change what the turn recorded. A
        failure anywhere here falls back to the plain call: an answer over
        pointers is worse than one over evidence and far better than no answer.
        """
        from fastworkflow.observation_offloading import answer_rehydration
        from fastworkflow.observation_offloading.state import (
            current_scope,
            durable_archive,
            record_event,
        )

        budget = answer_rehydration.max_bytes_from_env()
        scope = current_scope()
        archive = durable_archive()
        record_event(
            {
                "kind": "rehydration_started",
                "budget_bytes": budget,
                "bytes_before": answer_rehydration.trajectory_bytes(trajectory),
            },
            scope=scope, store=archive,
        )
        try:
            rehydrated, report = answer_rehydration.rehydrate(
                trajectory,
                scope=scope,
                archive=archive,
                budget=budget,
            )
        except Exception as error:  # noqa: BLE001
            logger.warning(
                "answer rehydration skipped: %s: %s", type(error).__name__, error
            )
            record_event(
                {
                    "kind": "rehydration_failed",
                    "error": type(error).__name__,
                    "detail": str(error)[:300],
                },
                scope=scope, store=archive,
            )
            return trajectory, None, budget, scope
        return rehydrated, report, budget, scope



    def _record_extract_finished(
        self, report, *, budget, scope, started, truncations_before
    ):
        """Close the rehydration record for one extract call."""
        from fastworkflow.observation_offloading.state import durable_archive, record_event

        duration_ms = round((time.monotonic() - started) * 1000.0, 3)
        overflowed = getattr(self, "_truncation_count", 0) > truncations_before
        if overflowed:
            record_event(
                {
                    "kind": "rehydration_overflow",
                    "truncations": (
                        getattr(self, "_truncation_count", 0) - truncations_before
                    ),
                    "budget_bytes": budget,
                    "bytes_after": report.bytes_after,
                },
                scope=scope, store=durable_archive(),
            )
        record_event(
            {
                "kind": "rehydration_finished",
                "extract_duration_ms": duration_ms,
                "extract_prompt_tokens": _extract_prompt_tokens(),
                "rehydration_overflow": overflowed,
                **report.as_event(),
            },
            scope=scope, store=durable_archive(),
        )

    def _extract_prediction(self, trajectory, **input_args):
        """The extract call, with rehydration."""
        selected, report, budget, scope = self._rehydrate_for_extract(trajectory)
        if report is None:
            return self._call_with_potential_trajectory_truncation(
                self.extract, selected, **input_args
            )
        truncations_before = getattr(self, "_truncation_count", 0)
        started = time.monotonic()
        try:
            return self._call_with_potential_trajectory_truncation(
                self.extract, selected, **input_args
            )
        finally:
            self._record_extract_finished(
                report, budget=budget, scope=scope, started=started,
                truncations_before=truncations_before,
            )

    def _model_view(self, trajectory: dict[str, Any]) -> dict[str, Any]:
        """A copy of ``trajectory`` without the oldest steps the fallback dropped.

        Steps are dropped by step index, not by key count: a parse-error recovery
        writes an ``observation_<n>`` with no thought, then a full thought/observation
        pair, so steps do not all have 4 keys.
        """
        dropped = set(_step_indexes(trajectory)[: self._dropped_steps])
        return {k: v for k, v in trajectory.items() if _step_index(k) not in dropped}

    def _call_with_potential_trajectory_truncation(self, module, trajectory, **input_args):
        for _ in range(3):
            try:
                return module(
                    **input_args,
                    trajectory=self._format_trajectory(self._model_view(trajectory)),
                )
            except (litellm_exceptions.BadRequestError, ContextWindowExceededError):
                logger.warning("Trajectory exceeded the context window, truncating the oldest tool call information.")
                self._count_truncation()
                self.truncate_trajectory(trajectory)

    def _count_truncation(self) -> None:
        """Bookkeeping only: the fallback's behaviour is untouched."""
        self._truncation_count = getattr(self, "_truncation_count", 0) + 1

    def truncate_trajectory(self, trajectory):
        """Drop the oldest step from what the model is shown. ``trajectory`` is never changed.

        Each call adds one step to ``_dropped_steps``; ``_model_view`` applies
        that to a copy when the trajectory is formatted.
        """
        if len(_step_indexes(trajectory)) - self._dropped_steps < 1:
            raise ValueError(
                "The trajectory is too long so your prompt exceeded the context window, but the trajectory cannot be "
                "truncated because it only has one tool call."
            )
        self._dropped_steps += 1
        return trajectory


_STEP_KEY = re.compile(r"^(?:thought|tool_name|tool_args|observation)_(\d+)$")


def _step_index(key: str) -> int | None:
    """The step index a trajectory key belongs to, or None for an unrecognised key."""
    match = _STEP_KEY.match(key)
    return int(match.group(1)) if match else None


def _step_indexes(trajectory: dict[str, Any]) -> list[int]:
    """Distinct step indexes in trajectory order, oldest first."""
    return list(dict.fromkeys(
        index for index in (_step_index(k) for k in trajectory) if index is not None
    ))


def _extract_prompt_tokens() -> int | None:
    """Prompt tokens of the most recent LM call, when the history holds them.

    The extract call is measured because it is the single large one at answer
    time. History can be disabled, empty, or carry no usage block, and
    none of those is an error: the measure is then simply absent.
    """
    try:
        lm = dspy.settings.lm
        history = getattr(lm, "history", None) or []
        if not history:
            return None
        usage = history[-1].get("usage") or {}
        tokens = usage.get("prompt_tokens")
        return int(tokens) if tokens else None
    except Exception:  # noqa: BLE001 - a measurement must never fail a turn
        return None


# The names an answer field goes by, in the order they are looked for.
_ANSWER_KEYS = ("final_answer", "answer", "output")


def _answer_text(extract: Any) -> str:
    """The final answer out of an ``extract`` prediction, or ""."""
    for key in _ANSWER_KEYS:
        try:
            value = extract.get(key) if hasattr(extract, "get") else getattr(extract, key, None)
        except Exception:  # noqa: BLE001 - an odd prediction has no answer
            value = None
        if value:
            return str(value)
    return ""


def _as_text(value: Any) -> str:
    """A span-safe rendering of a tool observation.

    Tools return whatever their author chose; span attributes are serialized
    to JSON by the store, so an exotic object would poison the write. The
    trajectory keeps the real value — only the trace gets the text.
    """
    if isinstance(value, str):
        return value
    try:
        return str(value)
    except Exception:
        return repr(type(value))


def _fmt_exc(err: BaseException, *, limit: int = 5) -> str:
    """
    Return a one-string traceback summary.
    * `limit` - how many stack frames to keep (from the innermost outwards).
    """

    import traceback

    return "\n" + "".join(traceback.format_exception(type(err), err, err.__traceback__, limit=limit)).strip()


_FIELD_MARKER = re.compile(r"\[\[ ## (\w+) ## \]\]")
_COMMAND_TOKEN = re.compile(r"[A-Za-z_][\w/]*")
_COMMAND_TOOL = "execute_workflow_query"

#: A step's ``kind`` on its span, by the tool it ran (any other tool is ``tool``).
_STEP_KINDS = {_COMMAND_TOOL: "command", "ask_user": "ask", "finish": "finish"}


def _dispatch_attributes(dispatch: dict) -> dict:
    """The ``fw.step`` keys of the command a step dispatched (``workflow_agent._execute_workflow_query`` notes them);
    none when it dispatched none."""
    if not dispatch:
        return {}
    return {
        "raw_command": dispatch.get("raw_command"),
        "response_text": dispatch.get("response_text"),
        "success": dispatch.get("success"),
        tracing.ATTR_COMMAND_CALL_ID: dispatch.get(tracing.ATTR_COMMAND_CALL_ID),
        tracing.ATTR_CONTEXT_BEFORE: dispatch.get(tracing.ATTR_CONTEXT_BEFORE),
        tracing.ATTR_CONTEXT_AFTER: dispatch.get(tracing.ATTR_CONTEXT_AFTER),
    }
# Finish reviews per agent run (the finish check, observation_offloading.finish_check): a second finish is
# reviewed too, so a run whose first note the agent did not act on is reopened once more. Past the cap the
# run may finish. The review itself still declines when too few iterations are left.
# Was 2 (fix-a67q); back to 1 after benchmark pass 4, where the second review never helped.
FINISH_REVIEWS_PER_RUN = 1
_ARG_KEY = re.compile(r"[A-Za-z_]\w*")
_TAG_LIKE = re.compile(r"</?[^<>]+>")


def _lm_responses(err: BaseException):
    """Raw LM replies carried by the adapter parse errors chained under *err*."""
    seen: set[int] = set()
    current: BaseException | None = err
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        response = getattr(current, "lm_response", None)
        if isinstance(response, str):
            yield response
        current = current.__cause__ or current.__context__


def _reply_fields(response: str) -> dict[str, Any]:
    """The output fields of a chat-format or JSON-format reply, unvalidated."""
    text = response.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        parts = _FIELD_MARKER.split(text)
        return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    return parsed if isinstance(parsed, dict) else {}


def _command_named_as_tool(
    err: BaseException, tools: dict[str, Any], available_commands: Any
) -> dict[str, Any] | None:
    """The step the agent meant when it named a workflow command as its tool.

    Small models write ``next_tool_name: open_item_explorer`` instead of calling
    ``execute_workflow_query`` with that command. When the rejected name is a
    command listed for the current context and its args are a JSON object
    whose values hold no tag-like text, return the equivalent
    ``execute_workflow_query`` step; otherwise None.
    """
    if _COMMAND_TOOL not in tools or not isinstance(available_commands, str):
        return None
    for response in _lm_responses(err):
        fields = _reply_fields(response)
        name = fields.get("next_tool_name")
        if not isinstance(name, str):
            continue
        name = name.strip()
        if name in tools or not _COMMAND_TOKEN.fullmatch(name):
            continue
        if not re.search(rf"^- {re.escape(name)}\s*$", available_commands, re.MULTILINE):
            continue
        args = fields.get("next_tool_args", {})
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except ValueError:
                continue
        if not isinstance(args, dict):
            continue
        values = {
            key: value if isinstance(value, str) else json.dumps(value)
            for key, value in args.items()
        }
        # The workflow reads parameters back with tag regexes and no unescaping,
        # so a value holding tag-like text would arrive cut or altered.
        if not all(
            isinstance(key, str) and _ARG_KEY.fullmatch(key) and not _TAG_LIKE.search(value)
            for key, value in values.items()
        ):
            continue
        command = " ".join(
            [name] + [f"<{key}>{value}</{key}>" for key, value in values.items()]
        )
        return {
            "next_thought": str(fields.get("next_thought", "")),
            "next_tool_name": _COMMAND_TOOL,
            "next_tool_args": {"command": command},
            "repaired_tool_name": name,
        }
    return None


"""
Thoughts and Planned Improvements for dspy.ReAct.

TOPIC 01: How Trajectories are Formatted, or rather when they are formatted.

Right now, both sub-modules are invoked with a `trajectory` argument, which is a string formatted in `forward`. Though
the formatter uses a general adapter.format_fields, the tracing of DSPy only sees the string, not the formatting logic.

What this means is that, in demonstrations, even if the user adjusts the adapter for a fixed program, the demos' format
will not update accordingly, but the inference-time trajectories will.

One way to fix this is to support `format=fn` in the dspy.InputField() for "trajectory" in the signatures. But this
means that care must be taken that the adapter is accessed at `forward` runtime, not signature definition time.

Another potential fix is to more natively support a "variadic" input field, where the input is a list of dictionaries,
or a big dictionary, and have each adapter format it accordingly.

Trajectories also affect meta-programming modules that view the trace later. It's inefficient O(n^2) to view the
trace of every module repeating the prefix.


TOPIC 03: Simplifying ReAct's __init__ by moving modular logic to the Tool class.
    * Handling exceptions and error messages.
    * More cleanly defining the "finish" tool, perhaps as a runtime-defined function?


TOPIC 04: Default behavior when the trajectory gets too long.


TOPIC 05: Adding more structure around how the instruction is formatted.
    * Concretely, it's now a string, so an optimizer can and does rewrite it freely.
    * An alternative would be to add more structure, such that a certain template is fixed but values are variable?


TOPIC 06: Idiomatically allowing tools that maintain state across iterations, but not across different `forward` calls.
    * So the tool would be newly initialized at the start of each `forward` call, but maintain state across iterations.
    * This is pretty useful for allowing the agent to keep notes or count certain things, etc.
"""
