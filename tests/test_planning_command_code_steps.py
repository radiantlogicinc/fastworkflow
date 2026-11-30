"""Steps run by code (fix-6llp): a phase's leading mechanical steps run without the model.

Offline, no model: the rule is read with the existing parsers, the runner is the real
``fastWorkflowReAct`` with a scripted model that fails the test when it is not
expected, and the end-to-end runs use the todo_list test workflow with its commands
run in code (the workflow ships no trained intent models). Neutral toy names only.
"""
from __future__ import annotations

import logging
from typing import Optional

import dspy
import fastworkflow
import pytest
from pydantic import BaseModel, Field

from fastworkflow.planning import planning_phases
from fastworkflow.observation_offloading import finish_check
from fastworkflow.planning.planning_phases import code_step, phase_query, plan_code_steps

CORE = ["IntentDetection/go_up", "IntentDetection/reset_context",
        "IntentDetection/what_can_i_do", "ErrorCorrection/abort"]
COMMANDS = ["Shelf/find_book", "Shelf/list_loans", "Shelf/open_book_by_uid",
            "Shelf/set_due", "Shelf/count_notes"]


class FindParams(BaseModel):
    query: Optional[str] = Field(default=None)
    start: Optional[int] = Field(default=None)


class LoanParams(BaseModel):
    scope_uid: Optional[str] = Field(default=None)
    filter: Optional[str] = Field(default=None)
    start: Optional[int] = Field(default=None)


class OpenParams(BaseModel):
    book_uid: str = Field(description="uid")


class DueParams(BaseModel):
    loan_uid: str = Field(description="uid")
    days: int = Field(description="days")


CLASSES = {"find_book": FindParams, "list_loans": LoanParams,
           "open_book_by_uid": OpenParams, "set_due": DueParams, "count_notes": None}


def _step(text):
    return finish_check.parse_plan(f"1. {text}", COMMANDS, CORE)[0]


def _read(text):
    """``(command, reason)`` as code reads one plan step."""
    [(_, command, reason)] = plan_code_steps(
        f"1. {text}", COMMANDS, CORE, lambda name: [CLASSES[name]] if name in CLASSES else [])
    return command, reason


# ----------------------------------------------------------------------
# The rule (fix-6llp.1)
# ----------------------------------------------------------------------

@pytest.mark.parametrize("text, command", [
    # bare: every field defaulted, or no parameters at all; the note is never sent
    ("list_loans (full list: next page with start=<n> until complete)", "list_loans"),
    ("count_notes", "count_notes"),
    # key=value, concrete
    ("open_book_by_uid book_uid=b1 (this opens it)", "open_book_by_uid book_uid=b1"),
    ("set_due loan_uid=l1 days=7", "set_due loan_uid=l1 days=7"),
    # a literal lookup, and a literal paging value: ordinary values
    ("find_book query=Dune Messiah (take a match whose name starts with Dune)",
     "find_book query=Dune Messiah"),
    ("find_book query=Dune start=20", "find_book query=Dune start=20"),
    ("list_loans filter=rare first editions; for its shelf", "list_loans filter=rare first editions"),
    # a quoted value keeps its "(" and ";"; a note after it is still a note (fix-ajir.40)
    ('find_book query="Dune (1965)"', 'find_book query="Dune (1965)"'),
    ('find_book query="Dune (1965)" (the novel)', 'find_book query="Dune (1965)"'),
    ("list_loans filter='rare; first' (full list)", "list_loans filter='rare; first'"),
    ('find_book query="Herbert, Frank"', 'find_book query="Herbert, Frank"'),
    # unquoted, the value still ends at the first "(" (its note), as before
    ("find_book query=Dune (1965)", "find_book query=Dune"),
])
def test_a_mechanical_step_runs_its_chain_and_never_its_note(text, command):
    assert code_step(_step(text), CLASSES[command.split()[0]]) == command


@pytest.mark.parametrize("text", [
    "open_book_by_uid book_uid=<the uid of the match>",     # placeholder
    "open_book_by_uid with the uid of the Dune match",      # prose, no value
    "list_loans for the full list",                         # prose after the command
    "list_loans scope_uid=x1, no filter",                   # prose swallowed into the value
    "open_book_by_uid",                                     # required field missing
    "set_due loan_uid=l1",                                  # one required field missing
    "find_book query=Dune start=<n>",                       # paging placeholder
    "find_book query=Dune start=",                          # paging with no value
    "only if nothing was found, find_book query=Dune",      # conditional
    "find_book query=Dune (skip when it is already open)",  # conditional
    "find_book query=Dune only when needed",                # condition in the chain (fix-ajir.32)
    "open_book_by_uid with the uid of the Dune match if there is one",
    "then find_book query=Dune",                            # command not the first word
    "find_book query=Dune tags=[a]",                        # a word= that is no field
    'find_book query="Dune" the novel',                     # prose after a quoted value
])
def test_an_open_step_is_left_to_the_agent(text):
    step = _step(text)
    assert code_step(step, CLASSES.get(step.command)) is None


def test_a_command_with_no_parameters_class_takes_no_chain():
    assert code_step(_step("count_notes on the book"), None) is None


@pytest.mark.parametrize("text, command", [
    ("go_up", "go_up"),
    ("reset_context (back to the top)", "reset_context"),
    ("go_up back to the shelf", None),            # prose after a core command
    ("what_can_i_do", None),                     # a core command code does not run
    ("go_up only if the book is not open", None),
    ("say which loans b1 has", ""),              # an answer step: passed over
    ("do not run list_loans again", ""),         # a negated step: passed over
    ("never go_up here", ""),
    ("next page with start=<n> and the same other arguments until done", None),
    ("open_shelf", None),                        # a command the workflow does not have
])
def test_steps_that_are_not_plain_command_steps(text, command):
    assert _read(text)[0] == command


def test_a_step_is_mechanical_only_under_every_context_that_defines_its_command():
    plan = "1. find_book query=Dune"
    one = plan_code_steps(plan, COMMANDS, CORE, lambda name: [FindParams])
    two = plan_code_steps(plan, COMMANDS, CORE, lambda name: [FindParams, OpenParams])
    assert one[0][1] == "find_book query=Dune"
    assert two[0][1] is None and two[0][2] == "differs by context"


def test_the_reason_is_given_for_the_replay():
    assert _read("list_loans (full list)")[1] == "bare"
    assert _read("count_notes")[1] == "no parameters"
    assert _read("find_book query=Dune")[1] == "key=value"
    assert _read("list_loans scope_uid=x1, no filter")[1] == "prose in value"
    assert _read("go_up")[1] == "no parameters"


def test_the_code_steps_framing_is_said_and_stripped_from_answers():
    query = phase_query("req", "1. find_book query=Dune", index=0, count=2, name="find",
                        code_steps=True)
    assert planning_phases._CODE_STEPS_DONE in query
    assert planning_phases._CODE_STEPS_DONE not in phase_query(
        "req", "1. x", index=0, count=2, name="find")
    last = phase_query("req", "1. x", index=1, count=2, name="report", code_steps=True)
    assert planning_phases._CODE_STEPS_DONE in last
    assert planning_phases.clean_answer(f"Dune is on loan. {planning_phases._CODE_STEPS_DONE}") \
        == "Dune is on loan."


@pytest.mark.parametrize("observation, more", [
    ("12 loans; showing 1-10. Next page: start=10, same arguments.", True),
    ("3 loans.", False),
    ("Nothing at start=0.", False),
    ("restart=5", False),
])
def test_more_pages_is_a_later_page_the_observation_names(observation, more):
    assert planning_phases._more_pages(observation, ["start"]) is more


# ----------------------------------------------------------------------
# The runner, end to end on the todo_list test workflow (fix-6llp.2 to .6)
# ----------------------------------------------------------------------

import json  # noqa: E402
import types  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import fastworkflow  # noqa: E402
from fastworkflow.observability import tracing  # noqa: E402
from fastworkflow._workflows.command_metadata_extraction.parameter_extraction import (  # noqa: E402
    ParameterExtraction)
from fastworkflow.engine.command_executor import CommandExecutor  # noqa: E402
from fastworkflow.planning.planning_commands import PlanningCommandCallPlan, call_phases  # noqa: E402

from fastworkflow.planning.planning_phases import Phase  # noqa: E402
from fastworkflow.core.turn import TurnStatus  # noqa: E402
from fastworkflow.agent.react import _step_indexes  # noqa: E402
from fastworkflow.agent.workflow_agent import initialize_workflow_tool_agent  # noqa: E402
from tests.test_turn_result_capture import no_review_gate  # noqa: F401 - the review gate is off for these turns
from tests.test_planning_command_phases import RecordingSink  # noqa: E402
from tests.test_turn_result_capture import (  # noqa: E402,F401 - shared fixtures
    _make_agent_ctx,
    _set_agents,
    initialized_fastworkflow,
    todo_workflow_path,
)


def command_from_module(name, module, path):
    """The skill a module of runtime parts gives (``plan(input) -> list[Phase]`` and/or
    ``steps(input)``), through ``planning_commands.planning_command_from_parts``, as the loader builds it
    from a ``PlanGenerator``: these runtime tests hand-build their ``Phase`` lists."""
    from fastworkflow.planning import planning_commands
    return planning_commands.planning_command_from_parts(name, module.Signature, path,
                                           steps_fn=getattr(module, "steps", None),
                                           plan_fn=getattr(module, "plan", None))


def _todo_signature(manager: str, command: str):
    """A todo_list_workflow command's Signature, loaded as the workflow loads it, so that its
    Output is the type a phase hands on (a facts model is typed with a command's Output)."""
    import os
    from fastworkflow.utils import python_utils
    folder = os.path.join(os.path.dirname(__file__), "todo_list_workflow")
    path = os.path.join(folder, "_commands", manager, f"{command}.py")
    return python_utils.get_module(path, folder).Signature


#: What list_todo_lists gives (``todolist_ids``) and what get_todo_list gives (``description``).
Lists = _todo_signature("TodoListManager", "list_todo_lists").Output
Opened = _todo_signature("TodoListManager", "get_todo_list").Output


def lists_steps():
    return ["list_todo_lists (every list)"]


def open_steps(lists: Optional[Lists] = None):
    return [f"get_todo_list id={lists.todolist_ids[-1] if lists else '<the id>'}",
            "get_all_children (full list)"]


def report_steps(open: Optional[Opened] = None):
    return ["get_properties (its description)",
            f"say what {open.description if open else 'the list'} holds"]


class ShowSignature:
    """Show one todo list and what it holds."""

    class Input(BaseModel):
        name: str = Field(description="the list's name")


PLANS = {
    "three": lambda input: [
        Phase("lists", lists_steps, output=Lists),
        Phase("open", lambda lists: open_steps(lists), output=Opened),
        Phase("report", lambda open: report_steps(open)),
    ],
}


def _planning_command(plan):
    module = types.ModuleType("show_list_planning_command")
    module.Signature = ShowSignature
    module.plan = plan
    return command_from_module("show_list", module, "_commands/show_list.py").command


def _flat_planning_command(steps, plan=None):
    """The skill ``show_list`` without phases: its ``steps(input)``, and a ``plan()`` (that
    gives no phases) when *plan* is given."""
    module = types.ModuleType("show_list_planning_command")
    module.Signature = ShowSignature
    module.steps = steps
    if plan is not None:
        module.plan = plan
    return command_from_module("show_list", module, "_commands/show_list.py").command


def _qualified(workflow, name):
    routing = fastworkflow.RoutingRegistry.get_definition(workflow.folderpath)
    return next((n for n in routing.get_command_names(workflow._current_command_context_name)
                 if n.split("/")[-1] == name), None)


class Workflow:
    """Runs the todo workflow's commands in code, as the NLU would route them (the test
    workflow ships no trained intent models); *scripted* commands answer from a table."""

    def __init__(self, ctx, wf):
        self.ctx, self.wf = ctx, wf
        self.sent: list[str] = []
        self.scripted: dict = {}
        self.toys: dict = {}

    def __call__(self, session, command):
        self.sent.append(command)
        name = command.split()[0]
        wf = self.wf
        if name in self.scripted:
            cls = self.toys.get(name)
            params = (ParameterExtraction._extract_parameters_from_key_values(command, cls, name)
                      or ParameterExtraction._extract_parameters_from_bare(command, cls, name)) \
                if cls is not None else None
            reply = self.scripted[name]
            reply = reply(command) if callable(reply) else reply
            response, output, success = (reply + (True,))[:3] if isinstance(reply, tuple) else (
                reply, None, True)
            return fastworkflow.CommandOutput(
                command_name=f"Shelf/{name}",
                command_parameters=params,
                command_response=fastworkflow.CommandResponse(
                    response=response, success=success, output=output))
        if name in ("go_up", "reset_context"):
            if name == "reset_context" or wf.get_parent(wf._current_command_context) is None:
                wf.record = wf.root
            else:
                wf.record = wf.get_parent(wf._current_command_context)
            return fastworkflow.CommandOutput(
                command_name=f"IntentDetection/{name}",
                command_response=fastworkflow.CommandResponse(
                    response=f"Context is now '{wf._current_command_context_displayname}'"))
        # As the CME walk does (3.9): a name on the lookup path runs bound to the record of its
        # scope. perform_action would reset the binding to the current object, so such a run
        # calls the response generator itself, after binding.
        from fastworkflow.core.context_navigation import command_on_path

        found = command_on_path(wf, name)
        bound = found is not None and len(found[1]) == 1 and found[0].record is not wf._current_command_context
        if found is not None and len(found[1]) == 1:
            qualified = found[1][0]
        else:
            qualified = _qualified(wf, name)
        routing = fastworkflow.RoutingRegistry.get_definition(wf.folderpath)
        cls = routing.get_command_class(qualified, fastworkflow.ModuleType.COMMAND_PARAMETERS_CLASS)
        params = None
        if cls is not None:
            params = (ParameterExtraction._extract_parameters_from_key_values(command, cls, name)
                      or ParameterExtraction._extract_parameters_from_bare(command, cls, name))
        if bound:
            from fastworkflow.engine.command_executor import call_response_generator

            wf._command_context_for_response_generation = found[0].record
            gen_cls = routing.get_command_class(
                qualified, fastworkflow.ModuleType.RESPONSE_GENERATION_INFERENCE)
            raw = call_response_generator(gen_cls(), wf, command, params, command_name=qualified)
            if isinstance(raw, fastworkflow.CommandOutput):
                out = raw
            else:
                out = fastworkflow.CommandOutput(
                    command_name=qualified, command_parameters=params,
                    command_response=fastworkflow.CommandResponse(
                        response=raw.model_dump_json() if isinstance(raw, BaseModel) else str(raw),
                        output=raw if isinstance(raw, BaseModel) else None))
        else:
            out = CommandExecutor.perform_action(wf, fastworkflow.Action(
                command_name=qualified, command=command,
                parameters=params.model_dump() if params is not None else {}))
        out.command_name = qualified
        text = out.command_response.response or ""
        if text.startswith("Response: "):
            out.command_response.output = json.loads(text[len("Response: "):])
        out.command_parameters = params
        return out


class Model:
    """The executor's model: scripted agent steps, and the answer call. Asked for a step
    nobody scripted, it fails the test, except right after a step code ran with every
    step done (fix-hia1.34): it then finishes, recorded in *closings*, not *asked*."""

    def __init__(self, agent):
        self.agent = agent
        self.steps: list = []
        self.asked: list[dict] = []
        self.closings: list[dict] = []
        self.answers: list[str] = []

    def __call__(self, module, trajectory, **inputs):
        if module is self.agent.react:
            last = max(_step_indexes(trajectory), default=None)
            if (not self.steps and last is not None
                    and "run by code" in str(trajectory.get(f"thought_{last}"))):
                self.closings.append({"query": inputs.get("user_query"),
                                      "trajectory": dict(trajectory)})
                return dspy.Prediction(next_thought="weighed", next_tool_name="finish",
                                       next_tool_args={})
            self.asked.append({"query": inputs.get("user_query"), "trajectory": dict(trajectory)})
            if not self.steps:
                raise AssertionError(f"the model was asked for a step after {trajectory}")
            thought, tool, args = self.steps.pop(0)
            return dspy.Prediction(next_thought=thought, next_tool_name=tool, next_tool_args=args)
        self.answers.append(inputs.get("user_query"))
        return dspy.Prediction(reasoning="", final_answer="the answer")

    def run(self, command):
        self.steps.append(("next", "execute_workflow_query", {"command": command}))

    def finish(self):
        self.steps.append(("done", "finish", {}))


@pytest.fixture
def todo(initialized_fastworkflow, todo_workflow_path, monkeypatch):
    """A phased skill call on the todo workflow, run by the real executor and tools."""
    ctx, wf = _make_agent_ctx(todo_workflow_path, monkeypatch)
    sink = RecordingSink()
    ctx.set_trace_sink(sink)
    ctx.push_active_workflow(wf)
    CommandExecutor.perform_action(wf, fastworkflow.Action(command_name="startup", command=""))
    # A second list, in memory only (the data file is never written). Its id is no
    # example value of get_todo_list, so a step that opens it binds in code.
    from tests.todo_list_workflow.application.todo_list import TodoList

    root = wf.root
    chores = TodoList(id=7, description="chores")
    chores.parent = root
    root.lists[7] = chores
    errands = TodoList(id=8, description="errands")
    errands.parent = root
    root.lists[8] = errands
    # A list prints its id as its instance label ("TodoList 8"), as a record does.
    from fastworkflow.core.context_identity import context_class_for

    monkeypatch.setattr(context_class_for(wf, "TodoList"), "instance_label_attr", "id",
                        raising=False)
    agent = initialize_workflow_tool_agent(ctx)
    _set_agents(ctx, agent)
    model = Model(agent)
    monkeypatch.setattr(agent, "_call_with_potential_trajectory_truncation", model)
    workflow = Workflow(ctx, wf)
    monkeypatch.setattr(CommandExecutor, "invoke_command",
                        classmethod(lambda cls, session, command: workflow(session, command)))
    state = SimpleNamespace(ctx=ctx, wf=wf, sink=sink, agent=agent, model=model,
                            workflow=workflow, plan=PLANS["three"], answered=[],
                            toys=workflow.toys, planning_command=None)
    # Toy commands (scripted in `workflow.scripted`) for what the todo workflow lacks:
    # their parameters classes, and their names among the commands a plan is read with.
    real_classes = planning_phases.parameter_classes
    monkeypatch.setattr(planning_phases, "parameter_classes", lambda routing, planning=None: (
        lambda name: [state.toys[name]] if name in state.toys
        else real_classes(routing, planning)(name)))
    real_names = ctx._phase_command_names

    def names():
        found = real_names()
        return {**found, "commands": found["commands"] + [f"Shelf/{n}" for n in state.toys]}

    monkeypatch.setattr(ctx, "_phase_command_names", names)

    def fake_plan(user_query, session, with_agent_inputs_and_trajectory=False,
                  planner_lm=None, planning_command=None, **kwargs):
        if planning_command is None:   # the reply to ask_user is planned too
            return user_query
        call = PlanningCommandCallPlan(plan="", args={"name": "groceries"}, notes=[], prediction=None,
                             phases=call_phases(planning_command, {"name": "groceries"}),
                             steps_after=list(getattr(state, "steps_after", [])),
                             steps_before=list(getattr(state, "steps_before", [])))
        session._phased_planning_command_call = (planning_command, call)
        session._initial_plan_text = ""
        return user_query

    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps", fake_plan)
    from tests.conftest import script_plan

    script_plan(monkeypatch, lambda text: state.planning_command or _planning_command(state.plan))
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.split_into_subtasks",
                        lambda *args, **kwargs: ["show the list groceries"])
    monkeypatch.setattr("fastworkflow.planning.planning_phases.write_answer",
                        lambda query: state.answered.append(query) or "written")

    def turn(text="show the list groceries"):
        return ctx.process_turn(text)

    state.turn = turn
    yield state
    ctx.pop_active_workflow()


def _phases(sink):
    return sink.named(tracing.SPAN_PHASE)


def test_a_phase_of_mechanical_steps_runs_with_no_model_call(todo):
    result = todo.turn()

    assert result.status == TurnStatus.COMPLETED
    # Every step ran in code, through the agent's own tool. Only the last phase (it
    # answers) went on to the model: one step, its finish, then the one answer call.
    assert todo.model.asked == []
    assert len(todo.model.closings) == 1
    assert len(todo.model.answers) == 1
    assert todo.workflow.sent == ["list_todo_lists", "get_todo_list id=8", "get_all_children",
                                  "get_properties"]
    spans = _phases(todo.sink)
    assert [s.attributes["phase"] for s in spans] == ["lists", "open", "report"]
    assert spans[0].attributes["facts"] == {"todolist_ids": [1, 7, 8]}
    assert spans[1].attributes["facts"] == {"description": "errands"}
    assert [s.attributes["steps_by_code"] for s in spans] == [1, 2, 1]
    assert [s.attributes["code_stop"] for s in spans] == ["done", "done", "done"]
    # The last phase's finish is its one model step (steps_used - steps_by_code).
    assert [s.attributes["steps_used"] for s in spans] == [1, 2, 2]
    assert all(s.status == tracing.STATUS_OK for s in spans)
    assert result.answer == "the answer"


def test_code_steps_are_ordinary_trajectory_steps_spans_and_archive_rows(todo):
    todo.turn()
    trajectory = todo.agent.trajectory
    first = min(int(k.rsplit("_", 1)[1]) for k in trajectory if k.startswith("thought_"))
    assert trajectory[f"thought_{first}"] == "Step 1 of the plan, run by code."
    assert trajectory[f"tool_name_{first}"] == "execute_workflow_query"
    assert trajectory[f"tool_args_{first}"] == {"command": "get_properties"}
    # Code steps never count toward the budget (a finish ends the loop uncounted, as ever).
    assert todo.agent.iteration_counter == 0
    steps = todo.sink.named(tracing.SPAN_STEP)
    assert len(steps) == 5 and all(s.attributes["run_by"] == "code" for s in steps[:4])
    assert steps[4].attributes["tool_name"] == "finish" and steps[4].attributes["run_by"] == "agent"
    # Each code step records the command it dispatched (bd fix-qjne.34: was its fw.agent.tool_call child).
    assert not todo.sink.named("fw.agent.tool_call")
    assert all(s.attributes["raw_command"] for s in steps[:4]) and "raw_command" not in steps[4].attributes
    runs = todo.ctx._archived_command_runs()
    assert [(r["step_index"], r["command"].split("/")[-1]) for r in runs] == [
        (0, "list_todo_lists"), (1, "get_todo_list"), (2, "get_all_children"),
        (3, "get_properties")]
    contract = tracing.SPAN_CONTRACTS[tracing.SPAN_STEP].attributes
    assert all(set(s.attributes) - tracing.ENVELOPE_ATTRIBUTES <= contract for s in steps)
    phase_contract = tracing.SPAN_CONTRACTS[tracing.SPAN_PHASE].attributes
    assert all(set(s.attributes) - tracing.ENVELOPE_ATTRIBUTES <= phase_contract
               for s in _phases(todo.sink))


def _plan(*phases):
    return lambda input: list(phases)


def _observations(trajectory):
    return [trajectory[k] for k in sorted(
        (k for k in trajectory if k.startswith("observation_")),
        key=lambda k: int(k.rsplit("_", 1)[1]))]


class ItemsParams(BaseModel):
    filter: Optional[str] = Field(default=None)
    start: Optional[int] = Field(default=None)


def test_the_retry_never_runs_a_code_step_twice(todo, monkeypatch):
    from dspy.utils.exceptions import AdapterParseError

    real = todo.model.__call__

    def answer_fails(module, trajectory, **inputs):
        if module is todo.agent.extract:
            raise AdapterParseError(adapter_name="ChatAdapter", signature=todo.agent.react.signature,
                                    lm_response="garbled")
        return real(module, trajectory, **inputs)

    monkeypatch.setattr(todo.agent, "_call_with_potential_trajectory_truncation", answer_fails)
    with pytest.raises(AdapterParseError):
        todo.turn()
    # The answer call failed after code ran its steps: no attempt runs them again.
    assert todo.workflow.sent.count("get_properties") == 1
    assert todo.workflow.sent.count("list_todo_lists") == 1


def test_a_mixed_phase_hands_over_after_the_code_prefix(todo):
    todo.plan = _plan(
        Phase("lists", lists_steps, output=Lists),
        Phase("open", lambda lists: ["get_todo_list id=8", "get_all_children for what it holds"],
              output=Opened),
        Phase("report", lambda open: ["get_properties"]))
    todo.model.run("get_all_children")
    todo.model.finish()
    result = todo.turn()

    assert result.status == TurnStatus.COMPLETED
    assert len(todo.model.asked) == 2
    first = todo.model.asked[0]
    assert planning_phases._CODE_STEPS_DONE in first["query"]
    # The agent sees the code-run step as its own earlier step, and goes on from it.
    assert first["trajectory"]["thought_1"] == "Step 1 of the plan, run by code."
    assert first["trajectory"]["tool_args_1"] == {"command": "get_todo_list id=8"}
    # The finish check counted the code-run step: finishing was not sent back (the
    # model would have been asked for a third step).
    spans = _phases(todo.sink)
    assert spans[1].attributes["code_stop"] == "open step 2"
    assert spans[1].attributes["steps_by_code"] == 1
    assert spans[1].attributes["steps_used"] == 3
    # Model steps = steps_used - steps_by_code.
    assert spans[1].attributes["steps_used"] - spans[1].attributes["steps_by_code"] == 2
    assert spans[1].attributes["facts"] == {"description": "errands"}


def test_a_failed_code_step_hands_over_with_the_failure_last(todo):
    todo.workflow.scripted["get_todo_list"] = ("No todo list has id 8.", None, False)
    todo.model.finish()
    todo.model.finish()  # the finish check sends it back once: step 1 has no run
    result = todo.turn()

    assert result.status == TurnStatus.COMPLETED
    asked = todo.model.asked[0]
    assert "No todo list has id 8." in _observations(asked["trajectory"])[-1]
    spans = _phases(todo.sink)
    assert spans[1].attributes["code_stop"] == "step 1 failed"
    # Code did not fail the phase; the fill did, as for any run that read nothing.
    assert "no successful run of 'TodoListManager/get_todo_list' fills the phase output" in spans[1].attributes["facts_error"]
    assert "stopped at its part 'open'" in result.answer


def test_an_answer_step_and_a_negated_step_do_not_stop_code(todo):
    todo.plan = _plan(Phase("report", lambda: [
        "get_todo_list id=8", "do not run get_all_children", "get_properties",
        "say what the list holds"]))
    todo.turn()
    assert todo.model.asked == []
    assert todo.workflow.sent == ["get_todo_list id=8", "get_properties"]
    assert len(todo.model.answers) == 1


def test_a_phase_whose_answer_is_not_shown_makes_no_call_and_the_last_one_call(todo):
    todo.turn()
    spans = todo.sink.named(tracing.SPAN_PHASE)     # one agent loop per phase (each phase records its own)
    assert len(spans) == 3 and not todo.sink.named("fw.agent.execute")
    # One answer call in all: the last phase's.
    assert len(todo.model.answers) == 1 and "part 3 of 3 (report)" in todo.model.answers[0]


def test_the_framing_sentence_never_reaches_the_answer(todo, monkeypatch):
    real = todo.model.__call__

    def echoes(module, trajectory, **inputs):
        if module is todo.agent.extract:
            return dspy.Prediction(reasoning="", final_answer=(
                f"The list holds nothing. {planning_phases._CODE_STEPS_DONE}"))
        return real(module, trajectory, **inputs)

    monkeypatch.setattr(todo.agent, "_call_with_potential_trajectory_truncation", echoes)
    result = todo.turn()
    assert result.answer == "The list holds nothing."


def test_planner_steps_before_run_first_and_the_first_phase_runs_its_code_steps(todo):
    todo.steps_before = ["list_todo_lists"]
    todo.model.run("list_todo_lists")
    todo.model.finish()
    result = todo.turn()

    assert result.status == TurnStatus.COMPLETED
    spans = _phases(todo.sink)
    assert [s.attributes["phase"] for s in spans] == [
        planning_phases.STEPS_BEFORE_PHASE, "lists", "open", "report"]
    # The agent runs the planner's steps (code never does); the first phase then runs
    # wholly by code, as with no steps_before.
    assert spans[0].attributes["code_stop"] == "off"
    assert spans[0].attributes["steps_by_code"] == 0
    assert [s.attributes["code_stop"] for s in spans[1:]] == ["done", "done", "done"]
    assert len(todo.model.asked) == 2 and todo.model.steps == []
    assert todo.workflow.sent == ["list_todo_lists", "list_todo_lists", "get_todo_list id=8",
                                  "get_all_children", "get_properties"]
    # Facts fill from the first phase's own run and the next phase binds them.
    assert spans[1].attributes["facts"] == {"todolist_ids": [1, 7, 8]}
    assert spans[2].attributes["facts"] == {"description": "errands"}


def test_a_suspended_phase_resumes_without_running_code_steps_again(todo):
    todo.plan = _plan(
        Phase("lists", lambda: ["list_todo_lists (every list)",
                                "ask which list the user means when it is unclear"],
              output=Lists),
        Phase("report", lambda lists: ["get_todo_list id=8"]))
    todo.model.steps.append(("ask", "ask_user", {"clarification_request": "Which list?"}))
    todo.model.finish()
    first = todo.turn()
    assert first.status == TurnStatus.AWAITING_USER
    assert todo.workflow.sent == ["list_todo_lists"]

    second = todo.ctx.process_turn("the errands list")
    assert second.status == TurnStatus.COMPLETED
    assert todo.workflow.sent.count("list_todo_lists") == 1
    spans = _phases(todo.sink)
    assert [(s.attributes["phase"], s.attributes["resumed"]) for s in spans][:2] == [
        ("lists", False), ("lists", True)]
    assert "code_stop" not in spans[1].attributes
    assert spans[0].attributes["code_stop"] == "open step 2"


# ----------------------------------------------------------------------
# Navigation (fix-6llp.3)
# ----------------------------------------------------------------------

def test_code_reaches_the_context_of_a_step_by_a_no_value_path(todo, climbable):
    todo.plan = _plan(Phase("report", lambda: ["get_todo_list id=8", "list_todo_lists"]))
    todo.turn()

    # 3.9: list_todo_lists is a TodoListManager command, on the path from the list, so it runs
    # in place (bound to the manager) and no go_up is inserted. The list stays current.
    assert todo.model.asked == []
    assert todo.workflow.sent == ["get_todo_list id=8", "list_todo_lists"]
    assert todo.wf._current_command_context.id == 8
    runs = [r["command"].split("/")[-1] for r in todo.ctx._archived_command_runs()]
    assert runs[:2] == ["get_todo_list", "list_todo_lists"]


def test_a_path_that_needs_a_value_stops_code_with_the_refusal(todo, monkeypatch):
    from fastworkflow.core import context_navigation
    from fastworkflow.core.context_navigation import DescendEdge

    monkeypatch.setattr(context_navigation, "collect_descend_edges", lambda path: (
        DescendEdge("TodoListManager", "get_todo_list", "TodoList", needs=("id",)),))
    todo.plan = _plan(Phase("report", lambda: ["get_all_children", "get_properties"]))
    todo.model.finish()
    todo.model.finish()
    todo.turn()

    asked = todo.model.asked[0]
    last = _observations(asked["trajectory"])[-1]
    assert "is not available in the current context" in last and "get_todo_list" in last
    assert _phases(todo.sink)[0].attributes["code_stop"] == "no path for step 1"
    assert "get_all_children" not in todo.workflow.sent


def test_opening_the_record_already_open_counts_as_done(todo, monkeypatch):
    from fastworkflow.core import context_navigation
    from fastworkflow.core.context_navigation import DescendEdge

    monkeypatch.setattr(context_navigation, "collect_descend_edges", lambda path: (
        DescendEdge("TodoListManager", "get_todo_list", "TodoList", needs=("id",)),))
    todo.plan = _plan(Phase("report", lambda: [
        "get_todo_list id=8", "get_todo_list id=8", "get_properties"]))
    todo.turn()

    # 3.9: get_todo_list is a TodoListManager command on the path from the list, so the repeat
    # runs in place (it re-enters the same list: the end state is unchanged) instead of being
    # refused as "already in context". The step still counts as done, with no model call.
    assert todo.model.asked == []
    assert todo.workflow.sent == ["get_todo_list id=8", "get_todo_list id=8", "get_properties"]
    assert todo.wf._current_command_context.id == 8
    assert _phases(todo.sink)[0].attributes["code_stop"] == "done"


def test_code_path_takes_only_one_shortest_no_value_path(monkeypatch):
    from fastworkflow.core import context_navigation
    from fastworkflow.core.context_navigation import DescendEdge, code_path

    wf = SimpleNamespace(_current_command_context_name="Shelf", folderpath="/x")
    monkeypatch.setattr(context_navigation, "live_context_chain",
                        lambda workflow: ("Shelf", "Library", "*"))
    homes = {"find": ["Catalog"], "two": ["Catalog", "Archive"], "deep": ["Book"]}
    monkeypatch.setattr(context_navigation, "home_contexts", lambda workflow, token: homes[token])
    edges = (DescendEdge("Library", "open_catalog", "Catalog"),
             DescendEdge("Library", "open_archive", "Archive"),
             DescendEdge("Catalog", "open_book_by_uid", "Book", needs=("book_uid",)))
    monkeypatch.setattr(context_navigation, "collect_descend_edges", lambda path: edges)

    assert code_path(wf, "find") == ["go_up", "open_catalog"]
    assert code_path(wf, "two") is None          # two equal homes
    assert code_path(wf, "deep") is None         # the path needs a uid


# ----------------------------------------------------------------------
# Paging and fan-out items (fix-6llp.4)
# ----------------------------------------------------------------------

def _paged_items(command):
    start = int((command.split("start=") + ["0"])[1].split()[0]) if "start=" in command else 0
    more = start < 20
    text = f"items {start}-{start + 9}." + (f" Next page: start={start + 10}." if more else "")
    return text, {"labels": [f"i{start}"]}


# ----------------------------------------------------------------------
# Which steps read every page: one rule for the runtime and the preview (fix-ajir.14)
# ----------------------------------------------------------------------

def _parameters(name):
    return [CLASSES[name]] if name in CLASSES else []


@pytest.mark.parametrize("text, paging", [
    ("list_loans (full list: next page with start=<n> until complete)", (["start"], True)),
    ("find_book query=Dune (every page)", (["start"], True)),
    ("list_loans (all of them)", (["start"], False)),      # no full-list phrase: page 1
    ("list_loans", (["start"], False)),                      # no note: page 1
    ("find_book query=Dune start=20", ([], False)),         # writes its page
    ("open_book_by_uid book_uid=b1 (full list)", ([], False)),   # not a paged command
])
def test_step_paging_reads_the_command_and_the_note(text, paging):
    step = _step(text)
    assert planning_phases.step_paging(step, _parameters) == paging
    # the runtime's rule is this one: code hands over after page 1 only for every_page
    code = SimpleNamespace(_parameters=_parameters)
    expected = paging[0] if paging[1] else []
    assert planning_phases.CodeSteps._paging(code, step, step.command) == expected


def test_code_step_pages_splits_the_paged_steps_by_their_note():
    plan = "\n".join(f"{i}. {text}" for i, text in enumerate([
        "find_book query=Dune",
        "list_loans (full list)",
        "open_book_by_uid book_uid=b1",
        "list_loans scope_uid=s1 start=10",
        "list_loans scope_uid=<the uid of the shelf>",   # open, still a paged step
        "say that the loans were listed",
    ], 1))
    assert planning_phases.code_step_pages(plan, COMMANDS, CORE, _parameters) == ([2], [1, 5])


@pytest.fixture
def paged(todo):
    todo.toys["list_items"] = ItemsParams
    todo.workflow.scripted["list_items"] = _paged_items
    return todo


def test_a_literal_paging_value_runs_exactly_that_page(paged):
    paged.plan = _plan(Phase("report", lambda: ["list_items start=20", "list_todo_lists"]))
    paged.turn()
    assert paged.model.asked == []
    assert [c for c in paged.workflow.sent if c.startswith("list_items")] == ["list_items start=20"]


def test_a_literal_value_with_more_pages_goes_on(paged):
    paged.plan = _plan(Phase("report", lambda: ["list_items start=10", "get_todo_list id=8"]))
    paged.turn()
    assert paged.model.asked == []
    assert paged.workflow.sent == ["list_items start=10", "get_todo_list id=8"]


@pytest.mark.parametrize("steps", [
    ["list_items start=<n>"],
    ["list_items filter=rare", "next page with start=<n> and the same arguments until done"],
])
def test_a_paging_placeholder_stops_code_and_the_agent_pages(paged, steps):
    paged.workflow.scripted["list_items"] = ("all 3 items.", {"labels": ["a", "b", "c"]})
    paged.plan = _plan(Phase("report", lambda: list(steps)))
    paged.model.finish()
    paged.turn()
    assert len(paged.model.asked) == 1
    assert _phases(paged.sink)[0].attributes["code_stop"] == f"open step {len(steps)}"


def test_a_paging_request_in_a_note_reads_every_page_by_code(paged):
    paged.plan = _plan(Phase("report", lambda: [
        "list_items (full list: next page with start=<n> until complete)", "list_todo_lists"]))
    paged.turn()

    # Code read page 1, then each page the observation named next (fix-ajir.36): no model step.
    assert paged.model.asked == []
    assert paged.workflow.sent == ["list_items", "list_items start=10", "list_items start=20",
                                   "list_todo_lists"]
    assert paged.agent.trajectory["thought_0"] == "Step 1 of the plan, run by code (its first page)."
    assert paged.agent.trajectory["thought_1"] == (
        "Step 1 of the plan, run by code (its page at start=10).")
    assert _phases(paged.sink)[0].attributes["code_stop"] == "done"


def test_code_reads_at_most_code_max_pages_then_stops_on_the_step(paged, monkeypatch):
    monkeypatch.setattr(planning_phases, "CODE_MAX_PAGES", 2)
    paged.plan = _plan(Phase("report", lambda: [
        "list_items (full list: next page with start=<n> until complete)", "list_todo_lists"]))
    paged.model.run("list_items start=20")
    paged.model.run("list_todo_lists")
    paged.model.finish()
    paged.turn()

    # Code read the two pages the cap allows, then stopped on the step with rows left: the
    # pages read are kept, and the agent reads on from start=20, not from page 1.
    assert paged.workflow.sent == ["list_items", "list_items start=10", "list_items start=20",
                                   "list_todo_lists"]
    span = _phases(paged.sink)[0]
    assert span.attributes["code_stop"] == "open step 1"
    assert span.attributes["steps_by_code"] == 2
    query = paged.model.asked[0]["query"]
    assert "Step 1 is not done: it is a full list, and code read 2 pages of it and stopped there" in query
    assert "Run its next page, `list_items start=20`" in query
    assert "Do not run it from page 1 again." in query


def test_fw_code_max_pages_sets_how_many_pages_code_reads(paged, monkeypatch):
    monkeypatch.setitem(fastworkflow._env_vars, planning_phases.CODE_MAX_PAGES_ENV, "2")
    paged.plan = _plan(Phase("report", lambda: [
        "list_items (full list: next page with start=<n> until complete)", "list_todo_lists"]))
    paged.model.run("list_items start=20")
    paged.model.run("list_todo_lists")
    paged.model.finish()
    paged.turn()

    assert paged.workflow.sent == ["list_items", "list_items start=10", "list_items start=20",
                                   "list_todo_lists"]
    assert _phases(paged.sink)[0].attributes["steps_by_code"] == 2


def test_the_page_cap_is_20_when_unset_and_a_bad_value_warns_and_means_20(monkeypatch, caplog):
    monkeypatch.delenv(planning_phases.CODE_MAX_PAGES_ENV, raising=False)
    monkeypatch.delitem(fastworkflow._env_vars, planning_phases.CODE_MAX_PAGES_ENV, raising=False)
    monkeypatch.setattr(planning_phases, "_warned_code_max_pages", set())
    assert planning_phases.CODE_MAX_PAGES == 20 and planning_phases.code_max_pages() == 20
    log = logging.getLogger("fastWorkflow")
    log.addHandler(caplog.handler)
    try:
        for raw in ("0", "-3", "abc"):
            monkeypatch.setitem(fastworkflow._env_vars, planning_phases.CODE_MAX_PAGES_ENV, raw)
            assert planning_phases.code_max_pages() == 20
    finally:
        log.removeHandler(caplog.handler)
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert sum("FW_CODE_MAX_PAGES" in m and "using the default 20" in m for m in messages) == 3


def _two_pages(command):
    """Two pages of ten items: the second is the last, so a list of two pages ends at a cap of 2."""
    start = int((command.split("start=") + ["0"])[1].split()[0]) if "start=" in command else 0
    more = " Next page: start=10." if start == 0 else ""
    return f"items {start}-{start + 9}.{more}", {"labels": [f"i{start}"]}


def test_a_list_that_ends_at_the_cap_is_done(paged, monkeypatch):
    monkeypatch.setattr(planning_phases, "CODE_MAX_PAGES", 2)
    paged.workflow.scripted["list_items"] = _two_pages
    paged.plan = _plan(Phase("report", lambda: [
        "list_items (full list: next page with start=<n> until complete)", "list_todo_lists"]))
    paged.turn()

    # Page 2 names no later page, so no rows remain at the cap: the step is done, and code goes on.
    assert paged.model.asked == []
    assert paged.workflow.sent == ["list_items", "list_items start=10", "list_todo_lists"]
    assert _phases(paged.sink)[0].attributes["code_stop"] == "done"


def test_the_cap_is_logged_with_the_pages_read_and_the_next_start(paged, monkeypatch, caplog):
    monkeypatch.setattr(planning_phases, "CODE_MAX_PAGES", 2)
    paged.plan = _plan(Phase("report", lambda: [
        "list_items (full list: next page with start=<n> until complete)", "list_todo_lists"]))
    paged.model.run("list_items start=20")
    paged.model.run("list_todo_lists")
    paged.model.finish()
    log = logging.getLogger("fastWorkflow")
    log.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="fastWorkflow"):
            paged.turn()
    finally:
        log.removeHandler(caplog.handler)

    assert ("code stopped at step 1 (list_items): 2 pages read and rows remain; "
            "the agent reads on from start=20") in caplog.text


@pytest.mark.parametrize("observation, start, later", [
    ("12 loans; showing 1-10. Next page: start=10, same arguments.", 0, ("start", 10)),
    ("477 holder(s); start=60, shown=60. Next page: start=120, same arguments.", 60,
     ("start", 120)),
    ("477 holder(s); start=420, shown=57, remaining=0.", 420, None),   # the last page
    ("3 loans.", 0, None),
])
def test_next_page_is_the_later_page_the_observation_names(observation, start, later):
    assert planning_phases._next_page(observation, ["start"], start) == later


def test_a_note_list_that_fits_one_page_goes_on(paged):
    paged.workflow.scripted["list_items"] = ("all 3 items.", {"labels": ["a", "b", "c"]})
    paged.plan = _plan(Phase("report", lambda: [
        "list_items (full list: next page with start=<n> until complete)", "get_todo_list id=8"]))
    paged.turn()
    assert paged.model.asked == []
    assert paged.workflow.sent == ["list_items", "get_todo_list id=8"]


@pytest.fixture
def climbable(monkeypatch):
    """The todo workflow's root object is a context of its own (TodoListManager): say
    so, so that go_up from a list is a path to it."""
    from fastworkflow.core import context_navigation

    real_chain = context_navigation.live_context_chain
    monkeypatch.setattr(context_navigation, "live_context_chain", lambda wf: (
        ("TodoList", "TodoListManager", "*") if wf._current_command_context_name == "TodoList"
        else real_chain(wf)))


def test_a_fan_out_of_mechanical_items_runs_every_item_with_no_model_call(todo, climbable):
    Props = Opened

    todo.plan = _plan(
        Phase("each", lambda item: [f"get_todo_list id={item}", "get_properties"],
              output=Props, over=[7, 8]),
        Phase("report", lambda each=None: [
            f"say {', '.join(p.description for p in each or [])}"]))
    result = todo.turn()

    assert result.status == TurnStatus.COMPLETED
    assert todo.model.asked == [] and todo.model.answers == []
    # 3.9: get_todo_list is a TodoListManager command on the path from each list, so the second
    # item runs in place: no go_up between the items. The last item stays current.
    assert todo.workflow.sent == ["get_todo_list id=7", "get_properties",
                                  "get_todo_list id=8", "get_properties"]
    assert todo.wf._current_command_context.id == 8
    items = [s for s in _phases(todo.sink) if s.attributes["phase"] == "each"]
    assert [s.attributes["facts"] for s in items] == [{"description": "chores"},
                                                      {"description": "errands"}]
    # The item record check ran on each item's span.
    assert all("record_issues" in s.attributes for s in items)
    assert [s.attributes["code_stop"] for s in items] == ["done", "done"]


@pytest.mark.parametrize("step", [
    "list_items (first page only; say how many of the total were shown)",
    "list_items",
    "list_items (the items it holds)",
])
def test_page_1_is_enough_unless_the_note_asks_for_the_full_list(paged, step):
    paged.plan = _plan(Phase("report", lambda: [step, "get_todo_list id=8"]))
    paged.turn()
    # More pages remain, but the note asks for none of them: code goes on.
    assert paged.model.asked == []
    assert paged.workflow.sent == ["list_items", "get_todo_list id=8"]
    assert paged.agent.trajectory["thought_0"] == "Step 1 of the plan, run by code."
    assert _phases(paged.sink)[0].attributes["code_stop"] == "done"


@pytest.mark.parametrize("note", ["(every page)", "(All pages of it)", "(page through it)",
                                  "(read until complete)"])
def test_each_full_list_phrase_reads_every_page(paged, note):
    paged.plan = _plan(Phase("report", lambda: [f"list_items {note}"]))
    paged.model.finish()
    paged.turn()
    assert _phases(paged.sink)[0].attributes["code_stop"] == "done"
    assert paged.workflow.sent == ["list_items", "list_items start=10", "list_items start=20"]


def test_a_planner_command_step_after_the_last_phase_is_left_to_the_agent(todo):
    todo.steps_after = ["get_all_children (what the list holds)"]
    todo.model.run("get_all_children")
    todo.model.finish()
    result = todo.turn()

    assert result.status == TurnStatus.COMPLETED
    report = _phases(todo.sink)[-1]
    assert report.attributes["steps"].endswith("3. get_all_children (what the list holds)")
    # Code ran the phase's own step, then handed the planner's step to the agent.
    assert report.attributes["code_stop"] == "open step 3"
    assert report.attributes["steps_by_code"] == 1
    assert len(todo.model.asked) == 2
    assert todo.workflow.sent[-2:] == ["get_properties", "get_all_children"]


def test_planner_answer_steps_after_the_last_phase_do_not_stop_code(todo):
    todo.steps_after = ["say how many items the list holds"]
    todo.turn()
    report = _phases(todo.sink)[-1]
    assert report.attributes["code_stop"] == "done"
    assert todo.model.asked == [] and len(todo.model.answers) == 1


# ----------------------------------------------------------------------
# Picks: an open step that opens the one match of the lookup before it (fix-6llp.5)
# ----------------------------------------------------------------------

def _pick(text, output, classes=(OpenParams,), lookup="find_book query=Dune"):
    return planning_phases.pick_step(_step(text), _step(lookup), output, list(classes))


@pytest.mark.parametrize("output, uid", [
    ({"labels": ["Dune"], "book_uids": ["b1"], "total": 1}, "b1"),
    ({"labels": ["Dune 1", " dune ", "Dune Messiah"], "book_uids": ["b1", "b2", "b3"]}, "b2"),
    ({"labels": ["Dune Messiah"], "book_uids": ["b3"]}, "b3"),        # the only row
    ({"labels": ["Dune", "Dune"], "book_uids": ["b1", "b2"]}, None),  # two exact matches
    ({"labels": ["Dune 1", "Dune 2"], "book_uids": ["b1", "b2"]}, None),  # none exact
    ({"labels": [], "book_uids": []}, None),                          # no rows
    ({"labels": ["Dune"]}, None),                                     # no uid column
    ({"labels": ["Dune"], "book_uids": ["b1"], "shelf_uids": ["s1"]}, None),  # two
    ("Dune: b1", None),                                               # no Output
])
def test_a_pick_opens_the_one_exact_match_or_the_only_row(output, uid):
    command, _ = _pick("open_book_by_uid with the uid of the Dune match", output)
    assert command == (f"open_book_by_uid book_uid={uid}" if uid else None)


def test_a_named_step_opens_the_only_row_only_when_the_row_writes_the_name_as_whole_words():
    """bd fix-ftdl.8.6: "note on Pat's record" over a substring find that returned only Raj Patel opened Raj Patel."""
    pat = "open_book_by_uid with the uid of the Pat match"
    command, reason = _pick(pat, {"labels": ["Raj Patel"], "book_uids": ["m9"]}, lookup="find_book query=Pat")
    assert command is None and reason == "no single row named 'pat'"
    # A first name the only row writes whole is that row; so is a row that names nothing.
    assert _pick(pat, {"labels": ["Pat Lee"], "book_uids": ["m2"]}, lookup="find_book query=Pat") == (
        "open_book_by_uid book_uid=m2", "only row")
    assert _pick("open_book_by_uid with the uid of the match", {"labels": ["Raj Patel"], "book_uids": ["m9"]},
                 lookup="find_book query=Pat") == ("open_book_by_uid book_uid=m9", "only row")


def test_a_pick_quotes_a_uid_containing_a_parenthesis_or_semicolon():
    # The command parser strips a trailing "(note)"; quoting keeps the uid (fix-ajir.40).
    assert _pick("open_book_by_uid with the uid of the Dune match",
                 {"labels": ["Dune"], "book_uids": ["b1(eu)"]}) == (
        'open_book_by_uid book_uid="b1(eu)"', "only row")
    assert _pick("open_book_by_uid with the uid of the Dune match",
                 {"labels": ["Dune"], "book_uids": ["west;1"]}) == (
        'open_book_by_uid book_uid="west;1"', "only row")
    assert code_step(_step('open_book_by_uid book_uid="b1(eu)"'), OpenParams) == \
        'open_book_by_uid book_uid="b1(eu)"'


def test_a_pick_names_the_lookup_value_and_has_one_required_uid():
    output = {"labels": ["Dune"], "book_uids": ["b1"]}
    # A step naming no lookup value opens the only row (the call's previous run is the
    # listing: ``pick_listing``, below); with several rows it stays open (fix-gyzq).
    assert _pick("open_book_by_uid with the uid of the match", output) == (
        "open_book_by_uid book_uid=b1", "only row")
    assert _pick("open_book_by_uid with the uid of the match",
                 {"labels": ["Dune", "Emma"], "book_uids": ["b1", "b2"]})[1] == \
        "names no lookup value"
    assert _pick("open_book_by_uid with the uid of the Emma match", output)[0] is None
    assert _pick("set_due for the Dune loan", output, (DueParams,))[1] == "not one required uid"
    assert _pick("open_book_by_uid with the uid of the Dune match", output,
                 (OpenParams, DueParams))[0] is None
    # A placeholder for the one uid is a pick like the prose form.
    assert _pick("open_book_by_uid book_uid=<the Dune match>", output)[0] == \
        "open_book_by_uid book_uid=b1"
    # A paging value of the lookup is never the named value.
    assert _pick("open_book_by_uid for Dune at 20", output,
                 lookup="find_book query=Dune start=20")[0] == "open_book_by_uid book_uid=b1"
    assert _pick("open_book_by_uid with the uid of the Dune match", output)[1] == "only row"


class FindListParams(BaseModel):
    query: Optional[str] = Field(default=None)
    start: Optional[int] = Field(default=None)


@pytest.fixture
def picks(todo):
    todo.toys["find_list"] = FindListParams
    todo.plan = _plan(Phase("open", lambda: [
        "find_list query=errands", "get_todo_list with the id of the errands match"]))
    return todo


def _found(picks, labels, ids, text="matches."):
    picks.workflow.scripted["find_list"] = (text, {"labels": labels, "list_ids": ids})


@pytest.mark.parametrize("labels, ids, opened, thought", [
    (["errands"], [8], 8, "the only row of step 1"),
    (["errands 1", "Errands", "weekly errands"], [7, 8, 9], 8,
     "the only exact match of step 1"),
    (["weekly errands"], [7], 7, "the only row of step 1"),
])
def test_code_runs_a_pick_of_the_one_match(picks, labels, ids, opened, thought):
    _found(picks, labels, ids)
    result = picks.turn()

    assert result.status == TurnStatus.COMPLETED
    assert picks.model.asked == []
    assert picks.workflow.sent == ["find_list query=errands", f"get_todo_list id={opened}"]
    span = _phases(picks.sink)[0]
    assert span.attributes["code_stop"] == "done" and span.attributes["steps_by_code"] == 2
    trajectory = picks.agent.trajectory
    assert f"Step 2 of the plan, run by code ({thought})." in trajectory.values()


@pytest.mark.parametrize("labels, ids, text", [
    (["errands", "Errands"], [7, 8], "matches."),                 # two exact matches
    (["chores", "weekly errands"], [7, 8], "matches."),           # none exact
    (["errands"], [8], "1-10 of 12. Next page: start=10."),       # more pages
])
def test_the_agent_picks_when_no_one_row_matches(picks, labels, ids, text):
    _found(picks, labels, ids, text)
    picks.model.run("get_todo_list id=8")
    picks.model.finish()
    result = picks.turn()

    assert result.status == TurnStatus.COMPLETED
    assert len(picks.model.asked) == 2
    assert _phases(picks.sink)[0].attributes["code_stop"] == "open step 2"
    assert picks.workflow.sent == ["find_list query=errands", "get_todo_list id=8"]


# A step that names no lookup value (fix-gyzq)

UNNAMED = "get_todo_list with the id of the match"


def _unnamed_plan(picks, *steps):
    picks.plan = _plan(Phase("open", lambda: list(steps)))


def test_code_runs_an_unnamed_pick_of_the_only_row_of_the_previous_step(picks):
    _unnamed_plan(picks, "find_list query=errands", UNNAMED)
    _found(picks, ["errands"], [8])
    result = picks.turn()

    assert result.status == TurnStatus.COMPLETED
    assert picks.model.asked == []
    assert picks.workflow.sent == ["find_list query=errands", "get_todo_list id=8"]
    assert _phases(picks.sink)[0].attributes["code_stop"] == "done"


@pytest.mark.parametrize("labels, ids, text", [
    (["errands", "weekly"], [7, 8], "matches."),                   # two rows
    (["errands"], [8], "1-10 of 12. Next page: start=10."),        # more pages
])
def test_an_unnamed_pick_stays_open_without_exactly_one_row(picks, labels, ids, text):
    _unnamed_plan(picks, "find_list query=errands", UNNAMED)
    _found(picks, labels, ids, text)
    picks.model.run("get_todo_list id=8")
    picks.model.finish()
    picks.turn()

    assert len(picks.model.asked) == 2
    assert _phases(picks.sink)[0].attributes["code_stop"] == "open step 2"


def test_an_unnamed_pick_stays_open_after_a_step_that_is_not_the_listing(picks):
    # The one-row listing is two steps back: only the previous step counts.
    _unnamed_plan(picks, "find_list query=errands", "list_todo_lists", UNNAMED)
    _found(picks, ["errands"], [8])
    picks.model.run("get_todo_list id=8")
    picks.model.finish()
    picks.turn()

    assert _phases(picks.sink)[0].attributes["code_stop"] == "open step 3"


def test_an_unnamed_pick_with_a_second_unwritten_field_is_not_a_pick():
    output = {"labels": ["Dune"], "book_uids": ["b1"]}
    assert _pick("set_due for the loan", output, (DueParams,))[0] is None


def test_an_unnamed_pick_never_binds_a_listing_for_another_value():
    runs = [{"command": "find_book", "input": {"query": "Emma"}, "success": True,
             "output": {"labels": ["Emma"], "book_uids": ["b9"]}}]
    named = _step("open_book_by_uid with the uid of the Dune match")
    assert planning_phases.pick_listing(named, runs, [OpenParams]) is None
    unnamed = _step("open_book_by_uid with the uid of the match")
    assert planning_phases.pick_listing(unnamed, runs, [OpenParams]) is not None
    # Only the last run counts; an earlier listing never does.
    older = [runs[0], {"command": "get_properties", "input": {}, "success": True,
                       "output": {"x": 1}}]
    assert planning_phases.pick_listing(unnamed, older, [OpenParams]) is None


def _two_lookups(first_output, last_output=None):
    def run(query, output):
        return {"command": "find_book", "input": {"query": query}, "success": True,
                "output": output}
    return [run("Dune", first_output),
            run("Emma", last_output or {"labels": ["Emma"], "book_uids": ["b9"]})]


@pytest.mark.parametrize("text", ["open_book_by_uid book_uid=<the Dune uid>",
                                  "open_book_by_uid for the Dune book"])
def test_a_step_naming_an_older_lookups_value_opens_that_lookups_row(text):
    runs = _two_lookups({"labels": ["Dune"], "book_uids": ["b1"]})
    found = planning_phases.pick_listing(_step(text), runs, [OpenParams])
    assert found is not None and found[0] is runs[0]
    assert planning_phases.pick_step(_step(text), *found, [OpenParams])[0] == \
        "open_book_by_uid book_uid=b1"


def test_a_step_naming_an_earlier_run_that_does_not_fit_never_uses_the_last_run():
    runs = _two_lookups({"labels": ["Dune 1", "Dune 2"], "book_uids": ["b1", "b2"]})
    step = _step("open_book_by_uid book_uid=<the Dune uid>")
    found = planning_phases.pick_listing(step, runs, [OpenParams])
    assert found is None or planning_phases.pick_step(
        step, *found, [OpenParams])[0] is None


# A field that declares its producer (fix-gyzq, option 2)

class ThingParams(BaseModel):
    thing_code: str = Field(
        description="code", pattern=r"^[A-Z]{2}\d+$",
        json_schema_extra={"from_command_output": "Shelf/list_things.thing_codes"})


class UndeclaredParams(BaseModel):
    thing_code: str = Field(description="code")


class TwoFieldParams(BaseModel):
    thing_code: str = Field(
        description="code",
        json_schema_extra={"from_command_output": "Shelf/list_things.thing_codes"})
    note: str = Field(description="note")


_THING_COMMANDS = ["Shelf/list_things", "Shelf/other_things", "Shelf/show_thing"]
_THING_STEP = "show_thing thing_code=<that thing_code>"


def _thing_step(text=_THING_STEP):
    return finish_check.parse_plan(f"1. {text}", _THING_COMMANDS, CORE)[0]


def _thing_run(codes, command="Shelf/list_things", column="thing_codes", more=False):
    return {"command": command, "input": {}, "success": True, "more_pages": more,
            "output": {column: codes, "labels": [f"t{i}" for i in range(len(codes))]}}


def _thing_pick(runs, classes=(ThingParams,), text=_THING_STEP):
    step = _thing_step(text)
    found = planning_phases.pick_listing(step, runs, list(classes))
    if found is None:
        return None, "no listing"
    return planning_phases.pick_step(step, *found, list(classes))


def test_a_field_that_declares_its_producer_opens_the_only_row():
    assert _thing_pick([_thing_run(["AB12"])]) == ("show_thing thing_code=AB12", "only row")


@pytest.mark.parametrize("runs, classes", [
    ([_thing_run(["AB12", "CD34"])], (ThingParams,)),                       # two rows
    ([_thing_run(["AB12"], more=True)], (ThingParams,)),                    # more pages
    ([_thing_run(["AB12"], command="Shelf/other_things")], (ThingParams,)),  # not the producer
    ([_thing_run(["AB12"])], (UndeclaredParams,)),                          # no producer declared
    ([_thing_run(["AB12"])], (TwoFieldParams,)),                            # a second field
    ([_thing_run(["AB12"], column="codes")], (ThingParams,)),               # column missing
    ([_thing_run(["AB12"]), _thing_run(["XY9"], command="Shelf/other_things")],
     (ThingParams,)),                                                       # not the previous run
])
def test_a_producer_field_pick_keeps_the_stop_otherwise(runs, classes):
    assert _thing_pick(runs, classes)[0] is None


def test_an_undeclared_non_uid_field_is_not_one_required_uid():
    assert planning_phases._uid_parameter(
        _thing_step(), [UndeclaredParams])[2] == "not one required uid"


def test_a_picked_producer_value_still_passes_the_command_validation():
    # The pattern of the field refuses a value the producer's output gave.
    assert _thing_pick([_thing_run(["bad value"])])[0] is None


# ----------------------------------------------------------------------
# A skill without phases runs as one phase (fix-6llp.11)
# ----------------------------------------------------------------------

FLAT_STEPS = ["list_todo_lists (every list)", "get_todo_list id=8", "get_all_children",
              "say what the list holds"]


@pytest.mark.parametrize("plan", [None, lambda input: None])
def test_a_planning_command_without_phases_runs_as_one_phase_with_code_steps(todo, monkeypatch, plan):
    monkeypatch.setattr(planning_phases, "PHASE_MAX_STEPS", 3)
    todo.planning_command = _flat_planning_command(lambda input: list(FLAT_STEPS), plan)
    result = todo.turn()

    assert result.status == TurnStatus.COMPLETED
    (span,) = _phases(todo.sink)
    assert span.attributes["phase"] == "show_list" and span.attributes["phase_count"] == 1
    assert span.attributes["steps_by_code"] == 3 and span.attributes["code_stop"] == "done"
    # The executor's own step cap, not PHASE_MAX_STEPS.
    assert span.attributes["step_budget"] == todo.agent.max_iters == 25
    assert todo.model.asked == [] and len(todo.model.answers) == 1
    assert todo.workflow.sent == ["list_todo_lists", "get_todo_list id=8", "get_all_children"]
    assert result.answer == "the answer"


def _record_finish_checks(monkeypatch):
    from fastworkflow.observation_offloading import finish_check

    seen: list[dict] = []
    real = finish_check.review_finish

    def recorded(**kwargs):
        seen.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(finish_check, "review_finish", recorded)
    return seen


def test_a_flat_call_code_ran_wholly_still_takes_a_model_step_that_finishes(todo, monkeypatch):
    # fix-hia1.34: code ran every step and the run answers, so the model weighs the
    # outputs in a step of its own; the finish check reads its finish.
    checks = _record_finish_checks(monkeypatch)
    extracted: list[dict] = []
    real = todo.model.__call__

    def model(module, trajectory, **inputs):
        if module is todo.agent.extract:
            extracted.append(dict(trajectory))
        return real(module, trajectory, **inputs)

    monkeypatch.setattr(todo.agent, "_call_with_potential_trajectory_truncation", model)
    todo.planning_command = _flat_planning_command(lambda input: list(FLAT_STEPS))
    result = todo.turn()

    assert result.status == TurnStatus.COMPLETED
    (closing,) = todo.model.closings
    assert todo.model.asked == []
    # Framed as done, with the copy rule; never "do these steps".
    assert planning_phases._CODE_STEPS_ALL_DONE in closing["query"]
    assert planning_phases._COPY_RULE in closing["query"]
    assert "Do these steps" not in closing["query"]
    assert planning_phases._CODE_STEPS_DONE not in closing["query"]
    # The model saw every code-run step and its output.
    assert [closing["trajectory"][f"tool_args_{i}"]["command"] for i in range(3)] == [
        "list_todo_lists", "get_todo_list id=8", "get_all_children"]
    assert all(f"observation_{i}" in closing["trajectory"] for i in range(3))
    assert len(checks) == 1
    # The answer call reads the trajectory that ends on the model's finish.
    (last,) = extracted
    assert last["thought_3"] == "weighed" and last["tool_name_3"] == "finish"
    (span,) = _phases(todo.sink)
    assert span.attributes["steps_by_code"] == 3 and span.attributes["code_stop"] == "done"
    assert span.attributes["steps_used"] - span.attributes["steps_by_code"] == 1
    assert todo.workflow.sent == ["list_todo_lists", "get_todo_list id=8", "get_all_children"]


def test_the_model_step_after_code_runs_a_command_the_plan_lacked(todo):
    todo.planning_command = _flat_planning_command(lambda input: ["get_todo_list id=8", "get_all_children"])
    todo.model.run("get_properties")
    todo.model.finish()
    result = todo.turn()

    assert result.status == TurnStatus.COMPLETED
    assert len(todo.model.asked) == 2 and todo.model.closings == []
    assert planning_phases._CODE_STEPS_ALL_DONE in todo.model.asked[0]["query"]
    # No code step ran again; the added command ran once, after them.
    assert todo.workflow.sent == ["get_todo_list id=8", "get_all_children", "get_properties"]
    (span,) = _phases(todo.sink)
    assert span.attributes["steps_by_code"] == 2 and span.attributes["code_stop"] == "done"
    assert span.attributes["steps_used"] == 4
    # One model step counted toward the budget (the finish ends the loop uncounted).
    assert todo.agent.iteration_counter == 1


def test_a_last_phase_of_say_that_lines_is_a_load_error():
    # Was: the answer-only last phase was written by code with no model step. A last phase
    # of 'say that' lines no longer loads (3.16): the answer is returned from __result__.
    from fastworkflow.planning.planning_commands import PlanningCommandFormatError

    with pytest.raises(PlanningCommandFormatError, match="writes the answer as 'say that' lines"):
        _planning_command(_plan(
            Phase("open", lambda: ["get_todo_list id=8"], output=Opened),
            Phase("report", lambda open=None: [
                f"say that the list is {open.description if open else 'named'}"])))


def test_a_flat_call_leaves_planner_steps_after_to_the_agent(todo):
    todo.planning_command = _flat_planning_command(lambda input: ["get_todo_list id=8", "get_properties"])
    todo.steps_after = ["get_all_children (what the list holds)"]
    todo.model.run("get_all_children")
    todo.model.finish()
    result = todo.turn()

    assert result.status == TurnStatus.COMPLETED
    (span,) = _phases(todo.sink)
    assert span.attributes["code_stop"] == "open step 3"
    assert span.attributes["steps_by_code"] == 2
    assert todo.workflow.sent == ["get_todo_list id=8", "get_properties", "get_all_children"]


def test_a_flat_call_suspended_and_restored_resumes_without_running_code_again(todo, monkeypatch):
    planning_command = todo.planning_command = _flat_planning_command(lambda input: [
        "list_todo_lists (every list)", "ask which list the user means when it is unclear"])
    todo.model.steps.append(("ask", "ask_user", {"clarification_request": "Which list?"}))
    todo.model.finish()
    first = todo.turn()
    assert first.status == TurnStatus.AWAITING_USER
    assert todo.workflow.sent == ["list_todo_lists"]

    # As after a restore: the one phase is rebuilt from the skill and the saved state.
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.load_planning_command_map",
                        lambda folder: {"show_list": planning_command})
    todo.ctx._phase_live = None
    second = todo.ctx.process_turn("the errands list")

    assert second.status == TurnStatus.COMPLETED
    assert todo.workflow.sent.count("list_todo_lists") == 1
    spans = _phases(todo.sink)
    assert [(s.attributes["phase"], s.attributes["resumed"]) for s in spans] == [
        ("show_list", False), ("show_list", True)]
    assert spans[0].status == tracing.STATUS_CANCELLED and spans[1].status == tracing.STATUS_OK
    assert "code_stop" not in spans[1].attributes
    assert "stopped at its part" not in second.answer


# ----------------------------------------------------------------------
# Picks: a step whose only placeholder is the one required uid (fix-6llp.11)
# ----------------------------------------------------------------------

class OpenAsParams(BaseModel):
    book_uid: str = Field(description="uid")
    format: Optional[str] = Field(default=None)
    pages: Optional[int] = Field(default=None)


def test_a_uid_placeholder_step_with_concrete_values_is_a_pick_of_one_row():
    one = {"labels": ["Dune"], "book_uids": ["b1"]}
    step = "open_book_by_uid book_uid=<the Dune uid> format=pdf"
    assert _pick(step, one, (OpenAsParams,)) == (
        "open_book_by_uid book_uid=b1 format=pdf", "only row")
    # The other values are sent as written, in their places.
    assert _pick("open_book_by_uid format=pdf book_uid=<the Dune uid> pages=3", one,
                 (OpenAsParams,))[0] == "open_book_by_uid book_uid=b1 format=pdf pages=3"
    several = {"labels": ["Dune", "Dune Messiah"], "book_uids": ["b1", "b2"]}
    assert _pick(step, several, (OpenAsParams,))[0] == "open_book_by_uid book_uid=b1 format=pdf"
    # Another required field written concretely: the uid is still the one left to fill.
    loans = {"labels": ["Dune"], "loan_uids": ["l1"]}
    assert _pick("set_due loan_uid=<the uid of the Dune match>, no note days=7", loans,
                 (DueParams,))[0] == "set_due loan_uid=l1 days=7"
    assert _pick("set_due loan_uid=<the Dune uid> days=<how many>", loans,
                 (DueParams,))[1] == "not one required uid"


@pytest.mark.parametrize("step, output", [
    # several rows, none the named one: the agent picks
    ("open_book_by_uid book_uid=<the Dune uid> format=pdf",
     {"labels": ["Dune 1", "Dune 2"], "book_uids": ["b1", "b2"]}),
    # another placeholder besides the uid's
    ("open_book_by_uid book_uid=<the Dune uid> format=<the format>",
     {"labels": ["Dune"], "book_uids": ["b1"]}),
    # a placeholder for another field, the uid written: not a pick
    ("open_book_by_uid book_uid=b9 format=<the Dune format>",
     {"labels": ["Dune"], "book_uids": ["b1"]}),
    # a value that does not validate
    ("open_book_by_uid book_uid=<the Dune uid> pages=many",
     {"labels": ["Dune"], "book_uids": ["b1"]}),
])
def test_a_uid_placeholder_step_is_left_to_the_agent_otherwise(step, output):
    assert _pick(step, output, (OpenAsParams,))[0] is None


def test_only_prose_left_after_code_is_answered_with_no_tools(paged):
    """bd fix-i438.3: code ran the phase's command step and only a prose step for the answer is left. The answer is
    written from the trajectory with no tools: the agent is not asked for a step it could only spend running commands."""
    paged.workflow.scripted["list_items"] = ("3 items: a, b, c.", {"labels": ["a", "b", "c"]})
    paged.plan = _plan(Phase("report", lambda: ["list_items filter=rare", "name the items and how many there are"]))
    paged.turn()
    assert paged.model.asked == [] and paged.model.closings == []
    assert paged.workflow.sent == ["list_items filter=rare"]
    assert len(paged.model.answers) == 1
