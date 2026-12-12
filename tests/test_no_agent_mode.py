"""No-agent mode (fix-rn9p): the framework run without the ReAct agent model (``LLM_AGENT`` not specified).

Real components throughout, on the library workflow copies: the real executor and execution context. The only seams
are the planner's split and plan and the turn's gate, and the agent LM itself, which is made to fail here: a test in
this file that reaches a model fails. With the agent model set nothing changes, and the rest of the suite is the proof
of that.
"""
from __future__ import annotations

import pytest

import fastworkflow
from fastworkflow.core import workflow_checks
from fastworkflow.core import no_agent_mode
from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine.workflow_execution_context import (
    NOT_RUN_ARTIFACT, TURN_PARTS_ARTIFACT, WorkflowExecutionContext)
from fastworkflow.review.review_proposals import Means, SubTask, SubTaskInput, SubTaskProposal
from tests.helpers_module_init import LIBRARY  # noqa: F401
from tests.helpers_library_env import library_env  # noqa: F401 - fixture
from tests.test_turn_result_capture import initialized_fastworkflow, no_review_gate  # noqa: F401 - shared fixtures

PLAN_TEXT = "1. Look up the trip.\n2. Book it."
FIND_DUNE = SubTask(goal="look up the book Dune", means=Means(kind="plain", name="Library/find_book"),
                    inputs=[SubTaskInput(name="query", value="Dune")])
MARS = SubTask(goal="plan a trip to Mars", means=Means())

@pytest.fixture(autouse=True)
def _no_agent(initialized_fastworkflow, no_agent_model, no_planner_key, monkeypatch):
    """Every case runs with no agent model; Jev is not needed here (the matches are scripted). The agent's LM must
    never be built: a case that reaches it fails."""
    def never(self):
        raise AssertionError("the agent LM was built in no-agent mode")

    monkeypatch.setattr(WorkflowExecutionContext, "_agent_dspy_context", never)


def _stops(result):
    """The turn's ``fw_not_run`` list, from the command output it travels on (the last one)."""
    assert result.command_outputs, "the turn has no command output to carry its stops"
    return result.command_outputs[-1].command_response.artifacts.get(NOT_RUN_ARTIFACT)


def _plan(monkeypatch, env, matches: dict | None = None, ad_hoc_plan: str = ""):
    """Script the planner and the part decision: a sub-task whose text holds a key of *matches* matches that execution
    command (a qualified name), any other is ad hoc and gets the text plan *ad_hoc_plan* (the planner's, no agent)."""
    import fastworkflow.agent.workflow_agent as workflow_agent
    from tests.conftest import script_command

    matches = matches or {}

    def plan(user_query, session, *args, **kwargs):
        session._initial_plan_text = ad_hoc_plan
        return user_query

    script_command(monkeypatch, lambda text: next((name for key, name in matches.items() if key in text), None),
                   decided_by="matcher")
    monkeypatch.setattr(workflow_agent, "build_query_with_next_steps", plan)


def _gate_binds(monkeypatch, *items):
    """The turn's gate settles on *items* (no review): the split gives their goals and the run binds them as drafted."""
    monkeypatch.setattr(WorkflowExecutionContext, "_subtask_gate",
                        lambda self, subtasks: setattr(self, "_turn_subtask_plan", SubTaskProposal(items=list(items))))
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.split_into_subtasks",
                        lambda *a, **k: [item.goal for item in items])


def _sent(env) -> list[str]:
    return list(env.runner.sent)


# ---------------------------------------------------------------- an ad hoc part

def test_an_ad_hoc_request_is_not_run_and_returns_the_planners_text_plan(library_env, monkeypatch):
    _plan(monkeypatch, library_env, matches={}, ad_hoc_plan=PLAN_TEXT)
    result = library_env.ctx.process_turn("plan a trip to Mars")

    assert result.status == TurnStatus.COMPLETED
    (stop,) = _stops(result)
    assert stop["kind"] == "not_run_here"
    assert (stop["command"], stop["means"]) == (None, "from_scratch")
    assert stop["suggested_plan"] == PLAN_TEXT
    assert result.answer == no_agent_mode.explanation(stop)
    assert result.answer.startswith("No matching command was found for this part. Free planning is not available")
    assert "A suggested plan is in the data (fw_not_run)." in result.answer
    assert _sent(library_env) == []
    assert library_env.model.asked == []


def test_an_ad_hoc_request_with_no_planner_text_has_no_suggestion(library_env, monkeypatch):
    _plan(monkeypatch, library_env, matches={}, ad_hoc_plan="")
    result = library_env.ctx.process_turn("plan a trip to Mars")

    (stop,) = _stops(result)
    assert stop["suggested_plan"] == ""
    assert "No plan could be suggested." in result.answer
    assert result.answer.startswith("No matching command was found for this part.")
    # The turn ran no command, so the stop travels on an output of its own, marked as plumbing for the page.
    (output,) = result.command_outputs
    assert output.framework is True


# ---------------------------------------------------------------- a multi-part turn

def test_a_multi_part_turn_runs_the_runnable_part_and_marks_the_ad_hoc_part(library_env, monkeypatch):
    _plan(monkeypatch, library_env, ad_hoc_plan=PLAN_TEXT)
    _gate_binds(monkeypatch, FIND_DUNE, MARS)
    result = library_env.ctx.process_turn("look up the book Dune and plan a trip to Mars")

    assert result.status == TurnStatus.COMPLETED
    (stop,) = _stops(result)
    assert stop["sub_task"] == 2 and stop["command"] is None and stop["means"] == "from_scratch"
    assert stop["suggested_plan"] == PLAN_TEXT
    ran = [o for o in result.command_outputs if o.command_name == "Library/find_book"]
    assert len(ran) == 1 and ran[0].success
    first = no_agent_mode.ran_note(ran[0].command_response.response, "Library/find_book")
    assert result.answer == (
        f"### 1. look up the book Dune\n{first}\n\n"
        f"### 2. plan a trip to Mars\n{no_agent_mode.explanation(stop)}")
    parts = result.command_outputs[-1].command_response.artifacts[TURN_PARTS_ARTIFACT]
    assert [(p["number"], p["answered"]) for p in parts] == [(1, True), (2, True)]
    # ``answered`` means "has text under its heading"; ``not_run`` marks the part whose text is a stop's explanation.
    assert [p.get("not_run", False) for p in parts] == [False, True]
    assert "not_run" not in parts[0]
    assert result.answer[parts[1]["start"]:parts[1]["end"]] == no_agent_mode.explanation(stop)
    assert library_env.model.asked == []


def test_a_stop_asked_for_during_a_no_agent_turn_changes_nothing(library_env, monkeypatch):
    """bd fix-sd2t: a stop ends a free-form agent run, and with no agent model there is none. Asked for while a split
    turn runs (from the split, the first seam inside the turn), it skips no part and latches nothing."""
    _plan(monkeypatch, library_env, ad_hoc_plan=PLAN_TEXT)
    _gate_binds(monkeypatch, FIND_DUNE, MARS)
    ctx = library_env.ctx
    asked = []

    def split(*args, **kwargs):
        asked.append(ctx.request_stop(ctx.current_turn_key))
        # The turn frame is the only frame: the mode alone makes the predicate say no.
        asked.append((ctx._stop_event.is_set(), ctx._stop_now()))
        return [FIND_DUNE.goal, MARS.goal]

    monkeypatch.setattr("fastworkflow.agent.workflow_agent.split_into_subtasks", split)
    result = ctx.process_turn("look up the book Dune and plan a trip to Mars")

    assert asked == [True, (True, False)]                        # recorded for this turn while it ran; predicate: no
    assert ctx.no_agent_mode is True
    assert ctx._turn_stopped is False                            # and took effect nowhere
    assert not ctx._stop_event.is_set()                          # the request is dropped when the call ends
    assert result.status == TurnStatus.COMPLETED
    (stop,) = _stops(result)
    assert stop["sub_task"] == 2 and stop["means"] == "from_scratch"
    ran = [o for o in result.command_outputs if o.command_name == "Library/find_book"]
    assert len(ran) == 1 and ran[0].success
    parts = result.command_outputs[-1].command_response.artifacts[TURN_PARTS_ARTIFACT]
    assert [(p["number"], p["answered"], p.get("not_run", False)) for p in parts] == [(1, True, False), (2, True, True)]
    assert library_env.model.asked == []


# ---------------------------------------------------------------- a plain single command answers from its response

def test_a_plain_command_in_an_agent_turn_answers_from_its_own_response(library_env, monkeypatch):
    from fastworkflow.review import review_proposals

    item = SubTask(goal="find the book Dune", means=Means(kind="plain", name="Library/find_book"),
                   inputs=[SubTaskInput(name="query", value="Dune")])
    monkeypatch.setattr(WorkflowExecutionContext, "_subtask_gate",
                        lambda self, subtasks: setattr(self, "_turn_subtask_plan", SubTaskProposal(items=[item])))
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.split_into_subtasks", lambda *a, **k: ["find the book Dune"])
    result = library_env.ctx.process_turn("find the book Dune")

    assert result.status == TurnStatus.COMPLETED
    ran = [o for o in result.command_outputs if o.command_name == "Library/find_book"]
    assert len(ran) == 1 and ran[0].success
    assert result.answer == no_agent_mode.ran_note(ran[0].command_response.response, "Library/find_book")
    assert _stops(result) is None
    assert library_env.model.asked == []
    assert review_proposals.drafting_on()


# ---------------------------------------------------------------- the mode and its startup

def test_the_mode_is_decided_in_one_place_from_llm_agent_alone(monkeypatch):
    assert no_agent_mode.agent_model_specified() is False
    monkeypatch.setitem(fastworkflow._env_vars, "LLM_AGENT", "   ")
    assert no_agent_mode.agent_model_specified() is False
    monkeypatch.setitem(fastworkflow._env_vars, "LLM_AGENT", "test/model")
    assert no_agent_mode.agent_model_specified() is True


def test_no_agent_model_and_no_jev_key_is_a_startup_problem_naming_both_settings_and_the_two_ways_out(monkeypatch):
    # A planner model alone is a base model (bd fix-ygxo), so the only problem left is the missing agent and Jev key.
    monkeypatch.setitem(fastworkflow._env_vars, "LLM_PLANNER", "test/planner")
    problem = no_agent_mode.startup_problem()

    assert problem is not None
    assert "LLM_AGENT" in problem and "JEV_API_KEY" in problem
    assert "Set LLM_AGENT" in problem and "or set JEV_API_KEY" in problem
    assert no_agent_mode.runtime_problems() == [problem]


def test_no_base_model_is_a_startup_problem_of_its_own(monkeypatch):
    """Neither LLM_AGENT nor LLM_PLANNER: no role has a model to fall back to (bd fix-ygxo), so a serving process stops
    at start instead of failing at the first model call."""
    monkeypatch.delitem(fastworkflow._env_vars, "LLM_PLANNER", raising=False)
    monkeypatch.delenv("LLM_PLANNER", raising=False)
    monkeypatch.setitem(fastworkflow._env_vars, "JEV_API_KEY", "key")

    assert no_agent_mode.runtime_problems() == [no_agent_mode.BASE_MODEL_PROBLEM]
    assert no_agent_mode.BASE_MODEL_PROBLEM in workflow_checks.load_problems(LIBRARY, runtime=True)
    # Training does not ask for it (`fastworkflow train` has its own check of the generator's model).
    assert no_agent_mode.BASE_MODEL_PROBLEM not in workflow_checks.load_problems(LIBRARY)

    monkeypatch.setitem(fastworkflow._env_vars, "LLM_PLANNER", "test/planner")
    assert no_agent_mode.runtime_problems() == []


def test_the_startup_problem_reaches_a_serving_process_and_never_training():
    problem = no_agent_mode.startup_problem()

    assert problem in workflow_checks.load_problems(LIBRARY, runtime=True)
    # `fastworkflow train` calls load_problems without it, and stops on any problem: training does not need the agent.
    assert problem not in workflow_checks.load_problems(LIBRARY)


def test_a_jev_key_and_a_planner_model_are_no_problem_and_the_mode_is_named_once(monkeypatch):
    # The minimal no-agent set (bd fix-ygxo): LLM_PLANNER, the base model, and JEV_API_KEY.
    monkeypatch.setitem(fastworkflow._env_vars, "JEV_API_KEY", "key")
    monkeypatch.setitem(fastworkflow._env_vars, "LLM_PLANNER", "test/planner")

    assert no_agent_mode.startup_problem() is None
    assert no_agent_mode.runtime_problems() == []
    assert "no-agent mode" in no_agent_mode.startup_line()
    assert workflow_checks.load_problems(LIBRARY, runtime=True) == workflow_checks.load_problems(LIBRARY)


def test_an_agent_model_alone_is_no_problem_and_names_no_mode(monkeypatch):
    monkeypatch.setitem(fastworkflow._env_vars, "LLM_AGENT", "test/model")

    assert no_agent_mode.startup_problem() is None
    assert no_agent_mode.startup_line() is None


def test_run_with_no_agent_model_falls_back_to_deterministic_mode_and_says_so(monkeypatch):
    run_as_agent, banner = no_agent_mode.run_mode(assistant_requested=False)

    assert run_as_agent is False
    assert banner == no_agent_mode.MODE_BANNER
    for phrase in ("agent model", "deterministic mode", "Ad hoc requests are not planned here",
                   "a request a command fits runs that command"):
        assert phrase.lower() in banner.lower()
    # An explicit --assistant needs no banner; an agent model keeps the agent.
    assert no_agent_mode.run_mode(assistant_requested=True) == (False, None)
    monkeypatch.setitem(fastworkflow._env_vars, "LLM_AGENT", "test/model")
    assert no_agent_mode.run_mode(assistant_requested=False) == (True, None)

