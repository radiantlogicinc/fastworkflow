"""The same question is not asked twice in one agent run (bd fix-n9z7).

The real agent (``initialize_workflow_tool_agent`` on an agent-mode context over the todo workflow) and its real
ReAct loop; only the agent model's choices are scripted (``agent.react``) and the remote reply reading is a stand-in
(``classify_user_reply``), as in ``tests/test_ask_user_reply_intent.py``.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from fastworkflow.agent import workflow_agent
from fastworkflow.agent.workflow_agent import (
    block_repeated_question,
    end_ask_user_hold_step,
    initialize_workflow_tool_agent,
    question_key,
    remember_reply,
    repeated_question_observation,
)
from tests.test_tracing_phase1 import (  # noqa: F401
    _make_agent_ctx,
    initialized_fastworkflow,
    todo_workflow_path,
)

QUESTION = "What is the full name of the author?"
UNAVAILABLE = "ask_user is not available now."


@pytest.fixture
def ctx(initialized_fastworkflow, todo_workflow_path, monkeypatch):  # noqa: F811
    context, wf = _make_agent_ctx(todo_workflow_path, monkeypatch)
    context.push_active_workflow(wf)
    context._begin_turn("find the books by Herbert")
    return context


@pytest.fixture
def agent(ctx):
    tool_agent = initialize_workflow_tool_agent(ctx)
    ctx._workflow_tool_agent = tool_agent
    return tool_agent


def _reads_as(monkeypatch, intent: str) -> None:
    monkeypatch.setattr(workflow_agent, "classify_user_reply", lambda reply, question: intent)
    monkeypatch.setattr(workflow_agent, "build_query_with_next_steps", lambda reply, *a, **k: f"replanned: {reply}")


def _step(tool: str, **args):
    return SimpleNamespace(next_thought=f"{tool} {args}", next_tool_name=tool, next_tool_args=args)


def _script(agent, steps) -> None:
    script = iter(steps)
    agent.react = lambda trajectory, **_input_args: next(script)  # type: ignore[method-assign]
    agent.extract = lambda trajectory, **_input_args: {"final_answer": "done"}  # type: ignore[method-assign]


def _ask_and_answer(ctx, agent, monkeypatch, reply: str, intent: str) -> None:
    """The run asks QUESTION (it suspends), and the user's reply is read as *intent*."""
    _script(agent, [_step("ask_user", clarification_request=QUESTION)])
    suspended = agent._run_loop({}, 0, {"user_query": "q"}, max_iters=12, exception_count=0)
    assert suspended.suspended is True and suspended.clarification == QUESTION
    _reads_as(monkeypatch, intent)
    workflow_agent._post_ask_user_response(QUESTION, reply, ctx)


# ---- the whole rule, through the real loop -------------------------------------------------------------------

def test_a_repeat_is_not_sent_and_takes_ask_user_away_for_one_step_then_for_the_run(ctx, agent, monkeypatch):
    """The trace's turn: the user said they do not know, and the agent asks the same question again (here in another
    case and spacing). Nothing is sent; the step after the block cannot ask at all; a different question is possible
    again after that; the second block of the same question takes ask_user away for the rest of the run."""
    _ask_and_answer(ctx, agent, monkeypatch, "no idea", "not_known")
    sent: list[str] = []
    monkeypatch.setattr(workflow_agent, "AskUserSuspend",
                        lambda q: sent.append(q) or (_ for _ in ()).throw(RuntimeError(f"sent: {q}")))
    _script(agent, [
        _step("ask_user", clarification_request="what is the FULL name of the author"),   # 1: blocked
        _step("ask_user", clarification_request="Which branch?"),                        # 2: ask_user is off
        _step("ask_user", clarification_request=QUESTION),                               # 3: blocked again
        _step("ask_user", clarification_request="Which branch?"),                        # 4: off for the run
        _step("finish"),
    ])
    trajectory: dict = {}
    result = agent._run_loop(trajectory, 0, {"user_query": "q"}, max_iters=12, exception_count=0)

    assert result is None and sent == []
    assert trajectory["observation_0"] == repeated_question_observation("what is the FULL name of the author", "no idea")
    assert trajectory["observation_0"].startswith("You already asked the user this in this run:")
    assert "They replied: no idea Do not ask it again." in trajectory["observation_0"]
    assert trajectory["observation_1"] == UNAVAILABLE
    assert trajectory["observation_2"] == repeated_question_observation(QUESTION, "no idea")
    assert trajectory["observation_3"] == UNAVAILABLE
    assert "ask_user" in agent.disabled_tools and agent.ask_user_hold == "run"


def test_after_one_block_a_different_question_is_asked_again(ctx, agent, monkeypatch):
    _ask_and_answer(ctx, agent, monkeypatch, "Frank Herbert", "answer")
    _script(agent, [
        _step("ask_user", clarification_request=QUESTION),           # blocked
        _step("what_can_i_do"),                                      # the step ask_user is away
        _step("ask_user", clarification_request="Which branch?"),    # a new question: sent (it suspends)
    ])
    result = agent._run_loop({}, 0, {"user_query": "q"}, max_iters=12, exception_count=0)

    assert result.suspended is True and result.clarification == "Which branch?"
    assert "ask_user" not in agent.disabled_tools and agent.ask_user_hold is None


def test_the_ask_after_a_wait_is_sent(ctx, agent, monkeypatch):
    """The framework tells the agent to ask again after a hesitation: that one repeat is not a repeat."""
    _ask_and_answer(ctx, agent, monkeypatch, "hold on", "wait")
    _script(agent, [_step("ask_user", clarification_request=QUESTION)])
    result = agent._run_loop({}, 0, {"user_query": "q"}, max_iters=12, exception_count=0)

    assert result.suspended is True and result.clarification == QUESTION
    assert agent.ask_memory[question_key(QUESTION)]["blocks"] == 0


def test_a_blocked_ask_does_not_reset_the_iteration_counter(ctx, agent, monkeypatch):
    """An ask resets the counter (it grants the run fresh iterations); a blocked one sends nothing and must not."""
    _ask_and_answer(ctx, agent, monkeypatch, "no idea", "not_known")
    agent.iteration_counter = 4
    assert agent.tools["ask_user"](clarification_request=QUESTION).startswith("You already asked the user this")
    assert agent.iteration_counter == 4


def test_a_new_run_forgets_the_questions(ctx, agent, monkeypatch):
    _ask_and_answer(ctx, agent, monkeypatch, "no idea", "not_known")
    _script(agent, [_step("finish")])
    agent.forward(user_query="q")
    assert agent.ask_memory == {} and agent.ask_user_hold is None


# ---- the parts ----------------------------------------------------------------------------------------------

def test_the_question_key_ignores_case_spacing_and_punctuation_only():
    assert question_key("What is the FULL  name of the author?") == question_key("what is the full name of the author")
    assert question_key("Which branch?") != question_key("Which branches?")


def test_the_memory_and_the_hold_survive_a_suspension_round_trip(agent):
    remember_reply(agent, QUESTION, "no idea", "not_known")
    agent.ask_user_hold = "next"
    agent._suspended = {"trajectory": {}, "idx": 0, "input_args": {"user_query": "q"}, "max_iters": 5,
                        "clarification": "Which branch?"}
    state = json.loads(json.dumps(agent.export_suspended()))
    restored = initialize_workflow_tool_agent(SimpleNamespace())
    restored.import_suspended(state)
    assert restored.ask_memory == {question_key(QUESTION): {"blocks": 0, "reply": "no idea", "intent": "not_known"}}
    assert restored.ask_user_hold == "next"


def test_the_guard_never_lifts_a_removal_it_did_not_make(agent):
    """An unattended turn's baseline (ask_user off) and a stop_asking removal stay: a block there holds nothing."""
    agent.disabled_tools = {"ask_user"}
    remember_reply(agent, QUESTION, "no idea", "not_known")
    assert block_repeated_question(agent, QUESTION) is not None
    assert agent.ask_user_hold is None
    end_ask_user_hold_step(agent)
    end_ask_user_hold_step(agent)
    assert agent.disabled_tools == {"ask_user"}


def test_a_first_question_and_an_unanswered_one_are_never_blocked(agent):
    assert block_repeated_question(agent, QUESTION) is None
    agent.ask_memory[question_key(QUESTION)] = {"blocks": 0}       # asked, no reply recorded yet
    assert block_repeated_question(agent, QUESTION) is None
