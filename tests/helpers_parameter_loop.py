"""Shared test helpers of the parameter clarification loop's turns on the library example: the ``no_agent`` context,
the ``_offline`` guard, the requests and the readers of a turn's question."""
from __future__ import annotations

import pytest
from dspy.utils import DummyLM
from fastworkflow.agent.workflow_agent import build_query_with_next_steps as REAL_BUILD  # noqa: F401 - the real one, taken at import (fixtures patch it)
from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext
from fastworkflow.review import approval_binding
from fastworkflow.review.approval_binding import Surface
from tests.conftest import script_matcher
from tests.network_guard import refuse_network
from tests.scripted_extractor import ScriptedExtractor


NOTE_PLAN = "Library/note_member"
BOOK_PLAN = "Library/book_by_title"
HOST = Surface(kind="host", verified=True, uid="user-1")
MEMBER, NOTE = "Zed Quill", "rehung the banner"
ABOUT_EMMA = "who wrote Emma and how many copies do we have"
A_NOTE = "put a note on a record"
ABOUT_DUNE = "who wrote Dune and how many copies do we have"


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """Nothing here can reach a model: litellm's calls raise and every non-local socket connection is refused."""
    import litellm

    def refuse(*args, **kwargs):
        raise AssertionError("a model call or a network connection was attempted")

    monkeypatch.setattr(litellm, "completion", refuse)
    monkeypatch.setattr(litellm, "acompletion", refuse)
    # A connection is refused as a machine with no network refuses it (ConnectionRefusedError), so the sentence
    # encoder's Hugging Face freshness check falls back to the local cache; any other connection still fails the test
    # (tests/network_guard.py, bd fix-9lcf).
    guard = refuse_network(monkeypatch, "a model call or a network connection was attempted")
    yield
    guard.check()


class _ReadsTheText(ScriptedExtractor):
    """The shared extractor's model: a value is found when the text it reads writes it, else it is NOT_FOUND."""

    def forward(self, prompt=None, messages=None, **kwargs):
        text = "\n".join(str(m.get("content", "")) for m in (messages or [])) or str(prompt)
        title = "Emma" if ABOUT_EMMA in text else ("Dune" if ABOUT_DUNE in text else "NOT_FOUND")
        self.answers = iter([{"reasoning": "scripted", "title": title,
                              "member": MEMBER if MEMBER in text else "NOT_FOUND",
                              "text": NOTE if NOTE in text else "NOT_FOUND"}])
        return super().forward(prompt=prompt, messages=messages, **kwargs)


@pytest.fixture
def no_agent(gated, no_agent_model, no_planner_key, monkeypatch):  # noqa: F811
    """The library context with no agent model, drafting on, and the model seams scripted. ``splits`` and ``matched``
    record every call of the planner's split and of the matcher."""
    from fastworkflow.parameters import signatures

    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "on")
    monkeypatch.setattr(WorkflowExecutionContext, "_agent_dspy_context",
                        lambda self: pytest.fail("the agent LM was built in no-agent mode"))
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps",
                        lambda user_query, session, **kwargs: setattr(session, "_initial_plan_text", "") or user_query)
    lm = _ReadsTheText([])
    original = signatures.dspy_utils.get_lm
    monkeypatch.setattr(signatures.dspy_utils, "get_lm",
                        lambda name, *a, **k: lm if name == "LLM_PARAM_EXTRACTION" else original(name, *a, **k))
    gated.splits, gated.matched, gated.parts = [], [], [ABOUT_EMMA, A_NOTE, ABOUT_DUNE]

    def split(user_query, **kwargs):
        gated.splits.append(user_query)
        return list(gated.parts)

    monkeypatch.setattr("fastworkflow.agent.workflow_agent.split_into_subtasks", split)
    def match(text):
        name = NOTE_PLAN if text == A_NOTE else (BOOK_PLAN if text in (ABOUT_EMMA, ABOUT_DUNE) else None)
        return {name: 0.9, "none": 0.0} if name else None

    gated.matched = script_matcher(monkeypatch, match)
    gated.script.steps = []
    return gated


def _reply(env, message, **kwargs):
    if getattr(env, "token", None) is None:
        delivery = approval_binding.take_delivery(env.wf)
        env.token = delivery["token"] if delivery else None
    return env.ctx.process_turn(message, approval_surface=HOST, approval_token=env.token, **kwargs)


def _request(out) -> dict:
    artifacts = out.command_outputs[-1].command_response.artifacts
    assert artifacts.get("question_kind") == "parameter", artifacts
    return artifacts["parameter_request"]


def _runs(env, name: str) -> list:
    """The runs of command *name* in the turn so far (its outputs), in order."""
    return [output for output in env.ctx._turn_outputs if output.command_name == name]


def _lookups(env) -> list[tuple[str, str]]:
    """What the turn looked for, in order: ``(find_book|find_member, name)``. A find_book or find_member run counts its
    query; the library's book_by_title, member_report and note_member are composite execution commands that run
    no find_book / find_member command of their own, so their own runs count as the look-up of their title or member."""
    found = []
    for output in env.ctx._turn_outputs:
        name = str(output.command_name).rpartition("/")[2]
        parameters = output.command_parameters
        get = (lambda key: parameters.get(key)) if isinstance(parameters, dict) else (
            lambda key: getattr(parameters, key, None))
        if name in ("find_book", "find_member"):
            found.append((name, str(get("query"))))
        elif name == "book_by_title":
            found.append(("find_book", str(get("title"))))
        elif name in ("member_report", "note_member"):
            found.append(("find_member", str(get("member"))))
    return found


EMMA_RAN = ("find_book", "Emma")
NOTE_RAN = ("find_member", MEMBER)
DUNE_RAN = ("find_book", "Dune")


def _loop(ctx):
    """The parameter question's loop: the one in the turn's waiting record, or None when no question is out."""
    from fastworkflow.parameters.parameter_clarification import ParameterLoop

    held = ctx._waiting
    return ParameterLoop.from_state(held.payload["loop"]) if held is not None else None


def _single_note_part(env):
    """A turn of ONE part that names note_member (the gate's fast path): it is not reviewed, so its values are asked at
    the gate as before (bd fix-tlny.5)."""
    env.parts = ["note_member"]
    asked = env.ctx.process_turn("note_member", approval_surface=HOST)
    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    assert _request(asked)["missing"] == ["member", "text"] and env.ctx._turn_subtask_review == "fast_path"
    return asked


def _as_a_new_process(ctx, blob: dict) -> None:
    """What is live is dropped and only what the saved state holds comes back (as tests/test_no_agent_decisions.py
    restores a paused step)."""
    ctx._clear_live_pending()
    ctx._turn_outputs, ctx._turn_key = [], None
    ctx._turn_user_message = ctx._turn_refined_message = None
    assert ctx._plan_resolution is None and not ctx._subtasks and ctx._turn_subtask_plan is None
    ctx.apply_serialized_state(blob)


class _TextPlanner(DummyLM):
    """The planner's model after the refusal that is not asked about: a one-line text plan."""

    def forward(self, prompt=None, messages=None, **kwargs):
        self.answers = iter([{"reasoning": "scripted", "next_steps": "1. find the book"}])
        return super().forward(prompt=prompt, messages=messages, **kwargs)
