"""The commands listed for an unmatched part (no-agent mode) are every application command on the request's lookup path
(``intent_loop.scope_path``: the detection's walk, then the global scope), not only the active context's own; the
listing (``no_agent_mode.available_commands``) lists execution commands (fix-1ma8.5).

Reproduced on the annotated library copy with a root-level command added to it (no context folder) and the active
context moved to a member object. Real components; the scripted seam is the remote decision model's distribution."""
from __future__ import annotations

import pytest

from fastworkflow.core import no_agent_mode
from fastworkflow.intent import intent_loop
from fastworkflow.review.approval_binding import Surface
from fastworkflow.engine.workflow_execution_context import NOT_RUN_ARTIFACT, WorkflowExecutionContext
from tests.test_approval_binding import annotated_library, todo  # noqa: F401
from tests.helpers_round1_gate import gated  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401
from tests.conftest import script_matcher

pytestmark = [pytest.mark.usefixtures("initialized_fastworkflow")]

ROOT_COMMAND = "count_everything"
LIBRARY_COMMAND = "Library/book_by_title"
UNVERIFIED = Surface(kind="host", verified=False, uid=None)
REQUEST = "tell Ann a joke about cats"     # no command fits it: the local model is unsure

ROOT_COMMAND_SOURCE = '''"""count_everything: the number of books, from the root (no context folder)."""
import fastworkflow
from pydantic import BaseModel, Field


class Signature:
    """Count every book the library holds (a root-level command)."""

    class Output(BaseModel):
        total: int = Field(description="how many books the library holds")

    plain_utterances = ["how many books are there in total"]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str, input: None) -> fastworkflow.CommandResponse:
        total = len(workflow.root.books)
        return fastworkflow.CommandResponse(response=f"{total} books.", output=Signature.Output(total=total))
'''


@pytest.fixture(autouse=True)
def _root_plan_added(annotated_library):  # noqa: F811
    """A root-level execution command in the library copy, before the workflow is built (this runs before ``gated``)."""
    (annotated_library / "_commands" / f"{ROOT_COMMAND}.py").write_text(ROOT_COMMAND_SOURCE, encoding="utf-8")


@pytest.fixture(autouse=True)
def _no_agent(_root_plan_added, gated, no_agent_model, no_planner_key, monkeypatch):
    monkeypatch.setattr(WorkflowExecutionContext, "_agent_dspy_context",
                        lambda self: pytest.fail("the agent LM was built in no-agent mode"))
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps",
                        lambda user_query, session, **kwargs: setattr(session, "_initial_plan_text", "") or user_query)
    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "off")


def _in_a_member_context(gated, monkeypatch):
    """The active context is a member object."""
    member = next(iter(gated.wf.root.members.values()))
    monkeypatch.setattr(gated.wf, "_current_command_context", member)
    assert gated.wf._current_command_context_name != "Library"


def test_the_listing_reaches_every_scope_on_the_path_and_leaves_out_the_core_commands(gated, monkeypatch):
    _in_a_member_context(gated, monkeypatch)
    names = [plan["name"] for plan in no_agent_mode.available_commands(gated.wf)]

    assert ROOT_COMMAND in names and "fine_rate" in names           # the global scope's
    assert any(name.startswith("Member/") for name in names)        # the active context's own
    assert not {name.rpartition("/")[2] for name in names} & intent_loop._core_names()
    assert len(names) == len(set(names))
    # with no scores, every command is the rest: by name
    assert names == sorted(names)


def test_the_listing_flags_the_closest_commands_across_scopes_and_lists_them_first(gated, monkeypatch):
    _in_a_member_context(gated, monkeypatch)
    script_matcher(monkeypatch, {REQUEST: {ROOT_COMMAND: 0.45, LIBRARY_COMMAND: 0.3, "none": 0.1}})  # no match
    # Unattended: the listing of a part that is not run is the subject (an attended turn asks which one is meant).
    out = gated.ctx.process_turn(REQUEST, approval_surface=UNVERIFIED, unattended=True)

    (stop,) = out.command_outputs[-1].command_response.artifacts[NOT_RUN_ARTIFACT]
    plans = stop["available_commands"]
    closest = [p["name"] for p in plans if p["closest"]]
    assert [p["closest"] for p in plans] == [True] * len(closest) + [False] * (len(plans) - len(closest))
    assert 1 <= len(closest) <= 3
    rest = [p["name"] for p in plans if not p["closest"]]
    assert rest == sorted(rest)
    assert "No commands are available here." not in out.answer
    assert "The closest commands available here:" in out.answer and f"- `{closest[0]}`" in out.answer


def test_an_empty_path_says_so(gated, monkeypatch):
    monkeypatch.setattr(intent_loop, "_scope_names", lambda workflow, context, core: [])   # no scope offers one
    assert no_agent_mode.available_commands(gated.wf) == []
    entry = no_agent_mode.stop_entry(command=None, suggested_plan="", means="from_scratch", available_commands=[])
    assert "No commands are available here." in no_agent_mode.explanation(entry)
