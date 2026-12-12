"""The per-part run records of a turn (bd fix-zake, fix-yaba).

fix-zake: on the direct path (a person's typed command, a direct action, the startup action) the command's own
response is the part's answer and no model writes it, so its ``fw.run.part`` says ``answered_by`` code, its failed
output included; a direct turn writes no ``fw.answer`` (only the turn path's answer stage does). A "/" turn that ends on
a which-command question opens no run part.

fix-yaba: each ``subtask_bindings`` record of the turn span carries ``part``, the number of the ``fw.run.part`` it ran
as, which counts the parts dropped at resolve, while ``subtask`` stays the step's number in the plan that ran.

Real workflows (hello_world, the todo_list test workflow, the annotated library copy of ``gated``). The model boundary
is scripted where a model would be asked: the remote decision model (``script_matcher``), the extractor's LM (its
``signatures.dspy_utils.get_lm`` returns a scripted LM), the split (``_split_into``) and, where the test says so, the
local model's absence (``no_local_model``); one application command's own code is replaced to make it raise. The
framework's own decisions run unchanged.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import dspy
import pytest
from dspy.utils import DummyLM

import fastworkflow
from fastworkflow import ModuleType
from fastworkflow.core.command_routing import RoutingRegistry
from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext
from fastworkflow.observability import tracing
from fastworkflow.parameters import signatures
from fastworkflow.review import review_proposals
from fastworkflow.review.review_engine import proposal_of
from tests import span_tree
from tests.conftest import no_local_model, script_matcher
from tests.helpers_round1_gate import EMMA, _split_into, gated  # noqa: F401
from tests.test_approval_binding import annotated_library, no_live_model, todo  # noqa: F401 - the fixtures
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401
from tests.todo_list_workflow.application.todo_manager import TodoListManager

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

HELLO_WORLD = str(Path(fastworkflow.__file__).resolve().parent / "examples" / "hello_world")
TODO_LIST = str(Path(__file__).parent.joinpath("todo_list_workflow").resolve())
LIST_COMMAND = "TodoListManager/list_todo_lists"


class _Sink:
    def __init__(self):
        self.spans: list[tracing.Span] = []

    def emit_span(self, span: tracing.Span) -> None:
        self.spans.append(span)

    def emit_turn_record(self, record) -> bool:
        return True

    def record_conversation_label(self, *args) -> None:
        pass


def _hello_world(sink) -> WorkflowExecutionContext:
    if not Path(HELLO_WORLD, "___command_info", "global", "threshold.json").is_file():
        pytest.skip("hello_world is not trained on this machine")
    workflow = fastworkflow.Workflow.create(HELLO_WORLD, workflow_id_str=f"run-parts-{uuid.uuid4().hex}")
    ctx = WorkflowExecutionContext(run_as_agent=False, trace_sink=sink)
    ctx.bind_app_workflow(workflow)
    return ctx


def _todo_list(sink, tmp_path, *, root: bool = True) -> WorkflowExecutionContext:
    workflow = fastworkflow.Workflow.create(TODO_LIST, workflow_id_str=f"run-parts-{uuid.uuid4().hex}")
    ctx = WorkflowExecutionContext(run_as_agent=False, trace_sink=sink)
    ctx.bind_app_workflow(workflow)
    if root:
        workflow.root = TodoListManager(str(tmp_path / "todo_list.json"))
    return ctx


def _one_run_part(sink) -> tracing.Span:
    (part,) = span_tree.named(sink, tracing.SPAN_RUN_PART)
    return part


# ----------------------------------------------------------------------
# fix-zake: the direct path's part is answered by code
# ----------------------------------------------------------------------

def test_a_typed_command_s_part_is_answered_by_code_and_the_turn_has_no_answer_stage(no_planner_key):
    sink = _Sink()
    ctx = _hello_world(sink)
    out = ctx.process_turn("add_two_numbers first_num=5 second_num=3")
    assert out.status is TurnStatus.COMPLETED and out.success
    part = _one_run_part(sink)
    assert part.attributes["outcome"] == "ran" and part.attributes["answered_by"] == "code", part.attributes
    assert span_tree.named(sink, tracing.SPAN_ANSWER) == []
    (turn,) = span_tree.named(sink, tracing.SPAN_TURN)
    assert turn.attributes["path"] == "direct"


def test_a_typed_command_whose_code_raises_is_answered_by_code_with_its_failed_output(no_planner_key, monkeypatch):
    sink = _Sink()
    ctx = _hello_world(sink)
    generator = RoutingRegistry.get_definition(HELLO_WORLD).get_command_class(
        "add_two_numbers", ModuleType.RESPONSE_GENERATION_INFERENCE)

    def boom(self, workflow, command, command_parameters):
        raise RuntimeError("the adder broke")

    monkeypatch.setattr(generator, "__call__", boom)     # the application's own code raises, not the framework's
    out = ctx.process_turn("add_two_numbers first_num=5 second_num=3")
    assert out.status is TurnStatus.COMPLETED and out.success is False
    assert out.answer.startswith("Execution error in ")
    part = _one_run_part(sink)
    assert part.attributes["outcome"] == "ran" and part.attributes["answered_by"] == "code", part.attributes
    assert span_tree.named(sink, tracing.SPAN_ANSWER) == []


def test_a_direct_action_s_part_is_answered_by_code(tmp_path):
    sink = _Sink()
    ctx = _todo_list(sink, tmp_path)
    turn = ctx.process_action_turn(fastworkflow.Action(command_name=LIST_COMMAND, command="list", parameters={}))
    assert turn.status is TurnStatus.COMPLETED
    part = _one_run_part(sink)
    assert part.attributes["decided_by"] == "caller", part.attributes
    assert part.attributes["outcome"] == "ran" and part.attributes["answered_by"] == "code", part.attributes
    assert span_tree.named(sink, tracing.SPAN_ANSWER) == []


def test_the_startup_action_s_part_is_answered_by_code(tmp_path):
    sink = _Sink()
    ctx = _todo_list(sink, tmp_path, root=False)
    action = fastworkflow.workflow_startup_action(TODO_LIST)
    assert action is not None and action.command_name == "startup"
    turn = ctx.process_action_turn(action)
    assert turn.status is TurnStatus.COMPLETED
    part = _one_run_part(sink)
    assert part.attributes["command"] == "startup", part.attributes
    assert part.attributes["outcome"] == "ran" and part.attributes["answered_by"] == "code", part.attributes


def test_a_slash_turn_that_ends_on_its_which_command_question_has_no_run_part(no_planner_key):
    """The question is not an answer: the CME binds no command, so no run part opens (nothing to say who answered)."""
    sink = _Sink()
    ctx = _hello_world(sink)
    out = ctx.process_turn("zqxv blorp wibble")
    assert out.command_outputs[-1].command_response.artifacts.get("question_kind") == "command_choice", out.answer
    assert span_tree.named(sink, tracing.SPAN_RUN_PART) == []
    assert span_tree.named(sink, tracing.SPAN_ANSWER) == []


# ----------------------------------------------------------------------
# fix-yaba: a binding record names the run part it ran as
# ----------------------------------------------------------------------

BOOK_BY_TITLE = "Library/book_by_title"
MEMBER_REPORT, AUTHOR_BOOKS = "Library/member_report", "Library/author_books"
RIDDLE = "tell me a riddle about a member"


class _ScriptedLM(DummyLM):
    def __init__(self, answers):
        super().__init__(list(answers), adapter=dspy.JSONAdapter())


def test_a_binding_after_a_part_dropped_at_resolve_carries_the_number_of_its_run_part(gated, monkeypatch,
                                                                                      no_planner_key):
    """Part 1 is dropped at its which-command question and part 2 runs bound: its binding record is step 1 of the plan
    that ran (``subtask`` 1) and run part 2 (``part`` 2), the number its ``fw.run.part`` has."""
    monkeypatch.setenv(review_proposals.DRAFT_ARGUMENTS_ENV_VAR, "on")
    monkeypatch.setenv("FW_SUBTASK_WORKERS", "1")
    monkeypatch.setitem(fastworkflow._env_vars, "FW_JEV_FIELD_GIVEN", "off")
    lm = _ScriptedLM([{"reasoning": "the title", "title": "Emma"}] * 4)
    monkeypatch.setattr(signatures.dspy_utils, "get_lm", lambda *a, **k: lm)
    no_local_model(monkeypatch)
    script_matcher(monkeypatch, lambda text: (
        {MEMBER_REPORT: 0.45, AUTHOR_BOOKS: 0.4, "none": 0.0} if text == RIDDLE
        else {BOOK_BY_TITLE: 0.95, "none": 0.0}))
    _split_into(monkeypatch, [RIDDLE, EMMA])

    first = gated.ctx.process_turn(f"{RIDDLE} and {EMMA}")
    assert first.command_outputs[-1].command_response.artifacts.get("question_kind") == "command_choice", first.answer
    gated.script.steps = [("finish", {})] * 20
    gated.ctx.process_turn("cancel")
    assert gated.store.active() is not None, "the one kept part is reviewed"
    out = gated.ctx.process_turn("yes")
    assert out.status is TurnStatus.COMPLETED, out.answer

    turns = [span for span in gated.sink.spans if span.name == tracing.SPAN_TURN]
    (binding,) = turns[-1].attributes["subtask_bindings"]
    assert binding["command"] == BOOK_BY_TITLE
    assert binding["subtask"] == 1 and binding["part"] == 2, binding
    trace = turns[-1].trace_id
    run_parts = {span.attributes["part"]: span for span in span_tree.named(gated.sink, tracing.SPAN_RUN_PART)
                 if span.trace_id == trace}
    assert run_parts[binding["part"]].attributes["command"] == BOOK_BY_TITLE, run_parts
    assert run_parts[1].attributes["reason"].startswith("dropped_at_resolve: "), run_parts[1].attributes


# ----------------------------------------------------------------------
# fix-mcym: the run's part numbers are worked out from the plan that runs, after the review
# ----------------------------------------------------------------------

PERSUASION = "who wrote Persuasion and how many copies do we have"
JOKE = "tell Ann a joke about cats"


def test_a_step_the_review_adds_after_a_part_dropped_at_resolve_gets_a_number_of_its_own(gated, monkeypatch,
                                                                                        no_planner_key):
    """Parts [EMMA, RIDDLE, PERSUASION]: RIDDLE is dropped at its which-command question, the review of the two kept
    parts adds a third step. The run's parts are numbered from the plan that runs: 1 and 3 for the kept parts, 4 for
    the added step, and 2 stays the dropped part's; no two run parts share a number."""
    monkeypatch.setenv("FW_SUBTASK_WORKERS", "1")
    no_local_model(monkeypatch)
    script_matcher(monkeypatch, lambda text: (
        {MEMBER_REPORT: 0.45, AUTHOR_BOOKS: 0.4, "none": 0.0} if text == RIDDLE
        else {"none": 0.95} if text == JOKE
        else {BOOK_BY_TITLE: 0.95, "none": 0.0}))
    _split_into(monkeypatch, [EMMA, RIDDLE, PERSUASION])

    first = gated.ctx.process_turn(f"{EMMA}, {RIDDLE} and {PERSUASION}")
    assert first.command_outputs[-1].command_response.artifacts.get("question_kind") == "command_choice", first.answer
    gated.ctx.process_turn("cancel")
    assert gated.store.active() is not None, "the two kept parts are reviewed"
    gated.ctx.process_turn(f"add after 2: goal={JOKE}")
    record = gated.store.active()
    assert record is not None and [item.goal for item in proposal_of(record).items][-1] == JOKE
    gated.script.steps = [("finish", {})] * 40
    out = gated.ctx.process_turn("yes")
    assert out.status is TurnStatus.COMPLETED, out.answer

    trace = [span for span in gated.sink.spans if span.name == tracing.SPAN_TURN][-1].trace_id
    numbers = [span.attributes["part"] for span in span_tree.named(gated.sink, tracing.SPAN_RUN_PART)
               if span.trace_id == trace]
    assert sorted(numbers) == [1, 2, 3, 4], numbers
    run_parts = {span.attributes["part"]: span for span in span_tree.named(gated.sink, tracing.SPAN_RUN_PART)
                 if span.trace_id == trace}
    assert run_parts[2].attributes["reason"].startswith("dropped_at_resolve: "), run_parts[2].attributes
    assert run_parts[4].attributes["command"] is None, run_parts[4].attributes


# ----------------------------------------------------------------------
# fix-8hiv: a step's values drafted at its run carry its run part's number
# ----------------------------------------------------------------------

def test_a_draft_made_at_the_run_carries_the_number_of_its_run_part(gated, monkeypatch, no_planner_key):
    """Part 1 is dropped at its which-command question; part 2 is bound with drafting off, so its values were never
    drafted. With drafting on at the run, the run drafts them (``reviewed_values``): that ``fw.parameters`` sits under
    run part 2 and carries ``part`` 2, the number of the run part, not the step's index (bd fix-8hiv)."""
    monkeypatch.setenv(review_proposals.DRAFT_ARGUMENTS_ENV_VAR, "off")
    monkeypatch.setenv("FW_SUBTASK_WORKERS", "1")
    monkeypatch.setitem(fastworkflow._env_vars, "FW_JEV_FIELD_GIVEN", "off")
    lm = _ScriptedLM([{"reasoning": "the title", "title": "Emma"}] * 4)
    monkeypatch.setattr(signatures.dspy_utils, "get_lm", lambda *a, **k: lm)
    no_local_model(monkeypatch)
    script_matcher(monkeypatch, lambda text: (
        {MEMBER_REPORT: 0.45, AUTHOR_BOOKS: 0.4, "none": 0.0} if text == RIDDLE
        else {BOOK_BY_TITLE: 0.95, "none": 0.0}))
    _split_into(monkeypatch, [RIDDLE, EMMA])

    gated.ctx.process_turn(f"{RIDDLE} and {EMMA}")
    gated.script.steps = [("finish", {})] * 20
    gated.ctx.process_turn("cancel")
    monkeypatch.setenv(review_proposals.DRAFT_ARGUMENTS_ENV_VAR, "on")     # the run drafts what nobody drafted
    assert gated.store.active() is not None, "the one kept part is reviewed"
    out = gated.ctx.process_turn("yes")
    assert out.status is TurnStatus.COMPLETED, out.answer

    trace = [span for span in gated.sink.spans if span.name == tracing.SPAN_TURN][-1].trace_id
    at_run = [span for span in span_tree.named(gated.sink, tracing.SPAN_PARAMETERS)
              if span.trace_id == trace and tracing.SPAN_RUN_PART in span_tree.path_of(span, gated.sink)]
    assert at_run, span_tree.render(span_tree.tree(gated.sink))
    assert [span.attributes.get("part") for span in at_run] == [2] * len(at_run), [s.attributes for s in at_run]
