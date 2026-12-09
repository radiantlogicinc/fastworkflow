"""Shared test helpers: a runnable copy of the library example and the real agent context driven over it. The
library's commands are all execution commands, some of them composite."""
from __future__ import annotations

from fastworkflow.parameters import fill
import fastworkflow
import os
import pytest
import shutil
from fastworkflow._workflows.command_metadata_extraction.parameter_extraction import ParameterExtraction
from fastworkflow.agent.react import fastWorkflowReAct
from fastworkflow.agent.workflow_agent import core_command_names, initialize_workflow_tool_agent
from fastworkflow.engine.command_executor import CommandExecutor, call_response_generator
from fastworkflow.parameters.signatures import InputForParamExtraction
from pydantic import BaseModel
from tests.helpers_agent_env import Model, RecordingSink
from tests.test_turn_result_capture import _make_agent_ctx, _set_agents
from types import SimpleNamespace


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBRARY = os.path.join(ROOT, "fastworkflow", "examples", "library")

_COPIED_COMMANDS = (
    "_commands/library_hours.py",
    "_commands/startup.py",
    "_commands/_shared/__init__.py", "_commands/_shared/wording.py", "_commands/_shared/branches.py", "_commands/_shared/names.py",
    "_commands/_shared/record_hooks.py",  # the snapshot hooks Book and Member inherit (bd fix-hx18.14)
    "_commands/Library/count_overdue.py",
    "_commands/Library/find_book.py",
    "_commands/Library/find_member.py",
    "_commands/Library/list_branches.py",
    "_commands/Library/open_book.py",
    "_commands/Library/open_member.py",
    "_commands/Book/list_loans.py",
    "_commands/Book/show_book.py",
    "_commands/Member/list_member_loans.py",
    "_commands/Member/show_member.py",
    "_commands/Record/add_note.py",
    "_commands/Record/show_notes.py",
)

_COPIED_CONTEXT_CLASSES = (
    "_commands/Library/_Library.py",
    "_commands/Book/_Book.py",
    "_commands/Member/_Member.py",
    "_commands/Record/_Record.py",
)


def _library_workflow(
    tmp_path,
    extra_commands: tuple[str, ...] = (),
    command_texts: dict[str, str] | None = None,
) -> str:
    """Build a runnable copy of the library workflow in *tmp_path*.

    *command_texts* maps a library command file (relative to the library folder) to the text
    the copy holds in its place: a test copy of a library command with a change in it.

    """
    folder = tmp_path / "library_wf"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(os.path.join(LIBRARY, "__init__.py"), folder / "__init__.py")
    shutil.copy2(os.path.join(LIBRARY, "startup_action.json"), folder / "startup_action.json")
    shutil.copytree(os.path.join(LIBRARY, "application"), folder / "application")

    commands_dir = folder / "_commands"
    commands_dir.mkdir(parents=True, exist_ok=True)
    for rel in dict.fromkeys((*_COPIED_CONTEXT_CLASSES, *_COPIED_COMMANDS, *extra_commands,
                              *(command_texts or {}))):
        src = os.path.join(LIBRARY, rel)
        dst = folder / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel in (command_texts or {}):
            dst.write_text(command_texts[rel], encoding="utf-8")
        else:
            shutil.copy2(src, dst)

    return str(folder)


def _qualified(workflow, name: str):
    routing = fastworkflow.RoutingRegistry.get_definition(workflow.folderpath)
    for ctx in (workflow._current_command_context_name, "*"):
        for candidate in routing.get_command_names(ctx):
            if candidate.split("/")[-1] == name:
                return candidate
    for candidate in routing.routing_definition_map:
        if candidate != "wildcard" and candidate.split("/")[-1] == name:
            return candidate
    return None


class LibraryRunner:
    """Runs the library copy's commands in code, as the NLU would route them."""

    def __init__(self, wf):
        self.wf = wf
        self.sent: list[str] = []
        #: When set, append ``Next page: start=…`` to ``find_book`` observations that still
        #: have rows (the library command returns JSON only; code reads paging from the text).
        self.name_find_book_next_pages = False

    def __call__(self, session, command: str):
        self.sent.append(command)
        wf = self.wf
        name = command.split()[0]
        if name in ("go_up", "reset_context"):
            if name == "reset_context" or wf.get_parent(wf._current_command_context) is None:
                wf.record = wf.root
            else:
                wf.record = wf.get_parent(wf._current_command_context)
            return fastworkflow.CommandOutput(
                command_name=f"IntentDetection/{name}",
                command_response=fastworkflow.CommandResponse(
                    response=f"Context is now '{wf._current_command_context_displayname}'"
                ),
            )
        # As the CME walk does (3.9): a name on the lookup path runs bound to the record
        # of its scope; a name of the current scope runs on the current object.
        from fastworkflow.core.context_navigation import command_on_path

        found = command_on_path(wf, name)
        if found is not None and len(found[1]) == 1:
            scope, (qualified,) = found
            bound_record = scope.record
        else:
            qualified = _qualified(wf, name)
            bound_record = wf._current_command_context
        routing = fastworkflow.RoutingRegistry.get_definition(wf.folderpath)
        cls = routing.get_command_class(qualified, fastworkflow.ModuleType.COMMAND_PARAMETERS_CLASS)
        gen_cls = routing.get_command_class(
            qualified, fastworkflow.ModuleType.RESPONSE_GENERATION_INFERENCE
        )
        params = None
        if cls is not None:
            by_code = bool(wf.context.get("by_code"))
            params = (
                ParameterExtraction._extract_parameters_from_key_values(
                    command, cls, name, code_written=by_code
                )
                or fill.from_bare(command, cls, name)
            )
        wf._command_context_for_response_generation = bound_record
        raw = call_response_generator(gen_cls(), wf, command, params)
        if isinstance(raw, fastworkflow.CommandOutput):
            out = raw
        elif isinstance(raw, BaseModel):
            out = fastworkflow.CommandOutput(
                command_name=qualified,
                command_parameters=params,
                command_response=fastworkflow.CommandResponse(
                    response=raw.model_dump_json(), output=raw
                ),
            )
        else:
            out = fastworkflow.CommandOutput(
                command_name=qualified,
                command_parameters=params,
                command_response=fastworkflow.CommandResponse(response=str(raw)),
            )
        out.command_name = qualified
        out.command_parameters = params
        if self.name_find_book_next_pages and name == "find_book":
            data = out.command_response.output
            if data is not None and hasattr(data, "book_uids") and hasattr(data, "total"):
                shown = (out.command_parameters.start or 0) + len(data.book_uids)
                if shown < data.total:
                    out.command_response.response = (
                        f"{out.command_response.response}\nNext page: start={shown}"
                    )
        return out


def script_every_agent(monkeypatch, model) -> None:
    """Send every agent's model calls to *model*, the nested frames' agents included.

    An agent may be built when a call runs, so no agent exists to patch in advance. The class method is patched
    instead, and *model* is told which agent
    asks (``model.agent``) before each call, so its scripted steps read that agent's modules.
    """
    def call(agent, *args, **kwargs):
        model.agent = agent
        return model(*args, **kwargs)

    monkeypatch.setattr(fastWorkflowReAct, "_call_with_potential_trajectory_truncation", call)


def script_command_extraction(monkeypatch, wf, extracted: dict[str, dict] | None = None) -> None:
    """Stand in for the command-extraction hop (the CME's ``wildcard`` action) on a copy.

    A copy has no trained intent models, so the NLU cannot run there. This takes the
    command name and its ``name key=value`` arguments the way the NLU's extraction would
    hand them over, and the rest of the dispatch is real: ``_invoke_command_impl`` decides
    what runs. The arguments then go through
    the CME's one validation step, ``InputForParamExtraction.validate_parameters``; a refusal
    comes back as the failed output the CME gives. *extracted* maps a qualified command name
    to the values the extraction returned in place of the parsed ones (a value the step does
    not write, for one). Every other action is passed through to
    ``CommandExecutor.perform_action`` unchanged.
    """
    original = CommandExecutor.perform_action

    def extract(cls, workflow, action):
        if action.command_name != "wildcard":
            return original(workflow, action)
        name = action.command.split()[0].lstrip("/")
        qualified = _qualified(wf, name)
        if qualified is None:
            return fastworkflow.CommandOutput(
                command_response=fastworkflow.CommandResponse(
                    response=f"Unknown command {name}", success=False),
                command_handled=True,
            )
        if qualified in core_command_names():
            # A core command (go_up, reset_context) is not routed to the app workflow: the
            # wildcard runs it on the CME workflow, which holds app_workflow in its context, and
            # hands the executor its output as handled (wildcard.py, the startup_action path).
            core = original(workflow, fastworkflow.Action(command_name=qualified,
                                                          command=action.command))
            core.command_response.artifacts["command_handled"] = True
            return core
        # What the CME's wildcard command does for a routed command (3.9): a name on the lookup
        # path runs bound to the record of its scope; any other name runs on the current object.
        from fastworkflow.core.context_navigation import command_on_path

        found = command_on_path(wf, name)
        if found is not None and len(found[1]) == 1:
            qualified = found[1][0]
            wf._command_context_for_response_generation = found[0].record
        else:
            wf._command_context_for_response_generation = wf._current_command_context
        routing = fastworkflow.RoutingRegistry.get_definition(wf.folderpath)
        cls_params = routing.get_command_class(
            qualified, fastworkflow.ModuleType.COMMAND_PARAMETERS_CLASS)
        params = None
        if cls_params is not None:
            params = (
                ParameterExtraction._extract_parameters_from_key_values(
                    action.command, cls_params, name, code_written=False)
                or fill.from_bare(action.command, cls_params, name)
            )
            for field_name, value in (extracted or {}).get(qualified, {}).items():
                setattr(params, field_name, value)
            if params is not None:
                is_valid, error_msg, _, _ = InputForParamExtraction.create(
                    wf, qualified, action.command).validate_parameters(wf, qualified, params)
                if not is_valid:
                    return fastworkflow.CommandOutput(
                        command_name=qualified,
                        command_response=fastworkflow.CommandResponse(
                            response=f"PARAMETER EXTRACTION ERROR FOR COMMAND '{qualified}'\n{error_msg}",
                            success=False),
                    )
        return fastworkflow.CommandOutput(
            command_response=fastworkflow.CommandResponse(
                response="",
                artifacts={"command_name": qualified, "cmd_parameters": params,
                           "command": action.command},
            ),
            success=True,
            command_handled=False,
        )

    monkeypatch.setattr(CommandExecutor, "perform_action", classmethod(extract))


@pytest.fixture
def library_env(tmp_path, initialized_fastworkflow, monkeypatch):
    """A runnable library workflow in *tmp_path* driven through the real phase runner."""
    folder = _library_workflow(tmp_path)
    ctx, wf = _make_agent_ctx(folder, monkeypatch)
    sink = RecordingSink()
    ctx.set_trace_sink(sink)
    ctx.push_active_workflow(wf)

    runner = LibraryRunner(wf)
    runner(ctx, "startup")

    agent = initialize_workflow_tool_agent(ctx)
    _set_agents(ctx, agent)
    model = Model(agent)
    monkeypatch.setattr(agent, "_call_with_potential_trajectory_truncation", model)
    monkeypatch.setattr(
        CommandExecutor,
        "invoke_command",
        classmethod(lambda cls, session, command: runner(session, command)),
    )

    state = SimpleNamespace(
        ctx=ctx,
        wf=wf,
        sink=sink,
        agent=agent,
        model=model,
        runner=runner,
        command=None,
        args={"title": "Dune"},
    )

    # The planner passes the request through; the part's command is the execution command a test names in
    # ``state.command`` (None: ad hoc).
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps",
                        lambda user_query, session, **kwargs: user_query)
    from tests.conftest import script_command

    script_command(monkeypatch, lambda text: state.command)
    monkeypatch.setattr(
        "fastworkflow.agent.workflow_agent.split_into_subtasks",
        lambda *args, **kwargs: ["look up the book"],
    )

    runner.sent.clear()
    yield state
    ctx.pop_active_workflow()


def _make_library_runner_env(
    tmp_path,
    initialized_fastworkflow,
    monkeypatch,
    *,
    extra_commands: tuple[str, ...] = (),
    args: dict | None = None,
    real_dispatch: bool = False,
    command_texts: dict[str, str] | None = None,
    extracted: dict[str, dict] | None = None,
    real_folder: bool = False,
):
    """Like ``library_env``, on a copy that may include extra commands or skills.

    With *real_folder* the library folder itself runs (no copy; *extra_commands* and *command_texts* must be
    empty), so the caller keeps its state root
    outside the folder.

    With *real_dispatch* the executor's own dispatch runs every command: the extraction
    hop is scripted (``script_command_extraction``, which takes *extracted*) and the nested
    frames' agents answer from ``state.nested`` (``script_every_agent``); ``state.runner``
    then only starts the library. Without it, ``LibraryRunner`` stands in for
    ``CommandExecutor.invoke_command``. *command_texts* replaces library command files in
    the copy (``_library_workflow``).
    """
    if real_folder:
        assert not (extra_commands or command_texts), "the real folder is not a copy"
        folder = LIBRARY
    else:
        folder = _library_workflow(tmp_path, extra_commands=extra_commands, command_texts=command_texts)
    ctx, wf = _make_agent_ctx(folder, monkeypatch)
    sink = RecordingSink()
    ctx.set_trace_sink(sink)
    ctx.push_active_workflow(wf)

    runner = LibraryRunner(wf)
    runner(ctx, "startup")

    agent = initialize_workflow_tool_agent(ctx)
    _set_agents(ctx, agent)
    model = Model(agent)
    monkeypatch.setattr(agent, "_call_with_potential_trajectory_truncation", model)
    nested = Model(None)
    if real_dispatch:
        script_command_extraction(monkeypatch, wf, extracted)
        script_every_agent(monkeypatch, nested)
    else:
        monkeypatch.setattr(
            CommandExecutor,
            "invoke_command",
            classmethod(lambda cls, session, command: runner(session, command)),
        )

    state = SimpleNamespace(
        ctx=ctx,
        wf=wf,
        sink=sink,
        agent=agent,
        model=model,
        nested=nested,
        runner=runner,
        command=None,
        args=args or {},
    )

    # The planner passes the request through; the part's command is the execution command a test names in
    # ``state.command`` (None: ad hoc).
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps",
                        lambda user_query, session, **kwargs: user_query)
    from tests.conftest import script_command

    script_command(monkeypatch, lambda text: state.command)
    monkeypatch.setattr(
        "fastworkflow.agent.workflow_agent.split_into_subtasks",
        lambda *args, **kwargs: ["look up the book"],
    )

    runner.sent.clear()
    return state


@pytest.fixture
def library_proof_env(tmp_path, initialized_fastworkflow, monkeypatch):
    state = _make_library_runner_env(
        tmp_path,
        initialized_fastworkflow,
        monkeypatch,
        extra_commands=("_commands/Library/overdue_summary.py", "_commands/Book/loan_report.py"),
    )
    yield state
    state.ctx.pop_active_workflow()
