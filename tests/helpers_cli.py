"""Shared test helpers: a copy of a workflow folder, the ``fastworkflow`` CLI in a subprocess with no model settings,
a free port, and a seam that fails any model call."""
from __future__ import annotations

import os
import pytest
import shutil
import socket
import subprocess
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBRARY = os.path.join(ROOT, "fastworkflow", "examples", "library")


def _copy(source: str, destination) -> str:
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", "___*"))
    return str(destination)


def _no_llm_env() -> dict:
    """The process environment without any model or key setting."""
    prefixes = ("LITELLM", "LLM_", "JEV", "OPENAI", "MISTRAL", "ANTHROPIC", "FW_")
    return {k: v for k, v in os.environ.items() if not k.startswith(prefixes)}


def _cli(*args, env=None, stdin=subprocess.DEVNULL, timeout=600) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "fastworkflow.cli", *args], cwd=ROOT, env=env,
                          stdin=stdin, capture_output=True, text=True, timeout=timeout)


@pytest.fixture
def no_model(monkeypatch):
    """A seam: any model call in the run fails the test (running a command by code makes no model calls by design)."""
    import litellm

    def refuse(*args, **kwargs):
        raise AssertionError("a command run by code called a model")

    monkeypatch.setattr(litellm, "completion", refuse)
    monkeypatch.setattr(litellm, "acompletion", refuse)
    try:
        import dspy

        monkeypatch.setattr(dspy.LM, "__call__", refuse)
    except (ImportError, AttributeError):
        pass
    yield


def _free_port() -> int:
    """A port nothing is listening on right now (the server gets it; the test does not hold it)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# ------------------------------------------------------------------ one execution command, run by code with no model


class RunCommandError(Exception):
    """A run that cannot go on: a start step or the command failed or raised (``text`` is what the run printed)."""

    def __init__(self, message: str, text: str = ""):
        super().__init__(message)
        self.text = text


class CommandRun:
    """What one run of an execution command gave: its response text (``text`` and ``answer``), its typed ``output``
    and the ``CommandOutput`` itself."""

    def __init__(self, text: str, output, command_output):
        self.text = self.answer = text
        self.output = output
        self.command_output = command_output


def open_workflow(folder: str):
    """A real ``Workflow`` on *folder*, started with its startup action as ``fastworkflow run_cli`` starts one."""
    import uuid

    import fastworkflow
    from fastworkflow.engine.command_executor import CommandExecutor

    if fastworkflow.RoutingRegistry is None:   # init sets the registries; {} is enough: no model is read
        fastworkflow.init({})
    workflow = fastworkflow.Workflow.create(folder, workflow_id_str=f"run-command-{uuid.uuid4().hex}")
    action = fastworkflow.workflow_startup_action(folder)
    if action is not None:
        CommandExecutor.perform_action(workflow, action)
    return workflow


def _qualified(routing, workflow, name: str) -> str:
    """The routing name of *name* (plain or qualified) in the workflow's current context."""
    from fastworkflow.observation_offloading.finish_check import plain_command_name

    names = routing.routing_definition_map
    if name in names and "/" in name:
        return name
    context = str(getattr(workflow, "_current_command_context_name", "") or "")
    plain = plain_command_name(name)
    if context and f"{context}/{plain}" in names:
        return f"{context}/{plain}"
    if plain in names:
        return plain
    found = [n for n in names if n != "wildcard" and plain_command_name(n) == plain]
    return found[0] if len(found) == 1 else name


def run_command(folder: str, command: str, input: dict | None = None, start_with=()) -> CommandRun:
    """Run one call of the execution command *command* on the workflow at *folder* through the real executor
    (``CommandExecutor.perform_action``: its validation, the command's own code), with no model.

    *start_with* are commands (``open_book book_uid=b1``) run first, in order, to put the workflow where the command
    starts. Raises ``RunCommandError`` when a start step or the command fails or raises."""
    import json

    import fastworkflow
    from fastworkflow import ModuleType
    from fastworkflow._workflows.command_metadata_extraction.parameter_extraction import ParameterExtraction
    from fastworkflow.core.command_routing import RoutingRegistry
    from fastworkflow.engine.command_executor import CommandExecutor

    folder = os.path.abspath(folder)
    workflow = open_workflow(folder)
    routing = RoutingRegistry.get_definition(folder)
    lines: list[str] = []
    for step in start_with:
        name = step.split()[0]
        qualified = _qualified(routing, workflow, name)
        cls = routing.get_command_class(qualified, ModuleType.COMMAND_PARAMETERS_CLASS)
        params: dict = {}
        if cls is not None:
            bound = (cls() if step.strip() == name else
                     ParameterExtraction._extract_parameters_from_key_values(step, cls, qualified))
            params = bound.model_dump() if bound is not None else {}
        try:
            out = CommandExecutor.perform_action(workflow, fastworkflow.Action(
                command_name=qualified, command=step, parameters=params))
        except Exception as error:  # noqa: BLE001 - the step fails, naming the command
            raise RunCommandError(f"step {step!r} failed: {qualified} raised {type(error).__name__}: {error}",
                                  "\n".join(lines)) from error
        if not out.command_response.success:
            raise RunCommandError(f"step {step!r} failed: {out.command_response.response}", "\n".join(lines))
        lines.append(f"started with: {step}")
    qualified = _qualified(routing, workflow, command)
    if qualified not in routing.routing_definition_map:
        raise RunCommandError(f"no command named {command!r} in this workflow", "\n".join(lines))
    text = json.dumps(input) if input else qualified
    try:
        out = CommandExecutor.perform_action(workflow, fastworkflow.Action(
            command_name=qualified, command=text, parameters=dict(input or {})))
    except Exception as error:  # noqa: BLE001 - the command failed, naming it
        raise RunCommandError(f"{qualified} raised {type(error).__name__}: {error}", "\n".join(lines)) from error
    response = out.command_response
    if not response.success:
        raise RunCommandError(f"{qualified} did not succeed: {response.response}", "\n".join(lines))
    return CommandRun(response.response, response.output, out)
