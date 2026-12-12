"""A context folder, the startup command and a command that does not load (bd fix-ftdl.7.3, fix-ftdl.7.5, B6 items 4-6).

* A command with no ``Signature`` runs only as an action (the startup action, a direct action): no typed name, no
  fuzzy name and no remote candidate reaches it, and no listing names it.
* A workflow-wide load problem says so (``LoadProblem.workflow_wide``); a command's own problem does not.
* An execution command that does not load is not in any scope's command set, and a trained head's answer naming it
  is "not here".

Each case is built on a TEMP COPY of the library example's commands (``tests.test_field_sources._build_workflow``).
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from dotenv import dotenv_values

import fastworkflow
from fastworkflow.core import workflow_checks
from fastworkflow.core import context_navigation
from fastworkflow.intent import intent_detector
from fastworkflow.agent import workflow_agent
from fastworkflow.parameters import field_sources as pc
from fastworkflow.core.command_routing import RoutingRegistry
from tests.test_field_sources import ROOT, _build_workflow
from tests.test_one_rule_for_author_mistakes import _exec


@pytest.fixture(autouse=True)
def _init():
    fastworkflow.init(env_vars=dict(dotenv_values(os.path.join(ROOT, "fastworkflow", "examples", "fastworkflow.env"))))
    RoutingRegistry.clear_registry()
    pc.resolve_field_sources.cache_clear()
    workflow_agent.split_settings.cache_clear()
    yield
    RoutingRegistry.clear_registry()
    pc.resolve_field_sources.cache_clear()




# ------------------------------------------------------------------ item 5: a command that does not load is not routable

_BROKEN = {"Library/greet": _exec(attributes="    writes = True")}     # a retired attribute: greet does not load


class _Router:
    """A trained head's answer, scripted (the shape ``CommandRouter.predict_with_details`` returns)."""

    def __init__(self, labels):
        self.labels = list(labels)

    def predict_with_details(self, utterance):
        return list(self.labels), {"confident": True, "topk_labels": list(self.labels),
                                   "topk_scores": [0.9] * len(self.labels)}


def test_an_execution_command_that_does_not_load_is_in_no_scopes_command_set(tmp_path):
    folder = _build_workflow(tmp_path, "wf_broken", extra_commands=_BROKEN)
    problems = workflow_checks.load_problems(folder)
    assert [p.split(": ", 1)[0] for p in problems] == ["Library/greet"], problems
    definition = RoutingRegistry.get_definition(folder)
    assert "Library/greet" in definition.command_directory.map_command_2_metadata    # the file was read
    for context in definition.contexts:
        assert "Library/greet" not in definition.get_command_names(context)
    assert "Library/greet" not in context_navigation.scope_command_names(folder, "Library")
    assert "Library/greet" not in {c.name for c in intent_detector.candidates(folder, "Library")}
    assert "Library/find_book" in definition.get_command_names("Library")           # the rest still routes


def test_a_heads_answer_naming_a_command_that_does_not_load_is_not_here(tmp_path):
    folder = _build_workflow(tmp_path, "wf_broken_head", extra_commands=_BROKEN)
    answer = intent_detector.ClassifierEngine(_Router(["Library/greet"]), workflow_folderpath=folder).decide("hi")
    assert answer.kind == intent_detector.NOT_MINE and answer.confident is False
    answer = intent_detector.ClassifierEngine(
        _Router(["Library/greet", "Library/find_book"]), workflow_folderpath=folder).decide("hi")
    # still not one sure answer: the other candidate stays a candidate, never a match
    assert answer.labels == ["Library/find_book"] and answer.kind == intent_detector.AMBIGUOUS


# ------------------------------------------------------------------ item 4: a workflow-wide problem stops every entry


def _bad_startup_action(tmp_path, name: str) -> str:
    folder = _build_workflow(tmp_path, name, extra_commands=_BROKEN)
    (Path(folder) / "startup_action.json").write_text('{"command_name": "strtup"}', encoding="utf-8")
    return folder


def test_each_load_problem_says_whether_it_stops_the_workflow(tmp_path):
    problems = workflow_checks.load_problems(_bad_startup_action(tmp_path, "wf_wide"))
    assert {p.split(": ", 1)[0]: p.workflow_wide for p in problems} == {
        "Library/greet": False, "startup_action.json": True}, problems


def _env_files() -> list[str]:
    examples = os.path.join(ROOT, "fastworkflow", "examples")
    return [os.path.join(examples, "fastworkflow.env"), os.path.join(examples, "fastworkflow.passwords.env")]


def test_fastworkflow_run_exits_on_a_workflow_wide_problem_naming_the_file(tmp_path):
    from tests.helpers_cli import _cli, _no_llm_env

    folder = _bad_startup_action(tmp_path, "wf_run")
    cli = _cli("run_cli", folder, *_env_files(), env=_no_llm_env(), timeout=300)
    assert cli.returncode == 1, cli.stdout + cli.stderr
    out = " ".join((cli.stdout + cli.stderr).split())
    assert "startup_action.json: command_name 'strtup' is no command of this workflow" in out
    assert "the workflow does not load" in out


def test_the_server_refuses_to_start_on_a_workflow_wide_problem_naming_the_file(tmp_path):
    import subprocess
    import sys

    from tests.helpers_cli import ROOT as REPO, _free_port, _no_llm_env

    folder = _bad_startup_action(tmp_path, "wf_server")
    result = subprocess.run(
        [sys.executable, "-m", "fastworkflow.cli", "run_fastapi_mcp", folder, *_env_files(),
         "--port", str(_free_port())],
        cwd=REPO, env={**_no_llm_env(), "PYTHONUNBUFFERED": "1"}, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=300)
    text = result.stdout + result.stderr
    assert "Application startup failed" in text, text      # uvicorn's own line
    assert "startup problem: startup_action.json: command_name 'strtup' is no command of this workflow" in text
    assert "Application ready to accept traffic" not in text
    assert result.returncode != 0, text                    # was 0: a supervisor read the failed start as a clean exit


def test_the_server_process_exits_non_zero_on_a_runtime_startup_problem(tmp_path):
    """The runtime problems (``load_problems(runtime=True)``: here no agent model and no Jev key) stop the server the
    same way, and its process exits non-zero, as ``fastworkflow run_cli`` exits 1."""
    import subprocess
    import sys

    from tests.helpers_cli import _free_port, _no_llm_env

    folder = _build_workflow(tmp_path, "wf_runtime")
    env_file, passwords = tmp_path / "bare.env", tmp_path / "bare.passwords.env"
    env_file.write_text(f"FASTWORKFLOW_STATE_ROOT={tmp_path / 'state'}\n", encoding="utf-8")
    passwords.write_text("", encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-m", "fastworkflow.cli", "run_fastapi_mcp", folder, str(env_file), str(passwords),
         "--port", str(_free_port())],
        # Both set empty (which means unset): importing litellm loads a .env it finds above its own install folder into
        # the process environment, never over a variable that is already there, and a developer's .env sets them.
        cwd=str(tmp_path), env={**_no_llm_env(), "LLM_AGENT": "", "JEV_API_KEY": "", "PYTHONUNBUFFERED": "1"},
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        start_new_session=True)
    try:
        out, _ = process.communicate(timeout=180)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, 9)
        out, _ = process.communicate()
        pytest.fail(f"the server did not exit on its startup problem:\n{out[-4000:]}")
    result = subprocess.CompletedProcess(process.args, process.returncode, out, "")
    text = result.stdout + result.stderr
    assert "Application startup failed" in text, text
    assert "LLM_AGENT" in text and "JEV_API_KEY" in text, text
    assert "Application ready to accept traffic" not in text
    assert result.returncode != 0, text


# ------------------------------------------------------------------ item 6: the test example workflow loads


def test_the_example_test_workflow_has_no_load_problem():
    # Its _commands/ is what the build test generates from application/ (no startup command); the tests that use it
    # set its root themselves, so it names no startup action.
    assert workflow_checks.load_problems(os.path.join(ROOT, "tests", "example_workflow")) == []


# ------------------------------------------------------------------ item 2b/c: a command with no Signature


def _on_the_root(folder: str, name: str):
    from fastworkflow.examples.library.application.library import Library

    workflow = fastworkflow.Workflow.create(workflow_folderpath=folder, workflow_id_str=name)
    workflow.root = Library()
    return workflow


@pytest.mark.usefixtures("no_planner_key")
def test_a_command_with_no_signature_is_reached_by_no_name_and_no_words(tmp_path):
    from fastworkflow.intent import intent_loop
    from fastworkflow.agent import run_listing
    from fastworkflow.review import review_plan_switch

    folder = _build_workflow(tmp_path, "wf_startup_name")
    definition = RoutingRegistry.get_definition(folder)
    assert "startup" in definition.get_command_names("*")              # it is a command: an action can run it
    assert "startup" not in context_navigation.scope_command_names(folder, "*")
    assert "startup" not in {c.name for c in intent_detector.candidates(folder, "*")}
    workflow = _on_the_root(folder, "b6-startup-name")
    assert context_navigation.command_on_path(workflow, "startup") is None
    for text in ("startup", "/startup", "startp"):
        assert intent_loop.resolve(workflow, text, core=True).command != "startup", text
    assert "startup" not in run_listing._global_line(definition, set())
    assert "library_hours" in run_listing._global_line(definition, set())
    assert "startup" not in review_plan_switch.known_plan_names(workflow)


def test_a_command_named_startup_that_has_a_signature_is_reached_by_name(tmp_path):
    # The test is the Signature, not the name: a startup command asked for in words is an ordinary command.
    folder = _build_workflow(tmp_path, "wf_startup_signature")
    (Path(folder) / "startup_action.json").unlink()
    (Path(folder) / "_commands" / "startup.py").write_text(_exec(), encoding="utf-8")
    assert "startup" in context_navigation.scope_command_names(folder, "*")


# ------------------------------------------------------------------ item 2a: build writes the startup action


def test_build_writes_the_startup_action_with_the_startup_command(tmp_path):
    import json

    from fastworkflow.build.__main__ import generate_startup_command

    app = tmp_path / "src" / "application"
    app.mkdir(parents=True)
    (app / "manager.py").write_text("class TestManager:\n    def __init__(self, filepath):\n        pass\n")
    workflow = tmp_path / "wf"
    (workflow / "_commands").mkdir(parents=True)
    assert generate_startup_command(str(workflow), str(tmp_path / "src")) is True
    startup = (workflow / "_commands" / "startup.py").read_text()
    # the class is read from the file, not made up from the file name (fix-oucq: it wrote ManagerManager)
    assert "from ..src.application.manager import TestManager\n" in startup
    assert "workflow.root = TestManager(filepath)" in startup
    assert "ManagerManager" not in startup
    assert json.loads((workflow / "startup_action.json").read_text()) == {"command_name": "startup"}
    # an author's own action file is kept
    (workflow / "startup_action.json").write_text('{"command_name": "open_shop"}')
    assert generate_startup_command(str(workflow), str(tmp_path / "src")) is True
    assert json.loads((workflow / "startup_action.json").read_text()) == {"command_name": "open_shop"}



def _app_with_files(tmp_path, files):
    app = tmp_path / "todo_app"
    for name, text in files.items():
        (app / name).parent.mkdir(parents=True, exist_ok=True)
        (app / name).write_text(text)
    workflow = tmp_path / "wf"
    (workflow / "_commands").mkdir(parents=True)
    return app, workflow


def test_build_reads_the_root_class_from_the_first_manager_file_in_sorted_order(tmp_path):
    from fastworkflow.build.__main__ import generate_startup_command

    # created in reverse order, so a choice that follows the file system's listing order would differ
    app, workflow = _app_with_files(tmp_path, {
        "z_manager.py": "class ZebraManager:\n    pass\n",
        "a_manager.py": "class Helper:\n    pass\n\nclass TodoListManager:\n    pass\n",
    })
    for _ in range(3):
        assert generate_startup_command(str(workflow), str(app), overwrite=True) is True
        startup = (workflow / "_commands" / "startup.py").read_text()
        assert "from ..todo_app.a_manager import TodoListManager\n" in startup
        assert "workflow.root = TodoListManager(filepath)" in startup
        assert "ZebraManager" not in startup


def test_build_writes_the_placeholder_when_the_manager_file_has_no_manager_class(tmp_path):
    from fastworkflow.build.__main__ import generate_startup_command

    # no class name is made up from the file name: the placeholder and a TODO line, never an import that fails
    for text in ("class TodoList:\n    pass\n", "class TodoListManager(:\n"):
        app, workflow = _app_with_files(tmp_path / str(len(text)), {"todo_manager.py": text})
        assert generate_startup_command(str(workflow), str(app)) is True
        startup = (workflow / "_commands" / "startup.py").read_text()
        assert "# TODO: Replace with your application's root context class\n" in startup
        assert "workflow.root = YourRootContextClass(filepath)" in startup
        assert "import" not in startup.replace("import fastworkflow", "")
        assert "Todo_managerManager" not in startup

def test_fastworkflow_run_stops_when_nothing_runs_the_startup_command(tmp_path):
    from tests.helpers_cli import _cli, _no_llm_env

    folder = _build_workflow(tmp_path, "wf_no_action")
    (Path(folder) / "startup_action.json").unlink()
    assert workflow_checks.load_problems(folder) == []     # a client may still pass its own startup action
    # The copy is untrained, so the run needs the remote decision model's key to start at all; the run stops at the
    # startup check, before any model call.
    env = {**_no_llm_env(), "JEV_API_KEY": "placeholder-never-called"}
    cli = _cli("run_cli", folder, *_env_files(), env=env, timeout=300)
    out = " ".join((cli.stdout + cli.stderr).split())
    assert cli.returncode == 1, out
    assert ("startup has no Signature, so it runs only as the workflow's startup action, and nothing names it: "
            "write startup_action.json") in out, out


# ------------------------------------------------------------------ item 3: field validators, a body's Refused, preview


def test_a_failing_field_validator_refuses_its_field_on_an_execution_command(tmp_path):
    from tests.test_parameter_validate import _command, _exec_driver, _run
    from fastworkflow.parameters.validate import REFUSED, Refusal

    command = _command(tmp_path, "field_rule")
    assert _run(command, "field_rule").refusal == Refusal("no digits in a name", ("name",), None, REFUSED)
    result, diagnostics, _ = _exec_driver(command, "field_rule")
    assert result[0] is False and result[3] == ["name"]               # asked again for that field, not ended
    assert diagnostics["validation_hook"]["refused_fields"] == ["name"]


def test_a_refusal_from_a_command_body_names_its_field_on_the_failed_answer():
    from fastworkflow.engine.command_executor import call_response_generator

    class ResponseGenerator:
        def __call__(self, workflow, command, input):
            raise fastworkflow.Refused("no copy of that title is in stock", field="title")

    output = call_response_generator(ResponseGenerator(), None, "lend Dune", None, command_name="Library/lend")
    response = output.command_response
    assert (response.success, response.response) == (False, "no copy of that title is in stock")
    assert response.artifacts == {"refused_fields": ["title"]}

    class Several:
        def __call__(self, workflow, command, input):
            raise fastworkflow.Refused("that branch is closed today", field=["branch"])

    response = call_response_generator(Several(), None, "x", None, command_name="hours_overview").command_response
    assert (response.success, response.response, response.artifacts) == (
        False, "that branch is closed today", {"refused_fields": ["branch"]})

    class Quiet:
        def __call__(self, workflow, command, input):
            raise fastworkflow.Refused("not today")

    assert call_response_generator(Quiet(), None, "x", None).command_response.artifacts == {}
