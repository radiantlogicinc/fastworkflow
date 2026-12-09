"""A command file that does not load is reported before anything runs: ``fastworkflow run_cli`` (its output before the first prompt),
``fastworkflow train`` (it stops before training) and the FastAPI server's startup log.

The sample workflow (``fastworkflow/examples/library``) is copied to ``tmp_path`` for every test and a broken command
file is written into the copy, so the repository stays clean. No model is called.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

import pytest

from tests.helpers_cli import ROOT, LIBRARY, _copy, _no_llm_env, _cli, _free_port

#: a command file that does not load: it imports a module that does not exist
BROKEN_COMMAND = '''import fastworkflow_no_such_module_for_this_test  # noqa: F401


class Signature:
    """A broken command."""
    plain_utterances = ["a broken command"]
'''


@pytest.fixture
def library(tmp_path) -> str:
    return _copy(LIBRARY, tmp_path / "library")


# ------------------------------------------------------------------ a command file that does not load

def _break_a_command_file(folder: str) -> None:
    with open(os.path.join(folder, "_commands", "Library", "broken_thing.py"), "w", encoding="utf-8") as fh:
        fh.write(BROKEN_COMMAND)


def test_fastworkflow_run_prints_the_load_problem_before_its_first_prompt(library):
    _break_a_command_file(library)
    env_files = [os.path.join(library, "fastworkflow.env"), os.path.join(library, "fastworkflow.passwords.env")]
    # The copy is not trained, and this test wants the run to stop there. Its passwords file holds the planner key,
    # with which an untrained workflow now starts on the model matcher (fix-yu3l.3): the classifier is required here.
    cli = _cli("run_cli", library, *env_files, env={**_no_llm_env(), "FW_REQUIRE_HEADS": "1"})
    out = cli.stdout + cli.stderr
    problem = "Load problem: Library/broken_thing"
    assert problem in out
    assert "User >" not in out   # no prompt was shown: the run stopped before one (the copy is not trained)
    assert out.index(problem) < out.index("is not trained")


def test_fastworkflow_train_exits_with_an_error_listing_the_problem_before_training(library):
    _break_a_command_file(library)
    env_files = [os.path.join(library, "fastworkflow.env"), os.path.join(library, "fastworkflow.passwords.env")]
    cli = _cli("train", library, *env_files, env=_no_llm_env())
    assert cli.returncode == 1
    assert "training stopped before it started" in cli.stderr
    assert "Library/broken_thing" in cli.stderr
    # Training writes its artifacts into ___command_info; the load check writes only its two caches there.
    info = os.path.join(library, "___command_info")
    written = set(os.listdir(info)) if os.path.isdir(info) else set()
    assert written <= {"command_directory.json", "routing_definition.json"}, f"training began: {sorted(written)}"


def _stop_process_group(process: subprocess.Popen, grace: float = 10.0) -> None:
    """SIGTERM the whole group the server was started in (the CLI and its server child), then SIGKILL."""
    def signal_group(sig: int) -> None:
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass   # the group is already gone

    signal_group(signal.SIGTERM)
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        signal_group(signal.SIGKILL)
        process.wait(timeout=grace)
    signal_group(signal.SIGKILL)   # a child that outlived its parent may still hold the port


def test_the_server_logs_the_load_problem_at_startup(library, tmp_path):
    _break_a_command_file(library)
    log = tmp_path / "server.log"
    ready = "Application ready to accept traffic"
    env_files = [os.path.join(library, "fastworkflow.env"), os.path.join(library, "fastworkflow.passwords.env")]
    env = {**_no_llm_env(), "PYTHONUNBUFFERED": "1"}
    port = str(_free_port())
    with open(log, "w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            [sys.executable, "-m", "fastworkflow.cli", "run_fastapi_mcp", library, *env_files, "--port", port],
            cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
            start_new_session=True,   # its own process group, so the CLI's server child can be stopped too
        )
        try:
            deadline = time.monotonic() + 120
            while ready not in log.read_text(encoding="utf-8"):
                if process.poll() is not None:
                    pytest.fail(f"the server exited before it was ready:\n{log.read_text(encoding='utf-8')}")
                if time.monotonic() > deadline:
                    pytest.fail(f"the server was not ready within 120s:\n{log.read_text(encoding='utf-8')}")
                time.sleep(0.2)
        finally:
            _stop_process_group(process)
    text = log.read_text(encoding="utf-8")
    assert "command file does not load, so the server does not serve it: Library/broken_thing" in text
    assert ready in text
