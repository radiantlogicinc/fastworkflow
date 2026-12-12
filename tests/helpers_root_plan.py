"""Shared test helper: a root-level command with no parameters (``branch_names``), written into the annotated library
copy before the workflow is built (an autouse fixture of the files that import it). It writes an execution command
(the command_choice question offers execution commands)."""
from __future__ import annotations

import pytest


NO_PARAMETERS = "branch_names"
NO_PARAMETERS_SOURCE = '''"""branch_names: the library's branches, a root-level execution command with no parameters."""
import fastworkflow
from pydantic import BaseModel

from ..application.library import HOURS


class Signature:
    """Name the library's branches."""

    class Input(BaseModel):
        pass

    plain_utterances = ["which branches do we have"]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        return fastworkflow.CommandResponse(response="Branches: " + ", ".join(HOURS) + ".")
'''


@pytest.fixture(autouse=True)
def _root_plan_added(annotated_library):  # noqa: F811
    """A root-level execution command with no parameters, in the library copy before the workflow is built."""
    (annotated_library / "_commands" / f"{NO_PARAMETERS}.py").write_text(NO_PARAMETERS_SOURCE, encoding="utf-8")
