"""plan_values: plans a recording of four values, each a plain required field (no default); the name is marked
``copied_from_command_text``. Once a planning command, now an execution command with the same inputs (bd fix-y30l.7)."""

from typing import List

import fastworkflow
from fastworkflow.core.workflow import Workflow
from pydantic import BaseModel, Field


class Signature:
    """Plan a recording of four values."""

    plain_utterances = ["plan a recording of the values"]

    class Input(BaseModel):
        name: str = Field(description="a name", json_schema_extra={"copied_from_command_text": True})
        count: int = Field(description="a count")
        ratio: float = Field(description="a ratio")
        ids: List[str] = Field(description="a list of ids")

    class Output(BaseModel):
        summary: str = Field(description="the planned recording")


class ResponseGenerator:
    def __call__(self, workflow: Workflow, command: str, input: Signature.Input) -> fastworkflow.CommandResponse:
        summary = f"Planned {input.name}."
        return fastworkflow.CommandResponse(response=summary, output=Signature.Output(summary=summary))
