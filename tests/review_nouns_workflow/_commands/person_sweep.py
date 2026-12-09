"""person_sweep: an execution command of the review-vocabulary fixture; the review tests read only its inputs.

It was a planning command until bd fix-y30l.7, with the same inputs."""
from typing import Literal

from pydantic import BaseModel, Field


class Signature:
    """Sweep a person."""

    plain_utterances = ["sweep the person"]

    class Input(BaseModel):
        person: str = Field(description="the person", json_schema_extra={"copied_from_command_text": True})
        right: str = Field(default="x", description="the right", json_schema_extra={"copied_from_command_text": True})


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "Planned."
