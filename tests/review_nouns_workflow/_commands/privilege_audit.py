"""privilege_audit: an execution command of the review-vocabulary fixture; the review tests read only its inputs.

It was a planning command until bd fix-y30l.7, with the same inputs."""
from typing import Literal

from pydantic import BaseModel, Field


class Signature:
    """Audit a right."""

    plain_utterances = ["audit the right"]

    class Input(BaseModel):
        right: str = Field(description="the right", json_schema_extra={"copied_from_command_text": True})
        include_risk: bool = Field(default=False, description="include the risk")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "Planned."
