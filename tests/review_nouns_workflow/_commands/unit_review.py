"""unit_review: an execution command of the review-vocabulary fixture; the review tests read only its inputs.

It was a planning command until bd fix-y30l.7, with the same inputs."""
from typing import Literal

from pydantic import BaseModel, Field


class Signature:
    """Review a unit."""

    plain_utterances = ["review the unit"]

    class Input(BaseModel):
        unit: str = Field(description="the unit", json_schema_extra={"copied_from_command_text": True})
        with_login_only: bool = Field(default=False, description="logins only")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "Planned."
