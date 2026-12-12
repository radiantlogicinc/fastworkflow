"""control_investigation: an execution command of the review-vocabulary fixture; the review tests read only its inputs.

It was a planning command until bd fix-y30l.7, with the same inputs."""
from typing import Literal

from pydantic import BaseModel, Field


class Signature:
    """Investigate a control."""

    plain_utterances = ["investigate the control"]

    class Input(BaseModel):
        control: str = Field(description="the control", json_schema_extra={"copied_from_command_text": True})
        family: str = Field(default="", description="the family")
        open_first_person: bool = Field(default=False, description="open the first")
        whole_list: bool = Field(default=False, description="the whole list")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "Planned."
