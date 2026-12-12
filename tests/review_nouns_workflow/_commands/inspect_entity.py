"""inspect_entity: an execution command of the review-vocabulary fixture; the review tests read only its inputs.

It was a planning command until bd fix-y30l.7, with the same inputs."""
from typing import Literal

from pydantic import BaseModel, Field


class Signature:
    """Inspect one entity."""

    plain_utterances = ["inspect the entity"]

    class Input(BaseModel):
        name: str = Field(description="the entity name", json_schema_extra={"copied_from_command_text": True})
        kind: Literal["person", "application", "unit", "right", "group", "login"] = Field(default="person", description="what kind of entity")


class ResponseGenerator:
    def __call__(self, workflow, command, command_parameters):
        return "Planned."
