"""find_record: how many books or members match a name, and which.

find_book reads a book search, find_member a member search, as the request's kind says; the answer names what
matched.
"""
from typing import Literal

import fastworkflow
from fastworkflow import call_response_generator, count_and_names_read
from pydantic import BaseModel, Field

from .find_book import ResponseGenerator as FindBook
from .find_member import ResponseGenerator as FindMember


class Signature:
    """Say how many books or members match the name the request gives, and name them."""

    plain_utterances = ["do you have a book called Emma", "is there a member named Lee"]

    class Input(BaseModel):
        name: str = Field(description="the name to look for",
                          json_schema_extra={"copied_from_command_text": True})
        kind: Literal["book", "member"] = Field(
            default="book", description="whether the request is about a book or a member")

    class Output(BaseModel):
        labels: list[str] = Field(description="the title or name of each match, in row order")
        total: int = Field(description="how many match")


#: The command that searches each kind of record.
FIND = {"book": FindBook, "member": FindMember}


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        listed = call_response_generator(FIND[input.kind](), workflow, command,
                                         {"query": input.name}).command_response.output
        labels = listed.titles if input.kind == "book" else listed.names
        return fastworkflow.CommandResponse(
            response=f"{input.name} matches {count_and_names_read(labels, listed.total, input.kind)}.",
            output=Signature.Output(labels=labels, total=listed.total))
