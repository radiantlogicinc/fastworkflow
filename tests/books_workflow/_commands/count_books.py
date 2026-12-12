"""count_books: how many books match the words the request gives.

find_book counts them; the answer says how many.
"""
import fastworkflow
from pydantic import BaseModel, Field

from ._shared.books import found


class Signature:
    """Say how many books have the request's words in their title or author."""

    plain_utterances = ["how many books by Jane Austen do you have"]

    class Input(BaseModel):
        query: str = Field(description="the title or author words",
                           json_schema_extra={"copied_from_command_text": True})

    class Output(BaseModel):
        total: int = Field(description="how many books match")


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        books = found(workflow, command, input.query)
        return fastworkflow.CommandResponse(response=f"{books.total} books match {input.query}.",
                                            output=Signature.Output(total=books.total))
