"""find_books: the books whose title or author holds the words the request gives, named."""
import fastworkflow
from fastworkflow import count_and_names_read
from pydantic import BaseModel, Field

from ._shared.books import found


class Signature:
    """Find the books whose title or author holds the request's words, and name them."""

    plain_utterances = ["find books by Jane Austen", "do you have Dune"]

    class Input(BaseModel):
        query: str = Field(description="the title or author words", json_schema_extra={"copied_from_command_text": True})

    class Output(BaseModel):
        titles: list[str] = Field(description="the title of each book found, in row order")
        total: int = Field(description="how many books match")


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        books = found(workflow, command, input.query)
        return fastworkflow.CommandResponse(
            response=f"Found {count_and_names_read(books.titles, books.total, 'book')}.",
            output=Signature.Output(titles=books.titles, total=books.total))
