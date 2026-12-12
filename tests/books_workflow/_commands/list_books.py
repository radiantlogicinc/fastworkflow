"""list_books: how many books match the words the request gives, and their titles.

count_books with its answer worded by count_and_names_read(): "2 books (Dune, Dune Messiah)", "none (0
books)", or "12 books (...; 10 of 12 shown)" when the page read holds fewer than all.
"""
import fastworkflow
from fastworkflow import count_and_names_read
from pydantic import BaseModel, Field

from ._shared.books import found


class Signature:
    """Say how many books have the request's words in their title or author, and name them."""

    plain_utterances = ["which books by Jane Austen do you have"]

    class Input(BaseModel):
        query: str = Field(description="the title or author words", json_schema_extra={"copied_from_command_text": True})

    class Output(BaseModel):
        titles: list[str] = Field(description="the title of each book read, in row order")
        total: int = Field(description="how many books match")


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        books = found(workflow, command, input.query)
        return fastworkflow.CommandResponse(
            response=f"{input.query} matches {count_and_names_read(books.titles, books.total, 'book')}.",
            output=Signature.Output(titles=books.titles, total=books.total))
