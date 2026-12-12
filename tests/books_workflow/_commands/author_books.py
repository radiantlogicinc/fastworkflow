"""author_books: each book by the author the request names, opened one by one.

find_book lists the author's books; show_book opens each one found (at most five); the answer names every book with
its copies.
"""
import fastworkflow
from fastworkflow import call_response_generator, count
from pydantic import BaseModel, Field

from ._shared.books import found
from .show_book import ResponseGenerator as ShowBook

#: The most books opened for one author.
MAX_BOOKS = 5


class Signature:
    """Name each book by the author the request names, with how many copies the library owns."""

    plain_utterances = ["what do you have by Frank Herbert, and how many copies of each"]

    class Input(BaseModel):
        author: str = Field(description="the author's name",
                            json_schema_extra={"copied_from_command_text": True})

    class Output(BaseModel):
        titles: list[str] = Field(description="each book's title, in row order")
        copies: list[int] = Field(description="how many copies the library owns of each book, in row order")


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        books = []
        for uid in found(workflow, command, input.author).book_uids[:MAX_BOOKS]:
            shown = call_response_generator(ShowBook(), workflow, command, {"book_uid": uid})
            if shown.success:
                books.append(shown.command_response.output)
        output = Signature.Output(titles=[b.title for b in books], copies=[b.copies for b in books])
        if not books:
            return fastworkflow.CommandResponse(response=f"No book by {input.author} was found.", output=output)
        listed = "; ".join(f"{b.title} ({count(b.copies, 'copy', 'copies')})" for b in books)
        return fastworkflow.CommandResponse(response=f"The books by {input.author}: {listed}.", output=output)
