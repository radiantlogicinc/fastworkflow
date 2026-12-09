"""book_by_title: the book whose title the request names, picked by its title.

find_book lists the matches; show_book opens the one whose title is the request's title (_shared/books.py); the
answer says what the book is, or that no book matches.
"""
import fastworkflow
from pydantic import BaseModel, Field

from ._shared.books import described, named_book


class Signature:
    """Show the author and copies of the book whose title the request names."""

    plain_utterances = ["who wrote Dune", "how many copies of Dune Messiah are there"]

    class Input(BaseModel):
        title: str = Field(description="the book's title",
                           json_schema_extra={"copied_from_command_text": True})

    class Output(BaseModel):
        found: bool = Field(description="a book has the title")
        author: str = Field(default="", description="the book's author")
        copies: int = Field(default=0, description="how many copies the library owns")


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        book = named_book(workflow, command, input.title)
        if book is None:
            return fastworkflow.CommandResponse(response=f"No book matches {input.title}.",
                                                output=Signature.Output(found=False))
        return fastworkflow.CommandResponse(
            response=described(book), output=Signature.Output(found=True, author=book.author, copies=book.copies))
