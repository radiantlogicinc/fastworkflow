"""book_by_title: the book whose title the request names, picked by its title.

find lists the matches; book opens the one whose title is the request's title (run(..., named=...)), and
is skipped when nothing matched; __result__ says the author and copies, or that no book
matches, and reports the book to a caller in its Output. The call ends on the book it
opened.
"""
from typing import Optional

from pydantic import BaseModel, Field, model_validator

from fastworkflow import CommandResponse
from fastworkflow.planning import run

from .._shared.wording import copies
from .find_book import Signature as FindBook
from .open_book import Signature as OpenBook
from .._shared.names import book_names, library_of, refuse_misspelt


class Signature:
    """Show who wrote a book, and how many copies the library owns, given its title."""

    plain_utterances = [
        "who wrote Dune",
        "how many copies of Dune Messiah are there",
        "who is the author of Persuasion, and how many copies do we have",
        "tell me about the book Emma",
        "what is Dune Messiah by, and how many copies",
        "give me the author and copy count for the title Emma",
        "does the library own Persuasion, and who wrote it",
        "how many copies of Emma do we own and who wrote it",
    ]

    class Input(BaseModel):
        title: str = Field(description="the book's title",
                           examples=["Dune", "Dune Messiah", "Persuasion"],
                           json_schema_extra={"copied_from_command_text": True})

        @model_validator(mode="after")
        def a_known_book(self, info):
            # A misspelt name is offered back as the closest names to confirm (bd fix-wsnf, _shared/names.py).
            if (library := library_of(info)) is not None:
                refuse_misspelt(self.title, book_names(library), field="title", kind="book")
            return self

    class Output(BaseModel):
        found: bool = Field(description="whether a book was opened for the title")
        book_uid: Optional[str] = Field(default=None, description="the uid of the book opened, such as b1",
                                        examples=["b1", "b3"])
        title: Optional[str] = Field(default=None, description="its title, as the library has it",
                                     examples=["Dune", "Emma"])
        author: Optional[str] = Field(default=None, description="its author",
                                      examples=["Frank Herbert", "Jane Austen"])
        copies: int = Field(default=0, description="how many copies the library owns")


class PlanGenerator:
    def find(self, input) -> FindBook.Output:
        return [run("find_book", query=input.title)]

    def book(self, input, find) -> OpenBook.Output:
        if not find.book_uids:
            return []
        return [run("open_book", named=input.title)]

    def __result__(self, input, book):
        if book is None:
            return CommandResponse(response=f"No book matches {input.title}.",
                                   output=Signature.Output(found=False))
        return CommandResponse(
            response=f"{book.title} is by {book.author}; the library owns {copies(book.copies)}.",
            output=Signature.Output(found=True, **book.model_dump()))
