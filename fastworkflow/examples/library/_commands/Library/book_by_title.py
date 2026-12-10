"""book_by_title: the book whose title the request names, picked by its title.

An execution command: it finds the books matching the title and picks the one whose title is the request's title
(else the only match). It says who wrote it, where it is held and how many copies the library owns and has out, and
reports the book in its Output. The call ends on the book it picked (``@descends_to("Book")``), so the book's own
commands act on it next.
"""
from typing import Optional

import fastworkflow
from pydantic import BaseModel, Field, model_validator

from ...application.library import Library
from .._shared import answer
from .._shared.book_search import shelf_of
from .._shared.names import book_names, library_of, refuse_misspelt, the_one
from .._shared.wording import copies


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
        # Phrases 9-13 ask where a named book is held (bd fix-xa80): this command names the branch, while
        # branch_books is given a branch and lists what it holds.
        "which branch keeps Dune Messiah",
        "where do we keep the book Persuasion",
        "what branch is Emma at, and who wrote it",
        "at which branch would I find Dune",
        "tell me the branch and copy count for Emma",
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
        found: bool = Field(description="whether a book was found for the title")
        book_uid: Optional[str] = Field(default=None, description="the uid of the book, such as b1",
                                        examples=["b1", "b3"])
        title: Optional[str] = Field(default=None, description="its title, as the library has it",
                                     examples=["Dune", "Emma"])
        author: Optional[str] = Field(default=None, description="its author",
                                      examples=["Frank Herbert", "Jane Austen"])
        branch: Optional[str] = Field(default=None, description="the branch that holds it",
                                      examples=["Central", "Riverside"])
        copies: int = Field(default=0, description="how many copies the library owns")
        on_loan: int = Field(default=0, description="how many copies are on loan")
        matches: list[str] = Field(default_factory=list,
                                   description="the titles that match when none is the title asked for")


@fastworkflow.descends_to("Book")
class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        found = library.find_books(input.title)
        uid = the_one(found, lambda u: library.books[u].title, input.title)
        if uid is None:
            titles = [library.books[u].title for u in found]
            if not titles:
                return answer(f"No book matches {input.title}.", Signature.Output(found=False))
            return answer(f"No book is titled exactly {input.title}; "
                          f"{fastworkflow.count_and_names_read(titles, len(titles), 'book')} match it.",
                          Signature.Output(found=False, matches=titles))
        book = shelf_of(library, uid)
        workflow.record = library.books[uid]
        return answer(f"{book.title} is by {book.author}; the library owns {copies(book.copies)}, held at the "
                      f"{book.branch} branch, {book.on_loan} on loan.",
                      Signature.Output(found=True, **book.model_dump()))
