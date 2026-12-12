"""book_loans: who has the book the request names on loan.

An execution command: it picks the book by its title (as book_by_title does), then names each borrower with the due
date, and says where the book is held and how many copies the library owns.
"""
from typing import Optional

import fastworkflow
from pydantic import BaseModel, Field, model_validator

from ...application.library import Library
from .._shared import answer, listed
from .._shared.book_search import shelf_of
from .._shared.names import book_names, library_of, refuse_misspelt, the_one
from .._shared.wording import copies, due


class Signature:
    """Say who has a book on loan, given its title."""

    plain_utterances = [
        "who has borrowed Dune",
        "is anyone reading Emma right now",
        "who is reading Persuasion at the moment",
        "which patrons have Dune Messiah out",
        "is anyone holding a copy of Emma",
        "names of everyone who borrowed Persuasion",
        "has anybody got Dune out, and until when",
        "who currently holds the title Dune Messiah",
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
                                        examples=["b1", "b4"])
        title: Optional[str] = Field(default=None, description="its title, as the library has it")
        branch: Optional[str] = Field(default=None, description="the branch that holds it")
        copies: int = Field(default=0, description="how many copies the library owns")
        borrowers: list[str] = Field(default_factory=list, description="each borrower's name, in row order",
                                     examples=[["Ann Lee", "Raj Patel"]],
                                     json_schema_extra={"ui": {"table": "loans"}})
        due_dates: list[str] = Field(default_factory=list,
                                     description="each loan's due date as an ISO date (YYYY-MM-DD), in row order",
                                     examples=[["2026-11-02", "2026-10-20"]],
                                     json_schema_extra={"ui": {"table": "loans"}})
        total: int = Field(default=0, description="how many loans the book has")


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
            return answer(f"No book is titled exactly {input.title}; {listed(titles)} match it: name one.",
                          Signature.Output(found=False))
        book = shelf_of(library, uid)
        loans = library.loans_of_book(uid)
        output = Signature.Output(found=True, book_uid=uid, title=book.title, branch=book.branch,
                                  copies=book.copies, borrowers=[who for who, _ in loans],
                                  due_dates=[when for _, when in loans], total=len(loans))
        held = f"the library owns {copies(book.copies)}, held at the {book.branch} branch"
        if not loans:
            return answer(f"No one has {book.title} on loan; {held}.", output)
        return answer(f"{book.title} is on loan to {fastworkflow.count(len(loans), 'borrower')}: "
                      f"{listed(due(output.borrowers, output.due_dates))}; {held}.", output)
