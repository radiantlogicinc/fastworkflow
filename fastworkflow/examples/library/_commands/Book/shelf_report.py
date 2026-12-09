"""shelf_report: where the open book is held, and who has it on loan.

An execution command of the Book context: it says where the book is held, how many copies the library owns, and
names each borrower with the due date.
"""
import fastworkflow
from pydantic import BaseModel, Field

from ...application.library import Book
from .._shared import answer, listed
from .._shared.wording import copies, due


class Signature:
    """Say where this book is held, how many copies there are, and who has it on loan."""

    plain_utterances = [
        "where is this book kept, and who has it",
        "is this book in",
        "which branch keeps this book, how many copies, and who is borrowing it",
        "where do we keep this title and is any copy out",
        "shelf location and loan status for this one",
        "is there a copy in the building right now",
        "tell me where this book sits and who holds the copies",
        "give me the shelf status of this title",
    ]

    class Output(BaseModel):
        title: str = Field(description="the book's title", examples=["Dune"])
        author: str = Field(description="the book's author", examples=["Frank Herbert"])
        branch: str = Field(description="the branch that holds the book", examples=["Central", "Riverside"])
        copies: int = Field(description="how many copies the library owns")
        on_loan: int = Field(description="how many copies are on loan")
        borrowers: list[str] = Field(description="each borrower's name, in row order",
                                     examples=[["Ann Lee", "Raj Patel"]],
                                     json_schema_extra={"ui": {"table": "loans"}})
        due_dates: list[str] = Field(description="each loan's due date as an ISO date (YYYY-MM-DD), in row order",
                                     examples=[["2026-11-02", "2026-10-20"]],
                                     json_schema_extra={"ui": {"table": "loans"}})


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: None) -> fastworkflow.CommandResponse:
        book: Book = workflow.record
        loans = book.library.loans_of_book(book.uid)
        output = Signature.Output(title=book.title, author=book.author, branch=book.branch, copies=book.copies,
                                  on_loan=len(loans), borrowers=[who for who, _ in loans],
                                  due_dates=[when for _, when in loans])
        held = f"{book.title} is held at {book.branch}, {copies(book.copies)}"
        if not loans:
            return answer(f"{held}; none is on loan.", output)
        return answer(f"{held}; on loan to {fastworkflow.count(len(loans), 'borrower')}: "
                      f"{listed(due(output.borrowers, output.due_dates))}.", output)
