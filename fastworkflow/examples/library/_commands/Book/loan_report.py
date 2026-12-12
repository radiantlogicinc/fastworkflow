"""loan_report: who has the open book on loan, and until when.

An execution command of the Book context: it is found only while the workflow stands on a book. It names each
borrower of the book with the due date, every loan on one answer (no paging).
"""
import fastworkflow
from pydantic import BaseModel, Field

from ...application.library import Book
from .._shared import answer, listed


class Signature:
    """Say who has this book on loan and when each loan is due back."""

    plain_utterances = [
        "who has this book",
        "when is it due back",
        "is this book out, and until when",
        "who is holding this one right now and what's the return date",
        "tell me who borrowed this book and when it comes back",
        "is this one on loan to anyone",
        "when will this copy be returned, and to whom",
        "who's got this book at the moment",
    ]

    class Output(BaseModel):
        title: str = Field(description="the book's title", examples=["Dune"])
        borrowers: list[str] = Field(description="each borrower's name, in row order",
                                     examples=[["Ann Lee", "Raj Patel"]],
                                     json_schema_extra={"ui": {"table": "loans"}})
        due_dates: list[str] = Field(description="each loan's due date as an ISO date (YYYY-MM-DD), in row order",
                                     examples=[["2026-11-02", "2026-10-20"]],
                                     json_schema_extra={"ui": {"table": "loans"}})
        total: int = Field(description="how many loans the book has")


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: None) -> fastworkflow.CommandResponse:
        book: Book = workflow.record
        loans = book.library.loans_of_book(book.uid)
        output = Signature.Output(title=book.title, borrowers=[who for who, _ in loans],
                                  due_dates=[when for _, when in loans], total=len(loans))
        if not loans:
            return answer(f"No one has {book.title} on loan.", output)
        return answer(f"{book.title}: " + listed(f"{who} has it until {when}" for who, when in loans) + ".",
                      output)
