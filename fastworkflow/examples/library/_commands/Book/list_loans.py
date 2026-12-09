"""list_loans: who has the open book on loan, and until when."""
from typing import Optional

import fastworkflow
from pydantic import BaseModel, Field

from ...application.library import Book, page
from .._shared import answer, listed, more_rows, plural_verb


class Signature:
    """List the loans of the open book: each borrower and the due date."""

    class Input(BaseModel):
        start: Optional[int] = Field(default=None, ge=0, description="the first row of the page")

    class Output(BaseModel):
        borrowers: list[str] = Field(description="each borrower's name, in row order",
                                     examples=[["Ann Lee", "Raj Patel"], ["Mia Chen"]],
                                     json_schema_extra={"ui": {"table": "loans"}})
        due_dates: list[str] = Field(description="each loan's due date as an ISO date "
                                                 "(YYYY-MM-DD), in row order",
                                     examples=[["2026-11-02", "2026-10-20"], ["2026-10-18"]],
                                     json_schema_extra={"ui": {"table": "loans"}})
        total: int = Field(description="how many loans the book has, on every page")

    plain_utterances = [
        "list this book's loans",
        "give me page two of this title's loans",
        "how many loans does this book have",
        "give me the full loan list for this title",
        "read out the borrowers and due dates of this book, row by row",
        "list the loans on this one, starting from row 11",
        "every loan this title has, please",
        "what loans are open on this book",
    ]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        book: Book = workflow.record
        loans = book.library.loans_of_book(book.uid)
        rows = page(loans, input.start)
        output = Signature.Output(borrowers=[m for m, _ in rows], due_dates=[d for _, d in rows],
                                  total=len(loans))
        if not loans:
            return answer(f"No copy of {book.title} is on loan.", output)
        shown = listed(f"{borrower} (due {due})" for borrower, due in rows)
        return answer(f"{book.title} is on loan to {shown}.", output,
                      paging=more_rows(input.start, len(rows), len(loans)))
