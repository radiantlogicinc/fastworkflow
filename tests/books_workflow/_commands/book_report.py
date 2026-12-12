"""book_report: the book the request names, and who has it on loan when asked.

With brief, find_book alone says whether the library has it. Otherwise the book is opened as book_by_title opens it
(_shared/books.py), and list_loans reads who has it only when the request asks.
"""
import fastworkflow
from fastworkflow import call_response_generator, count_and_names_read
from pydantic import BaseModel, Field

from ._shared.books import described, found, named_book
from .list_loans import ResponseGenerator as ListLoans


class Signature:
    """Show the book whose title the request names: its author and copies, and who has it on
    loan when asked. With brief, only whether the library has it."""

    plain_utterances = ["tell me about Dune and who has it", "do you have Emma at all"]

    class Input(BaseModel):
        title: str = Field(description="the book's title", json_schema_extra={"copied_from_command_text": True})
        loans: bool = Field(default=False,
                            description="the request asks who has the book on loan")
        brief: bool = Field(default=False,
                            description="the request only asks whether the library has the book")

    class Output(BaseModel):
        found: bool = Field(description="the library has a book of that title")
        borrowers: list[str] = Field(default_factory=list, description="each borrower's name, when asked")


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        books = found(workflow, command, input.title)
        if input.brief:
            has = bool(books.book_uids)
            answer = (f"Yes, the library has {input.title}." if has
                      else f"No, the library does not have {input.title}.")
            return fastworkflow.CommandResponse(response=answer, output=Signature.Output(found=has))
        book = named_book(workflow, command, input.title, books)
        if book is None:
            return fastworkflow.CommandResponse(response=f"No book matches {input.title}.",
                                                output=Signature.Output(found=False))
        lines, borrowers = [described(book)], []
        if input.loans:
            loans = call_response_generator(ListLoans(), workflow, command,
                                            {"book_uid": book.book_uid}).command_response.output
            borrowers = loans.borrowers
            lines.append(f"It is on loan to {count_and_names_read(loans.borrowers, loans.total, 'borrower')}.")
        return fastworkflow.CommandResponse(response="\n".join(lines),
                                            output=Signature.Output(found=True, borrowers=borrowers))
