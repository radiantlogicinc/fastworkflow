"""book_loans: the book the request names and who has it on loan.

Opens the book as book_by_title does (_shared/books.py), then list_loans reads every loan of it; the answer extends
book_by_title's with the borrowers.
"""
import fastworkflow
from fastworkflow import call_response_generator, count_and_names_read
from pydantic import BaseModel, Field

from ._shared.books import described, named_book
from .list_loans import ResponseGenerator as ListLoans


class Signature:
    """Show the book whose title the request names and who has it on loan."""

    plain_utterances = ["who has borrowed Dune", "is anyone reading Emma right now"]

    class Input(BaseModel):
        title: str = Field(description="the book's title",
                           json_schema_extra={"copied_from_command_text": True})

    class Output(BaseModel):
        found: bool = Field(description="a book has the title")
        borrowers: list[str] = Field(default_factory=list, description="each borrower's name, in row order")
        total: int = Field(default=0, description="how many loans the book has")


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        book = named_book(workflow, command, input.title)
        if book is None:
            return fastworkflow.CommandResponse(response=f"No book matches {input.title}.",
                                                output=Signature.Output(found=False))
        loans = call_response_generator(ListLoans(), workflow, command,
                                        {"book_uid": book.book_uid}).command_response.output
        answer = (f"{described(book)}\nIt is on loan to "
                  f"{count_and_names_read(loans.borrowers, loans.total, 'borrower')}.")
        return fastworkflow.CommandResponse(
            response=answer, output=Signature.Output(found=True, borrowers=loans.borrowers, total=loans.total))
