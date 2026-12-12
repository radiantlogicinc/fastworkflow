"""open_book: make one book, by its uid, the current record."""
import fastworkflow
from pydantic import BaseModel, Field

from ...application.library import Library
from .._shared import answer, listed, more_rows, plural_verb


class Signature:
    """Open one book by its uid, so that the book's own commands act on it."""

    class Input(BaseModel):
        book_uid: str = Field(
            description="the uid of the book to open",
            examples=["b1", "b3", "b2"],
            json_schema_extra={"from_command_output": "find_book.book_uids"},
            pattern=r"^b[0-9]+$",
        )

    class Output(BaseModel):
        book_uid: str = Field(description="the uid of the book now open, such as b1",
                              examples=["b1", "b3"])
        title: str = Field(description="the book's title", examples=["Dune", "Emma"])
        author: str = Field(description="the book's author",
                            examples=["Frank Herbert", "Jane Austen"])
        copies: int = Field(description="how many copies the library owns")

    plain_utterances = [
        "open book b1",
        "go to the book Dune",
        "open the book with uid b3",
        "make b2 the current book",
        "select b2 so I can act on it",
        "I want to act on b3 now",
        "make the Dune Messiah book the open one",
        "load uid b4 as the current book",
    ]


@fastworkflow.descends_to("Book")
class ResponseGenerator:

    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        book = library.books.get(input.book_uid)
        if book is None:
            raise fastworkflow.Refused(
                f"no book has the uid {input.book_uid}; find_book lists the uids")
        workflow.record = book
        return answer(f"Opened {book.title} by {book.author} ({book.uid}); the library owns "
                      f"{fastworkflow.count(book.copies, 'copy', 'copies')}.",
                      Signature.Output(book_uid=book.uid, title=book.title, author=book.author,
                                       copies=book.copies))
