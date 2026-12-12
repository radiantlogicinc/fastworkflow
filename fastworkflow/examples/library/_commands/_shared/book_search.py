"""What first_on_shelf and branch_books share: the words they take, and the shelf state of one book.

Each command writes ``class Input(BookWords)`` (branch_books makes the words optional), and reads the books it finds
through ``shelf_of``. Imported as ``from .._shared.book_search import ...``; this package is never read as commands.
"""
from pydantic import BaseModel, Field, model_validator

from .names import book_names, library_of, refuse_misspelt


class BookWords(BaseModel):
    """The input both commands take: words of a title or an author's name."""

    query: str = Field(description="words of the title or the author's name",
                       examples=["Dune", "Austen"],
                       json_schema_extra={"copied_from_command_text": True})

    @model_validator(mode="after")
    def a_known_book(self, info):
        # A misspelt name is offered back as the closest names to confirm (names.py).
        if (library := library_of(info)) is not None:
            refuse_misspelt(self.query, book_names(library), field="query", kind="book or author")
        return self


class Shelf(BaseModel):
    """One book as it stands now: where it is held, how many copies the library owns and how many are out."""

    book_uid: str
    title: str
    author: str
    branch: str
    copies: int
    on_loan: int

    @property
    def on_shelf(self) -> int:
        return self.copies - self.on_loan


def shelf_of(library, uid: str) -> Shelf:
    """The shelf state of the book *uid* of *library* (the application's own records)."""
    book = library.books[uid]
    return Shelf(book_uid=uid, title=book.title, author=book.author, branch=book.branch, copies=book.copies,
                 on_loan=len(library.loans_of_book(uid)))
