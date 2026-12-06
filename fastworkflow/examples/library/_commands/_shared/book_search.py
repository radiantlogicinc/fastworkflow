"""What first_on_shelf and branch_books share: the words they take, the phase that finds the books, and the facts of
one book looked at.

Each command writes ``class Input(BookWords)`` and ``class PlanGenerator(BookSearch)``, and adds its own fan-out
phase after ``find``, so each writes ``__phases__``. Imported as ``from .._shared.book_search import ...``; this
package is never read as commands.
"""
from pydantic import BaseModel, Field, model_validator

from fastworkflow.planning import run

from ..Book.show_book import Signature as ShowBook
from ..Library.find_book import Signature as FindBook
from ..Library.open_book import Signature as OpenBook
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
    """One book looked at: opened, then shown, which names its branch and says how many copies are out."""

    opened: OpenBook.Output
    shown: ShowBook.Output

    @property
    def on_shelf(self) -> int:
        return self.shown.copies - self.shown.on_loan


class BookSearch:
    """The shared phase: every public method here is a phase of each command that subclasses this class."""

    # Phase find: list the books whose title or author holds the words. Facts: find_book's Output.
    def find(self, input) -> FindBook.Output:
        return [run("find_book", query=input.query)]
