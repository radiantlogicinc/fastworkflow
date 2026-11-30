"""branch_books: which of the books matching some words one branch holds.

find lists the books whose title or author holds the words; book runs once per book found (at most
five), each its own sub-plan that opens that book and shows it, so its branch is known; __result__
keeps, in code, the books the named branch holds and says where the others are. The branches are
fixed in the application's code, so the branch is a Literal: a name in another case takes the
declared spelling, and a name that is no branch is refused with the allowed values.
"""
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from fastworkflow.planning import phase, run

from .._shared.wording import copies
from ..Book.show_book import Signature as ShowBook
from .find_book import Signature as FindBook
from .open_book import Signature as OpenBook
from .._shared.names import book_names, library_of, refuse_misspelt


class Signature:
    """Which matching books a branch has."""

    plain_utterances = [
        "does Central have anything by Frank Herbert",
        "are there any Austen books at Riverside",
        "which Herbert titles does the Central branch hold",
        "is Dune available at the Riverside branch",
        "what does Riverside have by Jane Austen",
        "any books by an author called Austen in Central",
        "can I find Persuasion at Central",
        "list the Herbert books kept at Riverside, with copies",
    ]

    class Input(BaseModel):
        query: str = Field(description="words of the title or the author's name",
                           examples=["Dune", "Emma"],
                           json_schema_extra={"copied_from_command_text": True})
        branch: Literal["Central", "Riverside"] = Field(description="the branch")

        @model_validator(mode="after")
        def a_known_book(self, info):
            # A misspelt name is offered back as the closest names to confirm (bd fix-wsnf, _shared/names.py).
            if (library := library_of(info)) is not None:
                refuse_misspelt(self.query, book_names(library), field="query", kind="book or author")
            return self


class Held(BaseModel):
    """One book found: the book opened, then shown, which names its branch."""

    opened: OpenBook.Output
    shown: ShowBook.Output


class PlanGenerator:
    def find(self, input) -> FindBook.Output:
        return [run("find_book", query=input.query)]

    @phase(over="find.book_uids", max_items=5, noun="books")
    def book(self, uid) -> Held:
        return [run("open_book", book_uid=uid), run("show_book")]

    def __result__(self, input, book):
        if not book:
            return f"No book matches {input.query}."
        shown = [held.shown for held in book]
        here = [b for b in shown if b.branch == input.branch]
        elsewhere = [b for b in shown if b.branch != input.branch]
        where_else = "; ".join(f"{b.title} is at {b.branch}" for b in elsewhere)
        if not here:
            return f"{input.branch} holds no book matching {input.query}. {where_else}."
        each = "; ".join(f"{b.title} by {b.author} ({copies(b.copies)}, {b.on_loan} on loan)" for b in here)
        answer = f"Yes. {input.branch} holds {each}."
        return f"{answer} {where_else}." if where_else else answer
