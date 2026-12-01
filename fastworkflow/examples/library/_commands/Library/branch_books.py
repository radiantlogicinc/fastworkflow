"""branch_books: which of the books matching some words one branch holds.

find lists the books whose title or author holds the words (a phase shared with first_on_shelf through BookSearch,
_shared/book_search.py); book runs once per book found (at most five), each its own sub-plan that opens that book
and shows it, so its branch is known; __result__ keeps, in code, the books the named branch holds and says where the
others are. The cap note's noun is a function of input (noun=lambda input: ...). The branches are fixed in the
application's code, so the branch is a Literal: a name in another case takes the declared spelling, and a name that
is no branch is refused with the allowed values.
"""
from typing import Literal

from pydantic import Field

from fastworkflow.planning import phase, run

from .._shared.book_search import BookSearch, BookWords, Shelf
from .._shared.wording import copies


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

    class Input(BookWords):   # query and its name check come from BookWords (_shared/book_search.py)
        branch: Literal["Central", "Riverside"] = Field(description="the branch")


class PlanGenerator(BookSearch):   # the phase find comes from BookSearch (_shared/book_search.py)
    def __phases__(self, input):    # required: it adds a phase to the base's
        return [self.find, self.book]

    # the cap note's noun is a function of input: "only the first 5 of 7 books matching Austen were covered"
    @phase(over="find.book_uids", max_items=5, noun=lambda input: f"books matching {input.query}")
    def book(self, uid) -> Shelf:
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
