"""branch_books: which of the books matching some words one branch holds, or every book it holds.

An execution command: it looks at the books whose title or author holds the words (every book when the request
gives none), keeps the ones the named branch holds and says where the others are. The branches are fixed in the
application's code, so the branch is a Literal: a name in another case takes the declared spelling, and a name that
is no branch is refused with the allowed values. Its input shares the words and their name check with
first_on_shelf through ``BookWords`` (_shared/book_search.py); here the words are optional.
"""
from typing import Literal

import fastworkflow
from pydantic import BaseModel, Field, field_validator

from ...application.library import HOURS, Library
from .._shared import answer
from .._shared.book_search import BookWords, shelf_of
from .._shared.wording import copies

#: Words around a branch's name that name the branch, not a book ("the Riverside branch").
_BRANCH_WORDS = {"the", "branch", "library", "at", "in", "books", "book", "all", "every", "any"}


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

    class Input(BookWords):   # the words' name check comes from BookWords (_shared/book_search.py)
        query: str = Field(default="", description="words of the title or the author's name; empty for every "
                                                   "book the branch holds",
                           examples=["Dune", "Austen"],
                           json_schema_extra={"copied_from_command_text": True})
        branch: Literal["Central", "Riverside"] = Field(description="the branch")

        @field_validator("query")
        @classmethod
        def no_branch_in_the_words(cls, value: str) -> str:
            # "the Riverside branch" names the branch, not a book: no words, so every book it holds.
            words = [w for w in value.replace(",", " ").split() if w.casefold() not in _BRANCH_WORDS]
            if all(w.casefold() in {b.casefold() for b in HOURS} for w in words):
                return ""
            return value

    class Output(BaseModel):
        branch: str = Field(description="the branch asked about")
        query: str = Field(default="", description="the words the books were matched on; empty for every book")
        titles: list[str] = Field(description="each matching book the branch holds",
                                  json_schema_extra={"ui": {"table": "here"}})
        authors: list[str] = Field(description="each one's author, in row order",
                                   json_schema_extra={"ui": {"table": "here"}})
        copies: list[int] = Field(description="how many copies of each the library owns, in row order",
                                  json_schema_extra={"ui": {"table": "here"}})
        on_loan: list[int] = Field(description="how many copies of each are on loan, in row order",
                                   json_schema_extra={"ui": {"table": "here"}})
        elsewhere: list[str] = Field(default_factory=list,
                                     description="each matching book held at another branch",
                                     json_schema_extra={"ui": {"table": "elsewhere"}})
        elsewhere_branches: list[str] = Field(default_factory=list,
                                              description="the branch that holds each of those, in row order",
                                              json_schema_extra={"ui": {"table": "elsewhere"}})


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        shown = [shelf_of(library, uid) for uid in library.find_books(input.query)]
        here = [b for b in shown if b.branch == input.branch]
        others = [b for b in shown if b.branch != input.branch]
        output = Signature.Output(branch=input.branch, query=input.query, titles=[b.title for b in here],
                                  authors=[b.author for b in here], copies=[b.copies for b in here],
                                  on_loan=[b.on_loan for b in here], elsewhere=[b.title for b in others],
                                  elsewhere_branches=[b.branch for b in others])
        if not shown:
            return answer(f"No book matches {input.query}.", output)
        matching = f" matching {input.query}" if input.query else ""
        where_else = "; ".join(f"{b.title} is at {b.branch}" for b in others)
        if not here:
            return answer(f"{input.branch} holds no book{matching}. {where_else}.", output)
        each = "; ".join(f"{b.title} by {b.author} ({copies(b.copies)}, {b.on_loan} on loan)" for b in here)
        if input.query:
            text = f"Yes. {input.branch} holds {each}."
            return answer(f"{text} {where_else}." if where_else else text, output)
        return answer(f"{input.branch} holds {fastworkflow.count(len(here), 'book')}: {each}.", output)
