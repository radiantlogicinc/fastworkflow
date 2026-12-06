"""count_books: how many books match the words the request gives.

The find phase runs find_book and hands its Output on; __result__ writes the answer from
that Output's total.
"""
from pydantic import BaseModel, Field, model_validator

from fastworkflow.planning import count, run

from .find_book import Signature as FindBook
from .._shared.names import book_names, library_of, refuse_misspelt


class Signature:
    """Count the books whose title or author holds some words."""

    plain_utterances = [
        "how many books by Jane Austen do you have",
        "how many Herbert books are in the catalogue",
        "what is the number of titles that mention Dune",
        "count how many books we hold with Persuasion in the title",
        "total of books matching Austen",
        "how big is our Austen collection",
        "how many titles have Emma in them",
        "tell me the count of Herbert titles we carry",
    ]

    class Input(BaseModel):
        query: str = Field(description="words of the title or the author's name",
                           examples=["Austen", "Dune", "Herbert"],
                           json_schema_extra={"copied_from_command_text": True})

        @model_validator(mode="after")
        def a_known_book(self, info):
            # A misspelt name is offered back as the closest names to confirm (bd fix-wsnf, _shared/names.py).
            if (library := library_of(info)) is not None:
                refuse_misspelt(self.query, book_names(library), field="query", kind="book or author")
            return self


class PlanGenerator:
    def find(self, input) -> FindBook.Output:
        return [run("find_book", query=input.query)]

    def __result__(self, input, find):
        return f"{input.query} matches {count(find.total, 'book')}."
