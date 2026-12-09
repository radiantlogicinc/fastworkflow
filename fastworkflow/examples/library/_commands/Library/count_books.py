"""count_books: how many books match the words the request gives.

An execution command that reads the library itself (``Library.find_books``) and answers with the count and the
titles it counted.
"""
import fastworkflow
from pydantic import BaseModel, Field, model_validator

from ...application.library import Library
from .._shared import answer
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

    class Output(BaseModel):
        query: str = Field(description="the words counted")
        total: int = Field(description="how many books match", json_schema_extra={"ui": {"hero": True}})
        book_uids: list[str] = Field(description="each matching book's uid", examples=[["b1", "b2"]],
                                     json_schema_extra={"ui": {"table": "books"}})
        titles: list[str] = Field(description="each matching book's title", examples=[["Dune", "Dune Messiah"]],
                                  json_schema_extra={"ui": {"table": "books"}})


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        found = library.find_books(input.query)
        titles = [library.books[uid].title for uid in found]
        output = Signature.Output(query=input.query, total=len(found), book_uids=found, titles=titles)
        return answer(f"{input.query} matches {fastworkflow.count_and_names_read(titles, len(found), 'book')}.",
                      output)
