"""find_book: the books whose title or author holds a query, or every book when there is none."""
from typing import Optional

import fastworkflow
from pydantic import BaseModel, Field, field_validator, model_validator

from ...application.library import Library, page
from .._shared.names import book_names, library_of, refuse_misspelt
from .._shared import answer, listed, more_rows, plural_verb


class Signature:
    """Find books by title or author, or list them all."""

    class Input(BaseModel):
        query: str = Field(default="", description="words of the title or the author's name; empty for every book",
                           examples=["Middlemarch", "George Eliot"],
                           json_schema_extra={"copied_from_command_text": True})
        start: Optional[int] = Field(default=None, ge=0, description="the first row of the page")

        @field_validator("query")
        @classmethod
        def every_book(cls, value: str) -> str:
            # Words for every book are no title to match (bd fix-wsnf): they list them all.
            return "" if value.strip().casefold() in EVERY_BOOK else value

        @model_validator(mode="after")
        def a_known_book(self, info):
            # A misspelt name is offered back as the closest names to confirm (bd fix-wsnf, _shared/names.py).
            if (library := library_of(info)) is not None:
                refuse_misspelt(self.query, book_names(library), field="query", kind="book or author")
            return self

    class Output(BaseModel):
        book_uids: list[str] = Field(description="each book's uid (b1, b2); open_book takes one",
                                     examples=[["b1", "b2"], ["b3"]],
                                     json_schema_extra={"ui": {"table": "books"}})
        titles: list[str] = Field(description="each book's title",
                                  examples=[["Dune", "Dune Messiah"], ["Emma"]],
                                  json_schema_extra={"ui": {"table": "books"}})
        total: int = Field(description="how many books match")

    plain_utterances = [
        # Phrases 2-3 list every item (bd fix-wsnf); the remote matcher reads the first 9.
        "find the book Dune",
        "list every book in the catalogue",
        "show me all the titles we have",
        "look up books by Jane Austen",
        "search the catalogue for anything with Persuasion in it",
        "which titles mention Herbert",
        "any books with Messiah in the name",
        "run a search for Dune across titles and authors",
        "show the next page of search results for Austen",
        "list the catalogue entries that contain Jane",
        "what is in the catalogue",
    ]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        found = library.find_books(input.query)
        rows = page(found, input.start)
        output = Signature.Output(book_uids=rows, titles=[library.books[u].title for u in rows],
                                  total=len(found))
        matching = f' matching "{input.query}"' if input.query else ""
        if not found:
            return answer(f"No book{matching} was found.", output)
        shown = listed(f"{library.books[u].title} ({u})" for u in rows)
        return answer(f"{fastworkflow.count(len(found), 'book')}{matching}: {shown}.", output,
                      paging=more_rows(input.start, len(rows), len(found)))


#: Words that name every book, not one: the whole catalogue.
EVERY_BOOK = {"all", "everything", "every book", "all books", "books", "book", "all titles", "titles",
              "the catalogue", "catalogue", "the catalog", "catalog", "the whole catalogue"}
