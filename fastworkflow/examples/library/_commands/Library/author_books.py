"""author_books: each book by the author the request names, with its copies.

An execution command: it finds the books whose title or author holds the name and names every one with how many
copies the library owns.
"""
import fastworkflow
from pydantic import BaseModel, Field, model_validator

from ...application.library import Library
from .._shared import answer
from .._shared.names import book_names, library_of, refuse_misspelt
from .._shared.wording import copies


class Signature:
    """Name each book by an author, with how many copies the library owns."""

    plain_utterances = [
        "what do you have by Frank Herbert, and how many copies of each",
        "list every Austen book we own with its copies",
        "what Herbert titles are on the shelves, and how many of each",
        "give me each book by Jane Austen with the copy count",
        "all the books by Frank Herbert, with copies",
        "name each title by Austen and how many copies it has",
        "which books by Jane Austen do we hold, copies included",
        "catalogue of Frank Herbert's books and copies",
    ]

    class Input(BaseModel):
        author: str = Field(description="the author's name",
                            examples=["Frank Herbert", "Jane Austen", "Austen"],
                            json_schema_extra={"copied_from_command_text": True})

        @model_validator(mode="after")
        def a_known_author(self, info):
            # A misspelt name is offered back as the closest names to confirm (bd fix-wsnf, _shared/names.py).
            if (library := library_of(info)) is not None:
                refuse_misspelt(self.author, book_names(library), field="author", kind="author")
            return self

    class Output(BaseModel):
        author: str = Field(description="the author asked about")
        book_uids: list[str] = Field(description="each book's uid", examples=[["b3", "b4"]],
                                     json_schema_extra={"ui": {"table": "books"}})
        titles: list[str] = Field(description="each book's title", examples=[["Emma", "Persuasion"]],
                                  json_schema_extra={"ui": {"table": "books"}})
        copies: list[int] = Field(description="how many copies of each the library owns, in row order",
                                  examples=[[2, 1]], json_schema_extra={"ui": {"table": "books"}})


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        books = [library.books[uid] for uid in library.find_books(input.author)]
        output = Signature.Output(author=input.author, book_uids=[b.uid for b in books],
                                  titles=[b.title for b in books], copies=[b.copies for b in books])
        if not books:
            return answer(f"No book by {input.author} was found.", output)
        each = "; ".join(f"{b.title} ({copies(b.copies)})" for b in books)
        return answer(f"The books by {input.author}: {each}.", output)
