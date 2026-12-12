"""first_on_shelf: the first book matching some words that has a copy on the shelf now.

An execution command: it looks at the matching books in catalogue order and names the first one with a copy that is
not on loan, or says every copy is out. Its input (the words and their name check) is shared with branch_books
through ``BookWords`` (_shared/book_search.py).
"""
from typing import Optional

import fastworkflow
from pydantic import BaseModel, Field

from ...application.library import Library
from .._shared import answer
from .._shared.book_search import BookWords, shelf_of
from .._shared.wording import copies


class Signature:
    """Name a book matching some words that has a copy on the shelf now, opening the books one by one."""

    plain_utterances = [
        "is any Austen book on the shelf right now",
        "can I borrow something by Frank Herbert today",
        "find me a Herbert title that isn't all checked out",
        "which Austen novel could I take home now",
        "is there a copy of Dune I could borrow right away",
        "anything by Jane Austen I can borrow today",
        "get me any Dune book with a free copy",
        "do you have an available copy of something by Herbert",
    ]

    class Input(BookWords):   # query and its name check come from BookWords (_shared/book_search.py)
        pass

    class Output(BaseModel):
        matched: int = Field(description="how many books match the words")
        found: bool = Field(description="whether a matching book has a copy on the shelf")
        book_uid: Optional[str] = Field(default=None, description="that book's uid, such as b3")
        title: Optional[str] = Field(default=None, description="that book's title")
        author: Optional[str] = Field(default=None, description="its author")
        branch: Optional[str] = Field(default=None, description="the branch that holds it")
        on_shelf: int = Field(default=0, description="how many of its copies are on the shelf",
                              json_schema_extra={"ui": {"hero": True}})


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        found = library.find_books(input.query)
        if not found:
            return answer(f"No book matches {input.query}.", Signature.Output(matched=0, found=False))
        free = next((book for book in map(lambda uid: shelf_of(library, uid), found) if book.on_shelf > 0), None)
        if free is None:
            return answer(f"Every copy of the {fastworkflow.count(len(found), 'book')} matching {input.query} "
                          "is on loan.", Signature.Output(matched=len(found), found=False))
        output = Signature.Output(matched=len(found), found=True, book_uid=free.book_uid, title=free.title,
                                  author=free.author, branch=free.branch, on_shelf=free.on_shelf)
        return answer(f"{free.title} by {free.author} has {copies(free.on_shelf)} on the shelf at {free.branch}.",
                      output)
