"""report_damage: record damage to a copy of the open book, and withdraw the copy when it cannot be lent.

The inputs show the question form's two widgets (`ui.widget`): the librarian's account of the damage is long free
text, drawn as a multi-line box (textarea), and the damaged part is a choice of six, drawn as radio buttons
(a Literal of more than five values is a drop-down without the hint). Whether to withdraw the copy is a yes or no
no word of the request writes as such ("it's falling apart, take it off the shelf"), so a classifier alone decides it
(classifier_decides); without JEV_API_KEY it keeps its default, False.

It returns a CommandResponse rather than the bare Output: `response` is the sentence the agent reads, `output` still
carries the Output, and `artifacts` hands the client a damage report it can file or print, which the agent does not
need to read.
"""
from typing import Literal

import fastworkflow
from pydantic import BaseModel, Field

from ...application.library import Book
from .._shared.wording import copies


class Signature:
    """Record damage to a copy of the open book, and withdraw the copy when it can no longer be lent."""

    class Input(BaseModel):
        part: Literal["cover", "spine", "pages", "binding", "water", "other"] = Field(
            description="the part of the copy that is damaged (water for water damage anywhere)",
            json_schema_extra={"ui": {"widget": "radio"}})
        details: str = Field(description="what is wrong with the copy, in the librarian's words",
                             examples=["coffee stain across pages 40 to 52", "the spine is split down the middle"],
                             json_schema_extra={"ui": {"widget": "textarea"}})
        withdraw: bool = Field(default=False,
                               description="the request says the copy can no longer be lent and should come off "
                                           "the shelf",
                               json_schema_extra={"classifier_decides": True})

    class Output(BaseModel):
        notes: int = Field(description="how many notes the book's record holds now")
        copies: int = Field(description="how many copies the library owns now")

    plain_utterances = [
        "report damage to this book: the spine is split",
        "a copy came back with water damage",
        "log that the cover of this one is torn",
        "pages 40 to 52 are stained, note the damage",
        "this copy is falling apart, take it off the shelf",
        "record that the binding has come loose on one copy",
        "the returned copy has a ripped page, write it up",
        "a copy is ruined beyond repair, withdraw it",
    ]


@fastworkflow.writes
class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        book: Book = workflow.record
        if input.withdraw:
            on_shelf = book.copies - len(book.library.loans_of_book(book.uid))
            if on_shelf <= 0:
                raise fastworkflow.Refused(f"every copy of {book.title} is on loan, so none can be withdrawn now; "
                                           "report the damage without withdrawing, and withdraw it once returned")
            book.copies -= 1
        withdrawn = " (copy withdrawn)" if input.withdraw else ""
        book.notes.append(f"damage, {input.part}: {input.details}{withdrawn}")
        return fastworkflow.CommandResponse(
            # the sentence the agent reads, in place of the Output's JSON
            response=f"Noted damage to the {input.part} of {book.title}{withdrawn}; "
                     f"the library owns {copies(book.copies)} now.",
            # required, because Signature.Output is declared
            output=Signature.Output(notes=len(book.notes), copies=book.copies),
            # for the client only: a damage report it can file or print
            artifacts={"damage_report": {"book_uid": book.uid, "title": book.title, "part": input.part,
                                         "details": input.details, "withdrawn": input.withdraw}})
