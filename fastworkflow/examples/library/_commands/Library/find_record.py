"""find_record: whether a book or a member goes by a name, and which.

An execution command: it searches the books or the members, by the kind the request asks about, and names each match.
"""
from typing import Literal

import fastworkflow
from pydantic import BaseModel, Field

from ...application.library import Library
from .._shared import answer


class Signature:
    """Say whether a book or a member goes by a name, and name each match."""

    plain_utterances = [
        "do you have a book called Emma",
        "is there a member named Lee",
        "do we have any member called Patel",
        "is there a book called Dune Messiah",
        "does anyone go by the name Mia",
        "is a title called Persuasion in the catalogue",
        "is there a patron named Raj",
        "check whether we have a book titled Dune and name the matches",
    ]

    class Input(BaseModel):
        name: str = Field(description="the name to look for",
                          examples=["Emma", "Lee", "Dune Messiah"],
                          json_schema_extra={"copied_from_command_text": True})
        kind: Literal["book", "member"] = Field(
            default="book", description="whether to look for a book or a member")

    class Output(BaseModel):
        name: str = Field(description="the name looked for")
        kind: Literal["book", "member"] = Field(description="whether books or members were searched")
        uids: list[str] = Field(description="each match's uid (b1 for a book, m1 for a member)",
                                examples=[["b3"], ["m1"]], json_schema_extra={"ui": {"table": "matches"}})
        names: list[str] = Field(description="each match's title or name", examples=[["Emma"], ["Ann Lee"]],
                                 json_schema_extra={"ui": {"table": "matches"}})
        total: int = Field(description="how many records match")


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        if input.kind == "book":
            uids = library.find_books(input.name)
            names = [library.books[uid].title for uid in uids]
        else:
            uids = library.find_members(input.name)
            names = [library.members[uid].name for uid in uids]
        output = Signature.Output(name=input.name, kind=input.kind, uids=uids, names=names, total=len(uids))
        return answer(f"{input.name} matches {fastworkflow.count_and_names_read(names, len(uids), input.kind)}.",
                      output)
