"""note_member: add the request's note to the record of the member it names.

An execution command that writes: it picks the member by name (the one whose name is the request's, else the only
match) and adds the note to their record, then says whose record holds it.
"""
import re
from typing import Optional

import fastworkflow
from pydantic import BaseModel, Field, model_validator

from ...application.library import Library
from .._shared import answer
from .._shared.names import library_of, member_names, refuse_misspelt, the_one


class Signature:
    """Add a note to a member's record."""

    plain_utterances = [
        "note on Raj Patel's record that he prefers email reminders",
        "put a note on Ann Lee: card renewed",
        "put on Mia Chen's record that she wants large print",
        "add to Raj Patel's record: moved address",
        "leave a note for Ann Lee saying her card is due for renewal",
        "write a note about Mia Chen: prefers pickup at Riverside",
        "record for Raj Patel that he asked for a call back",
        "attach to Ann Lee's record a note about the damaged card",
    ]

    class Input(BaseModel):
        member: str = Field(description="the member's name",
                            examples=["Raj Patel", "Ann Lee", "Mia Chen"],
                            json_schema_extra={"copied_from_command_text": True})
        text: str = Field(description="what the note says, without the request around it "
                                      "(to note that someone called: 'someone called')",
                          examples=["prefers email reminders", "card renewed",
                                    "asked for a call back"],
                          json_schema_extra={"copied_from_command_text": True})

        @model_validator(mode="after")
        def note_without_the_request(self):
            # A note on Mia Chen's record does not name Mia Chen: a text that does holds the
            # request ("Note on Mia Chen's record that ..."), not the note.
            if re.search(rf"\b{re.escape(self.member)}\b", self.text, re.IGNORECASE):
                raise ValueError(f"text is {self.text!r}, which holds the member's name: that is the "
                                 "request around the note; give only the words the note says")
            return self

        @model_validator(mode="after")
        def a_known_member(self, info):
            # A misspelt name is offered back as the closest names to confirm (bd fix-wsnf, _shared/names.py).
            if (library := library_of(info)) is not None:
                refuse_misspelt(self.member, member_names(library), field="member", kind="member")
            return self

    class Output(BaseModel):
        added: bool = Field(description="whether the note was added")
        member: str = Field(description="the member's name, as the library has it", examples=["Ann Lee"])
        member_uid: Optional[str] = Field(default=None, description="the member's uid, such as m1",
                                          examples=["m1"])
        text: str = Field(description="the note added")
        total: int = Field(default=0, description="how many notes the member's record holds now")


@fastworkflow.writes   # it adds a note to the member's record
class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        uid = the_one(library.find_members(input.member), lambda u: library.members[u].name, input.member)
        if uid is None:
            raise fastworkflow.Refused(f"no member is named {input.member}, so no note was added")
        member = library.members[uid]
        member.notes.append(input.text)
        output = Signature.Output(added=True, member=member.name, member_uid=uid, text=input.text,
                                  total=len(member.notes))
        return answer(f'Added the note "{input.text}" to {member.name}\'s record, which now holds '
                      f"{fastworkflow.count(len(member.notes), 'note')}.", output)
