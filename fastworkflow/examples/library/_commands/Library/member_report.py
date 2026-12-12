"""member_report: the member the request names, with their loans or notes when asked.

An execution command: it picks the member by name (the one whose name is the request's, else the only match) and
says how many books they have on loan; with ``loans`` it names each book with its due date, with ``notes`` it reads
the notes on their record. A request about every member is refused before it runs.
"""
from typing import Optional

import fastworkflow
from pydantic import BaseModel, Field, model_validator

from ...application.library import Library
from .._shared import answer, listed
from .._shared.names import library_of, member_names, refuse_misspelt, the_one


class Signature:
    """Show a member's loans, and the notes on their record when asked. One member per call."""

    plain_utterances = [
        "tell me about Raj Patel",
        "what has Ann Lee borrowed",
        "any notes on Mia Chen's record",
        "give me the summary for Ann Lee, loans and notes included",
        "how many books does Raj Patel have out, and what does his record say",
        "report on Mia Chen's account",
        "what is on Ann Lee's record, including her loans",
        "full picture for Mia Chen please",
    ]

    class Input(BaseModel):
        member: str = Field(description="the member's name",
                            examples=["Raj Patel", "Ann Lee", "Mia Chen"],
                            json_schema_extra={"copied_from_command_text": True})
        loans: bool = Field(default=False,
                            description="whether to name the books the member has on loan")
        notes: bool = Field(default=False,
                            description="whether to show the notes on the member's record")

        @model_validator(mode="after")
        def refuse_everyone(self, info):
            if self.member.casefold() in EVERYONE:
                raise fastworkflow.Refused(
                    f"member is {self.member!r}, which names no one member; this "
                    "command reports on one member: give that member's name", field="member")
            return self

        @model_validator(mode="after")
        def a_known_member(self, info):
            # A misspelt name is offered back as the closest names to confirm (bd fix-wsnf, _shared/names.py).
            if (library := library_of(info)) is not None:
                refuse_misspelt(self.member, member_names(library), field="member", kind="member")
            return self

    class Output(BaseModel):
        found: bool = Field(description="whether a member was found for the name")
        member_uid: Optional[str] = Field(default=None, description="the member's uid, such as m2",
                                          examples=["m2"])
        name: Optional[str] = Field(default=None, description="the member's name", examples=["Raj Patel"])
        on_loan: int = Field(default=0, description="how many books the member has on loan",
                             json_schema_extra={"ui": {"hero": True}})
        titles: list[str] = Field(default_factory=list,
                                  description="each borrowed book's title, when the loans were asked for",
                                  json_schema_extra={"ui": {"table": "loans"}})
        due_dates: list[str] = Field(default_factory=list,
                                     description="each loan's due date as an ISO date (YYYY-MM-DD), in row order",
                                     json_schema_extra={"ui": {"table": "loans"}})
        notes: Optional[list[str]] = Field(default=None,
                                           description="the notes on the member's record, when asked for")


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        uid = the_one(library.find_members(input.member), lambda u: library.members[u].name, input.member)
        if uid is None:
            return answer(f"No member is named {input.member}.", Signature.Output(found=False))
        member = library.members[uid]
        loans = library.loans_of_member(uid)
        output = Signature.Output(found=True, member_uid=uid, name=member.name, on_loan=len(loans))
        if input.loans:
            output.titles, output.due_dates = [t for t, _ in loans], [d for _, d in loans]
        on_loan = fastworkflow.count(len(loans), "book")
        if input.loans and loans:
            each = listed(f"{title} (due {when})" for title, when in loans)
            lines = [f"{member.name} has {on_loan} on loan: {each}."]
        else:
            lines = [f"{member.name} has {on_loan} on loan."]
        if input.notes:
            output.notes = list(member.notes)
            lines.append(f"{member.name}'s record holds "
                         f"{fastworkflow.count_and_names_read(member.notes, len(member.notes), 'note')}.")
        return answer("\n".join(lines), output)


#: Words that name every member, not one.
EVERYONE = {"everyone", "everybody", "all", "all members", "every member"}
