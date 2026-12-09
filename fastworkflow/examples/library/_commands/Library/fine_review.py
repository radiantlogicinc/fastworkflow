"""fine_review: what a member owes in late fees, and a reminder on their record when the request asks for one.

A command that reads and writes the library itself: it picks the member by name, lists each overdue loan
with its days late and fee, reads the notes on the record, and, when the member owes something and the request asks
for a reminder (``remind``), adds a reminder note. It never waives a fee. Its answer is the facts, written by code; a
request for advice on clearing the fees is the agent's.

The inputs show three field options: the member must be a record the request names (record_named_in_command_text,
so "Ann" of "Ann Lee" is widened to the whole name and a stray word is refused), a classifier checks which of the
names the request gives is meant (classifier_confirms), and only a classifier decides whether the request asks for a
reminder (classifier_decides; both need JEV_API_KEY, and without it ``remind`` keeps its default, False).
"""
from typing import Optional

import fastworkflow
from pydantic import BaseModel, Field, model_validator

from ...application.library import Library
from .._shared import answer
from .._shared.fines import usd
from .._shared.names import library_of, member_names, refuse_misspelt, the_one

#: The note a reminder adds to the member's record.
REMINDER = "reminded about unpaid late fees"


class Signature:
    """Review a member's late fees, and note a reminder on their record when asked. One member per call."""

    plain_utterances = [
        "what does Raj Patel owe in late fees",
        "review Mia Chen's fines and remind her about them",
        "does Ann Lee owe the library anything",
        "check Raj Patel's fees and put a reminder on his record",
        "how much is Mia Chen behind, and how could she clear it",
        "go over the late fees for Raj Patel",
        "is Mia Chen paid up on her fines",
        "fine review for Ann Lee, with a reminder if she owes",
    ]

    class Input(BaseModel):
        member: str = Field(description="the member's name",
                            examples=["Raj Patel", "Mia Chen"],
                            json_schema_extra={"record_named_in_command_text": True, "classifier_confirms": True})
        remind: bool = Field(default=False,
                             description="whether the request asks to put a reminder about the fees on the "
                                         "member's record",
                             json_schema_extra={"classifier_decides": True})

        @model_validator(mode="after")
        def a_known_member(self, info):
            # A misspelt name is offered back as the closest names to confirm (_shared/names.py).
            if (library := library_of(info)) is not None:
                refuse_misspelt(self.member, member_names(library), field="member", kind="member")
            return self

    class Output(BaseModel):
        found: bool = Field(description="whether a member was found for the name")
        member: str = Field(description="the member's name, as the library has it", examples=["Raj Patel"])
        member_uid: Optional[str] = Field(default=None, description="the member's uid, such as m2",
                                          examples=["m2"], json_schema_extra={"ui": {"format": "code"}})
        owed: float = Field(default=0.0, description="the late fees the member owes now, in US dollars",
                            json_schema_extra={"ui": {"hero": True, "format": "currency", "currency": "USD"}})
        titles: list[str] = Field(default_factory=list, description="each overdue book's title, oldest first",
                                  json_schema_extra={"ui": {"table": "fines"}})
        days_late: list[int] = Field(default_factory=list, description="how many days each loan is overdue",
                                     json_schema_extra={"ui": {"table": "fines"}})
        fees: list[float] = Field(default_factory=list, description="each loan's late fee in US dollars",
                                  json_schema_extra={"ui": {"table": "fines", "format": "currency",
                                                            "currency": "USD"}})
        notes: list[str] = Field(default_factory=list, description="the notes on the member's record, after any "
                                                                   "reminder")
        reminded: bool = Field(default=False, description="whether this call added a reminder note")


@fastworkflow.writes   # it may add a reminder note to the member's record
class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        uid = the_one(library.find_members(input.member), lambda u: library.members[u].name, input.member)
        if uid is None:
            return answer(f"No member is named {input.member}.", Signature.Output(found=False, member=input.member))
        member = library.members[uid]
        overdue = library.overdue_loans_of_member(uid)
        owed = library.fees_owed(uid)
        reminded = bool(input.remind and owed)
        if reminded:
            member.notes.append(REMINDER)
        out = Signature.Output(found=True, member=member.name, member_uid=uid, owed=owed,
                               titles=[library.books[loan.book_uid].title for loan in overdue],
                               days_late=[library.days_overdue(loan) for loan in overdue],
                               fees=[library.fee(loan) for loan in overdue],
                               notes=list(member.notes), reminded=reminded)
        if not owed:
            lines = [f"{out.member} owes no late fees."]
        else:
            each = "; ".join(f"{title}, {fastworkflow.count(days, 'day')} late, {usd(fee)}"
                             for title, days, fee in zip(out.titles, out.days_late, out.fees))
            lines = [f"{out.member} owes {usd(owed)} in late fees ({each})."]
        if reminded:
            lines.append(f'A reminder was noted on their record ("{REMINDER}").')
        if out.notes:
            lines.append(f"Their record says: {'; '.join(out.notes)}.")
        return answer("\n".join(lines), out)

