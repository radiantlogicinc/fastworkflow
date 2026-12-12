"""waive_fine: waive the late fee on one of the open member's overdue loans.

Waiving money is a decision a person makes, so the command carries both marks: @writes (it changes the
library's data) and @user_approval_for_execution (the user says yes before every run, with the question worded by
approval_template). Its inputs show three field options: the title must be one the request writes
(copied_from_command_text); the reason is a choice a classifier checks again, with each value's meaning and the
words users write for it (classifier_confirms in its dict form); and the comment is asked about even when the
request writes it (classifier_confirms_given), because a word of the request that names the book can land there.

The validator on the Input shows the three outcomes of a check: it corrects the title to the book's own spelling by
assigning it ("dune" becomes "Dune"), refuses the title (asked again) when no overdue loan of the member has it, and
refuses the whole call (nobody is asked) when the member has no overdue loan at all. Its Output subclasses `Owed`
(_shared/fines.py), the field show_fines declares too.
"""
from typing import Literal

import fastworkflow
from pydantic import BaseModel, Field, model_validator

from ...application.library import Member
from .._shared.fines import Owed, usd
from .._shared import answer, listed, more_rows, plural_verb


class Signature:
    """Waive the late fee on one of the open member's overdue loans, given the book's title."""

    class Input(BaseModel):
        title: str = Field(description="the title of the overdue book whose fee is waived",
                           examples=["Dune", "Persuasion"],
                           json_schema_extra={"copied_from_command_text": True})
        reason: Literal["staff_error", "first_time", "hardship"] = Field(
            description="why the fee is waived",
            json_schema_extra={"classifier_confirms": {
                "meanings": {"staff_error": "the library made a mistake, such as a return not checked in",
                             "first_time": "the member's first late return, waived as a courtesy",
                             "hardship": "the member cannot pay"},
                "words": {"staff_error": ["our mistake", "not checked in", "system error"],
                          "first_time": ["first offence", "one-off", "courtesy"],
                          "hardship": ["can't afford", "lost their job"]}}})
        comment: str = Field(default="", description="anything else the request says about the waiver, such as "
                                                     "who agreed to it; empty when it says nothing more",
                             examples=["agreed by the branch manager"],
                             json_schema_extra={"classifier_confirms_given": True})

        @model_validator(mode="after")
        def an_overdue_title(self, info):
            member = getattr((info.context or {}).get("workflow"), "record", None)
            if type(member).__name__ != "Member":   # drafted before a member is open: checked again when it runs
                return self
            library = member.library
            titles = [library.books[loan.book_uid].title for loan in library.overdue_loans_of_member(member.uid)]
            if not titles:
                # no field: no answer can fix this, so the command ends with this message
                raise fastworkflow.Refused(f"{member.name} has no overdue loan, so there is no late fee to waive.")
            by_folded = {title.casefold(): title for title in titles}
            if self.title.casefold() in by_folded:
                # correct: "dune" becomes "Dune", the book's own spelling
                self.title = by_folded[self.title.casefold()]
                return self
            # field named: the title is asked for again, with this message
            raise fastworkflow.Refused(
                f"{member.name} has no overdue loan of {self.title!r}; the overdue books are {', '.join(titles)}",
                field="title")

    class Output(Owed):   # owed, what the member still owes, comes from Owed (_shared/fines.py)
        waived: float = Field(description="the fee waived, in US dollars",
                              json_schema_extra={"ui": {"format": "currency", "currency": "USD"}})

    plain_utterances = [
        "waive the late fee on Dune, it was our mistake",
        "cancel the fine for Persuasion as a courtesy",
        "drop the overdue charge on this book, first time she's been late",
        "forgive the fee on Dune, the return wasn't checked in",
        "write off this member's fine for Persuasion, they can't afford it",
        "remove the late fee for Dune",
        "waive the overdue fine on Persuasion, approved by the manager",
        "clear the charge for the late Dune return",
    ]


@fastworkflow.user_approval_for_execution(fastworkflow.UserApproval.REQUIRED_ALWAYS)
@fastworkflow.writes
class ResponseGenerator:
    #: The approval question's own wording after "... with", filled from the Input like str.format: "You asked to
    #: run Member/waive_fine with the fee on "Dune", reason staff_error. Reply yes to approve ..."
    approval_template = 'the fee on "{title}", reason {reason}'

    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        member: Member = workflow.record
        library = member.library
        # the validator checked the title on this member and gave it the book's own spelling
        loan = next((loan for loan in library.overdue_loans_of_member(member.uid)
                     if library.books[loan.book_uid].title == input.title), None)
        if loan is None:
            raise fastworkflow.Refused(f"{member.name} has no overdue loan of {input.title}; show_fines lists them",
                                       field="title")
        if library.fee(loan) == 0:
            raise fastworkflow.Refused(f"the fee on {input.title} is already waived")
        waived = library.waive(loan.book_uid, member.uid)
        comment = f"; {input.comment}" if input.comment else ""
        member.notes.append(f"late fee of {usd(waived)} on {input.title} waived ({input.reason}{comment})")
        owed = library.fees_owed(member.uid)
        return answer(f"Waived the {usd(waived)} late fee on {input.title} for {member.name} ({input.reason}); "
                      f"{member.name} now owes {usd(owed)}.", Signature.Output(waived=waived, owed=owed))
