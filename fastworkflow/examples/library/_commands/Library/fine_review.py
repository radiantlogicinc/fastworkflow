"""fine_review: what a member owes in late fees, and a reminder on their record when the request asks for one.

find lists the members by name; member opens the one named (skipped when nothing matched); fines shows the
member's late fees. notes reads the notes on the record, which only help word the answer, so the phase is
optional (`@phase(optional=True)`): when it fails, the review still answers. remind runs only when the member
owes something, and holds two guarded steps: `when()` leaves it to the agent (or, with no agent model, to a yes or
no question) whether the request asks for a reminder, because only the request's meaning can decide that; and
`do_not_run()` tells the agent a review never waives a fee. __result__ writes the answer in code, except when the
request asks for advice, which is judgement: it returns `ANSWER_BY_MODEL` and a model writes the answer from the
facts.

The member input shows two field options: the name must be a record the request names (record_named_in_command_text,
so "Ann" of "Ann Lee" is widened to the whole name and a stray word is refused), and a classifier checks which of
the names the request gives is meant (classifier_confirms; it needs JEV_API_KEY).
"""
from pydantic import BaseModel, Field, model_validator

from fastworkflow.planning import ANSWER_BY_MODEL, count, do_not_run, phase, run, when

from ..Member.show_fines import Signature as ShowFines
from ..Record.show_notes import Signature as ShowNotes
from .._shared.fines import usd
from .._shared.names import library_of, member_names, refuse_misspelt
from .find_member import Signature as FindMember
from .open_member import Signature as OpenMember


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
        advice: bool = Field(default=False,
                             description="whether the request asks for advice on how the member could clear the fees")

        @model_validator(mode="after")
        def a_known_member(self, info):
            # A misspelt name is offered back as the closest names to confirm (_shared/names.py).
            if (library := library_of(info)) is not None:
                refuse_misspelt(self.member, member_names(library), field="member", kind="member")
            return self


class PlanGenerator:
    def find(self, input) -> FindMember.Output:
        return [run("find_member", query=input.member)]

    def member(self, input, find) -> OpenMember.Output:
        if not find.member_uids:
            return []
        return [run("open_member", named=input.member)]

    def fines(self, member) -> ShowFines.Output:
        if not member:
            return []
        return [run("show_fines")]

    @phase(optional=True)   # the notes only help word the answer: the review goes on without them
    def notes(self, member) -> ShowNotes.Output:
        if not member:
            return []
        return [run("show_notes")]

    def remind(self, fines):
        if not fines or not fines.owed:
            return []
        return [when("the request asks to remind the member about the fees",
                     run("add_note", text="reminded about unpaid late fees")),
                do_not_run("waive_fine")]

    def __result__(self, input, member, fines, notes):
        if not member or not fines:
            return f"No member is named {input.member}."
        if input.advice:
            return ANSWER_BY_MODEL   # advice is judgement: a model writes it from the facts above
        if not fines.owed:
            lines = [f"{member.name} owes no late fees."]
        else:
            each = "; ".join(f"{title}, {count(days, 'day')} late, {usd(fee)}"
                             for title, days, fee in zip(fines.titles, fines.days_late, fines.fees))
            lines = [f"{member.name} owes {usd(fines.owed)} in late fees ({each})."]
        if notes and notes.notes:
            lines.append(f"Their record says: {'; '.join(notes.notes)}.")
        return "\n".join(lines)
