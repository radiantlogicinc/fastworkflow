"""show_fines: the late fees the open member owes, loan by loan.

Its Output is the library's example of the display hints a client such as the chat page reads (`ui`): the amount
owed is the hero, shown as money; the member's share of the library's fees is a percent; the uid is code; the
status is a badge with the author's own tones; the overdue loans are one table; and the book uids, which only a
later step needs, are hidden from the view (they stay in the JSON). The Output subclasses `Owed` (_shared/fines.py),
which declares the amount owed once for this command and waive_fine.
"""
import fastworkflow
from pydantic import Field

from ...application.library import Member
from .._shared.fines import FineStatus, Owed, fine_status, usd
from .._shared import answer, listed, more_rows, plural_verb


class Signature:
    """Show the late fees the open member owes, with each overdue loan."""

    class Output(Owed):   # owed, the hero, comes from Owed (_shared/fines.py)
        member_uid: str = Field(description="the member's uid, such as m2", examples=["m2", "m3"],
                                json_schema_extra={"ui": {"format": "code"}})
        share: float = Field(description="the member's part of all the late fees the library is owed, as a "
                                         "percentage from 0 to 100", examples=[46.2],
                             json_schema_extra={"ui": {"format": "percent"}})
        status: FineStatus = Field(description="clear (no overdue loan), owing, or waived (every fee waived)",
                                   json_schema_extra={"ui": {"format": "badge", "tones": {
                                       "clear": "good", "owing": "bad", "waived": "neutral"}}})
        titles: list[str] = Field(description="each overdue book's title, oldest due date first",
                                  examples=[["Dune"]], json_schema_extra={"ui": {"table": "fines"}})
        days_late: list[int] = Field(description="how many days each loan is overdue, in row order",
                                     examples=[[12]], json_schema_extra={"ui": {"table": "fines"}})
        fees: list[float] = Field(description="each loan's late fee in US dollars, 0 when waived, in row order",
                                  examples=[[3.0]],
                                  json_schema_extra={"ui": {"table": "fines", "format": "currency",
                                                            "currency": "USD"}})
        book_uids: list[str] = Field(description="each overdue book's uid, in row order",
                                     examples=[["b1"]], json_schema_extra={"ui": {"hidden": True}})

    plain_utterances = [
        "what does this member owe",
        "show the late fees for this patron",
        "any fines on this account",
        "how much is this borrower behind on late fees",
        "list the overdue loans and what each one costs",
        "does this member owe us money",
        "what are the outstanding fines here",
        "fee breakdown for the open member, please",
    ]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: None) -> fastworkflow.CommandResponse:
        member: Member = workflow.record
        library = member.library
        overdue = library.overdue_loans_of_member(member.uid)
        owed = library.fees_owed(member.uid)
        everyone = library.fees_owed()
        output = Signature.Output(
            member_uid=member.uid, owed=owed,
            share=round(100 * owed / everyone, 1) if everyone else 0.0,
            status=fine_status(len(overdue), owed),
            titles=[library.books[loan.book_uid].title for loan in overdue],
            days_late=[library.days_overdue(loan) for loan in overdue],
            fees=[library.fee(loan) for loan in overdue],
            book_uids=[loan.book_uid for loan in overdue])
        if not overdue:
            return answer(f"{member.name} ({member.uid}) has no overdue loan and owes nothing.", output)
        loans = listed(f"{title}, {fastworkflow.count(days, 'day')} late, fee {usd(fee)}"
                       for title, days, fee in zip(output.titles, output.days_late, output.fees))
        return answer(f"{member.name} ({member.uid}) owes {usd(owed)} in late fees ({output.share}% of all late "
                      f"fees owed to the library): {loans}.", output)
