"""A small in-memory library: the application behind the planning-command tutorial.

Two branches, four books, three members and their loans. A Book and a Member each hold
the Library they belong to, which is how the workflow climbs from a record to the library
(``Context.get_parent``). A junior member's card sits on a guardian's card: Mia Chen's guardian is Raj Patel, so
from her record the workflow climbs to his record, then to the library. The workflow writes notes, waives late fees and withdraws damaged copies; nothing else
changes.

Late fees: an overdue loan costs ``FINE_PER_DAY`` for each day past its due date, counted up to ``TODAY`` (the loans'
dates are fixed, so "today" is too). A waived fee costs nothing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

PAGE_SIZE = 10

#: The late fee for each day a loan is overdue, in US dollars.
FINE_PER_DAY = 0.25
#: The day late fees are counted up to, as an ISO date: the example's loans have fixed due dates, so today is fixed too.
TODAY = "2026-11-01"

#: Opening hours by branch.
HOURS = {
    "Central": "9:00-18:00, Monday to Saturday",
    "Riverside": "10:00-16:00, Tuesday to Saturday",
}


def page(rows: list, start: int | None) -> list:
    begin = start or 0
    return rows[begin:begin + PAGE_SIZE]


@dataclass(eq=False)
class Book:
    library: Library = field(repr=False)
    uid: str
    title: str
    author: str
    copies: int
    branch: str
    notes: list[str] = field(default_factory=list)


@dataclass(eq=False)
class Member:
    library: Library = field(repr=False)
    uid: str
    name: str
    notes: list[str] = field(default_factory=list)
    #: The member whose card this junior card sits on; None for an adult's own card.
    guardian: Member | None = field(default=None, repr=False)


@dataclass(frozen=True)
class Loan:
    book_uid: str
    member_uid: str
    due: str
    overdue: bool


class Library:
    """The root object of the workflow: every book, member and loan."""

    def __init__(self, populate: bool = True) -> None:
        """``populate=False`` builds an empty library, which ``from_state_dict`` then fills."""
        self.branches = list(HOURS)
        self.books: dict[str, Book] = {}
        self.members: dict[str, Member] = {}
        self.loans: list[Loan] = []
        #: (book uid, member uid) of each loan whose late fee was waived.
        self.waived: set[tuple[str, str]] = set()
        if not populate:
            return
        self.books = {book.uid: book for book in [
            Book(self, "b1", "Dune", "Frank Herbert", 3, "Central",
                 notes=["one copy is a large-print edition"]),
            Book(self, "b2", "Dune Messiah", "Frank Herbert", 1, "Central"),
            Book(self, "b3", "Emma", "Jane Austen", 2, "Riverside"),
            Book(self, "b4", "Persuasion", "Jane Austen", 1, "Riverside"),
        ]}
        self.members = {member.uid: member for member in [
            Member(self, "m1", "Ann Lee"),
            Member(self, "m2", "Raj Patel", notes=["prefers email reminders"]),
            Member(self, "m3", "Mia Chen"),
        ]}
        self.members["m3"].guardian = self.members["m2"]   # a junior card on Raj Patel's card
        self.loans = [
            Loan("b1", "m1", "2026-11-02", overdue=False),
            Loan("b1", "m2", "2026-10-20", overdue=True),
            Loan("b3", "m2", "2026-11-05", overdue=False),
            Loan("b4", "m3", "2026-10-18", overdue=True),
        ]

    def to_state_dict(self) -> dict[str, Any]:
        """Snapshot the whole library as JSON-native data (the back-references are dropped)."""
        return {
            "branches": list(self.branches),
            "books": [
                {"uid": b.uid, "title": b.title, "author": b.author, "copies": b.copies,
                 "branch": b.branch, "notes": list(b.notes)}
                for b in self.books.values()
            ],
            "members": [
                {"uid": m.uid, "name": m.name, "notes": list(m.notes),
                 "guardian": m.guardian.uid if m.guardian else None}
                for m in self.members.values()
            ],
            "loans": [
                {"book_uid": l.book_uid, "member_uid": l.member_uid, "due": l.due, "overdue": l.overdue}
                for l in self.loans
            ],
            "waived": sorted([book_uid, member_uid] for book_uid, member_uid in self.waived),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "Library":
        """Rebuild a library from :meth:`to_state_dict`; every book and member points back at it."""
        library = cls(populate=False)
        library.branches = list(state["branches"])
        library.books = {
            b["uid"]: Book(library, b["uid"], b["title"], b["author"], b["copies"], b["branch"],
                           notes=list(b["notes"]))
            for b in state["books"]
        }
        library.members = {
            m["uid"]: Member(library, m["uid"], m["name"], notes=list(m["notes"]))
            for m in state["members"]
        }
        for m in state["members"]:   # a snapshot written before junior cards has no "guardian" key
            if m.get("guardian"):
                library.members[m["uid"]].guardian = library.members[m["guardian"]]
        library.loans = [Loan(**loan) for loan in state["loans"]]
        library.waived = {(book_uid, member_uid) for book_uid, member_uid in state.get("waived", [])}
        return library

    def find_books(self, query: str) -> list[str]:
        """Uids of the books whose title or author holds the query (case ignored)."""
        q = query.casefold()
        return [uid for uid, book in self.books.items()
                if q in book.title.casefold() or q in book.author.casefold()]

    def find_members(self, query: str) -> list[str]:
        """Uids of the members whose name holds the query (case ignored)."""
        q = query.casefold()
        return [uid for uid, member in self.members.items() if q in member.name.casefold()]

    def loans_of_book(self, book_uid: str) -> list[tuple[str, str]]:
        """(member name, due date) of each loan of the book."""
        return [(self.members[loan.member_uid].name, loan.due)
                for loan in self.loans if loan.book_uid == book_uid]

    def loans_of_member(self, member_uid: str) -> list[tuple[str, str]]:
        """(book title, due date) of each loan of the member."""
        return [(self.books[loan.book_uid].title, loan.due)
                for loan in self.loans if loan.member_uid == member_uid]

    def loans_by_branch(self, branch: str = "") -> list[tuple[str, str, str, str, bool]]:
        """(branch, book title, member name, due date, overdue) of each loan, by branch then due date; one branch
        (case ignored), or every branch when empty."""
        rows = [(self.books[loan.book_uid].branch, self.books[loan.book_uid].title,
                 self.members[loan.member_uid].name, loan.due, loan.overdue) for loan in self.loans]
        return sorted((row for row in rows if not branch or row[0].casefold() == branch.casefold()),
                      key=lambda row: (row[0], row[3]))

    def overdue_count(self, branch: str = "") -> int:
        """Overdue loans in one branch (case ignored), or in every branch when empty."""
        return sum(1 for loan in self.loans if loan.overdue and (
            not branch or self.books[loan.book_uid].branch.casefold() == branch.casefold()))

    def days_overdue(self, loan: Loan) -> int:
        """Days from the loan's due date to ``TODAY``; 0 for a loan that is not overdue."""
        if not loan.overdue:
            return 0
        return max((date.fromisoformat(TODAY) - date.fromisoformat(loan.due)).days, 0)

    def fee(self, loan: Loan) -> float:
        """The late fee the loan costs now: ``FINE_PER_DAY`` a day overdue, 0 when it was waived."""
        if (loan.book_uid, loan.member_uid) in self.waived:
            return 0.0
        return round(self.days_overdue(loan) * FINE_PER_DAY, 2)

    def overdue_loans_of_member(self, member_uid: str) -> list[Loan]:
        """The member's overdue loans, waived ones included, by due date."""
        return sorted((loan for loan in self.loans if loan.member_uid == member_uid and loan.overdue),
                      key=lambda loan: loan.due)

    def fees_owed(self, member_uid: str = "") -> float:
        """The late fees one member owes, or the whole library is owed when empty."""
        return round(sum(self.fee(loan) for loan in self.loans
                         if not member_uid or loan.member_uid == member_uid), 2)

    def waive(self, book_uid: str, member_uid: str) -> float:
        """Waive the late fee of the member's loan of the book; the amount waived."""
        loan = next(loan for loan in self.loans if (loan.book_uid, loan.member_uid) == (book_uid, member_uid))
        amount = self.fee(loan)
        self.waived.add((book_uid, member_uid))
        return amount
