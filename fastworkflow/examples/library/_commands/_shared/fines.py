"""What the late-fee commands share: the state of a member's fees, what a member owes, and money in words.

Imported as `from .._shared.fines import FineStatus, Owed, usd`. The fees themselves are the application's
(`Library.fee`, `Library.fees_owed`); this module only names and words them.
"""
from enum import Enum

from pydantic import BaseModel, Field


class FineStatus(str, Enum):
    """Where a member stands on late fees. A ``str`` Enum, so the Output's JSON holds the plain value ("owing")."""

    CLEAR = "clear"      # no overdue loan
    OWING = "owing"      # at least one overdue loan whose fee was not waived
    WAIVED = "waived"    # overdue loans, every fee waived


class Owed(BaseModel):
    """What a member owes now. A base of the Outputs of show_fines and waive_fine: each writes
    ``class Output(Owed)`` and adds its own fields, so this field is declared once."""

    owed: float = Field(description="the late fees the member owes now, in US dollars", examples=[3.0, 0.0],
                        json_schema_extra={"ui": {"hero": True, "format": "currency", "currency": "USD"}})


def fine_status(overdue_loans: int, owed: float) -> FineStatus:
    if not overdue_loans:
        return FineStatus.CLEAR
    return FineStatus.OWING if owed > 0 else FineStatus.WAIVED


def usd(amount: float) -> str:
    """An amount in US dollars, in words for an answer: "$3.50"."""
    return f"${amount:,.2f}"
