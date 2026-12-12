"""Wording the library's commands share.

Imported by the Library commands as `from .._shared.wording import copies`: _commands/_shared/ is the
workflow's helper package, which is never read as commands.
"""
from fastworkflow import count


def copies(number):
    """How many copies the library owns, in words: "1 copy", "3 copies"."""
    return count(number, "copy", "copies")


def due(borrowers, due_dates) -> list[str]:
    """Each loan as "<borrower> (due <date>)", in row order."""
    return [f"{who} (due {when})" for who, when in zip(borrowers, due_dates)]
