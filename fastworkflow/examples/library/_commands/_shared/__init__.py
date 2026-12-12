"""The library's helper modules: imported by its command files, never read as commands.

The package itself holds how the library's commands word their answer for a person. A command that returns its bare
``Signature.Output`` answers with the Output as JSON; a part bound to a command answers with the command's own
response, so each command returns ``fastworkflow.CommandResponse(response=<a sentence>, output=<its Output>)``: the sentence
is the answer, and the Output still feeds the cards and the ``from_command_output`` edges. Imported as
``from .._shared import answer, listed, more_rows, plural_verb``. They live here, not in a module of their own, so a
copy of some library commands that copies ``_shared/__init__.py`` has them.
"""
from typing import Iterable

import fastworkflow

from ...application.library import PAGE_SIZE


def plural_verb(number: int, one: str = "is", many: str = "are") -> str:
    """"is" for one, "are" for any other number."""
    return one if number == 1 else many


def listed(items: Iterable[str]) -> str:
    """Items in a sentence: "a", "a and b", "a, b and c"."""
    items = [str(item) for item in items]
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def more_rows(start: int | None, shown: int, total: int, *, name: str = "start") -> str:
    """The paging sentence of a page that leaves rows unread ("Rows 1-10 of 14; next page: start=10."), or ""."""
    first = start or 0
    after = first + shown
    if not shown or after >= total:
        return ""
    return f"Rows {first + 1}-{after} of {total}; next page: {name}={after}."


def answer(text: str, output, *, paging: str = "") -> fastworkflow.CommandResponse:
    """The command's response: *text* (and the paging sentence, on a line of its own), with its Output."""
    return fastworkflow.CommandResponse(response=f"{text}\n{paging}" if paging else text, output=output)


__all__ = ["PAGE_SIZE", "answer", "listed", "more_rows", "plural_verb"]
