"""The one check of a member name, book title or author, or branch name a request gives (bd fix-wsnf).

A value that some name holds stands as written: a fragment ("Lee", "Dune") is a search, not a misspelling. A value no
name holds is checked against the library's names with ``DatabaseValidator.fuzzy_match`` (whole names, and each word of
them, so "Hebert" finds Frank Herbert): when it is close to some, the call is refused with those names to choose from,
so the user (or the agent) confirms one instead of the library silently counting or finding nothing. Nothing is ever
replaced without that confirmation. A value close to no name stands, and finds nothing.

Validators call it from a ``@model_validator(mode="after")`` with ``info``; with no workflow in the validation context
(an ``Input`` built by code alone) nothing is checked.
"""
from __future__ import annotations

from typing import Any, Iterable, Optional

import fastworkflow
from fastworkflow.parameters.signatures import DatabaseValidator

from ...application.library import HOURS, Library

#: The most names a refusal offers.
MAX_OFFERED = 3
#: How far off (edits / length) a name may be to be offered: two edits in a short name, a few in a long one.
SUGGEST_WITHIN = 0.34


def library_of(info: Any) -> Optional["Library"]:
    """The library the call runs on, or None while a template renders (no workflow)."""
    workflow = (getattr(info, "context", None) or {}).get("workflow")
    root = getattr(workflow, "root", None) if workflow is not None else None
    # Read by what it holds, not its class: a copy of the workflow imports its own Library module.
    return root if all(hasattr(root, name) for name in ("members", "books", "branches")) else None


def member_names(library: Library) -> list[str]:
    return [member.name for member in library.members.values()]


def book_names(library: Library) -> list[str]:
    """Every title and every author, each once."""
    return list(dict.fromkeys([*(book.title for book in library.books.values()),
                               *(book.author for book in library.books.values())]))


def branch_names() -> list[str]:
    return list(HOURS)


def closest(value: str, names: Iterable[str]) -> list[str]:
    """The names *value* is close to (nearest first, at most ``MAX_OFFERED``), [] when a name holds it or none is close."""
    text = (value or "").strip()
    names = [name for name in names if name]
    if not text or not names:
        return []
    folded = text.casefold()
    if any(folded in name.casefold() for name in names):
        return []
    # Whole names and their words: a misspelt surname finds the person.
    owners: dict[str, list[str]] = {}
    for name in names:
        owners.setdefault(name, []).append(name)
        for word in name.split():
            if len(word) >= 3:
                owners.setdefault(word, []).append(name)
    # Tight bounds: a real misspelling is a couple of edits off; the loose final stage would offer unrelated names
    # ("the answer" -> Jane Austen), and an offered name refuses the value.
    matched, corrected, suggestions = DatabaseValidator.fuzzy_match(
        text, list(owners), threshold=0.9, suggest_threshold=SUGGEST_WITHIN)
    found = ([corrected] if matched and corrected else []) + list(suggestions or [])
    offered: list[str] = []
    for key in found:
        for name in owners.get(key, []):
            if name not in offered:
                offered.append(name)
    return offered[:MAX_OFFERED]


def refuse_misspelt(value: str, names: Iterable[str], *, field: str, kind: str) -> None:
    """Raise ``fastworkflow.Refused`` on *field* naming the closest names when *value* is a misspelling of some."""
    offered = closest(value, names)
    if offered:
        raise fastworkflow.Refused(
            # No closing full stop: the question built around a refusal adds its own (parameters.ask).
            f"no {kind} matches '{value.strip()}' (did you mean {_either(offered)}?)",
            # the same names as data: a review or a client offers them to pick (bd fix-bu7d)
            field=field, suggestions=offered)


def the_one(uids: Iterable[str], name_of: Any, wanted: str) -> Optional[str]:
    """The uid among *uids* whose name is *wanted* (case and spacing ignored), else the only uid, else None.

    How a command picks one record from a search: "Dune" finds Dune and Dune Messiah and picks Dune, "Patel" finds only
    Raj Patel, and "Austen", which finds two books and names neither, picks none. *name_of* maps a uid to its name."""
    uids = list(uids)
    plain = " ".join((wanted or "").split()).casefold()
    exact = [uid for uid in uids if " ".join(str(name_of(uid)).split()).casefold() == plain]
    if len(exact) == 1:
        return exact[0]
    return uids[0] if len(uids) == 1 else None


def _either(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + f" or {names[-1]}"
