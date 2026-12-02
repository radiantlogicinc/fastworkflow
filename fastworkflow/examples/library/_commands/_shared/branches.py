"""The one check of a branch name, shared by the Library commands that take one.

Imported as `from .._shared.branches import branch_name`. The branches are the application's (`HOURS`), so a branch
added there is accepted here with no other change.
"""
import fastworkflow

from ...application.library import HOURS

#: Words that name every branch, not one: the whole library.
EVERY_BRANCH = {"all", "all branches", "every branch", "each branch", "any branch", "the library",
                "the whole library", "library", "overall"}


def branch_name(value: str, *, field: str = "branch") -> str:
    """*value* as the branch's own spelling, "" for a word that means every branch (and for no value), or a refusal
    naming the branches: a name that is no branch never counts nothing silently. A misspelt branch is refused on
    *field* (the commands' field is ``branch``) with the closest branches as data too (``suggestions``), so a review or
    a client offers them to pick, as a misspelt member or book is (``names.refuse_misspelt``); a value close to no
    branch stays the plain ``ValueError`` it was (in a ``@field_validator`` that is a refusal of its field)."""
    text = (value or "").strip()
    if not text or text.casefold() in EVERY_BRANCH:
        return ""
    for name in HOURS:
        if text.casefold() == name.casefold():
            return name
    from .names import closest

    near = closest(text, HOURS)
    hint = f"did you mean {' or '.join(near)}? " if near else ""
    message = (f"branch is {value!r}, which is not a branch of the library; {hint}"
               f"the branches are {', '.join(HOURS)}, or leave it empty for every branch")
    if near:
        raise fastworkflow.Refused(message, field=field, suggestions=near)
    raise ValueError(message)
