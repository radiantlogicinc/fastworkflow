"""The one check of a branch name, shared by the Library commands that take one.

Imported as `from .._shared.branches import branch_name`. The branches are the application's (`HOURS`), so a branch
added there is accepted here with no other change.
"""
from ...application.library import HOURS

#: Words that name every branch, not one: the whole library.
EVERY_BRANCH = {"all", "all branches", "every branch", "each branch", "any branch", "the library",
                "the whole library", "library", "overall"}


def branch_name(value: str) -> str:
    """*value* as the branch's own spelling, "" for a word that means every branch (and for no value), or ValueError
    naming the branches: a name that is no branch never counts nothing silently."""
    text = (value or "").strip()
    if not text or text.casefold() in EVERY_BRANCH:
        return ""
    for name in HOURS:
        if text.casefold() == name.casefold():
            return name
    from .names import closest

    near = closest(text, HOURS)
    hint = f"did you mean {' or '.join(near)}? " if near else ""
    raise ValueError(f"branch is {value!r}, which is not a branch of the library; {hint}"
                     f"the branches are {', '.join(HOURS)}, or leave it empty for every branch")
