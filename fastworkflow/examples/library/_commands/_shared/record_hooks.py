"""The snapshot hooks a record inside the library shares: written once, inherited by Book and Member.

Each of ``_commands/Book/_Book.py`` and ``_commands/Member/_Member.py`` writes ``class Context(InLibraryHooks)``
and names the library's dict that holds its records in ``_collection``. A class that needs something different
writes that one method itself. Each still writes its own ``get_parent``, and ``inherits`` and ``parents``, which are
never inherited: Member's ``get_parent`` differs, because a junior card sits on a guardian's card.

Imported as ``from .._shared.record_hooks import InLibraryHooks``; this package is never read as commands.
"""
from typing import Any

import fastworkflow

from ...application.library import Library


class InLibraryHooks:
    """The hooks of a record that lives inside the library: a book or a member."""

    state_version = 1

    #: The library's dict that holds these records, by uid: "books" or "members". A helper: it starts with _.
    _collection = ""

    @classmethod
    def get_state(cls, record) -> dict[str, Any]:
        """A record is only ever reached through its library, so the snapshot is the library plus the record's uid."""
        return {"library": record.library.to_state_dict(), "uid": record.uid}

    @classmethod
    def from_state(cls, state: dict[str, Any], workflow: fastworkflow.Workflow, *, state_version: int):
        if state_version != cls.state_version:
            raise fastworkflow.UnsupportedStateVersion(state_version)
        library = Library.from_state_dict(state["library"])
        return getattr(library, cls._collection)[state["uid"]]
