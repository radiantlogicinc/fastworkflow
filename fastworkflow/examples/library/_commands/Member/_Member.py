from typing import Union

from ...application.library import Library, Member
from .._shared.record_hooks import InLibraryHooks


class Context(InLibraryHooks):
    inherits = ["Record"]
    #: Members nest: a junior card sits on a guardian's card, so a member's record sits in a Member or the Library.
    parents = ["Library", "Member"]

    #: get_state, from_state and state_version come from InLibraryHooks: they read the library's dict "members".
    _collection = "members"

    @classmethod
    def get_parent(cls, record: Member) -> Union[Member, Library]:
        return record.guardian or record.library   # the guardian's card, or the library for an adult's own card

    @classmethod
    def get_displayname(cls, record: Member) -> str:
        return f"Member: {record.name} ({record.uid})"
