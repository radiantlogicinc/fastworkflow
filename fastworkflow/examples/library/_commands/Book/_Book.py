from ...application.library import Book, Library
from .._shared.record_hooks import InLibraryHooks


class Context(InLibraryHooks):
    inherits = ["Record"]
    parents = ["Library"]

    #: get_state, from_state and state_version come from InLibraryHooks: they read the library's dict "books".
    _collection = "books"

    #: A book's identity in notes and records ("now in context 'Book' and b1"): its uid, which is unique; its title
    #: is not (bd fix-h89s).
    instance_label_attr = "uid"

    @classmethod
    def get_parent(cls, record: Book) -> Library:
        return record.library

    @classmethod
    def get_displayname(cls, record: Book) -> str:
        return f"Book: {record.title} ({record.uid})"
