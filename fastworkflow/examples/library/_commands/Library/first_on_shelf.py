"""first_on_shelf: the first book matching some words that has a copy on the shelf now.

find lists the matching books (a phase shared with branch_books through BookSearch, _shared/book_search.py); shelf
opens each one and shows it, once per book (a fan-out), and stops as soon as one has a copy that is not on loan
(`until=`), so the books after it are never opened; __result__ names that book, or says every copy is out.
"""
from fastworkflow.planning import count, phase, run

from .._shared.book_search import BookSearch, BookWords, Shelf
from .._shared.wording import copies


class Signature:
    """Name a book matching some words that has a copy on the shelf now, opening the books one by one."""

    plain_utterances = [
        "is any Austen book on the shelf right now",
        "can I borrow something by Frank Herbert today",
        "find me a Herbert title that isn't all checked out",
        "which Austen novel could I take home now",
        "is there a copy of Dune I could borrow right away",
        "anything by Jane Austen I can borrow today",
        "get me any Dune book with a free copy",
        "do you have an available copy of something by Herbert",
    ]

    class Input(BookWords):   # query and its name check come from BookWords (_shared/book_search.py)
        pass


class PlanGenerator(BookSearch):   # the phase find comes from BookSearch (_shared/book_search.py)
    def __phases__(self, input):    # required: it adds a phase to the base's
        return [self.find, self.shelf]

    # once per book found, stopping after the first with a copy on the shelf: shelf is the books' facts so far
    @phase(over="find.book_uids", noun="books", until=lambda shelf: any(book.on_shelf > 0 for book in shelf))
    def shelf(self, uid) -> Shelf:
        return [run("open_book", book_uid=uid), run("show_book")]

    def __result__(self, input, shelf):
        if not shelf:
            return f"No book matches {input.query}."
        free = next((book for book in shelf if book.on_shelf > 0), None)
        if free is None:
            return f"Every copy of the {count(len(shelf), 'book')} matching {input.query} is on loan."
        return (f"{free.shown.title} by {free.shown.author} has {copies(free.on_shelf)} on the shelf "
                f"at {free.shown.branch}.")
