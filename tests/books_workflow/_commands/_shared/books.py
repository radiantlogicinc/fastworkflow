"""books: what the book commands share: find the books a query matches, and open the one the request names.

``found`` runs find_book; ``named_book`` opens, with show_book, the book whose title is the request's title (case
ignored), or the only book found when there is one; None when no book matches. Both call the sibling commands with
``fastworkflow.call_response_generator``, forwarding the command's own text.
"""
from typing import Optional

from fastworkflow import call_response_generator

from ..find_book import ResponseGenerator as FindBook
from ..find_book import Signature as FindBookSignature
from ..show_book import ResponseGenerator as ShowBook
from ..show_book import Signature as ShowBookSignature


def found(workflow, command: str, query: str) -> FindBookSignature.Output:
    """What find_book lists for *query*."""
    return call_response_generator(FindBook(), workflow, command, {"query": query}).command_response.output


def named_book(workflow, command: str, title: str,
               books: Optional[FindBookSignature.Output] = None) -> Optional[ShowBookSignature.Output]:
    """The book whose title is *title*, opened; the only book found when it is the only one; None otherwise."""
    books = books if books is not None else found(workflow, command, title)
    exact = [uid for uid, name in zip(books.book_uids, books.titles) if name.casefold() == title.strip().casefold()]
    uids = exact or (books.book_uids if len(books.book_uids) == 1 else [])
    if not uids:
        return None
    shown = call_response_generator(ShowBook(), workflow, command, {"book_uid": uids[0]})
    return shown.command_response.output if shown.success else None


def described(book: ShowBookSignature.Output) -> str:
    """One sentence: the book's author and copies."""
    return f"{book.title} is by {book.author}; the library owns {book.copies} copies."
