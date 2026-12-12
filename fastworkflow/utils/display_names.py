"""A command's or a field's name as a PERSON reads it (bd fix-dxhw).

ONE function, ``display_name``, for every text a person reads that names a command or a field: the parameter question,
the which-command question, the review's step lines. A name an agent, a model or a client reads stays the raw name (the
agent wording, every model prompt, training rows, artifacts and payload data, the reply-hint syntax, no-agent answer
text), so nothing here is read by those.

The rule: the author's title, when there is one, as written; else the leaf (the part after the last ``/``) with
underscores, hyphens and camel-case humps as word breaks, each word lower case except an acronym of ``ACRONYMS`` (the map
the chat page's ``TM_ACRONYMS`` holds too; a test pins that the two agree) and a word the name writes all in capitals
(``getSKU`` is ``get SKU``); the context in parentheses only when the leaf is shared by another name of the listing
being shown (*shared_leaves*). Where a person may need to TYPE the name (a review line, the which-command list, "Did
you mean", a parameter question's task), the raw name follows in parentheses, by one rule (``with_raw``): it is left out
exactly when it is identical to the text shown (compared exactly, so a difference in case keeps it). Pure code, no import
of the rest of the package.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Optional

#: Words a name writes in lower case that a person reads in capitals. The chat page's ``TM_ACRONYMS``
#: (``run_chatbot/static/src/252-chat-schemas.js``) is the same map (``tests/test_display_names.py`` pins it).
ACRONYMS = {
    "id": "ID", "ids": "IDs", "uid": "UID", "uids": "UIDs", "url": "URL", "urls": "URLs",
    "uri": "URI", "api": "API", "utc": "UTC", "ip": "IP", "json": "JSON", "sql": "SQL",
    "html": "HTML", "sku": "SKU",
}

#: A word of a name: a run of capitals before a capitalised word (``SKU`` in ``SKUList``), a capitalised or lower-case
#: word, a run of capitals, or a run of digits; digits that follow letters stay with them (``address1`` is one word, so
#: the shown name keys to the field's own name, ``rules.member_key``).
_WORD = re.compile(r"[A-Z]+[0-9]*(?=[A-Z][a-z])|[A-Z]?[a-z]+[0-9]*|[A-Z]+[0-9]*|[0-9]+|[^\W\d_]+")


def _leaf(name: str) -> str:
    return str(name).rpartition("/")[2]


def _word(word: str) -> str:
    lower = word.lower()
    if lower in ACRONYMS:
        return ACRONYMS[lower]
    if len(word) > 1 and word.isupper():
        return word                 # written in capitals by the name itself: an acronym the map does not hold
    return lower


def words_of(name: str) -> list[str]:
    """The words of *name*'s leaf as a person reads them (``member_uid`` is ``member UID``, ``getSKUList`` is
    ``get SKU list``)."""
    return [_word(word) for piece in re.split(r"[\s_\-]+", _leaf(name)) if piece for word in _WORD.findall(piece)]


def display_name(qualified: str, *, title: Optional[str] = None, shared_leaves: Iterable[str] = ()) -> str:
    """*qualified* (``Context/leaf``, or a bare name) as a person reads it (the module docstring is the rule). *title*:
    the author's title (a field's ``Field(title=...)``), which wins as written. *shared_leaves*: the leaves two or more
    names of the listing being shown share; a name whose leaf is one of them gets its context in parentheses."""
    if title and str(title).strip():
        return str(title).strip()
    text = " ".join(words_of(qualified)) or _leaf(qualified)
    context = str(qualified).rpartition("/")[0]
    if context and _leaf(qualified) in set(shared_leaves):
        text = f"{text} ({context})"
    return text


def with_raw(name: str, shown: Optional[str] = None) -> str:
    """*shown* (default ``display_name(name)``) with the raw *name*, the one a person types, beside it in parentheses
    (``open book (Library/open_book)``), or *shown* alone when it is identical to *name* (``list``, not ``list (list)``).
    The comparison is exact: ``List`` shown for ``list`` keeps the raw name. The chat page's ``tmWithRawName`` is the
    same rule."""
    text = display_name(str(name)) if shown is None else str(shown)
    return f"{text}{raw_suffix(name, text)}"


def raw_suffix(name: str, shown: str) -> str:
    """`` (name)``, the raw name a person types in parentheses after the *shown* text, or "" when *shown* is identical
    to *name* (exact comparison). The one rule ``with_raw`` applies, for a text that puts something between the two
    (the quoted name of "Did you mean the command 'X' (raw)?")."""
    return "" if str(shown) == str(name) else f" ({name})"


def shared_leaves(names: Iterable[str]) -> frozenset[str]:
    """The leaves that two or more of *names* (qualified names of one listing) share."""
    counts = Counter(_leaf(name) for name in dict.fromkeys(str(name) for name in names))
    return frozenset(leaf for leaf, count in counts.items() if count > 1)


def capitalised(text: str) -> str:
    """*text* with its first letter in capitals (the start of a line), the rest as written."""
    return text[:1].upper() + text[1:] if text else text
