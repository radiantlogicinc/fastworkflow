"""The library's workflow settings: the shapes of its record ids.

A book's uid is "b" and digits (b1), a member's "m" and digits (m2). With these patterns the framework finds the ids
anywhere in a message: "show b3, then open m2" names two records, so a split keeps each id with its own part.
"""
import re


class Context:
    # \b, not ^...$: each pattern is searched inside the user's message
    identifier_patterns = [
        re.compile(r"\bb[0-9]+\b"),   # a book's uid: b1
        re.compile(r"\bm[0-9]+\b"),   # a member's uid: m2
    ]
