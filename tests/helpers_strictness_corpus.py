"""The strictness corpus: request, command and values cases the argument checkers are compared on."""
from __future__ import annotations

import re
from fastworkflow.parameters.signatures import NOT_FOUND


ACCOUNTS = (re.compile(r"\bacct_\d+\b"),)

#: (id, command, request, the extractor's values). The values are what the extractor answers, on the
#: first call and on the retry alike, so a refused value stays refused.
CORPUS = [
    # accepted values (the checks pass them, perhaps respelled)
    ("title", "book_by_title", "who wrote Dune", {"title": "Dune"}),
    ("title-case", "book_loans", "who has Dune Messiah on loan", {"title": "dune messiah"}),
    ("person", "author_books", "What do you have by Frank Herbert?", {"author": "Frank Herbert"}),
    ("two-roles", "transfer_loan", "Move Ann Lee's loan to the Main branch", {"member": "Ann Lee", "branch": "Main"}),
    ("pronoun-one-subject", "author_books",
     "What do you have by Frank Herbert, and how many copies does it have?", {"author": "it"}),
    ("enum", "find_record", "is there a member named Lee", {"name": "Lee", "kind": "member"}),
    ("bools", "book_report", "summarise the loans and shelf for Dune", {"title": "Dune", "loans": True, "brief": False}),
    ("whole-identifier", "book_by_title", "who has acct_4421", {"title": "4421"}),
    ("optional-placeholder", "transfer_loan", "Move Ann Lee's loan to the Main branch",
     {"member": "Ann Lee", "branch": "Main", "note": "<entity_name>"}),
    # placeholders (test_argument_screens)
    ("braces", "author_books", "Which books did the author write?", {"author": "{AUTHOR_PLACEHOLDER}"}),
    ("angle", "author_books", "Which books did the author write?", {"author": "<entity_name>"}),
    ("name-number", "author_books", "Which books did the author write?", {"author": "NAME_1"}),
    ("unspecified", "author_books", "Which books did the author write?", {"author": "unspecified_right"}),
    ("invented-example", "author_books", "Which books did the author write?", {"author": "John Doe"}),
    # pronouns with no single subject
    ("that-one", "author_books", "Which books did the author of that one write?", {"author": "that one"}),
    ("it", "author_books", "Which books did the author of that one write?", {"author": "it"}),
    # vocabulary words
    ("own-name", "author_books", "Which books did the author write?", {"author": "author"}),
    ("field-name", "find_books", "Which titles by Asimov?", {"query": "title"}),
    ("command-word", "transfer_loan", "Move the loan to the Main branch", {"member": "loan", "branch": "Main"}),
    ("declared-choice", "transfer_loan", "Move Ann Lee's loan to the account branch",
     {"member": "Ann Lee", "branch": "account"}),
    ("kind-word", "find_books", "Which book by Asimov?", {"query": "book"}),
    # adversarial
    ("invented-subject", "author_books", "list the books by Ursula Le Guin", {"author": "Stephen King"}),
    ("not-in-request", "book_loans", "who has Foundation on loan", {"title": "Dune Messiah"}),
    ("deictic", "book_by_title", "who wrote this book", {"title": "this book"}),
    ("identifier-fragment", "book_by_title", "who has acct_4421 or acct_4422", {"title": "acct_44"}),
    ("role-conflict", "transfer_loan", "Move the loan of member Ann Lee to branch Ann Lee",
     {"member": "Ann Lee", "branch": "Ann Lee"}),
    ("role-conflict-unwritten", "transfer_loan", "Ann Lee has a loan at Ann Lee",
     {"member": "Ann Lee", "branch": "Ann Lee"}),
    ("not-an-enum-value", "find_record", "is there a member named Lee", {"name": "Lee", "kind": "author"}),
    ("not-given-text", "book_details", "give me the details of this book", {"title": NOT_FOUND}),
    ("unknown-marker", "book_details", "give me the details of this book", {"title": "<UNKNOWN>"}),
    ("missing-required", "author_books", "show every book by this author", {"author": ""}),
]
