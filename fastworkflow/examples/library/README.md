# library: a sample workflow of execution commands

A small library (two branches, four books, three members and their loans). Every command is an execution command
(`Signature` plus `ResponseGenerator`); the composite ones (`count_books`, `member_report`, `fine_review` and the
others in the table below) read and write the application's own objects directly, as a domain-rich application does. The
tutorial [docs/tutorials/composite_commands](../../../docs/tutorials/composite_commands/README.md) is built on this
workflow, and also shows a composite that calls the library's own commands (`fastworkflow.call_response_generator`).

## Layout

```
library/
  startup_action.json            # runs the startup command
  application/library.py         # the in-memory library the commands read
  _commands/
    startup.py                   # makes a Library the root object
    library_hours.py             # global: found from every context
    fine_rate.py                 # global: the late fee per day (the older generate_utterances form)
    _workflow.py                 # the workflow's settings: identifier_patterns for book and member uids
    _shared/                     # helpers the commands share; never commands
      wording.py  branches.py    # answer wording; the one check of a branch name
      names.py    fines.py       # the check of a misspelt name; the late-fee status (an Enum), Owed and money wording
      record_hooks.py            # InLibraryHooks: the snapshot hooks Book and Member inherit
      book_search.py             # BookWords, Shelf, shelf_of: the input first_on_shelf and branch_books share
    Library/                     # the library, the root object
      _Library.py                # the context's class
      list_branches.py  count_overdue.py  loans_by_branch.py  find_book.py  open_book.py
      find_member.py    open_member.py
      overdue_summary.py  note_member.py  count_books.py  book_by_title.py
      member_report.py    author_books.py find_record.py  book_loans.py   branch_books.py
      search_notes.py     fine_review.py  first_on_shelf.py
    Book/                        # one book; inherits Record, its parent is the library
      _Book.py  show_book.py  list_loans.py  loan_report.py  shelf_report.py  report_damage.py
    Member/                      # one member; inherits Record; its parent is the library, or a guardian's card
      _Member.py  show_member.py  list_member_loans.py  show_fines.py  waive_fine.py
    Record/                      # a base of Book and Member; never an object
      _Record.py  show_notes.py  add_note.py
```

Every command answers a person with a sentence of its own and carries its `Signature.Output` for the cards and the
`from_command_output` edges: it returns `fastworkflow.CommandResponse(response=<the sentence>, output=<its Output>)`
through the helper `answer` of `_commands/_shared/__init__.py`. `startup` has no `Output` and returns text. A part of
a request bound to one of these commands answers with that sentence, with no model call.
Five commands change the library, and each says so with `@fastworkflow.writes`: `Record/add_note`,
`Book/report_damage`, `Member/waive_fine`, `Library/note_member` and `Library/fine_review` (which adds a reminder
note only when asked). `Member/waive_fine` also carries `@fastworkflow.user_approval_for_execution`: the user says yes
before every run. `Library/book_by_title` ends on the book it found (`@fastworkflow.descends_to("Book")`), so the
book's own commands act on it next; every other composite ends where it started.

Late fees: an overdue loan costs $0.25 a day, counted up to a fixed "today" (`FINE_PER_DAY` and `TODAY` in
`application/library.py`), and a waived fee costs nothing.

| composite command | what it answers |
|---|---|
| `Library/overdue_summary` | the branches, and the overdue loans of each or of the one named (an optional input checked by a field validator) |
| `Library/note_member` | adds a note to a named member's record (`copied_from_command_text` on a name and on free text) |
| `Library/count_books` | how many books match some words, naming them |
| `Library/book_by_title` | a book picked by its title: author, branch, copies; a typed `Output`; ends on the book |
| `Library/member_report` | a member's loans with due dates and the notes on the record when asked; refusing a request about everyone |
| `Library/author_books` | each book by an author with its copies (`table` columns in the `Output`) |
| `Library/find_record` | whether a book or a member goes by a name (a `Literal` choice of kind) |
| `Book/shelf_report` | where the open book is held, its copies and borrowers |
| `Library/book_loans` | who has a book on loan, given its title, with due dates |
| `Book/loan_report` | a command of a context: who has the open book and until when |
| `Library/fine_review` | a member's late fees; a reminder note when the request asks (`remind`, `classifier_decides`); `record_named_in_command_text` with `classifier_confirms` |
| `Library/first_on_shelf` | the first matching book with a copy on the shelf |
| `Library/branch_books` | which matching books (or all, with no words) a branch holds; a `Literal` branch |

The execution commands added for the design idioms pages, each the shipped example of what it shows:

| execution command | what it shows |
|---|---|
| `Member/show_fines` | `ui` display hints on an `Output`: `hero`, `format` currency / percent / code / badge, `tones`, `currency`, `hidden`, a `table` with a currency column, and an `Enum` field |
| `Member/waive_fine` | `@user_approval_for_execution` with `approval_template`; `classifier_confirms` with `meanings` and `words`; `classifier_confirms_given` |
| `Book/report_damage` | `ui` widgets on an `Input`: `textarea` and `radio`; `classifier_decides` |
| `Library/search_notes` | `command_text_after_command_name`; `examples_by`; `classifier_confirms` `words` |
| `fine_rate` | the older `template_utterances` and `generate_utterances` members of `Signature` |

The other design idioms, each in the files named:

| idiom | where |
|---|---|
| a validator that corrects a value by assigning it (and refuses one field, or the whole call) | `Member/waive_fine.py`, `an_overdue_title` |
| `identifier_patterns` in the workflow's settings | `_commands/_workflow.py` |
| nested records: a context listed in its own `parents` | `Member/_Member.py` (a junior card sits on a guardian's card: Mia Chen's on Raj Patel's) |
| context hooks inherited from a base in `_commands/_shared/` | `_shared/record_hooks.py`, inherited by `Book/_Book.py` and `Member/_Member.py` |
| a subclassed `Output` | `Member/show_fines.py` and `Member/waive_fine.py` write `class Output(Owed)` (`_shared/fines.py`) |
| an execution command's `CommandResponse` with `artifacts` | `Book/report_damage.py` (its own sentence, the `Output`, and a `damage_report` for the client) |
| a shared `Input` base in `_commands/_shared/` | `Library/first_on_shelf.py` and `Library/branch_books.py` write `class Input(BookWords)` (`_shared/book_search.py`); branch_books makes the words optional |
| picking one record from a search by its name | `_shared/names.py`, `the_one` |

Several of these cover similar requests, because each one teaches one idea. A real workflow
would keep the most general of them.

## Running it

```sh
fastworkflow examples fetch library
fastworkflow train ./examples/library
fastworkflow run_cli ./examples/library
```

Then try "who wrote Dune?", "which branch holds it?", "who has this book?", "go back", "what
has Raj Patel borrowed, and any notes on his record?" and "who has borrowed Emma?".
Agent mode is the default; `--assistant` runs the deterministic path, where a command named or matched runs with
its values asked for when one is missing.
