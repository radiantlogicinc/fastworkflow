# library: the sample workflow of the planning-command tutorial

A small library (two branches, four books, three members and their loans) whose commands are
the worked examples of [docs/tutorials/planning_commands](../../../docs/tutorials/planning_commands/README.md).

> **Status.** Written for the release that implements the unified command architecture,
> sixth amendment included: planning commands in `_commands/`, `from_command_output`, `__result__`, field
> options such as `copied_from_command_text` on any command's `Input` fields, nested planning commands,
> scoped lookup, commands that return their `Output`, facts typed by the commands that
> produce them, steps written with helpers, and `run(..., named=...)` reading the listing wherever the
> call read it. It does not load on earlier releases, which have no `fastworkflow.planning`
> and no `from_command_output` key.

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
      book_search.py             # BookSearch, BookWords, Shelf: the phase and input first_on_shelf and branch_books share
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

In each context folder, a file with a `ResponseGenerator` is an execution command and a file
with a `PlanGenerator` is a planning command. Every execution command returns its
`Signature.Output`, except `startup`, which has none and returns text, and `Book/report_damage`, which returns a
`CommandResponse` carrying its `Output`.
Three commands change the library, and each says so with `@fastworkflow.writes`: `Record/add_note`,
`Book/report_damage` and `Member/waive_fine`. Inside a planning command's phase such a command runs only when a
step of that phase names it, so `note_member` adds its note and a read-only planning command such as
`author_books` never does. `Member/waive_fine` also carries `@fastworkflow.user_approval_for_execution`: the user
says yes before every run.

Late fees: an overdue loan costs $0.25 a day, counted up to a fixed "today" (`FINE_PER_DAY` and `TODAY` in
`application/library.py`), and a waived fee costs nothing.

| planning command | tutorial page | what it shows |
|---|---|---|
| `Library/overdue_summary` | 1 | two phases, an optional input, a fan-out over names that are not records (`bind=False`), an answer `__result__` writes (page 1 shows the tutorial workflow's earlier form, whose last step the agent words) |
| `Library/note_member` | 2 | inputs, `copied_from_command_text` on a name and on free text, `run(named=...)`, a call with one phase |
| `Library/count_books` | 3 | a phase that hands on a command's `Output`, an answer `__result__` writes |
| `Library/book_by_title` | 4, 11 | skipping, `run(named=...)` from an earlier phase's listing, a `_` helper, a typed `Output` that `__result__` returns with the answer |
| `Library/member_report` | 6, 9 | `__phases__`, `run(..., all_pages=True)`, refusing a call |
| `Library/author_books` | 8 | a fan-out, bound to the records it opens |
| `Library/find_record` | 10 | a union of `Output`s: whichever search ran |
| `Book/shelf_report` | 10 | a facts model with one field per command |
| `Library/book_loans` | 12 | calling a planning command as a step |
| `Book/loan_report` | 14 | a planning command of a context |
| `Library/fine_review` | - | `@phase(optional=True)`, `when()`, `do_not_run()`, `ANSWER_BY_MODEL`, `record_named_in_command_text` with `classifier_confirms` |
| `Library/first_on_shelf` | - | a fan-out that stops early (`@phase(until=...)`) |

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
| shared phases: a `PlanGenerator` that subclasses a base in `_commands/_shared/` | `Library/first_on_shelf.py` and `Library/branch_books.py` subclass `BookSearch` (`_shared/book_search.py`) |
| a `@phase` option written as a function of `input` | `Library/branch_books.py`: `noun=lambda input: f"books matching {input.query}"` |

Several of these cover similar requests, because each one teaches one idea. A real workflow
would keep the most general of them. Most of them also need no agent once their arguments
are known: code runs every step and `__result__` writes the answer. In a real workflow such
a job is shorter as an execution command; a planning command is for a job the agent should
run, judge or recover part of (page 1 of the tutorial).

## Running it

```sh
fastworkflow examples fetch library
fastworkflow train ./examples/library
fastworkflow run_cli ./examples/library
```

Then try "who wrote Dune?", "which branch holds it?", "who has this book?", "go back", "what
has Raj Patel borrowed, and any notes on his record?" and "who has borrowed Emma?".
Planning commands run in agent mode, the default; `--assistant` runs execution commands only.

The planner plans every request, and sees each planning command with its template: it calls
the command for a request the command covers, calls it with other steps for one it covers in
part, or adapts its steps. `JEV_API_KEY`, in `fastworkflow.passwords.env`, is optional: with
it, the Jev decision model tells the planner which planning command fits first, and sends the
request and the planning commands' descriptions to TypeSafe.

The preview of these planning commands, which shows the template the planner sees for each one,
comes with a later release. `fastworkflow command preview` still reads planning commands from
`_skills/`, and this library has none.
