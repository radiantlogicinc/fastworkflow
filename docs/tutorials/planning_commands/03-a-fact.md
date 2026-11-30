# 3. A fact passed on, and an answer written in code

**Goal:** "how many books by Jane Austen do you have?" answered by code, with no model writing
the answer. Page 1's phases passed nothing on; here the `find` phase runs the search and hands
on what it found, `find_book`'s `Output`, and `__result__` writes the answer from it.

## The planning command file

<!-- file: fastworkflow/examples/library/_commands/Library/count_books.py -->
```python
"""count_books: how many books match the words the request gives.

The find phase runs find_book and hands its Output on; __result__ writes the answer from
that Output's total.
"""
from pydantic import BaseModel, Field, model_validator

from fastworkflow.planning import count, run

from .find_book import Signature as FindBook
from .._shared.names import book_names, library_of, refuse_misspelt


class Signature:
    """Count the books whose title or author holds some words."""

    plain_utterances = [
        "how many books by Jane Austen do you have",
        "how many Herbert books are in the catalogue",
        "what is the number of titles that mention Dune",
        "count how many books we hold with Persuasion in the title",
        "total of books matching Austen",
        "how big is our Austen collection",
        "how many titles have Emma in them",
        "tell me the count of Herbert titles we carry",
    ]

    class Input(BaseModel):
        query: str = Field(description="words of the title or the author's name",
                           examples=["Austen", "Dune", "Herbert"],
                           json_schema_extra={"copied_from_command_text": True})

        @model_validator(mode="after")
        def a_known_book(self, info):
            # A misspelt name is offered back as the closest names to confirm (bd fix-wsnf, _shared/names.py).
            if (library := library_of(info)) is not None:
                refuse_misspelt(self.query, book_names(library), field="query", kind="book or author")
            return self


class PlanGenerator:
    def find(self, input) -> FindBook.Output:
        return [run("find_book", query=input.query)]

    def __result__(self, input, find):
        return f"{input.query} matches {count(find.total, 'book')}."
```

The `a_known_…` validator in this file offers the closest names when the one given is misspelt (`_commands/_shared/names.py`, shared by the library's commands that take a name; page 9 is about refusing). It is not part of this page's idea.

## Line by line

- **One phase**, `find`. Nothing passes from one phase to the next, or to the answer, but
  the workflow's position and the **facts**, so `find` says what it hands on.
- **`-> FindBook.Output`** (the return annotation) says it: the `Output` of the phase's
  `find_book` run, as it is. After the phase, code takes that run's `Output` and hands it on,
  with no model call. If the phase ends without a successful `find_book` run, the phase
  fails.
- **`from .find_book import Signature as FindBook`**: `FindBook` is `find_book`'s
  `Signature`, imported from the file beside this one. The reference is plain Python, so a
  command that is renamed or moved fails at the import, and your editor follows it to the
  command. A phase annotated with a command's `Output` must run that command: a phase whose
  steps never name `find_book` fails the load.
- **`def __result__(self, input, find)`** writes the call's result in code. A parameter named
  after a phase gets that phase's facts: here `find_book`'s `Output`, so `find.total` is its
  `total`. A misspelt name fails the load. It runs once, after the last phase.
- **It returns a `str`**, as an execution command's `__call__` returns a `str` when it has no
  `Output`: that text is the call's answer, as it is. When this command is the whole plan
  for a request, the user reads it as written: no model rewrites it. `__result__` can also
  return the command's `Output`, or both (page 11). Returning `None` instead leaves the answer
  to the agent, as with no `__result__`.
- **`count(find.total, 'book')`** writes "1 book" or "2 books" (page 7 has the other
  helpers).
- **`query`** describes what this command takes, in its own words. Here that happens to be
  what `find_book` takes too. Its `copied_from_command_text` option makes it words the command text
  writes (page 2).

A command without `__result__` has its answer written by its last phase's agent, as on
pages 1 and 2. When the facts a later phase or `__result__` needs come from more than one
command, page 10 shows how to hand them on.

## The same job as an execution command

No step of `count_books` needs the agent, so the job is shorter as an execution command
that calls the app (page 1, Which kind to write). A sketch, not a file of the sample:

```python
class ResponseGenerator:
    def __call__(self, workflow, command, input: Signature.Input) -> str:
        library: Library = workflow.record
        found = library.find_books(input.query)
        return f"{input.query} matches {count(len(found), 'book')}."
```

It answers the same, runs in assistant mode and through direct API and MCP calls too, and
needs none of the planning idioms. The sample keeps `count_books` as a planning command to
show a phase handing on a command's `Output`.

The template the planner reads for `count_books` (its steps with the query unknown):

<!-- template: count_books -->
```text
find_book query=<query>
```

## What the agent plans from

The agent's list of commands shows the phases' steps joined, every fact a placeholder named
by where it is read:

```text
find_book query=<query>
```

The preview adds a table of the phases and of what each hands on, and the answer
`__result__` writes with every fact a placeholder (`count` on a placeholder writes the plural,
since the number is not known yet):

```markdown
## Phases

| phase | output | runs | fans out |
|---|---|---|---|
| `find` | `Library/find_book`'s `Output` | always | no |

## Facts

What each phase's output holds, filled in code from the commands the phase ran.

### `find` -> `Library/find_book`'s `Output`

| fact | type | from |
|---|---|---|
| `book_uids` | `list[str]` | not filled from a command |
| `titles` | `list[str]` | not filled from a command |
| `total` | `int` | not filled from a command |

## Answer

Written by `__result__`: <query> matches <find.total> books.
```

The planning command's preview: its phases and its facts.

<!-- preview: count_books -->
```markdown
| phase | output | runs | fans out |
|---|---|---|---|
| `find` | `find_book`'s `Output` | always | no |
```

## At run time

For "how many Dune books do you have" (`query=Dune`):

```text
Phase find
  1. find_book query=Dune
  code runs: find_book query=Dune
  facts: Output(book_uids=['b1', 'b2'], titles=['Dune', 'Dune Messiah'], total=2)
answer written by __result__:
  Dune matches 2 books.
```

And for `query=Persuasion`:

```text
Phase find
  1. find_book query=Persuasion
  code runs: find_book query=Persuasion
  facts: Output(book_uids=['b4'], titles=['Persuasion'], total=1)
answer written by __result__:
  Persuasion matches 1 book.
```

Code ran `find_book`, handed its `Output` on, called `__result__` with it, and the text it
returned is the answer: no model wrote a word of it.

Page 1's overview could say its branches the same way: annotate its `branches` phase with
`ListBranches.Output`, imported from `list_branches.py`, and read it through a parameter
named `branches`.

Run offline, `find` hands its fact on and `__result__` writes the sentence from it:

<!-- dry-run: count_books {"query": "Dune"} -->
```text
Phase find
  1. find_book query=Dune
  code runs: find_book query=Dune
  facts: Output(book_uids=['b1', 'b2'], titles=['Dune', 'Dune Messiah'], total=2)
answer written by __result__:
  2 books match Dune.
```

## What you learned

A phase annotated with a command's `Output` hands that `Output` on, and whatever reads it
names the phase as a parameter. `__result__` returns the call's result in code, from the
input and the phases' facts; a `str` it returns is the answer, as written. A job that needs
no agent at all is shorter as an execution command.
