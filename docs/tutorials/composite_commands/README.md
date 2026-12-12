# Composite commands: a tutorial on the library example

fastWorkflow has one kind of command: a file in `_commands/` (or `_commands/<Context>/`) with a `Signature` and a
`ResponseGenerator`. A job that takes several steps in a known order (find a record, open it, read it, answer) is
written as one such command whose `ResponseGenerator` does the steps in plain Python. This page calls that a
**composite command**.

Every example here comes from, or runs on, the shipped library example (`fastworkflow examples fetch library`). Its
README lists the composite commands it ships: [fastworkflow/examples/library/README.md](../../../fastworkflow/examples/library/README.md).

## 1. Call the application directly

When your application has a rich object model, a composite reads and writes it directly. The library's
`Library/fine_review` picks the member by name, reads the overdue loans and fees, and adds a reminder note when the
request asks for one (`_commands/Library/fine_review.py`):

```python
@fastworkflow.writes   # it may add a reminder note to the member's record
class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        library: Library = workflow.record
        uid = the_one(library.find_members(input.member), lambda u: library.members[u].name, input.member)
        if uid is None:
            return answer(f"No member is named {input.member}.", Signature.Output(found=False, member=input.member))
        member = library.members[uid]
        overdue = library.overdue_loans_of_member(uid)
        owed = library.fees_owed(uid)
        reminded = bool(input.remind and owed)
        if reminded:
            member.notes.append(REMINDER)
        ...
```

Nothing here is special to fastWorkflow: it is code over the `Library` object. The command carries
`@fastworkflow.writes` because one branch changes data, and it answers with a sentence for a person plus its typed
`Output` (the helper `answer` in `_commands/_shared/__init__.py` builds the `CommandResponse`). A choice in the middle
of the job (should a reminder be added?) is an input: `remind` is a `bool` field marked
`classifier_decides`, so it is settled before the command runs.

## 2. Call sibling commands

When your commands are thin wrappers over an API, a composite calls its sibling commands with
`fastworkflow.call_response_generator`. This command, `Library/member_fees`, is not shipped; put it in
`_commands/Library/member_fees.py` of a copy of the library to try it:

```python
"""member_fees: what one member owes, read by calling the library's own commands."""
import fastworkflow
from fastworkflow import call_response_generator, preserve_record
from pydantic import BaseModel, Field

from ..Member.show_fines import ResponseGenerator as ShowFines
from .open_member import ResponseGenerator as OpenMember


class Signature:
    """Say what the member with a given uid owes in late fees."""

    class Input(BaseModel):
        member_uid: str = Field(description="the member's uid", examples=["m1", "m2"], pattern=r"^m[0-9]+$")

    plain_utterances = ["what does member m2 owe", "late fees of m1"]


class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        with preserve_record(workflow):    # open the member, read, and end back on the library
            opened = call_response_generator(OpenMember(), workflow, command, {"member_uid": input.member_uid})
            if not opened.success:         # a refusal while open_member runs is a failed output
                raise fastworkflow.Refused(opened.command_response.response)
            fines = call_response_generator(ShowFines(), workflow, command)
        return fastworkflow.CommandResponse(response=fines.command_response.response,
                                            output=fines.command_response.output)
```

- **Name a sibling by its `ResponseGenerator` class**, imported from its command file with a relative import
  (`.open_member` in the same folder, `..Member.show_fines` in another context). There is no lookup by a string name.
- **The values are a `dict`, and they are validated** by the sibling's `Input`: its field types, `Field(pattern=...)`
  and its validators, which may rewrite a value. The sibling receives the validated `Input`, with its defaults. A
  refusal raises `fastworkflow.Refused` with the validator's message and the field it names; not caught, it is the
  composite's own failed answer. A key that is no field of the `Input` raises `TypeError`. A sibling with no `Input`
  takes no values (`None`, the default).
- **Pass `command` through unchanged.** It is the request text the composite received, and the sibling's validators
  read it as `command_text`. Do not replace it, and do not add values to it to get past a check.
- **Values from code are not checked against the request.** The checks that catch a model inventing a value (a field
  marked `copied_from_command_text` or `record_named_in_command_text` must be written in the request, and the
  pronoun and placeholder screens) do not run on these values, so a uid the composite read from an earlier sibling's
  output passes. A sibling's own validator that compares a value with `command_text` can tell: the validation context
  carries `given_by_code` (`info.context.get("given_by_code")` is `True` here and `False` on every other path).
- **A refusal while the sibling runs is a failed output, not an exception.** Check `.success` before using the
  result: above, an unknown uid makes `open_member` raise `Refused` as it runs, and `member_fees` passes the message on.
  Any other exception propagates.
- **The sibling runs on the record a dispatch of it would pick at that moment.** After `open_member` opened the member,
  `show_fines` (a `Member` command) runs on that member; a `Library` command would run on the library. Inside the
  composite, `workflow.record` still reads the record the composite was invoked on.

## 3. Where the session ends

A sibling that moves the session (`open_member` opens a member) leaves it moved. Choose one of two endings:

- End where you started: put the calls in `with preserve_record(workflow):`, as `member_fees` does. It puts the record
  back when the block ends, also on an exception, and the composite declares no move.
- End on the record: declare the move on the composite, as the library's `Library/book_by_title` does
  (`@fastworkflow.descends_to("Book")`), so the book's own commands act on it next.

A composite that moves the session without either fails as any command does that makes an undeclared move.

## 4. Marks: changing data and approval

A composite carries the marks of what it calls. Calling a `@fastworkflow.writes` sibling needs `@fastworkflow.writes`
on the composite; calling a sibling marked `@fastworkflow.user_approval_for_execution` needs that mark on the composite
at the same level or a stricter one (`REQUIRED_ALWAYS` is stricter than `REQUIRED_UNTIL_DELEGATED`). Each mark is
checked on its own, against the outermost command the framework dispatched (when A calls B and B calls C, C is
checked against A), and a call that breaks the rule raises `RuntimeError` naming both commands. The check runs when
the call is made, so a test must cover every branch that writes.

`Record/add_note` is `@writes`, so this composite is too:

```python
"""remind_member: put a reminder note on one member's record."""
import fastworkflow
from fastworkflow import call_response_generator, preserve_record
from pydantic import BaseModel, Field

from ..Record.add_note import ResponseGenerator as AddNote
from .open_member import ResponseGenerator as OpenMember


class Signature:
    """Put a reminder about late fees on a member's record."""

    class Input(BaseModel):
        member_uid: str = Field(description="the member's uid", examples=["m1", "m2"], pattern=r"^m[0-9]+$")

    plain_utterances = ["remind member m2 about their fees"]


@fastworkflow.writes   # add_note is @writes, so the command that calls it must be too
class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str,
                 input: Signature.Input) -> fastworkflow.CommandResponse:
        with preserve_record(workflow):
            opened = call_response_generator(OpenMember(), workflow, command, {"member_uid": input.member_uid})
            if not opened.success:   # open_member refused while it ran (an unknown uid)
                raise fastworkflow.Refused(opened.command_response.response)
            added = call_response_generator(AddNote(), workflow, command,
                                             {"text": "reminded about unpaid late fees"})
        return added.command_response
```

Without the mark, the call to `AddNote` raises `RuntimeError`. Check `opened.success` before going on: for an unknown
uid (`m99`) `open_member` refuses while it runs and returns a failed output, the session stays on the Library, and
without the check `add_note` would run on the Library itself and raise `AttributeError`. With it the composite fails
with `no member has the uid m99; find_member lists the uids`.

## 5. One command to the runtime

The siblings a composite calls are not gated, reviewed, policy-checked or traced on their own. The composite is one
command: its own `fw.command` span (which counts the sibling calls as one aggregate, `sibling_calls`, span contract
70), its own parameter checks, its own approval and its own review line. The agent's
policy table governs that outer command only; a composite that calls application methods directly never reaches the
table for those calls either. Put a rule that must hold inside a composite in the composite's own code.

## 6. Its response is the answer

When a part of a request is bound to one command and its values are settled before the run (named by the user, picked
at a question, or shown in the review and accepted), the command runs with those values and its own response is the
part's answer, with no model call. The agent takes over only when a required value is missing, the command fails or
refuses, or there is no path to its context. So write the response for the person who reads it: a sentence that names
what was found, with the typed `Output` beside it for cards and for `from_command_output` edges.

## 7. Helpers

Helper modules (a paging helper, shared wording, a shared `Input` base) live in `_commands/_shared/` and are imported
as `from ._shared.x import Y` from a root command and `from .._shared.x import Y` from a context folder. The answer
helpers `fastworkflow.count`, `fastworkflow.count_and_names_read` and `fastworkflow.bulleted_answer` are public.
There is no framework paging helper: a list that spans pages is read by a small loop in your own code.
