---
name: author-composite-commands
description: >-
  Write a fastWorkflow command that does a job of several steps (a composite execution command): one
  `_commands/<name>.py` or `_commands/<Context>/<name>.py` file whose `ResponseGenerator` runs the steps in plain
  Python, calling the application directly or other commands of the workflow with
  `fastworkflow.call_response_generator` and `fastworkflow.preserve_record`. Covers when to call the application and
  when to call sibling commands, naming a sibling by its imported `ResponseGenerator`, passing the outer command text
  through, dict values validated by the sibling's `Input` (`fastworkflow.Refused`, `TypeError`, `given_by_code`),
  checking `output.success`, which record a sibling runs on, `preserve_record` versus `@descends_to`, the per-mark
  guard (`@writes`, approval at the same level or stricter, checked against the outermost command), what covers the
  siblings (one span, the outer approval and policy check), helpers in `_commands/_shared/`, a response written for a
  person. Use when a request needs several commands' work as one job, or when reviewing such a command.
---

# Authoring composite execution commands

fastWorkflow has one kind of command: a `Signature` and a `ResponseGenerator` whose `__call__` runs your code. A job
of several steps (find a member, read their loans, add a note) is one such command whose code does every step. To the
runtime it is one command: one match, one review line, one approval, one `fw.command` span.

When a turn's part is bound to the command and every required value is settled, the command runs once and its own
response is the part's answer: no model call writes it. So the response must be written for the person who reads it.
The agent takes over only when a required value is unbound, the command fails or refuses, or code finds no path to the
command's context.

## Decide the shape

| The application offers | Write the steps as |
|---|---|
| rich methods (find, list, compute) | direct calls to the application, as in `fastworkflow/examples/library/_commands/Library/fine_review.py` and `note_member.py` |
| thin API wrappers, with the logic in the commands' own validators and record moves | calls to sibling commands through `fastworkflow.call_response_generator` |

Mixing both in one command is fine.

A choice inside a job that depends on the request ("does the request ask for a reminder?") is an input: a `bool` (or a
`Literal`) with `json_schema_extra={"classifier_decides": True}` (needs `JEV_API_KEY`; without it the field keeps its
default). There is no way to hand the middle of a command to a model, no mid-command question and no partial answer:
advice a model would write is the agent's, on a request no command serves.

## The file

```python
import fastworkflow
from fastworkflow import call_response_generator, preserve_record
from pydantic import BaseModel, Field

from .open_member import ResponseGenerator as OpenMember
from ..Member.show_fines import ResponseGenerator as ShowFines
from ..Record.add_note import ResponseGenerator as AddNote


class Signature:
    """Note a fee reminder on a member's record and show what they owe."""

    class Input(BaseModel):
        member_uid: str = Field(description="the uid of the member to remind", examples=["m2"],
                                pattern=r"^m[0-9]+$")

    plain_utterances = ["remind m2 about their late fees"]


@fastworkflow.writes   # add_note is @writes, so a command that calls it must be too
class ResponseGenerator:
    def __call__(self, workflow: fastworkflow.Workflow, command: str, input: Signature.Input) -> str:
        with preserve_record(workflow):   # open_member moves to the member; this puts the Library back
            opened = call_response_generator(OpenMember(), workflow, command, {"member_uid": input.member_uid})
            if not opened.success:   # open_member refused while it ran: its message is the answer
                raise fastworkflow.Refused(opened.command_response.response)
            call_response_generator(AddNote(), workflow, command, {"text": "reminded about late fees"})
            fines = call_response_generator(ShowFines(), workflow, command)
        return fines.command_response.response
```

This file was run as `Library/remind_member.py` on a copy of the library example (it is not shipped). For `m2` it
answered "Raj Patel (m2) owes $3.00 in late fees (46.2% of all late fees owed to the library): Dune, 12 days late, fee
$3.00.", added the note, and left the session on the Library. A real command would usually also declare an `Output`
and seed utterances; see `validate-command-parameters` and `declare-parameter-producers` for the `Input` side.

## The rules of `call_response_generator`

Signature: `fastworkflow.call_response_generator(response_generator, workflow, command, command_parameters=None, *,
command_name="")`. The contract is the docstring in `fastworkflow/engine/command_executor.py`.

1. **Name the sibling by its class.** Import its `ResponseGenerator` from its command file with a relative import
   (`from .open_member import ...` in the same folder, `from ..Member.show_fines import ...` from another context
   folder) and pass an instance. There is no call by a string name. Its `Input` is the `Signature.Input` in that file,
   and its qualified name (`Member/show_fines`) is read from the file path.
2. **Pass `command` through unchanged.** It is the outer command's text as `__call__` received it. The sibling's
   validators read it as `command_text`; a validator that skips itself on an empty text skips for the sibling too.
   Never replace it, not even with `""`. Over MCP or `/perform_action` it may already be empty; pass it on.
3. **Give the values as a dict.** They are validated with `fastworkflow.parameters.validate.validate` (field types,
   `Field(pattern=...)`, the `Input`'s validators and their rewrites), and the sibling gets the validated `Input`
   instance with its defaults. A refusal raises `fastworkflow.Refused` with the validator's message, the sibling's
   field names and its suggestions for one field; uncaught, it is the composite's own failed answer. A key that is no
   field of the `Input` raises `TypeError`. An empty dict is validated too, so a missing required field is a refusal.
   Pass `None` for a sibling with no `Input`. An `Input` instance you build is passed unvalidated: avoid it.
4. **Values from code are not checked against the text.** The extraction guards that catch a model inventing a value
   (a `copied_from_command_text` or `record_named_in_command_text` field must be written in the request, its duplicate
   rule, the template-token, pronoun and field-name screens) do not run on these values, so a uid read from an earlier
   sibling's output passes. The validation context carries `"given_by_code": True` (False on every model or person
   path): a sibling's own validator that compares a value with `command_text` skips that comparison with
   `if info.context.get("given_by_code"): ...`. Never append values to `command` to get past such a check.
5. **A refusal while the sibling runs is a failed output**, not an exception: check `output.success` before reading
   `output.command_response.output`. Any other exception propagates.
6. **Report a failure with `raise fastworkflow.Refused(message)`.** Returning `CommandResponse(success=False)` fails
   the command with "success is the framework's to set".

## Records

Inside the composite, `workflow.record` keeps reading the record the composite was invoked on. Each sibling runs on
the record a dispatch of it would pick at the moment of the call (the nearest scope of the current position that owns
it; the root for a global command), so open first, then call the opened record's commands. A move a sibling makes
stays, and the composite's own move check (`_check_move`) reads it:

- to end where it started, put the calls inside `with fastworkflow.preserve_record(workflow):` (one block per item of
  a traversal) and declare no `@descends_to`; it restores on a normal exit and on an exception;
- to end on the opened record, declare `@fastworkflow.descends_to("<Context>")` on the composite.

## The marks (per-mark guard)

Every call is checked against the OUTERMOST command the framework dispatched (A calls B calls C: C is checked against
A), each mark on its own; a call that breaks one raises `RuntimeError` naming both commands:

- a `@writes` sibling needs `@writes` on the outer command, also when the write is on one branch only;
- a `@user_approval_for_execution` sibling needs the mark on the outer command at the same level or stricter
  (`REQUIRED_ALWAYS` is stricter than `REQUIRED_UNTIL_DELEGATED`; `command_declarations.APPROVAL_STRICTEST_FIRST`).

The check runs at call time, not at load: write a test that runs every branch that calls a marked sibling. A direct
call with no command running (a test or a script) is itself the outermost command: it is not checked, and the calls
nested in it are checked against it.

## What covers the siblings

The siblings are part of the composite. They are not gated, reviewed, policy-checked or traced on their own: the
composite's own approval, review line, policy-table check and `fw.command` span cover the whole job (that span
counts the sibling calls as one aggregate, `sibling_calls`, span contract 70), and a stopped
turn lists the composite alone. The policy table governs the outer command only; a composite that calls the
application directly never reaches it either. Put a rule the table must enforce on the command the user or the agent
calls.

## Helpers and wording

- Shared code (a lookup, an app-layer paging loop, shared wording, a base `Input` or `Output` model) goes in
  `_commands/_shared/`, imported as `from ._shared.x import Y` from a root command and `from .._shared.x import Y`
  from a context folder. The framework has no paging helper.
- `fastworkflow.count`, `fastworkflow.count_and_names_read` and `fastworkflow.bulleted_answer` word counts and lists.
- Return `fastworkflow.CommandResponse(response=<a sentence for a person>, output=Signature.Output(...))`: the
  sentence is the answer, and the `Output` feeds clients and `from_command_output` edges. The library's helper
  `answer` in `_commands/_shared/__init__.py` does exactly that.

## Checks before you finish

- `fastworkflow check <workflow>` exits 0 (load problems, `from_command_output` edges, the object model page when
  there is one).
- A test runs each branch through the framework's dispatch (`CommandExecutor.perform_action` with a
  `fastworkflow.Action`), with no model, and asserts the response text and where the session stands after.
- `fastworkflow train <workflow>` after a change to the `Signature` (the embedding head refits in seconds).

## Related

- `docs/design_idioms/e-compose.html` (the idiom page) and `docs/tutorials/composite_commands/README.md`, in the
  fastWorkflow repository.
- `validate-command-parameters` (validators, `Refused`, `given_by_code`), `declare-parameter-producers`,
  `design-context-models` (records, `@descends_to`, `parents`).
