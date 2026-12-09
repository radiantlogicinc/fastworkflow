# One waiting record and one transition table for a turn

Built under bd fix-fpyb.8 (with fix-fpyb.6, `//cancel` knows every pending kind, and fix-fpyb.7, what a "/" message does
while a question is pending), then fix-fpyb.11 and .12, and trimmed under bd fix-y30l. This
note describes the code as it is. `WEC` is `fastworkflow/engine/workflow_execution_context.py`; the record type, the kind
table and the transition function are `fastworkflow/core/waiting.py`. The migration that built it (ten steps, each with
its corrections to an earlier revision of this note) is in the git history of this file. Code comments that cite the
earlier numbering: its section 3.4 (the transition table) is section 3 here, 3.6 (the asking rule) is section 5, 3.7
("/" while a question is out) is section 4, 7 (the differences between the paths) is section 9, and migration steps 4 to
7 built sections 2, 1, 5 and 6.

Why. The deterministic ("/") path and the turn's resolution path must give the same intent detection, the same
parameter extraction and the same clarification experience, with no switch on the path. Before this design the paths
kept their pending question in different places (about twelve flags in six records, held in the WEC, the plan
resolution and two CME contexts), read it with five different if-chains and stopped asking by different rules; the
chains agreed only because records were cleared in a particular order, and `//cancel` knew two of the nine kinds there
were. Now there is ONE record type in ONE home (the turn object), ONE `parameters` kind, ONE transition function and ONE
asking rule, and what differs between the paths is only what is inherent (section 8).

## 1. One record, one home

```python
KINDS = ("intent", "parameters", "review", "approval", "agent")

@dataclass
class Waiting:
    kind: str          # one of KINDS
    owner: str         # "plan" (the turn's resolution, the review, an approval, the agent) or "cme" (the "/" path)
    question: str      # the text the user saw, as the reader needs it
    payload: dict      # per kind, below; plain JSON data only
    assistant: bool    # the round was started by a "/" message
```

"No record" is None. A record in the slot means a question is out. The home is ONE attribute, `WEC._waiting` (it moves
with the turn and is parked with it); `WEC.waiting` reads it. `_put_record` replaces whatever is there, so two questions
cannot be out at once.

| Kind | `question_kind` | Payload |
|---|---|---|
| `intent` | `command_choice` | `record`: the `intent_loop.open_question` dict; `part` (the turn's resolution: index of the part) |
| `parameters` | `parameter` | `loop`: `ParameterLoop.to_state()`; `after`: what follows the answer (below); `part`; `waited` (a request for a moment in a row); for `after == "run_command"` also the CME's scratch keys `command` and `command_name` |
| `review` | `review` | `record_id` (the approval store's record; the store keeps it, the record points at it); `slot`: a nested `Waiting` of kind `parameters` with `after == "edit_slot"`, or None; `gate` (the turn's sub-task gate opened it); `suspended_agent` |
| `approval` | `approval` | `record_id`, `suspended_agent`; `asked_again` once a reply to an approval raised outside the agent's loop was not understood |
| `agent` | `agent` | `message`: the turn's user message (the question is `Waiting.question`) |

`after` says where the answer goes; it is decided where the record is opened, so what the reader reads and how the
question is worded are the same for every value: `resolve_next` (the turn's gate: carry the resolution on to the next
part, the review or the run; put only on a turn that will not be reviewed, since a reviewed turn shows its open values
in the review, bd fix-tlny.5), `run_command` (the CME: run the command with the values) and `edit_slot` (the review's slot
question). The resolution's progress record (`PlanResolution`: the parts, where it stands, `reviewed`, `values_asked`,
each part's `intent_done`) is saved beside it under `plan_resolution` and holds no question.

Every value question of a turn's part is asked at the gate, before the run (`resolution._values_question`); the run asks
no more intent or parameter questions.

## 2. How the built-in commands reach the record

The built-in commands run in a CME `Workflow` whose context is a dict (`context["app_workflow"]`); they do not see the
WEC. The record stays on the WEC and the CME is given a port to it, under `context["waiting"]` (`waiting.PORT_KEY`).

- `Port` (`get`, `put`, `clear`, `assistant`, `end_round`). `put` replaces any record; `clear` drops only the kinds the
  holder owns (`CME_KINDS`: `intent`, `parameters`), so it never drops a review, an approval or the agent's question.
- `OwnerPort`: the WEC's port, home `WEC._waiting`, holding the WEC weakly (a strong reference would make a cycle through
  its workflow's context). `_install_waiting_ports` puts one in the CME's context after every `Workflow.create` of it (a
  workflow created again under one id keeps its context).
- `SlotPort`: the port of the plan CME (the review's own commands): it reads and writes the slot of the turn's review
  record. With no review out `get` is None and `clear` does nothing; a `put` then raises (a defect: the slot question is
  asked only while the review is).
- `Holder`: the fallback, a port that keeps its record in itself and the "/" flag under `is_assistant_mode_command` in
  its context; `port_of(context)` installs one in a CME context built without an execution context (unit tests).
- The helpers keep their names and go through the port: `intent_loop.store`, `clear`, `pending_record`, `waiting_for`;
  `parameter_clarification.pending`, `store(after=)`, `requestion`, `clear`. `Workflow.end_command_processing` clears
  through the port. The reply to a CME parameter question is read outside `_commands/`
  (`command_metadata_extraction/parameter_reply.read_reply`), and `wildcard.py` only dispatches it (`_dispatch_reply`),
  so a change to how a reply is read is not a CME retrain.
- The "/" flag is `WEC.assistant_round` while the round runs, mirrored on the record as `Waiting.assistant` while its
  question is out; `start_round` sets it (the route) and one `end_round` clears it.

## 3. One transition function

`waiting.step(record, event, facts) -> Move`, pure over data, no model call. `Event` is MESSAGE (the text as typed),
CANCEL or RESTORE (the saved state); `Facts` are `agent_path`, `assistant_round`, `manage` and `cancel_pending`; a `Move`
carries `action`, `text` (a reply with its leading "/" removed), `begin`, `assistant`, `reader`, `label` and, for a
RESTORE, `record`.

| Event | Decision |
|---|---|
| CANCEL | the kind's cancel reply (`TABLE`), delivered as a reply through the same path; nothing for no question and for the agent's own question, which is not a reply (`cancel_pending` ends it) |
| RESTORE | the record the saved state describes (None for none) |
| MESSAGE, nothing out | a turn begins; a "/" message opens the assistant round |
| MESSAGE, a question out | the message is its reply, every leading "/" removed; a management message (`/approvals` ...) and `/cancel_pending` keep their text and meaning. In order: a management message is answered unless an approval or a review that suspended the agent is out; an approval or a review resolves the message unless it suspended the agent in its loop (then only `/cancel_pending` is handled there); on the agent path a reply continues the suspended turn and a request starts the agent, unless a "/" round is open; everything else is the deterministic path's |

`WEC._route` runs it for a message and applies the "/" round; `_execute_message` begins a turn when `move.begin` and takes
the action (`ACT_MANAGE`, `ACT_APPROVAL`, `ACT_RESUME_AGENT`, `ACT_START_AGENT`, else the deterministic path);
`ChatSession._pending_cancel_reply` is the CANCEL event; `_apply_waiting` takes the RESTORE event's record. The kind table
(`KindSpec`: `question_kind`, `cancel_text`, `cancel_label`, `cme_cancel_text`, `reader`, `cme_reader`) names where a reply
goes, and `_resume_agent_message` and `_pending_prompt_kind` (its payload builders are in
`fastworkflow/engine/prompt_payloads.py`) read it.

| Kind | Cancel text | Reader |
|---|---|---|
| `intent` | `cancel` (`abort` when the CME holds it) | the resolution's `take_reply` / the CME's `wildcard` |
| `parameters` | `cancel` (`abort` on the CME) | the resolution's `take_reply` / the CME's `wildcard` |
| `review` | `no` | `approval_binding.resolve_reply` |
| `approval` | `no` | `approval_binding.resolve_reply` |
| `agent` | none (the blocked read's own cancel, or `cancel_pending`) | `_post_ask_user_response` |

What stays outside `step`: the readers themselves; the branches inside `_resume_agent_message` that run the agent after
the reply; the "can anyone answer" predicates (`waiting.can_ask`, `can_review`: asked before a question exists, not when
a message arrives; each call site adds only its own conditions); and `process_action`, which refuses with one text
(`AWAITING_ANSWER_REFUSAL_MESSAGE`) whenever any question is out (`_question_is_out`).

Rules in every row:

1. A message while a record is out is its reply or a cancel. It never begins a turn, a request or an action.
2. `put` replaces the slot, so two records cannot exist. A restored blob holds one `waiting`.
3. Cancel is the kind's cancel text delivered as a reply (the CLI puts it on the user queue). `agent` is the one cancel
   that is not a reply.
4. Parking for a conversation change moves one `Waiting.to_state()` whole, with its `assistant` flag (section 6).

## 4. "/" while a question is out (fix-fpyb.7). CONFIRMED

While any question is out, a "/" message is the reply to it, with the leading "/" removed. It never starts a command and
never runs beside the question. `/approvals`, `/revoke_approval` and `/cancel_pending` keep their meaning. Why: it is the
rule the deterministic path already had, so the two paths agree and there is one idiom; nothing is appended to a
suspended turn; the way out of a question is already one thing. `process_action` is refused while the CME's own
question is out too; the refusal asks the record, not a flag.

Considered and rejected: refusing the message with the text `process_action` uses (a user who typed a command gets a
refusal where the reader would say "unclear"), and cancelling the question and running the command (drops state unasked;
makes "/" a second way to cancel).

## 5. The asking rule. CONFIRMED

One rule for a missing or refused value, on every path (`parameter_clarification`):

1. Keep asking while each reply makes progress (`made_progress`: a value the last question listed is no longer open; a
   value the reply gives that is then refused is still open, so it is no progress).
2. After a reply with no progress, ask once more. After a second such reply in a row, stop
   (`stopped`: `ParameterLoop.stalled >= no_agent_mode.MAX_NO_PROGRESS`).
3. Cancel always ends it.
4. The only thing that depends on the session is what "stop" hands over to: with an agent model the refusal goes to the
   text planner or the agent (never asked a third time); otherwise the part ends as not run, or the CME's command as a
   failed output, naming exactly what is missing.

`advance` (a reply at the gate) and `record_round` (the CME's stage) measure progress the same way. On the deterministic
path the stop is not delivered through the dispatcher's `stop` action: progress is known only after the extraction, so
`ParameterExtraction._extract_impl` ends the command (as it ends a refusal that names no input) and `wildcard.py` returns
its failed output unchanged.

Baseline measured before the migration (one round of 119 tasks on a large private workflow, 2026-11-19): with no agent
model 123 questions and 2 turns with more than one question; with an agent model set 126 questions.

## 6. One reply reader

ONE reader of a reply to a value question, `fastworkflow/parameters/reply.py` `read_reply`, used by both paths and
importable without the model stack. Order: (1) `cancel` and its synonyms (`abort`, `stop`, `never mind`; the code rule of
`parameters.read`) are `decline`; (2) the caller's `phrases`: the plain utterances of `abort` (`decline`) and of
`you_misunderstood` (`misunderstood`), `reply.phrase_of`; (3) the caller's own rule, `replaces` (the CME's pending command
sent again in full: `replace`); (4) a reply that read as `name: value` lines is values and is read no further; (5) any
other reply goes to the caller's `remote` function ONCE (`reply.remote_intent`: the CME's
`classify_missing_value_reply`, with its threshold, prompt and `FW_JEV_MISSING_VALUE_REPLY` switch; no call with no key,
with the switch off or when the call fails): `wait`, `abort` (`decline`), `misunderstood`, `different_command`
(`different`); `answer` leaves the code's reading; (6) else `parameters.read`'s `values` or `free`. A reply that is
exactly a value the question offered for its one open field is read in code with no remote read. On the CME the remote
read is skipped when the app context has `run_as_agent` (a person's "/" round in an agent or no-agent session included).

| Reply | CME (`parameter_reply.read_reply` -> action) | A part at the gate (`resolution._take_values`) |
|---|---|---|
| `name: value` lines, values | `merge`, no remote read | values kept; the next question, the review or the run |
| a plain value | one remote read, then `merge` | one remote read, then values (or the extractor) |
| wait | `wait` (the question stays; a wait counts nothing) | the record is put back; the answer is "OK, take your time." and the question |
| `you misunderstood` (phrase or remote) | `run` `you_misunderstood` (the CME's listing question) | back to the which-command question of that part (`resolution.ask_misunderstood`), the part unbound until picked |
| a different request | not run: counts as a reply with no progress; the question comes back once under a line saying it was read as a new request (cancel, then send it), the second in a row ends the command | the part is dropped (`DIFFERENT_REQUEST_REASON`); the reply is not run |
| `cancel`, `abort`, `stop`, `never mind` | `run` `abort` | the part is dropped ("it was declined") |
| unreadable | `merge`; the extraction asks again | asked again, counted |

The CME's frozen reply-dispatch vocabulary (`parameter_reply.Reply`, handled in `wildcard._dispatch_reply`) is `run`,
`wait`, `different`, `replace`, `merge` and `stop`; `different` and `stop` are handled there but no reader returns them,
and removing them would edit `wildcard.py` (a CME retrain).

## 7. Review, approval and the agent's question

- A pending review is the record of kind `review`, put by `WEC._put_review_record` when `review_engine.open_review` opens
  it; `run_framework_command` sets `gate` when the turn's sub-task gate opened it (its accept runs the turn's sub-tasks,
  `_accept_subtask_review`). The `fw.review` span's `outcome` is `open` while the gate's record is out
  (`_subtask_review_mark`).
- An approval is the record of kind `approval`, put by `approval_binding.gate` when it asks (`WEC._put_approval_record`),
  through the store's owner (`ReviewStore.owner_ref`, set by `WEC.bind_app_workflow`): `process_action` and a direct
  `CommandExecutor.perform_action` run with no trace host, so the host cannot be used.
- The store ends a record by itself in one place: `review_engine.transition` calls the owner's `_store_record_ended` when
  a record leaves the active states (accepted, declined, expired, invalidated, cancelled), which drops the turn's record
  that points at it (`_drop_store_record`, which also clears the review slot's CME scratch).
- The agent's own question is the record of kind `agent` (`WEC._ask_agent_question`). A question that rides on the same
  suspension (a review, a resolution question, an approval) is already the record and stays; the CME's open command, left
  by a refused call in an agent session, gives way to it.
- `WEC._awaiting_user` is a read-only property: a record is out and it `rides_suspension` (false for the CME's open
  command; for a review or an approval, true iff `suspended_agent` or `asked_again`; true for every other kind).
- Parking (a message of another conversation): `_pending_snapshot` takes the store's record out of the store into the
  turn's record (`payload["store_record"]`, `approval_binding.take_record`) and `_restore_parked_pending` puts it back: one
  thing is parked. An approval is cancelled, never parked.

## 8. Saved state

The session blob holds the record under `waiting` (the review's slot nested in its payload, with the CME's scratch keys
`command` and `command_name` in a `parameters` payload) and the resolution's progress under `plan_resolution`. A blob of
another `SCHEMA_VERSION` is refused, never partly applied (`IncompatibleSessionState`); the version history is in
`fastworkflow/session/session_state_store.py`. Version 11 is current: a saved parameter loop has no `kind`, and the
which-command question's data and an ad hoc entry's command list are `command_choice` and `available_commands`.

## 9. Differences between the paths that remain

| Difference | Why it stays |
|---|---|
| The CME can also pick the framework's core commands (`abort`, `what_can_i_do` ...); a turn's part cannot | they are the framework's own commands, answerable where a message is one command |
| One candidate: the turn binds it and its one review confirms; the CME asks "Did you mean the command 'X'?" | the deterministic path has no review |
| Two unreadable replies to which-command: the turn drops the part (a not-run entry); the CME ends with the `what_can_i_do` listing | a turn has later parts to go on to; the CME has nothing else to do |
| `after`: resolve the next part, run the command, or apply the review edit | where the answer goes next is inherent to the caller |
| The CME's question carries the validators' messages, what was extracted so far and how to leave; the gate's is built from the part's open values (`review_proposals.open_values`) | different callers; one builder (`parameters.ask`) and one `Extraction` contract |
| The audience of the wording (an agent reads the unchanged agent text, a person one plain sentence, `ask.audience_of`) | who reads it, not what is asked |
| The turn gate with parts, one review and the fast path exists on the resolution path only | a "/" or deterministic message is one command |
| `command` and `command_name` remain CME scratch keys, saved in the `parameters` payload | keeps `wildcard.py` small (a training-signature input) |
| "You misunderstood": the gate asks which command again (every command available here); the CME runs `you_misunderstood` (its listing, navigation included) | the turn has no `you_misunderstood` command |
| `cancel` on the turn's gate ends the part; on the CME it ends the command | the same word, the same meaning; what ends differs |

## 10. Leftovers

- The frozen dispatcher's `different` and `stop` actions (section 6): deleting them edits `wildcard.py` (a retrain).
- `CME_KINDS` names the kinds a CME port may drop, not an owner test; a rename would touch the built-in commands'
  imports.
- `WEC._route_message` (the text half of `_route`) is still called by `tests/test_slash_approval_restores_agent_routing.py`.
- `resolution.ask_misunderstood_running_part` has no caller: a part's question is asked only at the gate now.
