# Changelog

## Unreleased

## 5.0.0 — one kind of command: composites replace planning commands

### Span contract 74: the span gaps closed and one vocabulary for what spans store (bd fix-pde4, fix-pbsr, fix-ncau, fix-ndkh, fix-8hiv, fix-5eaq, fix-w2h4, fix-02j0, fix-zake, fix-yaba, fix-mcym, fix-4pdt, fix-xmir)

**Changed**

- Stored span keys and values use the words of `docs/design_idioms/` and CLAUDE.md: one word per fact, the two links
  of intent detection are `local` and `remote`, and nothing stored says "plain", "means" or "planning command". Each
  name is translated where it is put on a span; the runtime names (the detector's `details`, the `Means` class,
  learning rows' `how`, session blobs, payloads, artifacts, the review binding and fingerprint, model prompts,
  training rows) are unchanged. Stores written before contract 74 are not read by the framework's tools for the
  renamed keys and values (no old-name map, no dual writing), as at contract 63.

  | Span (version) | Before contract 74 | Contract 74 |
  |---|---|---|
  | `fw.turn` (v14) | `subtask_bindings[].means` (`plain:NAME`) | `subtask_bindings[].command` (bare name; null for an ad hoc step) |
  | `fw.turn` | `path` `plan` | `path` `turn` (`direct` unchanged) |
  | `fw.resolve` (v3) | `plan_ambiguity` `[{subtask, means, alternatives}]` | `command_questions` `[{part, command, alternatives}]` |
  | `fw.resolve.part` (v3) | `means` | removed (use `command` and `outcome`) |
  | `fw.run.part` (v3 -> v5 within contract 74) | `means` | removed (use `command`) |
  | `fw.run.part` | `handed_from` `plain:NAME` | `handed_from` bare name |
  | `fw.review` (v3) | `outcome` `reviewed` | `outcome` `accepted` (other values unchanged) |
  | `fw.review` | `rounds`, `items` | `replies`, `parts` |
  | `fw.review.edit` (v4) | `edits_applied`, `refused_names` | `edits_kept`, `refusal` |
  | `fw.review.revision` (v2) | `round`, `items_changed` | `revision`, `parts_changed` |
  | `fw.plan` (v14) | `plan_source` `text` | `plan_source` `planner` (`none`, `review`, `user` unchanged) |
  | `fw.approval` (v2) | `approval_reason` "mandatory" | "required always" |
  | `fw.approval` | "delegatable asks until delegation exists" | "required until delegated: no delegation exists" |
  | `fw.approval` | "delegatable, and the user's own instruction" | "required until delegated: the user's own instruction" |
  | `fw.question` (v4) | `kind` `which_command`, `parameters` | `kind` `command_choice`, `parameter` (the client's `question_kind`; `review`, `approval`, `agent` unchanged) |
  | `fw.intent` (v16) | `matcher_layer` (`classifier`, `matcher`, name layers) | `layer` (`local`, `remote`; `exact_prefix`, `known_name_foreign_context`, `fuzzy_prematch`, `question_reply` kept) |
  | `fw.intent` | `engine_chain` `["classifier", "matcher"]` | `links_asked` `["local", "remote"]` |
  | `fw.intent` | `engine_fallback` | `link_fallback` |
  | `fw.intent` | `classifier`, `classifier_signal_version` | `local_model`, `local_model_signal_version` |
  | `fw.intent` | `matcher` (so `matcher.error`) | `remote_model` (so `remote_model.error`) |
  | `fw.intent` | `escalation_outcome` `honored`, `suppressed_by_ambiguity` | `vague_reply_outcome` `answered`, `dropped_from_question` (`not_evaluated`, `absent` kept) |
  | `fw.intent` | `escalation_labels_discarded` | `vague_reply_labels_dropped` |
  | `fw.intent` | `is_cme_command` | `is_core_command` |
  | `fw.intent` | `question_kind` (`ambiguity`, `misunderstanding`) | `choices_are` |
  | `fw.command` (v10) | `resolved_by` `exact_name` | `resolved_by` `name` |
  | diagnosis phase events | kind `ask_user` | kind `question` |

- `fw.approval` (v2): an agent's write of a command with no approval mark, asked at call time, is recorded with its
  real mark (`approval_annotation` "") and, on the gate's rows, the reason "unconfirmed write"; it was recorded as
  `required_always` and "mandatory" (fix-pde4). The gate's "already ran" answer writes one row with
  `approval_outcome` and `approval_state_after` `already_ran`; it wrote none (fix-pbsr).
- `fw.intent` (v16) and `fw.parameters` (v18): the turn path writes its reads of the reply to a part's which-command
  question and values question under that part's `fw.resolve.part`, with the "/" path's writers (fix-ncau); a
  decision or draft read at the run carries the run part's `part` (fix-8hiv).
- `fw.command` (v10): `resolved_by`, `parameters_read_by` and `parameters_valid` are set on every exit of all three
  openers, never null (`resolved_by` gains `reply` and `none`, `parameters_read_by` `none`) (fix-w2h4). A typed read
  whose classifier check asked the remote model is written with that call as its child (fix-02j0: the rule already
  held; documented).
- `fw.run.part` (v5): a direct turn's part (a "/" command, a direct action, the startup action) that ran, its failed
  output included, is `answered_by` code; a direct turn has no `fw.answer` (fix-zake). `fw.turn` (v14): each
  `subtask_bindings` record carries `part`, the number of the `fw.run.part` it ran as (fix-yaba).
- `fw.parameters` (v18) declares `argument_notes` and `fw.llm.call` (v4) `trajectory_manifest` and
  `prompt_slots_ref`, which were written but undeclared. The contract test's scan follows a bag handed on by keyword or
  position into the callee's own module, does not shift the parameter of a plain method called through the class
  (a `@classmethod` called through it binds `cls`, a `@staticmethod` binds nothing), fails on a bag it cannot follow
  (into `*args`/`**kwargs`, returned, stored on an attribute, or handed to a callee it cannot find by name, a few
  builtins and the attribute enricher's dispatch excepted), and puts an attribute enricher's keys on
  the spans that write the key it reads (fix-5eaq).
- An ad hoc plan step no longer makes a second remote decision call at its run when the turn's memo was lost (the
  accept ran in another thread or process): its closest commands are its reviewed item's (fix-ndkh).

**Fixed**

- The run's part numbers are worked out once from the plan that runs, after the review, so a step the review adds
  after a part dropped at resolve takes the next free number and no two `fw.run.part` share one (fix-mcym). The
  leaves of a joined item left as drafted are numbered by the same function after they are expanded, so they keep
  clear of a part dropped at resolve too; that case is not covered by a test.
- `fw.intent` (v16): when neither link is sure (the chain's `unsure_both`), `links_asked` is `["local", "remote"]` and
  the remote model's facts are `remote_model`; they were stored under `local_model.matcher` with `links_asked`
  `["local"]`. When the remote model's answer stands, `remote_model` no longer repeats the local model's facts
  (`classifier`), which are `local_model`.
- CLAUDE.md, the debug and grading skills and the design idiom pages describe contract 74 (fix-4pdt).

### A model-read edit that re-states a value keeps the input's mark (bd fix-okmg)

**Fixed**

- The review's free-text reader could read a reply as an edit that sets an input to the value it already holds
  (`name=<the drafted name>` for a reply about another input). Applying it made the drafted input the user's, so the
  record differed from the one shown only in that mark: the engine took the reading for a change, read back a card the
  person saw unchanged, and the first-pick rule (bd fix-sw9q), which runs only when the reader's reading changes
  nothing, did not run. The reader's post-model code now leaves out, silently, each piece that re-states an input's
  name, value and source when the reply does not write that value (`review_proposals._without_restated_values`,
  `rules.written_at`), so the input keeps its mark. A reading of only such pieces changes nothing: the first pick is
  applied when it ranks ahead of "none of these", with no pick the reply is asked again, and a reply that opens with an
  accept is an accept, which still needs the explicit yes on a turn that changes data and is still refused while a
  value is open. A piece whose value the reply writes stands, so the value becomes the user's and counts as written
  (`checked_text`), as before. Typed edits (`change N: ...`, a bare offered name, a values question) are unchanged, and a
  value pick still makes its input the user's.

### A `${name}` value is a template token (bd fix-wn60)

**Fixed**

- The one template-token verdict (`rules.placeholder_like`, read through `signatures.classify_bracketed_value`) took
  `{name}`, `{{name}}`, `<name>` and `<ID>` but not `${name}`, so a value that was entirely `${file}` (written by the
  review's free-text reader for a reply that asked for no name) was taken as a value the user gave and shown in the
  review. One optional `$` before the braces is now part of the shape, judged by the same inner-shape rule, on every
  path that reads the verdict (the parameter screen, both guards, the review's check and a bound step's run): `${file}`
  and `${FILE_NAME}` are refused as placeholders; `${Ann Lee}`, `$file`, `$100`, `price ${file}` and `{"a": 1}` stay
  values. A value that really is wholly `${identifier}` is now refused, as `{identifier}` already was.
- An inputs edit in the review no longer rewrites the step's goal. `review_engine.apply_edits` replaced, in the goal,
  every substring of the old value of an input named `name` by the new value, so a reader-written `${file}` showed in
  the goal ("on ${file}?") and a short old value corrupted words (old `on`, new `Lee`: "applicatiLees"). The goal now
  stays the user's words; the checks and the run read every value the user gave on its own line (`checked_text`,
  `run_text`), as before.
- A re-draft in the review never overrides what the edit left of a step's inputs (`SubTaskProposal.revised`,
  `review_proposals._untouched_fallback`): an input the edit did not touch keeps its value, one it changed takes the new
  value, and one it removed stays removed. The re-draft after a goal edit used to bring back an input the same reply
  cleared, and a step never drafted for its command (a failed draft, an added step) lost the user's untouched inputs to
  the draft on any edit. A command change still carries none of the earlier command's inputs over.
- So a name edit on a drafted step whose old name the goal wrote no longer decides the command again or re-drafts the
  step: its values are checked again with no model call, as any other value edit is.

### A value correction the reader read as no change takes the remote model's first pick (bd fix-sw9q; span contract 73, `fw.review.edit` v3)

**Changed**

- The review's value picks (bd fix-odrk) applied only picks at or above 0.9, so a right pick below the bar was unused
  even when the free-text reader's own reading of the reply changed nothing, and the step ran as it was. Now, when the
  reader's reading changes nothing as the review engine judges it (`_validate_edits_decision` gives no edit: no edit,
  edits that change nothing, a refused or unread reply; a question about a command name or about which step is meant is
  still asked), the remote model's first answer is applied when it names a listed candidate, ranking it ahead of "none
  of these", whatever its probability; the picking goes on from it and every later pick still needs 0.9. No threshold
  was added; nothing competes with the pick, and the review is read back as after any edit, so nothing runs without a
  yes. When the reader's reading does change something, nothing changed. `FW_REVIEW_VALUE_PICKS=off` turns it off with
  the rest of the stage.
- `fw.review.edit` gains `value_picks_structural`: the labels of `value_picks_applied` applied under this rule (`[]`
  when none). Span contract 73.

**Fixed**

- A pick's edit went through the reader's quoted-name completion, which could add another input from a quoted phrase
  of the reply (a pick that set one choice input also set the record's name to a question the reply quoted). Picks now
  skip it (`_proposed_edits_to_engine(quoted_names=False)`); the reader's own edits are unchanged.

### A refused bound part with nothing succeeded after it is answered by code (bd fix-eunu)

**Fixed**

- The finish check counted code's own refused dispatch of a bound step as a run of that step: the archived row carries
  the shown values and the command's own refusal, which no failure marker names, so the step looked met, the check said
  nothing, and the bd fix-ptmn rule (a refused step is met only by a successful run of its command) never applied.
  `finish_check.unmet_steps` now judges a refused step by the commands that ran successfully alone, so the agent is held
  once ("a plan step could not be run", with the command's message) when it finishes with the step unmet.
- Seen live twice in ten attempts: the agent then finished with facts no command output held. A part bound to one
  command whose code dispatch was refused or failed, that ends with no command of the workflow succeeded after that
  dispatch, is now answered by code (`bound_command_step.not_done_answer`): "This was not done: <command> did not
  succeed, and no other command succeeded for it.", the call that ran, and the command's own message; the agent's text
  is not used. `fw.run.part` records `outcome` refused, `answered_by` code and the reason (existing keys and values; no
  span contract change). A framework command such as listing the commands does not count as success; a successful run
  of the same command with other values, or of another command, keeps the agent's answer. Not applied to ad hoc parts,
  a part waiting on the user (ask_user or an approval), a stopped turn, or a run that ran out of steps.

### The agent that takes over a refused bound step is not told to run the refused call again (bd fix-0zlz)

**Changed**

- When code's own dispatch of a part bound to an execution command was refused or the command failed, the agent took
  the part over with the run's own text, "<request> (inputs: ...)\n\nExecute these next steps:\n1. <the call code just
  ran>": it was told to run the call the command had just refused, and every run value, including ones a check or the
  draft chose and nobody accepted, was listed as the request's input. Its first retry copied the refused value in every
  attempt of a live retest. Its model steps now read `bound_command_step.take_over_text`: the call code ran, that it did
  not succeed (the command refused it or failed, or the call was refused before the command ran) and the command's own
  message. Under "inputs" are the values the request writes for one field or the user accepted
  (`review_proposals.value_provenance`: on a reviewed and accepted turn every value the review showed; otherwise an input
  the user typed or a drafted value the step's goal writes). A value the request writes fewer times than the call used
  it is said as such (`"login" is written once in the request; the call used it for both kind and connected.`), and the
  values worked out from the request and not written in it are listed on one line. The text ends: "Do not run the same
  call again. Run <command> again with the values the message is about changed and the others kept; use another command
  only if <command> cannot do this." Built in code from facts the framework holds; no model call, no retry by code. The
  checks of the agent's own calls never read this text: the guards and the classifier check read the agent's command
  text, and the duplicate rule counts the turn's own message (a test pins it).
- The finish check is unchanged: its plan is still the bound step, met by the agent's own successful run of the command
  (bd fix-ptmn). No behaviour change when code's dispatch succeeded, for a part with an unbound required value, or for
  an ad hoc part. No span key changed (the `fw.plan` and trace input are still the bound step).

### A review reply that corrects a value is read with the remote decision model's pick (bd fix-odrk; span contract 72, `fw.review.edit` v2)

**Changed**

- A free-text reply to the review that corrects one input value ("X is a group, not a login") was read by the
  generative reader alone, which often set the value on the wrong input (two inputs of one command can share a choice
  member), rewrote the goal instead, or left the value out. Now, while the reader reads, code lists the value edits the
  reply can mean, with no model call: declared choice members the reply writes (a member's plain plural only when no
  member of that input is that plural), quoted and name-like spans for text inputs, and clears of an optional input the
  reply names with a remove cue; only for the steps the reply names, at most 12. The remote decision model picks among
  them one at a time, or "none of these", at most 4 calls. A pick at or above 0.9 replaces the reader's edit of that
  step's input, and the reader's setting of the same value on another input of that step; the reader's other edits
  stand. The merged edits go through the reader's own checks; when they fail, the reader's reading stands. When the
  reader read nothing, the picks alone are the reading. A value outside the listed candidates is never produced.
- The picks run in a background thread beside the reader (`fastworkflow/review/review_value_picks.py`), under the
  caller's trace context, joined for at most one remote call's own timeout; when the reader raises (a guard question,
  a refusal, a stop) the thread makes no further call and is joined. No key, a failed call (reported once through the
  remote outage notice), no candidate, or a reply a code form reads (`change N: ...`, a yes) makes no change and, in
  the last three cases, no call.
- `FW_REVIEW_VALUE_PICKS=off` turns the stage off; it is on by default and needs `JEV_API_KEY`. Tests run with it off
  (`tests/conftest.py`); its own tests script the remote model.
- `fw.review.edit` gains `value_pick_calls` (0 when the stage did not run) and `value_picks_applied` (the
  `step N: field=value` picks merged, `[]` when none). A span recorded before this has neither key.
- Measured on 46 held-out value-correction review replies and 32 replies that correct no value, live models. Scoring
  each reader reading with and without its picks (the same reading, so the reader's own run-to-run variation is out of
  the comparison): exact 18 to 23 and 25 to 28 in two runs, rows with a wrong change applied 13 to 11 and 7 to 6, and
  no change on the 32. Every reply the picks changed became exact; none got worse. About 1.1 remote calls per reply,
  median 0.16 s, asked while the reader reads.

### A classifier check does not repeat a refused call in the same turn (bd fix-9a84; span contract 71, `fw.parameters` v17)

**Changed**

- A field marked `classifier_confirms` or `classifier_decides` takes the remote check's value whenever the check is
  sure, over what the caller gave or left out. When that value made the command refuse, an agent's retry with the
  field left out was checked again and given the same value, so the same call was refused again; on one benchmark task
  an agent spent 12 to 20 calls this way and then gave up. Now, within one logical turn, the check's choice is withheld
  (the field keeps what the caller gave, or its default when not given) when earlier in the turn the command refused
  that field's value by name (`fastworkflow.Refused(message, field=...)`), or refused a call, naming no field, whose
  values were exactly the values the check's choices would give now. No model call; a value the caller writes is never
  withheld, and a different value the check chooses is set as before.
- Only a command the framework dispatched is remembered: a refusal by its `Input`'s validators at the dispatch (the
  CME's parameter stage) or a `fastworkflow.Refused` raised while it ran. A plan part's draft and a composite's sibling
  calls record nothing. The memory (`fastworkflow/parameters/withheld_checks.py`) is emptied when a logical turn begins
  and is saved with the session under the additive key `refused_check_calls` (no session schema change).
- `fw.parameters` gains `fields_check_withheld` (`{field: value}`, absent when nothing was withheld), and the call's
  `argument_notes` say which value was withheld and why. A span recorded before this has no such key.

### Where a named book is held routes to its command; a lone-candidate value question says how to reject it (bd fix-xa80)

**Changed**

- Library example: `Library/book_by_title` has five more seed phrasings that ask which branch holds a named book, and
  the example's head is retrained with them. On 12 held-out requests of that shape the local head answered the
  right command confidently on 10 (none before, where the only candidate offered was `branch_books`, the command
  that lists a given branch's books). The development intent benchmarks moved by one or two cases either way.
- A part bound as the only candidate (`resolution._bind_only_candidate`) whose values are asked on a turn that is not
  reviewed (a host surface such as REST or MCP with an agent model) ends its question with
  `If this is not the command you meant, reply "you misunderstood".` That reply already reopened the which-command
  question; the line only says so. The part carries a JSON-safe `lone_bound` mark, saved with the session; a command
  the person picks afterwards is asked without the line. No behaviour changed.

### A review reply that asks for several new steps adds them all (bd fix-4cft)

**Changed**

- A free-text review reply the review head routes to `add` is now read by the free-text edit reader too
  (`ProposalReplyPolicy._add_decision`): the head's `add` builds ONE step from the whole reply, so "add a step before
  step 1 and another after it" added one. The reader's reading stands when it adds at least one step (it may also
  change values in the same reply); otherwise the head's one step is added as before. One more planner-role model call
  for such a reply.
- A read `add` that carries two or more goals in its `parts` adds one step per part, in order, at the same place
  (`_normalize_reader_edits`); an `add` with one part is one step as before.
- A read edit that sets a step's means to one of the framework's own review commands (`review_subtasks`,
  `review_proposal`, a `ProposalReview/...` command) is left out and the rest of the reading stands; when it was the
  only edit, the reply is read once more (`_without_review_means`). A workflow's own command of that leaf name
  (`Shelf/review_subtasks`) is not affected.

- The reader's prompt (the `ReadSubTaskEdits` instructions, which `RepairSubTaskEdits` shares) is new. It was optimized
  with DSPy GEPA (light budget) for bedrock/nvidia.nemotron-nano-3-30b, the planner model of every benchmark run here,
  on recorded review replies, then rewritten to name nothing of any one workflow and scored again. Measured live with
  the code changes above, replies read exactly right: held-out tuning replies 23 and 22 of 46 (two runs) against 19 and
  16 with the earlier prompt, and no reply read wrong that the earlier prompt did not; sealed test replies, scored once,
  13 of 38 against 11, with wrong edits 2 to 0. It states the proposal line's format, one `name=value` input edit per
  value, that a step given values gets input edits only, how prose names a value and a choice, when a means is
  from_scratch, and how to answer a repair. Not measured on other planner models.

### A command whose generated parameter examples are all rejected is cached as such (bd fix-74k3)

When every parameter example the model generated for a command parsed and was rejected, nothing was cached, so every
`fastworkflow train` asked the model again for that command and it still ran its parameter extraction with no examples.
When every one of those examples parsed and was refused for its values (a value the request does not write, a
required value left out, a wrong type or a value outside the allowed ones, a field the Input does not have), the
trainer now stores that result in the parameter-example cache under the command's usual key (no accepted example,
the rejected ones, and `all_rejected_reason`, one line saying why: `3 with a required value left out (first_num,
second_num)`), so a later train makes no model call for it; a change to the command's Input or
`--regenerate-utterances` asks again. Each train prints one notice naming the command and the reason, and `fastworkflow
check` prints the same notice from the command's `<command>_param_labeled.json` (`check_param_example_notices`). The
cache summary line adds "N with every example rejected". A response that parsed to no example at all, or one with an
example that did not parse (a model that put a comma after each `.with_inputs("command")`), is still not cached: the
notice then says so and the next train asks again (`param_example_cache.rejected_for_values`).

Also fixed: a command with a `default_factory` field (`Field(default_factory=list)`) stopped `fastworkflow train` with
"Object of type PydanticUndefinedType is not JSON serializable" when its `<command>_param_labeled.json` was written: the
trainer's missing-value example took the field's `default`, which is undefined for such a field. It now takes the
factory's value (`missing_value_example`; not a cache key input). The retail example could not be trained before this. `generate_dspy_examples` is unchanged (its source is a key input of every parameter-example cache entry, so
editing it would make every command ask the model again); its WARNING for such a command still says "Nothing was
cached", which is no longer true. No training signature input changed; no cache format change (an older entry with no
accepted example still reads as a miss).

### A bound part's deviation no longer says the agent ran a command it did not run

When code's own dispatch of a bound part did not reach its command (refused before it ran, no path to its context, or
the command raised), the turn span's `subtask_bindings` deviation always read "code did not run it (...), the agent ran
it instead", also when the agent never ran the command successfully. It now reads "code did not run it (...), and the
agent did not run it either" unless the record carries `agent_ran` (the agent's own successful run of the command); when
that run waited for the user's yes, the text is rewritten when the run is read at the end of the turn. Values only: no
span key was added or removed, and the span contract version is unchanged.

The same holds for a bound part code did not run because a required value was unbound (bd fix-fp7d): its deviation
read "unbound X, the agent ran it instead" without checking. It now reads "unbound X, the agent ran it instead" only
when the agent's own run of the command succeeded (recorded under `agent_ran`, as for a dispatch that did not
succeed), else "unbound X, and the agent did not run it either"; a run that waited for the user's yes is read at the
end of the turn and rewrites the text. Values only, as above.

### The finish check no longer sends the agent back to re-run a bound step code's dispatch was refused for (bd fix-ptmn)

In a part bound to one command, the finish check met the step only with a successful run with the shown values, so
when code's own dispatch of it was refused (or the command failed) the agent's first finish was sent back with "Step 1
(X) was not run: run it now", also after the agent had run the command successfully with corrected values. Now, only
when code's own dispatch of the step ran and was refused or failed, the step is also met by any successful run of its
command in the run (a different command or a failed run does not meet it); with none, the note says "Step 1 (X) could
not be run with the shown values: <what the dispatch answered>" and tells the agent not to run it again with those
values, but to run it with corrected values when it has them or else finish and report it as not done. A step code's
dispatch never reached (no path to its context) or never tried is held as before. Still one finish review per run.
The `finish_check` offload event lists such steps under `unmet_refused` (`unmet_not_executed` lists only the others).
No model call, no span change.

### A step code wrote is never read by the extraction model; the given-check reads the request without the retry's note (bd fix-n5mw, fix-jwzj)

**Fixed**

- A part bound to an execution command, run by code (`by_code`), whose value fails its field's own constraint
  (`Field(pattern=...)`, `gt`/`lt`, `max_length`, a `Literal` it is not a member of, a type it does not convert to, a
  field validator) was sent to the parameter-extraction model (two calls seen) when `fill.from_key_values` gave up on
  it. With code-written text the form now keeps such a value as written (`fill.unchecked_model`) and the one validation
  step refuses it by name, with no model call; the dispatch fails and the agent takes the part over as for any failed
  code dispatch. With `by_code` in the context the CME's parameter stage never calls the extraction model: a
  code-written line no code form reads ends as a failed output (`ParameterExtraction._unread_code_step`), and the bare
  command name binds no value, so validation names each required value missing. The agent's
  own typed calls and the "/" path are unchanged.
- On the one second extraction pass the remote "was this value given" check (`signatures.fields_not_given`) read the
  request with the retry's note after it ("A first extraction from this command was refused: ..."). It now reads the
  request alone on both passes (`InputForParamExtraction.request_text`, set by `fill.fill`); the extractor still reads
  the note. This changes what a model reads; no accuracy claim is made here.

**Changed (pinned outputs)**

- `tests/fixtures/parameter_pipeline_equivalence.json`: the second recorded statement of the given-check in the eleven
  cases with a second pass and a check is now the request without the note; six `impl-agent_code-*` cases whose
  code-written text no code form reads (prose, a lone positional value) end as "<command> was not run: its values could
  not be read ..." with no model call, and `impl-agent_code-bare-required-llm` (the bare command name) gives the same
  "missing query" output with no model call; `form-key_value_code-050` (a code-written `start='x'` for an `int`) binds
  with the value kept as written instead of giving up.

### The review's free-text reader keeps more of what a reply says (bd fix-9cip)

**Fixed**

- A read edit of several inputs that clears one of them (`kind=member, linked_name=`) keeps the clear; the merge of the
  reader's input edits lost it (`review_proposals._dedupe_engine_edits`).
- A quoted text that is a declared choice of an input of the step's command (`'science'` for a `shelf` that declares
  it) is never written into the step's name: it is the value of the one input that declares it when that input is
  open (`open_values`) and the reader's edits leave it alone, and otherwise it is written nowhere
  (`_apply_quoted_names_from_reply`). A quoted text that is no declared choice is read as before.

**Changed**

- One bare value (no input name) in a read edit of a step with exactly one open value is that value; with two open
  values it is refused as before (`_bare_value_to_the_one_open_input`).
- When the reply clearly says which steps to remove, a read drop of a step the reply names but does not remove
  (`remove step 2 ... I want step 1 as shown` read as dropping step 1) is not applied (`_guard_removals`).
- A read `add` after a step beyond the last adds at the end (`_proposed_edits_to_engine`).

Typed edits (`change N: ...`, `add after N: ...`) are read by code and are unchanged. Measured by replaying the
post-model layers on the recorded reader output of the selection set of `scripts/experiments/score_review_reader.py`
(one workflow, one answerer persona; 113 replayed rows): exact 37 -> 43, one wrong -> partial, no row gained an edit
its label does not expect. The replay now gives each bound step the open values the user was shown.

### A `</think>` inside a model's answer no longer costs a JSON retry (bd fix-96h4)

**Fixed**

- The agent's adapters cut a reply at a leaked-thinking marker (`</think>`) and parse what follows it. When the model
  ended a field with the marker and wrote its other fields after it, the cut lost the fields before the marker, the
  reply failed to parse and DSPy retried with the JSON adapter (one more model call, a re-sampled answer). The cut is
  still parsed first, unchanged; only when it does not parse is the reply kept whole without the marker, and only when
  the marker sits inside ONE answer: exactly one marker, and for the chat format nothing before the first header, only
  declared output fields (and `completed`) as headers, none written twice, and a declared field on both sides of the
  marker; for the JSON format text on both sides and the whole reply one strict JSON object with no key written twice
  (`agent/chat_adapter.py`, `_chat_answer_around_marker`, `_json_answer_around_marker`). A reply that parsed before parses
  the same; a draft of the answer, thinking prose before the first header, or a marker with nothing after it is still
  an error and still gets the JSON retry.

### A declared choice and a name are read as they are shown (bd fix-gl1b, fix-3ybn, fix-dxhw)

**Fixed**

- A declared choice written with spaces, hyphens, dashes or another case (`first time`, `First-Time`) is its declared
  spelling (`first_time`) on every path: extraction (`Literal` and `Enum`), the guards, the reply reader, the review's
  choice check, the vocabulary's choice test and the written-in-the-request test before the remote "was this value
  given" check. One key, `rules.member_key`; two members with one key match nothing; a member inside a longer text
  ("not first time") is still refused.
- A reply names a field as the question shows it: `member uid: m7` (any case, spaces, hyphens or the author's
  `Field(title=...)`) fills `member_uid` when the question listed it, and the review's `change 1: member uid=m7` and
  `change 1: inputs=Member-UID=m7` set the declared input of step 1. A which-command reply such as
  `Open book (Library/open_book)` or `set properties (TodoList)` picks that command.

**Changed**

- Person-facing text names commands and fields by their display name (`fastworkflow.utils.display_names`): the
  parameter question ("I can't run member report (Library/member_report) yet ... Which member UID should I use?", not
  "Library/member report"),
  the which-command question (`1. Open book (Library/open_book): ...`; "Did you mean the command 'open book'
  (Library/open_book)?"), the review's lines ("runs open book (Library/open_book)", "Closest: find member (Library/find_member).", "Step 2,
  runs member report (Library/member_report): member UID is missing.") and the chat page's review card and
  which-command buttons. The raw name stays beside it wherever a person may type it, and agent text, model prompts,
  training rows, payload data and no-agent answer text keep raw names.
- One rule says when that raw name is shown (`display_names.with_raw` and `raw_suffix`; the chat page's
  `tmWithRawName` and `tmRawSuffix`): it is left out exactly when it is identical to the text shown, compared exactly,
  so a difference in case keeps it. The review's "runs X" line (and the blocked-step sentence that repeats it) followed
  a different rule from its "Closest:" list and always added the raw name: a command named `list` read "runs list
  (list)" and now reads "runs list", as "Closest:" already did; `A` still reads "runs a (A)". The parameter question's
  command, the which-command list ("List (list)": the capital keeps it), "Did you mean the command 'list'?" and the chat
  page's review card and which-command buttons use the same rule (`tests/fixtures/display_with_raw.json`, one table read
  by `tests/test_display_names.py` and the review card's DOM test).

### The splitter is given no job list; the gate's list is names only above 63 commands (bd fix-5tmy, fix-ourv)

Given the workflow's commands as `job_types`, the splitter sometimes wrote a step in the list's `- name: description`
shape instead of the user's words (a replay of four library requests: 14 such steps of 41 with the list, 0 of 50
without). The splitter and its demos now get `job_types` "(none)" (`workflow_agent.SPLITTER_JOB_TYPES`); its rules are
unchanged. The one-job gate keeps the list (`_job_types_for`), which is now `- name` lines only when the scope path has
`intent_detector.MATCHER_MAX_OPTIONS` (64) commands or more, so the gate is never given more described commands than one
matcher call; the bundled workflows are under it, so their gate prompt is unchanged.

### A composite's sibling calls are on its `fw.command` span (bd fix-9mb7; span contract 70, `fw.command` v8)

The calls a command makes through `fastworkflow.call_response_generator` still have no span of their own (a loop can
make thousands); the command's own `fw.command` span now carries them as one aggregate: `sibling_calls`, one entry per
distinct sibling command in the order of its first call, `{command, writes, calls, failed, refused, ms, max_ms, max_at,
first_failure: {at, message}}`, and `sibling_call_count`, the calls counted. `refused` counts calls whose passed values
the sibling's `Input` refused before it ran; `failed` counts calls whose output failed or that raised (the exception's
type name is the message); an `ask_user` suspension is not counted. `max_at` and `first_failure.at` are call ordinals
within the command, so they name the slow or failing iteration of a loop. Nested composites are all recorded on the
outermost command's span. A command that called no sibling writes `[]` and 0; a span recorded before this has neither
key. A direct call with no span open records nothing. The per-call order across different siblings and their
parameters are not kept.

### The finish check: a conditional plan step claims no run (bd fix-0jnk)

`finish_check.attribute_rows` gives runs to command steps only. A conditional step ("only when ...", "if needed",
"(skip when ...)") is held to nothing, but it used to take a run of its command, so it could take the only run of a
later plain step naming the same command and that step was named unmet in the finish note.

### Planning commands are removed; a job of several steps is a composite command (BREAKING)

fastWorkflow has one kind of command: a `Signature` and a `ResponseGenerator`. A job of several steps is one
execution command whose own code runs every step (a **composite command**). Tutorial:
[docs/tutorials/composite_commands/README.md](docs/tutorials/composite_commands/README.md); skill:
`fastworkflow/skills_for_coding_fastworkflows/author-composite-commands/SKILL.md`.

**Removed (BREAKING; these shipped in 4.0.0)**

- Planning commands: the `fastworkflow.planning` package and everything in it (`PlanGenerator`, phases, `@phase`,
  `__phases__`, the step helpers `run`, `when` and `do_not_run`, typed phase facts, `__result__`). A command file
  holds a `ResponseGenerator`; a file that defines `class PlanGenerator` is not a command. The field-option types,
  `UserApproval`, `descends_to`, `user_approval_for_execution`, `writes` and `UiOptions` are imported from
  `fastworkflow`; `count` and `count_and_names_read` are `fastworkflow.count` and `fastworkflow.count_and_names_read`.
- `fastworkflow command run-code`. To run one command with no model in a test, call
  `CommandExecutor.perform_action`.
- `fastworkflow command preview` and its pages, with no alias. `fastworkflow check` and `fastworkflow object_model`
  (under **Changed**) do what is left of it.
- The setting `FW_TURN_MAX_STEPS` (no longer read).
- The question kind `phase_step` and its artifact.
- The training tools that scored the planning listing and the planning-command match (`fastworkflow/train/score_listing.py`,
  `score_planning_match.py`, `planning_step1.py`, `planning_test_set.py`).
- The span envelope attribute `frame_alias` (a turn has one frame).

**Added**

- **`fastworkflow.call_response_generator(response_generator, workflow, command, command_parameters=None, *,
  command_name="")`** runs a sibling command from inside a command and returns its `CommandOutput`. The sibling is
  named by an instance of its `ResponseGenerator`, imported from its command file. `command` is the calling command's
  own text (for a part bound to it, the part's checked text), passed on unchanged. A `dict` of values is validated by the sibling's `Input` (field types,
  `Field(pattern=...)`, its validators and their rewrites), and the sibling gets the validated instance with its
  defaults; a refusal raises `fastworkflow.Refused` with the validator's message and field, and a key that is no field
  of the `Input` raises `TypeError`. An `Input` instance is passed as it is. A `Refused` the sibling raises while it
  runs comes back as a failed output (`success` False).
- **`given_by_code` in the validation context**: True for the values a composite passes, False on every other path.
  The extraction guards that catch a model inventing a value (the written-in-the-request check of a
  `copied_from_command_text` or `record_named_in_command_text` field, its duplicate rule, the template-token, pronoun
  and field-name screens) do not run on them; every check of the value itself does. A validator of your own that
  compares a value with `command_text` skips that comparison when `info.context.get("given_by_code")` is set.
- **The per-mark guard.** Every call is checked against the outermost command the framework dispatched, one mark at a
  time: a `@writes` sibling needs `@writes` on that command, and a sibling marked `@user_approval_for_execution` needs
  that mark on it at the same level or a stricter one (`REQUIRED_ALWAYS` is stricter than `REQUIRED_UNTIL_DELEGATED`).
  A call that breaks a rule raises `RuntimeError` naming both commands. A direct call with no command running (a test,
  a script) is not checked, and the calls nested in it are checked against it.
- **A composite is one command to the runtime.** Its siblings get no approval, review, policy-table check or
  `fw.command` span of their own; the composite's own cover the whole job.
- **`fastworkflow.preserve_record(workflow)`**, a context manager that puts the session back on the record it stood
  on when the block exits, normally or by an exception, so a composite that opens records passes the move check
  without declaring a move.
- **`fastworkflow.bulleted_answer`** beside `fastworkflow.count` and `count_and_names_read`
  (`fastworkflow/utils/answer_text.py`).

**Changed**

- **A bound execution command's own response is the answer.** A turn's part bound to one execution command with its
  values settled before the run (the user named it, the local or remote model was confident of it, it was picked at
  the which-command question, or it was accepted in the review) runs that command once, and when the command ran, its
  response is the part's answer with no model call, in agent mode too. `fw.run.part` `answered_by` and `fw.answer`
  `written_by` are then `code`. The agent takes over only when a required value is unbound, the command fails or
  refuses, or code finds no path to its context. Write each command's response for the person who reads it.
- **Values settled before the run are not judged again.** At run time they are validated (the guards that read the
  values, type and pattern checks, the `Input`'s validators with their rewrites), but no `classifier_confirms` or
  `classifier_decides` verdict is asked for and no `classifier_decides` value is reset to its default. The `/` path
  and the agent's own tool calls keep those checks.
- **A bound part's run reads the text the gate checked.** The `Input` validators of a part bound to an execution
  command read as `command_text` the step's goal and the values the user typed (`review_proposals.checked_text`, the
  text the gate's check and the review used), never the typed line code dispatches, and the command gets that text as
  its `command` (so a composite forwards it to its callees). A value the review showed and the gate accepted runs
  unchanged; one the request does not support is refused at the gate. The agent's own tool calls and the `/` path keep
  their own text.
- **The one-job gate and the splitter are given the commands a request can ask for.** Their job list
  (`job_types`) is one `- name: description` line per application command of the request's scope path (where the
  workflow stands; core and review commands left out), the description being the command's `Signature` docstring on
  one line. It is "(none)" only with no workflow.
- **The review blocks on an open value of a bound execution step (agent mode).** A missing required value that no
  `from_command_output` field fills, and a validator's refusal that names a field, block the accept until the value
  is given or the step is handed to the agent with `agent N`. A missing value another command's output fills, and a
  guard's refusal, are left to the agent. An unattended turn runs as drafted.
- **Every workflow does a full retrain on its next `fastworkflow train`** (`model_pipeline_training.py`, a
  training-signature input, changed). With the rows and generation caches unchanged, the retrain of the library example
  made no generation call and wrote byte-identical head files. Heads trained before still load.
- **A composite competes with the other execution commands in intent detection.** Give each composite seed utterances
  (`plain_utterances`) that name the record or the job it serves, retrain, and read the training report's most
  confused pairs. A workflow whose full command listing passes `run_listing.FULL_LISTING_MAX_CHARS` (11,000
  characters) gets the shortlist of the commands its trained heads pick instead of the full listing.
- **Checking a workflow and its object model page.** `fastworkflow check <workflow>` writes nothing, prints every load
  problem, `from_command_output` source that is not found, kind-list warning and notice, and exits 1 on a problem or on
  an object model page that is stale (or missing, when `--out DIR` names its folder; with no `--out` the page at the
  default place is checked only when it exists). `fastworkflow object_model <workflow> [--out DIR]` writes the page to
  `docs/object_models/<workflow>.md` next to the workflow folder (or `DIR/<workflow>.md`). Move a page kept in
  `docs/command_previews/_object_models/` there, or regenerate it.
- **Wire.** `GET /command_schemas` (MCP `get_command_schemas`) lists `kind: "execution"` for every command. A
  capability question ("what can you do?") is an ordinary turn; the unused capability-answer helpers and the
  `capabilities` artifact are gone.
- **Wire names that never shipped in a release are renamed**, with no alias: the which-command question's
  `question_kind` and artifact `plan_choice` are `command_choice`; the parameter question's `question_kind`
  `planning_parameter` is `parameter`; an ad hoc `fw_not_run` entry's `available_plans` is `available_commands`.
- **Python names.** `PlanningCommandCommand` is `StatedCommand`, `PlanningCommandInputError` `CommandInputError`,
  `PlanningCommandCallError` `CommandCallError`, `PlanningCommandFormatError` `CommandFormatError`
  (`fastworkflow.parameters.command_arguments`); `check.check_plan` is `check.check_stated`, `check.check_execution`
  `check.check_extracted`, `command_arguments.execution_command` `command_arguments.stated_input`,
  `parameter_clarification.planning_question` `values_question`, `no_agent_mode.available_plans`
  `available_commands`.
- **The review's edit reader** is no longer given a list of planning commands. `RESERVED_NAMES` is only `reasoning`.
- **Saved sessions.** The session blob's `SCHEMA_VERSION` is 11; a suspended session saved by an earlier version is
  not read (`IncompatibleSessionState`): the server discards it with one error line and that channel starts clean.
- **Span store.** `SPAN_CONTRACT_VERSION` is 66. Spans recorded before may carry keys the framework's readers no longer
  read.

**Measured** (same models, harness and graders; each run twice):

- Library example, 32 tasks in agent mode: 29/31 tasks passed (30/30 with the retrained head), with about 2.6 model
  calls, 0.25 to 0.33 questions and 0.22 reviews per turn.
- A large external private workflow, 133 tasks: 130/128 passed, with 0.44 to 0.45 questions and 0.27 to 0.30 reviews
  per turn, and 10.3 to 10.4 model calls per turn. Routing misroutes were 14/16 of 664 requests, after its composites
  were given seed utterances that name their record.

### Other changes since 4.0.0

- **A value the bound command's own validators rewrite at the run is recorded as a rewrite, not as a deviation (bd
  fix-btvd).** The turn span's `subtask_bindings` record now names such values under `rewritten`
  (`{field: {shown, ran}}`, worked out before the run with no model call, `review_proposals.validator_rewrites`), so
  "ran a value other than the one shown" and `match` false mean a change the validators did not make; what the review
  shows and what runs are unchanged (span contract 67, `fw.turn` v11).
- **A bound step whose command failed with the shown values is no longer recorded as having run other values (bd
  fix-noiw).** A `subtask_bindings` record's `ran` comes from code's own dispatch only; the command's own failure is
  under `failed` and the agent's later run of the command under `agent_ran` (span contract 69, `fw.turn` v12).
- **A value a command's validator refuses is shown in the review with the names it offers, and one reply or one click
  takes one (bd fix-bu7d).** "tell me about rja patel" bound to `Library/member_report`, whose validator refused the
  drafted name ("no member matches 'rja patel' (did you mean Raj Patel?)"), and the review showed "the required value
  'member' is missing" with an empty box. Four changes.
  (1) The refused value is kept, for both kinds of command. A drafted value a VALIDATOR of the command refused is held in the hidden `SubTask.refused_values`, and `review_proposals.rechecked` (the one place a review item is checked) reads it back, so the review says
  "Cannot run as shown: no member matches ..." and the payload row is `refused` with the value. The one second
  extraction pass no longer turns a validator's refusal into "missing": a value a validator refused
  (`pipeline.Verdict.by_validator`) that the second fill withdraws is put back and judged again; a guard-refused value
  the model withdraws stays withdrawn.
  (2) Suggestions are data. `fastworkflow.Refused(message, field=, suggestions=[...])` (a list of text values, exactly
  one field) carries the values a refusal offers; `rechecked` stores them as the hidden `check_suggestions`; the
  review line gives each as the reply that takes it; the payload's `fields` rows gain `suggestions` (`[]` unless the
  row is `refused`), and the gate's and the "/" path's `parameter_request` gains `suggestions` = `{field: [values]}`
  (absent when empty). The library's `_shared/names.py` passes the closest names of a misspelt member, book or author,
  and `_shared/branches.py` those of a misspelt branch (it raises `Refused` on `branch` when a branch is close, the
  same message as before; no command file changed, so no retrain).
  (3) The offered name alone is a reply. When a review has exactly ONE refused value with suggestions
  (`review_proposals.offered_value`), a reply that is, whole, one of the offered names is read in code as
  `change N: inputs=<field>=<name>` in the offer's spelling (`review_engine.bare_name_edit`; case, one pair of
  surrounding quotes and a trailing `.` or `!` ignored), after every other form code reads, which wins, and before the
  review head and any model; a listed number is not read; `reply_forms` lists each such name as kind `offered_value`.
  On the gate's and the "/" path's value question a reply that is exactly a value offered for the ONE open field is
  that value, with no remote read (`read.Slot.offered`).
  (4) **Behaviour change: a reply can give values and run.** A reply that only gives values, read in code (typed
  `change N: <field>=...` clauses or the bare name), on a review that some step blocked, after which no step blocks,
  runs the turn in that reply when the turn needs no explicit yes; before, every edit was shown back and a second
  reply, `yes`, ran it. A turn that changes data still shows the review once more for the explicit yes, and every
  other edit (a goal, drop, merge, split, means, hand-over, starting plan, anything a model read, and a value edit of
  a review that could already be accepted) is shown back as before. The closing line of a refused accept now ends
  "Then reply yes if the review is shown again." The `fw.review.reply` span of such a reply has `read_as` `accept`
  with `reason` `typed edits`: no key or value was added, so the span contract stays at 65.
  (5) **Behaviour change: a value a reply gives is validated before the part runs.** At the gate's value question the values a reply completes the question with are judged by the check the first question
  came from (the guards, then the command's own validators: `resolution._checked_as_first_asked`). A value the
  validator refuses, required or optional, is asked about again with the refused text, the reason and the offered
  values; before, the part ran, was refused at run time and ended as not run. A value refused twice in a row stops
  (the asking rule is unchanged), and the stop names the refusal: "it cannot run as planned (no member matches
  'rjaa patel' (did you mean Raj Patel?)), and no usable reply was given", never "missing required argument" for a
  value that was given. Wording: a guard's reason keeps what the guard said ("the count 99 is not a number the
  request writes (3, 4)", "the kind must be one of: book, member" on the "/" path too) where it read "... is not
  valid"; a refused value is quoted from the refusal, never as `''`; a validator's refusal that names several fields
  is said once ("I can't run X yet: <message>. What should the a and b be?").
  The chat page: on the review card a refused field keeps its box (prefilled with the refused value, free text
  allowed) and shows the offered values as buttons under it ("Did you mean:"). A click sends the name alone when the
  server reads it as a bare reply (`reply_forms` kind `offered_value`) and nothing else on the card was changed;
  otherwise (two or more refused values with suggestions, or another edit waiting) it fills the box and
  **Apply changes** sends every edit in one reply, so a click never discards an edit. The "/" parameter form and the gate's value form show `parameter_request.suggestions` the same way: with one open value
  and no other field changed a click sends the value as the whole reply, else it fills the field
  (`tmOfferedButtons`, `tmParameterSuggestions` in `256-chat-forms.js`). The terminal needs no change: it prints the
  review text, and the name typed at the prompt is the reply.
  **Wording change:** a refused parameter's line reads
  `- member (required): not usable: <reason>` (it ended at `not usable`), and that parameter's row in
  `parameter_request.parameters` gains `why` (the reason) and carries the refused text as `value` when the framework
  holds it (`Extraction.refused`, set by `review_proposals.open_values`; null before), as a review field row does; no
  other row and no other key changed, and a refused value is still never in `values`. The chat form shows the refused
  text in its box with "Not accepted: <reason>", and **Run** does not send that text back unchanged. The frozen table
  `tests/fixtures/parameter_ask_read_equivalence.json` was recorded again: 28 rows (70 confirm questions) moved, each
  only by that reason and that key.
  The two parameter questions (the gate's and the "/" path's) now say the same of a refused value, on
  the first ask and when asked again. The gate's and the "/" path's `parameter_request` gain the additive key
  `refused` = `{field: {"value": <the refused text>, "why": <the reason>}}` (absent when no refused text is known;
  `Extraction.refused_rows`), and their chat forms show it (`tmParameterRefused`: the box
  prefilled, "Not accepted: <why>", the refused text never sent back unchanged). A refusal the reply leaves as it was
  stands when the question is asked again, with its reason, refused text and offered values, instead of reading as
  "missing" (`parameter_clarification._standing`; the loop's saved state gains `refused` and `reason`). Both frozen tables were recorded
  again, every difference checked by script: `parameter_ask_read_equivalence.json` (14 confirm rows: the reworded
  reason in the line and `why`, and `value` now the refused text; 131 rows gain `refused`; 28 loop states gain the two
  keys) and `parameter_pipeline_equivalence.json` (24 cases gain `refused`, 30 loop states the two keys; no text moved).
  `tests/test_parameter_request_artifact.py::test_a_field_refusal_is_reported_as_invalid` gains the key.
  Five existing tests changed their expectation because a value-only reply now runs:
  `test_no_agent_review.py::test_accepting_runs_the_runnable_item_and_returns_the_ad_hoc_item_as_a_stop`,
  `test_resolve_before_review.py::test_a_part_the_review_accepted_is_recorded_confirmed_and_a_part_the_user_picked_is_a_user_choice`,
  `test_review_accept_blocked.py::test_an_edit_or_a_decline_is_not_refused`,
  `test_review_write_needs_yes.py::test_an_accept_refused_for_a_missing_value_is_shown_alone_then_heads_the_steps` and
  `test_pending_prompt_description.py` (its `_no_agent_review` helper adds an edit that is no value, so the review it
  describes stays out; its row keys gain `suggestions`). Two more pin the reworded closing line
  (`test_review_accept_blocked.py`) and one the review line of a misspelt typed name
  (`test_drafted_subtask_inputs.py::test_a_misspelt_name_the_user_typed_is_the_validators_refusal`). New tests:
  `tests/test_review_offered_value.py`, `tests/test_review_offered_value_turns.py` (the terminal included), and the
  DOM tests of the review card and the three parameter forms. No retrain, no re-record.

- **The review shows an editable starting plan for each step that goes to the agent, and the run uses it (bd fix-5puk,
  stages 1 to 4).** A reviewed step the agent works out (no command matched, handed to the agent, or the request kept whole)
  that reads no earlier step's output and is not a joined item still as drafted gets the planner's text plan when the
  review opens, in agent and no-agent mode alike (`WorkflowExecutionContext._starting_plan`, which replaces
  `_plan_preview`, `_ad_hoc_plan_previews` and `_turn_plan_previews`; its `fw.plan` span carries `trigger` "review"
  under `fw.review`), and again after an edit only when the step's goal, outcome, inputs, closest commands or hand-over
  changed. The review shows it in full under the step ("Starting plan (the agent starts here and revises it as it
  goes; ...)", "Suggested plan (not run here):" with no agent model; no line when the planner made none). The reply
  `starting plan N: <steps>` (alias `change N: starting_plan=<steps>`) is read in code before every other reader and
  replaces it; `starting plan N: reset` restores the planner's; a bound, linked or joined step and an empty plan are
  refused. The plans are hidden `SubTask` fields (`planner_plan`, `user_plan`, `plan_key`), absent from the binding
  when empty (a review with no ad hoc step keeps its fingerprint); the payload item gains `starting_plan` =
  `{text, by, editable, note}` and `reply_forms` a `starting_plan` form; no-agent `plan_preview` is the shown plan,
  planned from the step's run text. The run (stage 2, owner decisions D1 to D3) uses the plan the review showed: an
  offered step's first run makes no planner call; the agent gets the step's run
  text with the plan as "Execute these next steps:" (`workflow_agent.next_steps_query`, extracted from
  `build_query_with_next_steps`, so the text has the shape it always had) plus the closest-commands hint as before;
  the plan is the run's initial plan, so the finish check reminds the agent once of a command the plan (the user's
  included) names that it did not run; and the run's `fw.plan` carries `trigger` "initial" and `plan_source` "review"
  (the planner's, unedited) or "user" (the user's), with no model, its id on the steps that follow. With no agent model
  the not-run entry's `suggested_plan` is the shown plan (`== plan_preview`, the user's when edited): one planner call
  per ad hoc step where there were two. A step the review showed no plan for (the planner made none or failed, a step
  reading an earlier step, a joined item, don't split's at-once run) plans at its run as before; hand-off continuations
  and every re-plan are unchanged. A distillation pass's plan capture holds the plan that ran, never the review's
  preview. No retrain, no re-record.
  The spans (stage 3): span contract 65, `fw.plan` v12, new values and no new attribute: `trigger` "review" (the
  review's starting plan: a model call, kind `llm`, under `fw.review`, or `fw.review.revision` after an edit) and
  `plan_source` "review" / "user" (the run's first plan of that step: trigger "initial", no model, kind `internal`, so
  no reader that sorts by kind takes it for a model call; model calls are counted by their `fw.llm.call` spans). A
  reviewed ad hoc step therefore has two `fw.plan` spans, and every reader that counts plans or re-plans or reads the
  first plan counts the run's only: the consistency comparison's plan segments (`consistency._plan_segments`: the
  review's plan is neither a re-plan nor counted twice) and the distillation reconstruction
  (`distillation_trace._run_plans`: the run's plan stays "the first plan", and the planning feedback anchors on the
  plans that ran). The debug page labels the review's plan "Planning (review)" (was "Replanning") and its model call
  "planning (review)". The grading skill's losses script reads `fw.plan` (it read the pre-63 name) and skips the
  review's plan, so a reviewed turn's `plan_source` is the run's, not "mixed".
  The chat card (stage 4, `262-chat-review.js`): a step whose payload carries `starting_plan.text` gets a collapsed
  "Starting plan" box holding the plan in a growing textarea that keeps its new lines (read-only when `editable` is
  false), the line "The agent starts here and revises it as it goes." ("Suggested plan; it is not run here." with no
  agent model), an "edited" chip when the user wrote it and "Use the planner's plan", which sends `starting plan N:
  reset`. Editing it makes the button "Apply changes"; `tmComposeReviewEdits` appends each changed plan as `starting
  plan N: <text>` after every other clause, each form on its own line, the text as typed; an emptied plan is not sent
  (marked, and put back on blur), and a plan holding a line or a `;` piece that begins `starting plan M:` (or `change M:
  starting_plan=`), which would start another step's plan, or that is only `reset`, is refused on the field. Unticking
  "Use <command>" on a bound step shows "Its starting plan is made when you apply changes."; a skipped step sends no
  plan, "Don't split" only its reply, a handed-over step's plan box shows while it is unticked, and a plan never
  blocks. The payload's one addition: a step that goes to the agent and reads an earlier step's output (agent mode)
  carries `starting_plan` = `{text: "", by: "", editable: false, note: "Its starting plan is made when it runs, after
  step M."}`, the review text's line, which the card shows with no box (`prompt_payloads._starting_plan_data`). The
  shared grammar fixture (`tests/fixtures/review_form_edits.json`) gains the composed plan replies, read through the
  server's first reader (`_starting_plan_decision`) in `tests/test_review_reply_grammar.py`.

- **The review: hand a step to the agent, values in the review, and don't split (bd fix-tlny, the epic; the entries
  below, fix-tlny.1 to .9, are its parts).** What a user sees now, on an attended turn the framework reviews: the
  which-command questions come first, as before; then no value question is asked (.5), and the review shows each bound
  step's open values (a value missing or refused) and refuses every accept while one is open (.4). From the review the
  user gives an open value (`change N: <name>=<value>`, or the chat card's fields, .8), hands a step to the agent
  (`agent N`, .3: the step loses its command and its values; `step N: use <command>` puts the command back), or, on a
  review of a request that was split, sends the request as written to the agent as one step (`don't split`, .6);
  `yes` runs, `no` declines. With no agent model a step handed to the agent, or a request kept whole, is not run here
  and comes back as a `fw_not_run` entry with a suggested plan. A turn that is not reviewed (one part the user named or picked, the fast path, a turn nobody can review) keeps its value questions in today's order. The
  review payload carries the same facts as data (.7), and the spans say where each part's values were settled (.9,
  span contract 64). Documentation sweep (bd fix-tlny.10; docs only): `AGENTS.md` (the turn's resolution paragraph
  made one description: the turns with no review listed once; a picked plan's values and the parameter loop's entry
  are asked only on a turn that will not be reviewed; the hand-over forms are the stated way to an ad hoc step),
  `docs/unified_command_pipeline_design.md`, `docs/design_idioms/r-turn.html` (the example review shows the request
  and hand-over lines; the replies `agent N`, `don't split` and `step N: use <command>` on a handed step) and
  `e-input.html`, `docs/parameter_pipeline_design.md` (open values: one reader for the gate, the review and its
  accept), `docs/pending_state_design.md`, `docs/run_chatbot_cli_parity.md`, the README, the FastAPI architecture doc,
  the planning-command tutorials 9 and 14, and the skills integrate-chat-agent, grade-benchmark-runs,
  debug-workflow-conversations (its span catalog gains the contract 64 keys) and create-workflow-benchmarks (what a
  scripted responder must reply to a review with an open value). Question counts of an attended benchmark shift by
  construction (fewer value questions, more review rounds, a single reviewed part shows its review first): compare
  only runs of the same build.

- **Span contract 64: the spans say where a part's values were settled, which steps were handed to the agent and
  whether the request was kept whole (bd fix-tlny.9).** `fw.resolve` (v2) gains `values_asked` (the value questions put
  before the run, from `PlanResolution.values_asked`, the fast path's included; `asked` still counts which-command
  questions only, which is why a turn could show `asked: 0` beside its value questions) and `values_in_review` (the
  bound steps the review shows with an open value, `review_proposals.open_values`); `fw.resolve.part` (v2) gains
  `values` (`asked`, `in_review`, `complete`, or null for an ad hoc part, a dropped part never asked and the direct
  path's part; a part asked carries `values_asked` in the saved resolution); `fw.review` (v2) gains `handed_to_agent`
  (steps of the accepted proposal with `handed_from`) and `as_written` (the accepted proposal is the request kept
  whole), null while the review is not accepted; `fw.review.reply` (v2) documents the `reason` values `values missing`
  (`read_as` refused) and `as written`; `fw.run.part` (v2) gains `handed_from` (a step handed to the agent in the review,
  or a joined item's leaf with an open value). Fixed: a don't-split reply's `explicit_yes_required` was worked out on the
  split proposal, so it could say True when the one-step proposal the verdict was judged on needed no yes
  (`review_engine._judged_proposal`). No behaviour change otherwise. Tests in `tests/test_values_in_the_review.py`,
  `tests/test_handed_step_run.py`, `tests/test_review_dont_split.py` and `tests/test_span_contract_versioning.py`;
  README's span tree updated.

- **On a turn that will be reviewed, no value question is asked before the review: the review shows each bound step's
  open values (bd fix-tlny.5).** The resolution (`_workflows/plan_metadata_extraction/resolution.py`) now walks the
  parts twice. The first pass asks only which command each part gets; a part that reaches its values stage is left open.
  Then `resolution.will_review` (the test `WorkflowExecutionContext._after_resolution` now decides with: a kept part, somebody can review (`Turn.can_review`, from `waiting.can_review`), not a single part the user picked or
  the fast path took, and with no agent model not every part ad hoc) decides. Reviewed: every open part's item is
  `review_proposals.rechecked` and the review opens, showing the open values, which block the accept (bd fix-tlny.4).
  Not reviewed: a second pass asks the values part by part, after every which-command question. A turn nobody can review is decided "not reviewed" before any question, so a host surface (REST, MCP) with an agent model,
  which can answer a question but gets no review, keeps its value questions in today's order. New record fields, all
  with defaults (no session schema change): `PlanResolution.reviewed` (None until decided) and `values_asked`, each
  part's `intent_done`, and `resolution.Turn.can_review` (default False, so a `Turn` built by hand keeps today's order).
  A joined item over the split's cap that the review left as drafted runs its leaves as before, but a leaf whose values
  are open (`open_values` of its `rechecked` facts) is handed to the agent (`handed_to_agent`, `handed_from` the command
  it was drafted for; with no agent model it is not run here), since nobody reviewed it and nothing asks
  (`review_proposals.expand_joined_parts(no_agent=)`). Visible change: a multi-part or reviewed single-part turn no
  longer opens with value questions; a client that answered them now gives the values in the review (`change N:
  <name>=<value>`, or the chat card's fields), or hands the step to the agent (`agent N`). Tests: new `tests/test_values_in_the_review.py`; five tests whose subject was a
  value question before a review were replaced, with the owner's approval, by tests of the same cases on an unreviewed
  part plus `agent N` in the review; about thirty more updated for the new order (the gate's value-question tests now
  drive a fast-path single part, which is still asked at the gate). Documented in `AGENTS.md`,
  `docs/unified_command_pipeline_design.md`, `docs/design_idioms/r-turn.html` and
  `docs/pending_state_design.md`.

- **The chat review card draws each step's values with their state, blocks "Run as shown" while a step cannot run, and
  adds a "Use <command>" checkbox per step and "Don't split" (bd fix-tlny.8; the chat page only, no server change).**
  The card (`run_chatbot/static/src/262-chat-review.js`) reads the payload keys of fix-tlny.7 when they are there; a
  payload without them draws exactly as before. A bound step's declared fields are drawn by state: a given value is
  today's editable line, an earlier step's value reads "from step N", a missing one is an empty line (or a select for
  declared choices and a yes/no for a `bool`) labelled `name *` with "Required." and the reason, a refused one is
  prefilled with "Not accepted: <why>" and, when optional, **Remove**; optional values not given sit under a closed
  **More values (K)**, and a required value the agent finds is drawn empty, not blocking, with "The agent will find this
  value if you leave it empty." **Run as shown** is disabled while a step blocks (first paint is the server's
  `blocking`; after an edit of the step the card works it out again from its fields), and a status line above the
  buttons gives the server's sentences (`blocking_text`, the same pattern when recomputed) and one closing line of the
  card's own; focus goes to the first blocked field. Any edit enables **Apply changes**, which sends every changed field
  of every step in ONE reply (`change N: inputs=<name>=<value>` for a value given, `change N: <name>=none` for a
  removal; each reply counts against the review's cap of 8). Each bound step's means line is a **Use <command>**
  checkbox: unticked, its fields are hidden (kept on the card), it shows that the agent will work it out (no-agent mode:
  that it is not run here and a suggested plan is returned), it takes the `ad_hoc_badge` (a look-up-only step keeps
  its own), no longer blocks, and the reply carries `agent N` (from the `to_agent` reply form) after any goal edit and
  none of the step's values, since the server refuses a hand-over beside values; a step that arrived handed over shows
  it unticked, and ticking it sends `step N: use <command>`; skipping wins (`drop N`). On a review that came from a
  split, the request as written and **Don't split** sit under the title; it sends `unsplit_reply` verbatim and discards
  the card's edits. New CSS rules in the review block of `010-style.css`. Tests: thirteen new rows in
  `tests/fixtures/review_form_edits.json`, each run through the real reply reader
  (`tests/test_review_reply_grammar.py`; `step N: use <command>` against the library's real command names) and driven
  through the card; new DOM sections (fields, blocked, the Use checkbox, Don't split, disabled after a send) in
  `tests/chatbot_review_form_dom.cjs`. Documented in `docs/run_chatbot_cli_parity.md` (the review row and two new rows)
  and the README's chat table.

- **The review payload carries each step's field states and the turn's request, for every client (bd fix-tlny.7;
  additive, no behaviour change).** `artifacts.review` (built by `prompt_payloads._review`, beside the item dump, so
  `binding` and `fingerprint` do not move) gains the turn's `request` (the message the split made the steps of, `""`
  when not split), `split`, `unsplit_reply` (`"don't split"`, or null when not split or already kept whole), `no_agent`
  (so a client words the hand-over and don't split by their effect) and `ad_hoc_badge` (the badge a handed-over step
  would carry; `review_proposals.ad_hoc_badge`, extracted from `SubTaskProposal.badges`, which is unchanged). Each item
  gains `bound`, `command`, `as_written`, `handed_from` (only when set), `blocking` (`blocks`), `blocking_text` (the
  server's sentence, `Step 2 (uses X): member is missing.`), `refusal` (a refusal that names no field) and `fields`: one
  row per declared parameter of the bound command, in declared order, a `classifier_decides` one left out
  (`review_proposals.item_fields`, no model call): `{name, type, required, choices, description, value, source
  (user|drafted|step|null), from_step, state (given|from_earlier|missing|refused|left_empty|not_given), why,
  blocking}`. The items are `rechecked` first, as the accept is, and the rows read `open_values`, so the payload, the
  review text and the accept agree; a required value the agent finds is `not_given`, required and not blocking. No
  hand-over key: the `to_agent` entry of `reply_forms` is its one carrier. Documented with the text-only replies
  (`change N: <name>=<value>`, `agent N`, `step N: use <command>`, `don't split`, `yes`, `no`, `cancel_pending`) in the
  integrate-chat-agent reference, the FastAPI architecture doc and the README. New tests in
  `tests/test_pending_prompt_description.py`.

- **Don't split: one reply sends the user's request, as written, to the agent as a single step (bd fix-tlny.6; a new
  reply form and a BEHAVIOUR CHANGE of the review text).** A review of a turn the split made two or more parts of now
  carries the message that started the turn (`SubTaskProposal.request`, new, set by `_after_resolution`; in the binding
  and the dump only when set, so other bindings and fingerprints do not move) and shows two lines above its steps:
  `Your request: "..."` and "I split it into the steps below. To send it to the agent as you wrote it instead, reply
  "don't split"." (no-agent mode: the request is then not run here and a suggested plan is returned); `reply_forms`
  gains `{"kind": "unsplit", "reply": "don't split", "per_item": false}`. The reply `don't split` (also `do not split`,
  `dont split it`, `don't split my request`, `run it as written`, `send my request as written`, `as written`, `keep it
  whole`, `don't break it up`; `no, don't split` and `yes, don't split` are the form, not a decline or an accept) is the
  new edit `AsWritten`, read in code before the hand-over forms, the cues, the review head and any model (no retrain,
  no re-record). It makes the proposal one ad hoc step, the request verbatim, with the hidden `as_written` and look-up
  only when every step was (`review_proposals.kept_whole`); it is refused beside any other edit and on a review that did
  not come from a split. Owner decision D3: it runs at once when that one step needs no explicit yes (the enforcing
  approval gate, no writes, or no agent model; `reply_to_proposal` applies the edit to the record, its rendering
  included, and confirms), else the one-step review is shown once more for the yes, where `step 1: use X` binds it again
  (binding a command now clears `as_written`). The accepted step runs through its one-item plan as a free-form agent
  part, not matched again: one run part numbered 1 (the new `tracing.forget_unopened_parts` drops the run-part facts
  of parts dropped at resolve), no `### N.` headings, no `fw_sub_tasks`, no intent-learning row, and no not-run entry for
  a part dropped before the review. With no agent model it comes back as one `fw_not_run` entry whose reason is "it was
  kept whole in the review, and no agent model is set to run it here (LLM_AGENT)". Three tests' expected reply forms or
  line index updated for the new lines; new tests in `tests/test_review_dont_split.py` and
  `tests/test_no_agent_review.py`.

- **No accept of the review while a bound step has an open value (bd fix-tlny.4; BEHAVIOUR CHANGE; closes fix-nqm2).**
  A plain yes used to run over "Cannot run as shown" items, and the step then fell to the agent silently or failed. Now
  every accept (a yes, an accept cue such as "go ahead", an accept leading a reply with no edit, the review head's
  confirm) is refused with reason `values missing` (the `fw.review.reply` span's `reason`; no span version change) while
  a step whose command stays bound has an open value: one predicate, `review_proposals.blocks(item, no_agent=)` on top of
  `open_values`, read from each item `rechecked` at the accept (fresh facts, no model call). It blocks what the gate
  would ask about, a validator's refusal that names a field, and a refusal that names none (on a step drafted for its
  command, or with no agent model). It does NOT block a step never drafted for its command with an agent model (drafting
  off, a failed draft), an execution step's merely missing or guard-refused value with an agent model, or an ad hoc or
  handed step; `change N: check=...` cannot unblock a step. The reply is "Not run yet: these steps cannot run as they
  are.", one line per blocked step (`Step 2 (uses X): member is missing.`, `runs X` for an execution step) and how to go
  on (give the values, then yes; or `agent N`, worded by its effect in no-agent mode), shown alone on the first reply and
  heading the structured prompt after; a blocked step's own review line gains `Or reply "agent N" ...`. A refused accept
  counts toward the review's cap of 8 replies. New: `SubTaskProposal.cannot_run()` / `cannot_run_message()`,
  `review_engine.VALUES_MISSING_REASON`, `ProposalReplyPolicy(no_agent=)` and `reply_policy(no_agent=)`. Bug fix: the
  rest of a reply beside a switch or hand-over clause was read by the full `decide`, so its post-checks ran on a fragment
  (`step 2: use the agent; yes` lost the switch when another step needed a yes or a value); it is read by `_decide` now.
  Three tests that asserted the silent hand-over were replaced (owner-approved) by tests that the accept is refused and
  `agent N` then hands the step over; new tests in `tests/test_review_accept_blocked.py` and
  `tests/test_review_write_needs_yes.py`.

- **A reviewed step can be handed to the agent (bd fix-tlny.3, review half; new reply forms and a BEHAVIOUR CHANGE of
  the review text).** `agent N` (also `agent: N`, `agent step N`, `agent 2 and 4`, `agent 2, 4`, `agent 2-4`), `let|have
  the agent do|handle|work out|take step N`, `hand|give|send step N to the agent`, `step N: use the agent` (and `use the
  agent for step N`, `switch step N to the agent`, with the targets `agent`, `from scratch`, `no command`, `none`) and
  `change N: means=from_scratch|agent|none` all become `change N: means=from_scratch`, read in code before the accept and
  decline cues, the review head and any model (no retrain, no re-record); `yes, agent 2` and `go ahead with agent 2` are
  the hand-over, no longer an accept; a command of the workflow named `agent` or `none` wins over the hand-over. While
  the head's "which step" question is out, a reply of hand-overs only ends it. The handed step
  (`review_proposals.handed_to_agent`) is ad hoc with a new hidden field `handed_from` (the command it had)
  and loses its inputs and every check fact (it used to keep stale inputs and checks); a later goal edit no longer
  binds it to a command again; a value for it is refused ("Step N is handed to the agent, so it takes no values. ...")
  until `step N: use <command>` puts the command back, which re-drafts it. A second hidden field, `as_written`, is
  declared for bd fix-tlny.6. Both are absent from the dump when empty, so bindings and fingerprints do not move. The
  review says "You handed this step to the agent instead of X; ..." on that step, and, whenever a step is bound, a new
  line above the hint, "To have the agent work out a step instead of its command, reply "agent N" ..." (no-agent mode:
  "To leave a step unrun and get a suggested plan for it ..."); `reply_forms` gains `{"kind": "to_agent", "pattern":
  "agent N", "per_item": true, "separator": ";"}`. The free-text reader's instructions (`ReadSubTaskEdits`) say to set
  `from_scratch` when the user wants the agent to do a step. Links: a `from sub-task N` input that points at a step the
  same reply drops, merges away, splits or hands over is now cleared (the step is re-checked and shows the value
  missing), and one to a step whose number moved is renumbered (they used to dangle or point at the wrong step).
  Bug fix fix-2uu3: `revised` paired a reply's items with the previous ones by position, so a reply that dropped one
  step and added another left the added step undecided (ad hoc) when the dropped one was bound; `apply_edits` now
  records the item each new item came from and `revised` pairs by it, drafting on or off. **The run (engine half;
  BEHAVIOUR CHANGE, a bug fix).** A handed step used to reach the run as an ad hoc step that
  `_call_agent_for_query` matched again: the remembered match bound the very command the user removed, so it ran anyway. Now a step with `handed_from` or `as_written` is not matched at
  the run at all (no closest-commands hint): the text
  planner plans it and the agent runs it with the full listing (it may still call the removed command on its own
  judgement). With no agent model a handed step comes back as an ad hoc `fw_not_run`
  entry (its request, the planner's suggestion, `available_commands`) whose reason is "it was handed to the agent in the
  review (it was X), and no agent model is set to run it here (LLM_AGENT)". Unchanged and now tested: a write the agent
  calls inside a handed step is asked at call time under the enforcing gate (shadowing: `may change data` and the
  explicit yes), no intent-learning row is written for a handed step, and a stop acts on it as on any free-form part.
  Tests in `tests/test_review_hand_to_agent.py`, `tests/test_step_command_redraft.py`, `tests/test_handed_step_run.py`
  and `tests/test_no_agent_review.py`.
- **One check and one reader for every bound review step (bd fix-tlny.2; BEHAVIOUR CHANGE).** `review_proposals.rechecked`
  is now the only place the guards and the `Input`'s validators run on a review item, for every bound step, and every draft ends with it (`drafted_item`; a draft whose refusal names no field keeps its own
  facts). An execution step is checked with its hidden refused drafted values (`refused_values`) for the fields it does
  not hold. A validator's refusal that names a field is now recorded on that field (`check_refused`), so the line says
  `Reply "change N: <field>=..." to change it`; on an execution step a field another command's output fills
  (`from_command_output`) is left to the agent. Two hidden facts are added, absent from the dump when empty so existing
  bindings and fingerprints do not move: `check_reasons` (why each refused or screened name is open) and `check_by`
  (`guards` or `validators`). The new pure reader `review_proposals.open_values(item, *, no_agent, pinned=False)` returns
  the open values as an `Extraction`; the gate's values question (`resolution._values_question`) is now `rechecked` ->
  `open_values` -> the loop, so (owner decision D2) a part that is not reviewed is also asked about a validator's
  refusal that names a field, where the run used to refuse it and hand the part to the agent or leave it not run. The
  review draws an execution step's "Cannot run" line only for what `open_values` reports (with an agent model, a
  missing value or a guard's refusal is the agent's and shows no line), and a value a step holds that the guards read as
  missing (a template token such as `{name}`, a pronoun) is open and shows the "Cannot run yet" line with its reason
  (it was hidden because the step held a value). `change N: <name>=value` is read for any parameter of step N's own bound command (it used to answer "Item N has no field" for an execution step's own field).
  `resolution._produced_fields` moved to `review_proposals.output_filled_fields`. Tests in
  `tests/test_drafted_subtask_inputs.py` and `tests/test_reviewed_subtask_inputs.py`.
- **A value the user typed counts as written in the review's re-check (bd fix-tlny.1; bug fix).** The gate's value loop
  accepted a value the user typed for a marked field (`copied_from_command_text`), the review's re-check then refused
  the same value as "not written in the request" (it read the step's goal alone), and the run accepted it again. One
  text now: `review_proposals.checked_text(item)`, the step's goal followed by one `name: value` line for each input the
  user gave (typed at the values question or as a review edit; not drafted, not `from sub-task N`). `rechecked` (every
  review edit, `resolution._overlay`) and the gate's values question (`resolution._values_question`, its guards, its
  validators and the loop it opens) read it; the run keeps `run_text`. A drafted value is still checked against the goal
  alone, and types, allowed values, validators and the placeholder, pronoun and vocabulary screens apply as before; the
  duplicate rule still counts a value no more often than the request writes it (`review_proposals.counted_in_request`),
  so the typed lines never let two marked fields hold a value the request writes once. An
  `inputs` review edit that names a field held in `SubTask.refused_values` removes that entry (`inputs=none` removes
  them all), so a refused drafted value never comes back after the user replaced or cleared it. Tests in
  `tests/test_drafted_subtask_inputs.py`.
- **A running turn can be stopped: Ctrl-C in `fastworkflow run_cli`, a Stop button on the chat page, `POST /stop_turn`
  and the MCP tool `stop_turn` (bd fix-sd2t; new feature, and a BEHAVIOUR CHANGE: the first Ctrl-C while a turn runs
  no longer abandons it).** The stop is cooperative and acts on free-form agent work only: the agent's run ends at
  its next step, nothing in flight is cut short, and the turn ends as an ordinary COMPLETED turn whose answer is
  written in code.
  - **Engine.** `WorkflowExecutionContext.request_stop(turn_key=None)` records a request; it is safe from any thread
    and may be repeated, and True means only that it was recorded. A request is recorded only while a per-message call
    is in flight on the context (`_stop_call`, around `_execute_message`, `process_action` and a stand-alone
    `run_framework_command`), for the logical turn key the context holds (`current_turn_key`): a key that is
    not the running turn's is refused, so a late stop never stops the next turn. It is dropped when that call ends
    (completed, failed or suspended on a question) and when a new turn begins (`_begin_turn`, in one locked step with
    minting the key); a reply continues its turn under the same key, so a request recorded once the reply's call is in
    flight stops the reply's run. The turn frame's agent asks `_stop_now` (its `should_stop`) at each step boundary of
    `fastWorkflowReAct._run_loop`: true only when the request names the running turn, and never with no agent model. The run then ends there; an action that a
    model call in flight picked is not run (the step's observation is
    `Not run: the turn was stopped at your request.`, so no command, `ask_user`, or approval card is reached), `_final_extract` returns the stopped line with no model call, and `_run_entry` starts no
    later part of a split turn (each answers `Not run: the turn was stopped at your request.`). The turn is
    COMPLETED, never FAILED, exhausted or handed off. `_finalize_agent_output` writes its answer in code:
    `Stopped at your request.`, then `Commands run before the stop:` with one line per command the turn ran, its
    parameters and `ok` or `failed` (`_commands_run_block`: read from the turn's command outputs, no result text, the
    last 30 with a count of the earlier ones, omitted when no command ran), and it stores a code-written conversation
    summary in place of the model's (`_record_stopped_turn`: the request,
    `The user stopped this turn before it finished.` and the same list). No model is called after the stop. The three
    texts are in `fastworkflow/engine/suspension.py`; tests in `tests/test_turn_stop.py`.
  - **CLI.** The first Ctrl-C while a turn runs asks for the stop (`ChatSession.request_stop`) and keeps waiting; the
    terminal says "Stop requested. The step in flight finishes first; a free-form agent run then ends at its next
    step, and anything else runs to its end. Press Ctrl-C again to stop waiting (the turn then finishes in the
    background and its output is discarded)." A second Ctrl-C is the abandon the first one used to be
    (`ChatSession.abandon_turn`, unchanged), and so is a first one with nothing to stop (no turn of this wait is
    running, or an abandoned turn is still finishing). `--timeout_seconds` is unchanged: it abandons at the deadline,
    asks for no stop first and still applies after a first Ctrl-C. Because the message invites a second press, ONE
    Ctrl-C that lands after a stopped turn has already ended (while its output prints or at the next prompt, where a
    Ctrl-C ends the session) is forgiven with "The turn has already ended, so that Ctrl-C was ignored. Press Ctrl-C
    again to exit." (`StoppedTurnGrace` in `run_cli/turn_wait.py`). Tests in `tests/test_cli_turn_control.py`.
  - **Server.** `POST /stop_turn` (operation and MCP tool `stop_turn`; `turns.request_turn_stop`) takes an optional
    `{turn_key}`, the turn's execution key or its logical key, and answers at once while the turn runs: it takes no
    `runtime.lock`, is not a turn (never a 409), keeps no server state and is safe to repeat. Always 200 with
    `{channel_id, turn_running, key_matched, stop_requested, reason, turn_key, logical_turn_key, kind}`; 404 when the
    channel has no live session. `reason` is null when `stop_requested` is true, else `no_turn_running`,
    `key_mismatch`, `turn_starting` (a fresh turn whose logical key is not minted yet: ask again),
    `turn_not_in_flight` (the run has not entered yet or has already ended: asking again is harmless) or
    `not_a_conversational_turn` (`perform_action`, the startup command). The stopped turn's result arrives where a
    turn's result always does (the original call, `GET /turns/{turn_key}`) and is stored like any turn. Tests in
    `tests/test_fastapi_stop_turn.py`.
  - **Chat page.** A **Stop** button sits beside Send while a streamed (agent-path) turn runs; a "/" message has none.
    A press posts `/stop_turn` with the turn's key, disables the button and shows "Previous turn is finishing…" with a
    count-up (m:ss) and "(usually seconds; a slow model call can take a couple of minutes)". Send stays disabled, and
    nothing is polled: the page keeps reading the stream it holds and the turn's terminal frame ends the wait and
    shows the answer. `turn_starting` and `turn_not_in_flight` are asked again every second, at most 5 more times per
    press; any other refusal is one "Stop: ..." note in the Activity panel and the button can be pressed again. No
    second-press detach. `tmStopBegin` in `run_chatbot/static/src/260-chat-live.js`; DOM test
    `tests/test_chat_stop_turn_dom.py` (runs only with `TEST_JSDOM_ROOT`).
  - **Limits.** "Stop requested" and `stop_requested: true` say the request was recorded, not that the turn will end
    early. The model call or command in flight is never cut short (a model call is bounded by `LLM_TIMEOUT_SECONDS`,
    default 120, per attempt, times DSPy's retries; a workflow command has no bound). A composite command is one command to the runtime: a stop asked for while it runs waits for it to end. A "/" turn and a
    session with no agent model (`LLM_AGENT` unset) ignore it. A part bound to one execution command (the fast path
    included) is not started when the stop is already recorded; once its command runs, the command runs to its end
    and the turn then ends with the stopped answer in place of a model-written one. A stop during the turn's
    resolution, before the agent starts, can still be followed by the gate's own question (which command, a value,
    the review); nothing has run, and the request is dropped when that call ends. On a reply to a question one
    planner call runs before the first step boundary. A stop recorded after the agent's last step boundary leaves the
    real answer in place, and one recorded inside a call before the turn begins is dropped although True was
    returned. On the server the channel stays busy (409) until the stopped turn ends. No span attribute was added:
    the stop is one INFO log line, and a part that was not started is a `not_run` run part.
- **A value an execution command's checks refuse is asked about before the part runs, in agent mode too (bd fix-wsnf;
  BEHAVIOUR CHANGE).** A bound part's drafted value its `Input` checks refuse with a named field (a misspelt name,
  with the closest names) is put to the user at the gate, as with no agent model; before, the refused value was dropped
  from the draft and the command ran on the field's default (an optional search then matched everything) and the agent
  picked a result itself. A field another command's output fills (`from_command_output`, such as a uid) stays the
  agent's to look up, and a value that is only missing is still the agent's to find. An execution command's draft keeps
  a refused value hidden (`SubTask.refused_values`, never shown as an input), and that field is unbound at run time, so
  a run nobody was asked about never falls back to the field's default: the agent takes over with the refusal.
- **Library example: search and list, with misspelt names offered back (bd fix-wsnf).** `find_member`, `find_book` and
  `list_branches` take an optional name fragment: empty (or a word for "all") lists everything, so "confirm there are
  only 3 members" is answered. The commands that take a member name, a book title or author, or a branch check it with
  `DatabaseValidator.fuzzy_match` (`_commands/_shared/names.py`): a value some name holds stands (a fragment is a
  search), one close to names is refused naming up to three to confirm ("no member matches 'Rja Patel' (did you mean
  Raj Patel?)"), and nothing is replaced without that confirmation.
- **A local candidate the remote model scored as not it is no longer offered (bd fix-wsmy; fixes a regression of
  fix-i438.4).** "confirm there are only 3 members in the library" was bound to `overdue_summary`: the local model handed
  it on at 0.204 though the remote model scored it 0.0, it was the only candidate above 0.2, and a lone candidate is
  bound for the review to confirm. A local candidate the remote model scored below 0.02 is now left out; with none left
  the part goes to the agent with its closest commands. On the repo's library benchmarks the unsure case now asks 11 of
  827 requests, the right command among the choices in 8 (a second rule, "none" under 0.5, was measured and dropped: it
  asked none).
- **The review text names the command a bound item runs (bd fix-1wiy):** "runs X", under the item, as the chat card
  already did.
- **A value that is another command's declared choice is no longer dropped as a workflow word (bd fix-i438.1).** The
  vocabulary screen treats a free-text value that is only a workflow word as not given, and every command's `Literal`
  and `Enum` values were workflow words: the library's `branch_books.branch: Literal["Central", "Riverside"]` made
  "Central" a dropped value in `count_overdue.branch`, which then counted the whole library (a wrong per-branch
  answer). A value that a field of the SAME NAME declares as a choice anywhere in the workflow now stands in that field;
  it is still screened in any other field. The stored `workflow_vocabulary.json` is format 4 (`field_choices`); an
  older file is derived again in memory until the next train.
- **Neither intent link sure: the caller chooses among the local model's candidates (bd fix-i438.4; BEHAVIOUR
  CHANGE: more which-command questions).** When the local model is not confident and the remote model keeps no
  candidate, with "none" below its decline bar and no command of any scope above 0.2, the scope used to decline and the
  part reached the agent with nothing. The local model's candidates at or above 0.2 now go to the caller (the
  which-command question for a person, the candidate list for the agent); a remote answer that points at another
  scope's command above 0.2 still climbs. On the repo's library benchmarks this asks 1.0% more requests (10.3% against
  9.3%, all routing requests; the expected command is among the choices in 6 of 8); no escalation request changes. A part no command serves carries its closest commands nobody rejected (`SubTask.closest`): its
  review says "No command matched; the agent will work this out. Closest: ...", and its planner and agent are told them.
- **A write inside a part no command serves is confirmed when the agent calls it (bd fix-i438.5; BEHAVIOUR CHANGE).**
  Such a part no longer carries the "may change data" badge or needs an explicit yes up front: while the approval gate
  enforces, a command that changes data the agent calls inside it is asked through the approval card, naming the
  command and its values (`approval_binding.ad_hoc_write`). The part is still reviewed. With the gate off or shadowing,
  the badge and its explicit yes stay; a turn nobody can answer runs as drafted, as before.
- **DSPy field markers are removed from every free-text model output by one rule (bd fix-i438.6):**
  `utils/field_markers.strip_field_markers`, read by the splitter, the answer, the conversation summary (where a weak
  model's `[[ ## completed ## ]]` was stored and replayed), the planner's plan, conversation labelling and the answer card.
- **run_chat: a pending question's Details shows the question (bd fix-i438.7).** On the agent path the pending entry's
  response is the user's empty answer; the page now reads the question from the entry (`tmLastPromptArtifacts`), for the
  review, approval and plan-choice cards.
- **Library example: `loans_by_branch` lists the open loans of one or every branch; `overdue_summary` counts every
  branch by code (bd fix-i438.11, .12, .13).** `overdue_summary` counts every branch in its own
  code (no agent step, so no made-up per-branch number); `count_overdue`, `overdue_summary` and
  `loans_by_branch` share one branch check (`_commands/_shared/branches.py`), so a name that is no branch is refused
  instead of counting nothing. `overdue_summary` has per-branch seeds ("how many loans are overdue in each branch"), so
  a per-branch question no longer goes to `count_overdue`, which counts one branch (bd fix-i438.15).
- **A one-part turn runs with no review when the remote model is confident of its command (bd fix-dj5r; BEHAVIOUR
  CHANGE: fewer reviews).** Until now only a command's name or a confident local model skipped the review; a match the
  remote model (Jev) made at or above `INTENT_REMOTE_ACCEPT_THRESHOLD` was always reviewed. Now, for a turn of one part:
  a command the remote model is confident of runs when the local model was not confident of a different command; a local pick the remote model replaced with another command is reviewed as before. A command that
  changes data (`@writes`) or carries an approval mark is still confirmed when a model chose it
  (`intent_loop.unconfirmed_pick`, unchanged). `resolution.is_fast_path` is the one rule; `FAST_PATH_DECIDERS` gains
  `matcher`.
- **The agent never asks the same question twice in one run (bd fix-n9z7).** The ask_user tool checks a question against the questions the run already asked (its text with case, spacing and punctuation ignored; `workflow_agent.question_key`) before it is sent. A repeat is not sent unless the last reply to it was read as a `wait`; the agent is told what the user replied and to look it up or answer without it. The first block of a question takes ask_user away for the next step only, the second for the rest of the run; a removal the guard did not make (an unattended turn's, a `stop_asking`) is never lifted by it. The memory is per agent run (`fastWorkflowReAct.ask_memory`, `ask_user_hold`) and kept with a suspension. A blocked step is an ask_user step whose observation is the block (no new span attribute). Tests: `tests/test_ask_user_repeat_guard.py`.
- **A reply that the user does not know is no longer a hesitation (`not_known`).** The agent's reply classifier (`classify_user_reply`, the remote model's read; no phrase list) has a fifth intent, `not_known` ("I don't know the full name", "no idea"): the reply is not planned from (a plan read from "don't know" asked the same question again) and the agent is told the user cannot give it (`not_known_observation`). The `wait` description no longer lists "not sure", which reads as not knowing. Measured on 26 replies over the five intents with the real model: 26 right, twice.
- **Library example: `branch_books` says which books matching some words one branch holds** (it opens and shows each of `find_book`'s matches and keeps those the branch holds; the branch a `Literal['Central', 'Riverside']`). "are there any books by an author with the last name of herbert in central?" now routes to it and is answered in code; before, the agent asked the user for the author's full name and whether the book was at Central. The library's full listing is 7,999 characters, one under `FULL_LISTING_MAX_CHARS`.
- **A core install has no PyTorch: the intent head's encoder runs in ONNX Runtime, and torch and transformers moved to the `training` extra (bd fix-4njd.1; BEHAVIOUR CHANGE for an install without the extra).** `pip install fastworkflow` is about 0.4 GB installed (83 packages), against about 3.2 GB before. `SentenceEncoder` loads the encoder's published ONNX export (`onnx/model.onnx`, else `model.onnx`), its `tokenizer.json` and `config.json` from the Hugging Face cache (downloaded on first use, at the head's pinned revision when it has one), at train and at run time; both shipped encoders publish one, their tokens are the same and their vectors equal the torch model's within 3e-7, and one request's encoding takes about half the time (e5-base-v2 10 ms against 19 ms, bge-small 4 ms against 10 ms). An encoder that publishes no export is read with torch and transformers, and says to install the extra when they are missing. The committed framework rows retrain to the reviewed review head on the ONNX vectors (`tests/test_committed_framework_rows.py`). New core dependencies: `onnxruntime`, `tokenizers`, `huggingface-hub`, `numpy` (all arrived before through torch or transformers) and `rich`, which the CLI imports and which had arrived only through transformers. `EmbeddingLayoutTrainer` moved to `train/workflow_model.py` (the name still resolves from `embedding_head`), so answering a request imports no training stack; `fastworkflow.init()` no longer pre-loads `datasets`. Running a workflow trained in the `per_context` or `workflow` layout needs the extra, and the error names it. Because `embedding_head.py` changed, the training signature of every embedding-layout workflow changed: its next `fastworkflow train` refits the head (seconds, no utterance is generated again).
- **scikit-learn (and scipy) moved to the `training` extra, and importing fastworkflow no longer imports torch, transformers or scikit-learn (bd fix-4njd.3; BEHAVIOUR CHANGE for an install without the extra).** A core install is 44 MB smaller to download and 130 MB smaller installed. `fastworkflow train` and `fastworkflow learn` now need `fastworkflow[training]` and say so at start (`utils.extras`; without `datasets` train still trains from the seeds alone, as before); the chat page's Train button needs the whole extra. Running a workflow trained in the `per_context` or `workflow` layout reads a pickled scikit-learn label encoder, so it needs the extra too, and the error names it; the default embedding layout does not. `intent/router.py` imports torch, transformers and scikit-learn where it uses them (`device` is computed on first read), so `import fastworkflow` plus `init()` takes 0.6 s and loads none of the three. Tests: `tests/test_training_extra.py`.
- **A core install no longer gets pyarrow (bd fix-4njd.2; a pip user of `fastworkflow[training]` sees no change).** The `pyarrow>=23.0.1` security floor moved from the core dependencies into the `training` extra beside `datasets`, the only package that pulls pyarrow (and pandas). A core install is 55 MB smaller to download and 152 MB smaller installed (pandas, also only via datasets, no longer arrives either). The wheel no longer ships a stray `.DS_Store` (bd fix-4njd.4).
- **The project is managed with uv instead of Poetry, and built with `uv_build` (bd fix-4njd.5; no change for a pip user).** `pyproject.toml` is PEP 621 (`[project]`, `[project.optional-dependencies]`, `[dependency-groups]` dev/test/aws, `[tool.uv.sources]` for the CPU torch index, `[tool.uv.build-backend]` with the files that never ship); `uv.lock` replaces `poetry.lock`, locked at exactly the versions `poetry.lock` pinned (143 packages, none changed). The 4.0.0 wheel built with `uv_build` has the same files as Poetry's (the stray `.DS_Store` aside) and the same requirements. Developers: `uv sync --all-extras` (replaces `poetry install --all-extras`), `uv run`, `uv add`, `uv lock`, `uv version --bump`; the venv stays `.venv`. `make publish` / `make publish-testpypi`: a clean `dist/`, `uv build`, `uv publish --token ...` (the token is no longer written to a global config; `PUBLISH_FLAGS=--dry-run` rehearses). `make audit` and the security scans export from or read `uv.lock`; pip-audit reads the pinned export as is (`--disable-pip --no-deps`). `make install-gpu-torch` uses `uv pip`. The install hints in `fastworkflow run_fastapi_mcp`, the chatbot launcher and the training check say `uv sync --extra ...` for a clone.
- **The library example's `Book` context declares its uid as the instance label (bd fix-h89s; the library's local head retrains when next trained).** `instance_label_attr = "uid"` in `_commands/Book/_Book.py`, so notes and records name the book ("now in context 'Book' and b1", context clause "Book b1") rather than the context alone; the uid, not the title, because it is unique. 
- **The plan path answers a command name only another context owns with the routing hint, as "/" does (bd fix-ftdl.8.9; nothing retrains).** The foreign-name guard's hint (`Intent.hint`) was computed and then dropped on the plan path, so the part became ad hoc: with no agent model the user was asked which command to run. Now each part carries the hint (`resolution.start`); with no agent model such a part is not asked about and ends as not run with the reason "it names a command this context does not have." followed by the hint (`resolution.foreign_name_reason`). A reply to the which-command question that names such a command ends the question the same way (the CME's `foreign_hint` check). With an agent model the part is reviewed as before. Tests: `tests/test_command_choice_question.py`.
- **Two shipped examples follow the startup rule (bd fix-ftdl.8.2; their local heads retrain when next trained).** `extended_workflow_example` ships its own `startup_action.json` (a derived workflow does not inherit its base's), and its startup calls the base startup with its three arguments and uses the text it returns (it raised before). `messaging_app_2`'s `startup` command, which takes the user's name, is renamed `initialize_user`, as in `messaging_app_3`: a command named `startup` is treated as the startup action and got no training rows, so "login as Alice" could never reach it. `fastworkflow-article-2.md` is updated to match. Tests: `tests/test_workflow_inheritance.py`, `tests/test_workflow_serialization_hooks.py`.
- **A restored session never lands silently on no record or the wrong one (bd fix-ftdl.8.12; nothing retrains).** A saved checkpoint's context record now also names the context of the object each slot held (`current_context`, `response_context`, additive keys). On restore both slots are resolved and checked before anything is applied: a saved CURRENT locator (where the user stands) that the rebuilt root's `find_by_locator` resolves to nothing, or to a record of another context than the one saved, raises `fastworkflow.UnsupportedStateVersion`, as a wrong-class anchor already did, so the checkpoint is quarantined instead of moving the user onto no record. The RESPONSE slot (the record the last command was bound to) may be one the checkpoint does not hold, such as the child just left with `go_up`: it restores empty, as before, and is never filled with a record of another context. A record saved before these keys is restored as before (only the nothing-found check applies to it). Tests: `tests/test_workflow_serialization_hooks.py`.
- **Removed: the training-data generator's support reads (bd fix-0iuo.23; nothing changes at run time; nothing retrains).** The parameter extractor stays the DSPy one; the experimental fine-tuned extractor and its generator are not part of the framework, so the reads only they used are gone: `signatures.extraction_messages`, `extraction_answer` (and the private `_extraction_predictor`), `workflow_agent.split_examples()` (the splitter reads a workflow's `split_examples` through `split_settings`, unchanged), `ObservabilityStore.count_spans_without_turn` and the `name=` filter of `spans_for_turns`. `signatures.extraction_signature`, which `extract_parameters` builds its signature with, and `store.REDACTED` stay. The training-only field options `classifier_confirms` `words` and `examples_by` (fix-0iuo.16) stay. Tests: `tests/test_generator_support_api.py` is replaced by `tests/test_extraction_signature.py` (its two tests of what stays); `tests/test_split_examples_declared.py` reads `split_settings`.
- **The framework workflows' heads are reproducible through any retrain (bd fix-w8oo; no model call; the next train of the framework workflows retrains them and reproduces the reviewed heads exactly).**
  - **Committed rows (fix-w8oo.1).** The plan metadata extraction and command metadata extraction workflows hold their commands' training rows as source: `<workflow>/training_rows.jsonl`, one `{"command", "text"}` per line, in fit order. They are frozen from the reviewed heads' `rows.npz`: plan `20261118T123510Z-94bf9a`, 191 rows; CME `20261127T095750Z-d21c56`, 263 rows. The trainer reads them in place of generation (`model_pipeline_training._get_utterances`, `train/committed_rows.py`) and never calls a generator or reads an utterance cache for such a workflow. The reserved rows, the name and description rows and the seed weights still come from the code. Their parameter examples are committed too, in `<workflow>/param_examples/<command>_param_labeled.json`, and `train` copies them into `___command_info`. A missing or malformed file, or a command with no rows, is a training error naming the file and the fix. The rows file's digest is in the training signature (`embedding_head.committed_rows_sha256`), and the generator digest and persona source are `committed rows (no generator)` for these workflows, so a generator edit retrains neither. Measured: a scratch copy with no `___command_info`, every model call refused, trained through `fastworkflow train`'s own path, reproduces both reviewed heads exactly (largest coefficient difference 0.0). A second run is "up to date". `python -m fastworkflow.train.committed_rows freeze <workflow> <version>`, `freeze-param-examples <workflow>` and `draft <workflow> <command> --out <file outside the workflow>` are the maintainer's tools.
  - **Pinned encoder revision (fix-w8oo.2).** `FRAMEWORK_ENCODER` is loaded at `FRAMEWORK_ENCODER_REVISION` (`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, the revision the reviewed heads were trained with) at train and run time. The revision is in `embedding_settings` and so in the training signature, and it is recorded in the head's `scopes.json` encoder block, which the runtime and the refit read (`SentenceEncoder.of`). A head without a recorded revision, and every application head, loads the model's default branch as before.
  - **A fresh test set (fix-w8oo.3).** `plan_metadata_extraction/heldout_reply_testset.jsonl` holds 70 new review replies, 10 per label. It shares no reply with the seeds, the committed rows, the built-in vague replies or the 76-reply `heldout_reply_corpus.jsonl`, which seed experiments have read several times and which is now the selection set. On the test set the reviewed head answers 60 of 70 right (`look_up` 5/10, `edit` 8/10, `vague` 8/10), with 3 confident wrong answers ("maybe" and "let me get back to you" read as a confident confirm, "set the limit in step 4 to 20" as add).
  - **A publish gate (fix-w8oo.4).** A retrained framework head publishes only when it meets `gate.json`'s bar on the test set (at least 60/70 right, every label at least 0.50, at most 3 confident wrong: the reviewed head's numbers) and gives every reply of `reference_answers.json` (the reviewed head's answers, the same as the reader tests' recordings) its reference answer. Otherwise `FrameworkHeadGateError` is raised before publication and the current head stays current (`train/framework_gate.py`). `fastworkflow train --accept-changed-framework-answers` (new flag) waives the reference answers only, never the bar. `python -m fastworkflow.train.framework_gate check|record <workflow>` scores the current head and records its answers. The CME has no gate (no test set yet).
- **Field option `classifier_confirms_given: True` (bd fix-jn70; opt-in, nothing changes without it).** The remote "was this value given?" check (`signatures.fields_not_given`, `FW_JEV_FIELD_GIVEN`, needs `JEV_API_KEY`) asks about such a field's value even when the request writes it at word boundaries, and a confident "not given" (>= 0.9) resets it to not given, as for any other filled field. Without the option a value the request writes still stands and is never asked about. It is for a field where a word of the request that names the thing asked about can land although the right answer is "not given". A load error on a field marked `copied_from_command_text` or `record_named_in_command_text` (the strict check decides those), on a `bool` (never written, so always asked), and for any value but `True`. A reset is recorded in the span's `fields_reset_not_given` as before; there is no new span attribute.
- **One required model: every role falls back to the agent model, keys follow the model, and one precedence rule for every setting (bd fix-ygxo; BEHAVIOUR CHANGE: a variable exported in the shell now overrides the workflow's env file; no model call; a retrain with no model call, see below).**
  - **Precedence (BEHAVIOUR CHANGE).** `fastworkflow.get_env_var` (and the new quiet `raw_env_var`, with `env_source` naming the layer) reads the process environment first, then the env files `init` loaded, then the code default; an empty process value counts as set. Before, the env files won, and a call site's default hid a shell export. Every reader that read `os.environ` or the env-file dict directly goes through it (observability `_env`, `MAX_LIVE_SESSIONS` and the other session limits, the topic timeout, `context_budget.env_value`, `state_paths`), and the four process-only settings (`FW_REQUIRE_HEADS`, `FW_OFFLOAD_EVIDENCE_REDACTION`, `FASTWORKFLOW_CONSISTENCY_EMBEDDING_MODEL`, `FASTWORKFLOW_CHATBOT_ACCESS_LOG`) now also work from an env file. An empty `MAX_LIVE_SESSIONS`, timeout or `FW_OBS_*` exported in the shell now means the default instead of falling through to the env file. **litellm no longer loads a `.env` (BEHAVIOUR CHANGE).** litellm, when imported, copies the first `.env` it finds searching upward from its own installed file into the process environment, where under the new rule it would beat the workflow's env files. `import fastworkflow` now sets `LITELLM_MODE=PRODUCTION` (the variable's only effect in litellm is to skip that load) unless `LITELLM_MODE` is already set (`fastworkflow._stop_litellm_loading_a_dotenv_file`), and logs a warning when litellm was imported first. A setting or key that lived only in such a `.env` is no longer read: put it in the workflow's env files or export it; `LITELLM_MODE=DEV` restores litellm's load.
  - **`LOG_LEVEL`** has one reader (`utils/logging.parse_log_level`), in any case; a bad value warns instead of raising at import. Read at import from the process only, and applied again by `init` under the rule.
  - **Role fallback.** `dspy_utils.resolve_role(model_var)` (rule in `utils/model_roles.py`) is the one owner: the base model is `LLM_AGENT`, else `LLM_PLANNER`; `LLM_PLANNER` falls back to `LLM_AGENT`; `LLM_SYNDATA_GEN`, `LLM_PARAM_EXTRACTION`, `LLM_CONVERSATION_STORE`, `LLM_OBSERVATION_SEARCH`, `LLM_POLICY_INTENT` and `LLM_COMMAND_METADATA_GEN` fall back to the base; `LLM_RESPONSE_GEN` and the distillation roles do not. The key follows the model (own key, else the source role's, else the base role's on the same provider; a proxy model takes `LITELLM_PROXY_API_KEY`, Bedrock none); no key ever crosses a provider and `litellm.api_key` is no longer set. `get_lm(model_var, **kwargs)` lost its key argument; the two generators call `litellm` through `dspy_utils.role_completion`; the ad hoc fallbacks of `policy_intent.policy_lm` and `observation_offloading.search` are gone; provenance records the resolved model and `model_from` (`provenance.LLM_ROLE_VARS` moved to `model_roles.ROLE_KEY_VARS`). A fallback is logged once per role per process.
  - **Startup.** No base model is a startup problem of `run_cli` and the servers (`no_agent_mode.BASE_MODEL_PROBLEM`); `train` stops at start with no generator model and its key notice names the key the resolved model reads; `run_cli`'s `LITELLM_API_KEY_SYNDATA_GEN` notice is removed. `build` and `refine` load the env files like `train` (`--env-file-path`, `--passwords-file-path`).
  - **Generated data.** The generator model left the training signature (`syndata_model`) and the utterance- and parameter-example-cache keys: changing it never regenerates. The three `SYNTHETIC_UTTERANCE_GEN_*` counts default to 4, 5 and 1 (the template values, so no key changes). Existing cache files miss once unless re-keyed: run `python scripts/rekey_generation_caches.py <workflow folder> ...` (no model call, idempotent, `--dry-run`). `generate_synthetic.py` changed, so its source digest (a training-signature input) changes: the next `fastworkflow train` of every workflow is a full retrain that reuses the re-keyed caches with no model call.
  - **Docs.** The README's environment reference lists every variable the framework reads with its default and whether it is required, and the fallback rule replaces "all default to mistral-small"; `JEV_API_KEY` is in the passwords table and template; `SPEEDDICT_FOLDERNAME` (read by nothing) is out of the current skills.

- **The terminal command is `fastworkflow run_cli`; `fastworkflow run` is removed (BEHAVIOUR CHANGE FOR USERS: replace `run` with `run_cli` in scripts; nothing retrains).** It is named for its transport like its siblings `run_chatbot` and `run_fastapi_mcp`, and `run` is no longer an alias. The package `fastworkflow/run/` is `fastworkflow/run_cli/` (`python -m fastworkflow.run_cli`).
- **The framework's modules live in subpackages (bd fix-bl97; BEHAVIOUR CHANGE FOR IMPORTERS: no compatibility names; every workflow's next `fastworkflow train` is a full retrain, utterances from the cache).** Only `fastworkflow/__init__.py` (the public API) and `cli.py` stay at the package root. `fastworkflow.core`: what a workflow is (`workflow`, `command_directory`, `command_routing`, `command_context_model`, `context_navigation`, the declarations, `turn`, `waiting`, `no_agent_mode`, `context_utils`). `fastworkflow.engine`: one turn (`workflow_execution_context`, `command_executor`, `chat_session`, `turn_gate`, `active_workflow`, `suspension`, ...). `fastworkflow.intent`: which command a request means (`intent_loop`, `intent_detector`, `intent_clarification`, `intent_learning`, `nlu_labels`, `remote_outage`, and `router`, which holds `CommandRouter`, `ModelPipeline` and `is_workflow_trained`, moved out of the trainer). `fastworkflow.parameters`: getting and asking for values (`signatures`, `field_options`, `parameter_clarification`, `argument_checks`, ...). `fastworkflow.review`: reviews and approvals, with the framework's review commands in `review/commands/` (was `_framework_commands/`). `fastworkflow.agent`: `workflow_agent`, `split_merge`, `run_listing`, `react`, `tool_agent` (was `observation_offloading.agent`). `fastworkflow.session`, `fastworkflow.policy`, `fastworkflow.evaluation`; `tracing` and `metrics` in `fastworkflow.observability`; `model_pipeline_training` and `generate_param_examples` in `fastworkflow.train`; `mcp_server` in `fastworkflow.run_fastapi_mcp`; `context_budget` and `answer_rehydration` in `fastworkflow.observation_offloading`. `AskUserSuspend` and `NoSuspendedAgentStateError` are in `fastworkflow.engine.suspension`; `is_union` is in `fastworkflow.utils.python_utils`. `fastworkflow.chat_session` is a declared process global (the live `ChatSession`, None until set); the module is `fastworkflow.engine.chat_session`. `scripts/reorg/moves.py --step N --apply --root <your tree>` rewrites an importer (steps 2 to 6); the step 7 symbols are listed above. `fastworkflow train <package root>` is refused: the package holds workflows but is not one. `tests/test_import_layers.py` holds the layer order; one exception is left (fix-ld76).
- **Validators first on a tie (bd fix-qjne.38; no model call, nothing retrains).** When the duplicate rule refuses a required marked field and the command's own `Input` validators, run on the same values, refuse too, the validators' refusal is the one reported (its message and the fields it names) (`parameters.check.validators_first`, applied in `command_arguments.checked_arguments` and `InputForParamExtraction.validate_parameters`); when they pass, the duplicate rule's refusal stands. The same rule words the question built from a command's argument gaps and a review item's check line (`command_arguments.argument_gaps`, `review_proposals.rechecked`), only when the duplicate rule's refusal is the only gap (every other value present): the gap is then the validators' refusal (message and fields; their rewrites are dropped; one naming no field leaves nothing to ask and the run reports it); with any other gap the validators are not run and the framework's wording stands. Tests: `tests/test_duplicate_refusal_defers_to_validator.py`.
- **A marked optional `str` field an execution command's request does not give reaches the command as its default (None), not `""` (bd fix-7n2w; no model call, nothing retrains).** `InputForParamExtraction._write_guarded` writes the guarded arguments through `command_arguments._absent_as_none`, the one conversion the planning path already applies, so a command no longer sees an empty filter for "not given". Tests: `tests/test_marked_optional_not_given.py`.
- **A context's class declares what it inherits and what contains its records; `_commands/context_inheritance_model.json` is removed (bd fix-qjne.36; BEHAVIOUR CHANGE FOR AUTHORS: every workflow must move its file; a mistake the new checks catch stops the workflow).** The `class Context` of `_commands/<Context>/_<Context>.py` may declare `inherits = ["Base", ...]` (the contexts whose commands it also has; `"*"` the global commands) and `parents = ["Ctx", ...]` (every context a record of it can sit in, the context itself when records nest; no `parents` is a top-level context). Both are list literals read from the class body without importing (`command_context_model.read_declarations`); the merged model every reader sees is unchanged. Load checks, each one workflow-wide line naming the file: a name that is no context (with a did-you-mean), a name given twice, an empty list, a value that is not a list of string literals, a context inheriting itself, an inheritance cycle, a folder with no command file that inherits none (as before), `parents` without `get_parent` or `get_parent` without `parents`, `parents` on an `occupiable = False` context, and the file `_commands/context_inheritance_model.json` itself (a removed spelling, not read). A context command's `@descends_to` target must list the command's context (or a context it inherits, or one inheriting it) among its `parents` (that command's load problem; a global command is not checked). At run time a record `get_parent` returns (other than None) must be of a declared parent context or one that inherits it, otherwise the climb raises `MissingGetParentError` naming the context, its parents and the record's context. The JSON's `"*"` key (the global commands inheriting a context) is dropped (unused). `fastworkflow migrate-contexts <workflow>` writes `inherits` from a workflow's old file into each `class Context` (creating the file when needed), deletes the file, and lists the contexts with a `get_parent` whose `parents` must be written by hand (they cannot be derived from code). The empty, unread `context_inheritance_model.json` at the retail example's workflow root is deleted. Every workflow in the repo is migrated (fix-qjne.37.3 to 37.5): the shipped examples (hello_world, library, messaging_app_1 to 4, simple_workflow_template; extended_workflow_example and retail_workflow had nothing to move), and the test workflows, with `parents` written by hand where a context has `get_parent` (library Book and Member `["Library"]`, messaging_app_4 User and PremiumUser `["ChatRoom"]`, simple_workflow_template WorkItem `["WorkItem"]`, todo_list_workflow TodoItem `["TodoList"]` and TodoList `["TodoList", "TodoListManager"]`; messaging_app_3's `get_parent` methods, which only returned None, are deleted); the resolved command set of every context is identical before and after, and no training signature input changed (context class files are not one; the label spaces are unchanged). A derived workflow's context folder with no `_<Context>.py` of its own now reads the declarations of the base workflow's context class, the class it loads (`read_declarations`). The tests that wrote the file into a temp workflow write the declarations instead (`tests/context_declarations.declare_inherits`); the build integration test, which regenerates the untracked `tests/example_workflow/_commands`, runs the build's own derivation (fix-qjne.37.1). **`fastworkflow build` writes no `context_inheritance_model.json` and never edits an existing `_<Context>.py` (fix-qjne.37.1).** It derives each context's bases from the application's class hierarchy (`build/context_model_generator.derive_inherits`) and prints one line per context: the `inherits = [...]` line, the file it belongs in, and whether that file declares it, declares something else ("differs, not changed") or does not exist; a leftover JSON file is named (run `fastworkflow migrate-contexts`), not read or deleted. A `_<Context>.py` that did not exist when the build started (a new workflow, or a new class) is created, so the derived line is written into it with the migration helper's writer (`migrate_context_declarations.write_inherits`); the build lists every context whose `get_parent` has no `parents` beside it, which only the author can write (the generated `get_parent` stub still has none). The build's other generators (context folders, navigator and command stubs, the commands README) take the derived model instead of the file; the README generator reads the declarations. `build/inheritance_block_regenerator.py`, which merged into the file, is removed; its tests (`tests/test_build/test_inheritance_block_regenerator.py`) now test the derivation with the same intents, and `tests/test_build/test_context_model_generator.py` asserts no file is written. New: `tests/test_build/test_build_declares_inherits.py` (a built copy of the example application has no JSON file, its declarations resolve every context to the command set the old file gave, and a second build leaves every `_<Context>.py` byte-identical). **The object model is generated (fix-qjne.37.2).** `fastworkflow command preview` also writes `<out>/_object_models/<workflow folder>.md` (`object_model_view.render_object_model`; `object_model(folder)` returns it as data for a test or a coding agent): every context once, what it inherits, its parents, the commands whose `@descends_to` enters it, the top-level contexts (no `parents`) and the never-entered ones (`occupiable = False`), as an indented containment tree under the global commands and a table, in sorted order. No file declares the root record (the workflow sets `workflow.root` at run time), and the page says so. `command preview` writes it and `--check` reports it missing or stale through `write_previews` and `check_previews`; there is no "extra" object model, since each workflow owns one file named after its folder and workflows sharing a previews folder cannot tell another's file from a leftover. Generated for the library example, whose object model is committed. New: `tests/test_object_model_view.py`. **Migrating a workflow:** run `fastworkflow migrate-contexts <workflow>` (remove a `"*"` key from the old file first: it has no replacement and the helper stops on it), then write `parents = [...]` beside every `get_parent` it lists, naming each context whose records that `get_parent` can return (the context itself when records nest; the return annotation it prints is a hint, not the answer); in a workflow with no root, delete a `get_parent` that only returns None (it means what no `get_parent` means there); `fastworkflow command preview` then draws the result. **Documentation (fix-qjne.37.7 to 37.10):** the design idiom pages (c-folder, c-base, c-parent, c-state, e-object, r-shapes, r-helpers, the index, and removed.html, which lists `context_inheritance_model.json` with its home and the migration helper, and gives `context_hierarchy_model.json` the home `get_parent` and `parents`), the README (contexts, the workflow folder layout, the CLI reference and the migration note), AGENTS.md, `.claude/rules/command-authoring.md` and the author skills describe the declarations, the checks and the generated object model; c-folder no longer says an underscore file in a context folder is a place for helpers (it stops the workflow; helpers live in `_commands/_shared/`).
- **A turn's spans follow its stages (bd fix-qjne.34, span-tree revision steps 2 to 9; BEHAVIOUR CHANGE FOR READERS OF THE STORE: new and renamed span names; `SPAN_CONTRACT_VERSION` 62 to 63).** The turn root now has a span per stage, each with a deterministic id (`tracing.stage_span_id`) under the root: `fw.split`, `fw.resolve` (one `fw.resolve.part` per part, under it), `fw.review` and `fw.run`. A turn that waits for the user closes the open stage and its parts with the turn's status and the reply reopens the SAME spans, in this process or one built from the saved session (`resumed`, `segments`; the turn accumulator saves the bookkeeping as `stages`); every close is a rebuild by the session from its saved state (`_close_split_span` and the others), so a later close writes the whole span. `fw.split` holds the split record that was the turn's `subtask_split` (`request`, `raw`, `merged`, `rules` (was `changed_by`), `failed`, `attempts`, `prompt_digest`, `prompt_source`, `parts`; `fw.turn` no longer writes `subtask_split`), and its steps are spans of their own with their model calls under them: `fw.split.gate` (the one-job gate's verdict, was `subtask_split.gate`), `fw.split.splitter` (one per model attempt: `attempt`, `raw`, `failed`), `fw.split.merge` (`merged`, `rules`, `doubts`) and `fw.split.referent` (`part`, `subject`, `description`). `fw.nlu.intent` is `fw.intent` (`stage` became `reads_reply` and `question_kind`; `engine` became `decided_by`: `local`, `remote`, `question`, `name`, `fuzzy`, `foreign_name`, `reply` for a reply's reading), `fw.nlu.param_extraction` is `fw.parameters` (plus `reads_reply`), and `fw.ask_user` is `fw.question` for every wait for a person (`kind`: which_command, parameters, review, approval, decision, agent; `part`; `agent_query` became `asked`), a child of the part it asks about, else of the open stage. A plan-path part's decision and draft are children of its `fw.resolve.part` (`tracing.part_span`, inside the pooled worker); the "/" path's decision and extraction sit under `fw.resolve > fw.resolve.part` 1. The remote decision model's model calls carry `role` `JEV`. Tests: `tests/span_tree.py` (the span tree of a recording sink, `path_of`), `tests/test_turn_stage_spans.py`. Steps 5 to 7: **the review** is recorded as the review: under `fw.review` (now `outcome`, `rounds`, `items`) sit `fw.approval` (the review record's transitions), `fw.question` (kind review), `fw.review.reply` (one per reply: `read_as` accept/decline/edit/refused/unclear/wait, `by` code/head/model, `reason`, `explicit_yes_required`; it replaces the review router's `fw.intent`/`fw.parameters`), `fw.review.edit` (the free-text edit reader: `edits_read`, `edits_applied`, `repaired`, `refused_names`, its model calls under it) and `fw.review.revision` (`round`, `items_changed`, `rechecked`); **The run**: `fw.run` (`parts`, `ran`, `not_run`, `refused`) has one `fw.run.part` per part (`tracing.enter_part`, a deterministic id; `means` command/ad_hoc, `command`, `outcome` ran/not_run/refused, `answered_by` code/agent, `reason`, `open_step`, `decided_by` caller for a direct action, and the agent loop's `agent_input`, `model`, `attempts`, `final_answer`, `exhausted`, `error_type`). `fw.agent.execute` is gone (its facts are on the part); `fw.agent.step` and its `fw.agent.tool_call` are one `fw.step` (`run_by` code or agent, `kind` command/ask/finish/tool/answer, `plan_span_id`, and the dispatch's `raw_command`, `response_text`, `success`, call id and contexts; `by_code` is gone), the agent's model call its child; `fw.skill.answer` is `fw.step` `kind` answer (`run_by` code, or model for a deferred answer); `fw.command.execute` is `fw.command`, with `resolved_by`, `parameters_read_by` and `parameters_valid`, and the `fw.intent`/`fw.parameters` of a command a step dispatched are written only when they decided something (not for an exact name read with typed values, all valid, no model call); `fw.planner.plan`/`fw.planner.replan` are one `fw.plan` under the part it plans for (`replan_trigger` became `trigger`: initial, refused, handoff or what planned again; `skill*` became `command*`), and the steps after it carry its id. The "/" path is `fw.resolve > fw.resolve.part` then `fw.run > fw.run.part > fw.command` (no tool-call span); a direct action (`process_action`) is `fw.run > fw.run.part` (`decided_by` caller) `> fw.command`. A question of the run is a child of its run part. **The answer**: `fw.answer` (`written_by` code/agent, `chars`, `summary_failed`) holds the conversation summary's model call, which carries `purpose` `conversation_summary` (`tracing.model_purpose`); an answer card's `fw.compose` is its child when the turn has one. **Corrections**: a part dropped while the turn was resolved (none, cancel, two unreadable replies) is still a run part, `outcome` not_run with `reason` `dropped_at_resolve: <why>`, and the run numbers its parts as the split did (a dropped part 2 leaves part 3 numbered 3; `tracing.number_parts`), so every part of a turn appears under `fw.run` with an outcome, also when every part was dropped; a command's own `fw.intent`/`fw.parameters` that decided nothing is not written on ANY path (the "/" path's bare command included: `tracing.is_command_decision`), its facts being on `fw.command`; a question form's `fw.compose` is the child of the turn's last `fw.question` (the question it composes). **Step 8, the readers (owner decision: no legacy path)**: every reader of the store in this repo reads the names of contract 63 only, and the framework has no old-to-new name map and no old name constant (`tracing.SPAN_NLU_INTENT`, `SPAN_ASK_USER`, `SPAN_AGENT_*`, `SPAN_PLANNER_*`, `SPAN_PLANNING_COMMAND_*`, `SPAN_COMMAND_EXECUTE`, `V1_SPAN_NAMES`, `AGENT_LOOP_SPAN_NAMES` and `RESERVED_V2_SPAN_NAMES` are removed): `diagnosis` (`KNOWN_SPAN_NAMES` is the current contracts, a dispatch is `fw.command`), `turn_derivations` (re-exported by `run_chatbot.turn_annotations` as `SPAN_COMMAND`, `SPAN_QUESTION`, `SPAN_INTENT`), `comparison` (`SPAN_COMMAND`), `consistency` (`SPAN_PLAN`; a plan's `trigger` other than `initial` makes it a replan), `distillation_trace` (steps, commands and plans by their new names; the execution feedback anchor is the run part), `policy_replay` (a step's command is its own `fw.command` child), `scripts/experiments/parameter_pipeline_gate.py` and the diagnostics skill's `trace_turn.py`. The debug page draws a turn by its stages, parts, numbered steps and commands, a model call labelled by its parent or its `purpose`; its planning/execution grouping of the old agent loop is removed, and the turn-wide record sits on the Run stage. **A store written before contract 63 is not read by the framework's tools** (it renders without stage grouping and its old spans are not recognised); the one place that maps old names is the benchmark dump tool outside the repo. The support API answers new names only: a caller asking `SPAN_CONTRACTS` or the store's `spans_for_turns(name=)` / `count_spans_without_turn(name=)` for `fw.command.execute` must ask for `fw.command`. **Step 9**: `SPAN_CONTRACT_VERSION` is 63 (one history paragraph in `tracing.py`); per-span versions `fw.turn` 10, `fw.intent` 14, `fw.parameters` 16, `fw.plan` 11, `fw.step` 9, `fw.command` 6, `fw.question` 3, `fw.llm.call` 3, the new spans 1; `fw.turn` no longer writes `subtask_review` (it is `fw.review`'s `outcome`; a turn with no review has no `fw.review`, and a fast path says so on `fw.resolve.part` `fast_path`) nor `subtask_plan_ambiguity` (it is `fw.resolve`'s `plan_ambiguity`), and gains `path` (`plan`, `direct`) and `mode` (`agent`, `no_agent`). Tests: `tests/test_span_tree_readers.py` (each reader on a turn of contract 63, the jsdom check `tests/chatbot_span_tree_dom.cjs`); the reader tests that seeded old-shaped trees seed new ones, dropped parts in `tests/test_plan_path_spans.py`, the question form's parent in `tests/test_compose_trace.py`; the readers of the turn's review mark read `fw.review` (`tests/test_round1_gate.py` `_marker`). Outside the repo, the benchmark dump tool still reads only the old names (step 10).
- **Spans opened by parallel per-part work are parented by the span that started the work, not by a sibling part's span (bd fix-qjne.34 step 1; no span name, attribute or contract version change).** The span parenting stack was one list on the session shared by every thread, so the parts' `fw.nlu.intent` and `fw.nlu.param_extraction` spans, decided side by side, nested under each other and their model calls landed under whichever span was on top. Every thread-pool submission (`subtask_pool.map_in_order`, the argument checks of `check_verdicts`, `signatures.fields_not_given`, the CME's background argument checks) now goes through `tracing.traced_call`, which runs the call with its own copy of the caller's stack; only `parent_span_id` changes.
- **A workflow's helper modules have one home, the package `_commands/_shared/`, and any other underscore file in `_commands/` is a load error (bd fix-qjne.33; BEHAVIOUR CHANGE FOR AUTHORS: move the helpers; no behaviour change at run time; no model call; nothing under `fastworkflow/train/` changed).** An underscore no longer means "ignored": `_commands/` holds command files, context folders (command files and the folder's own `_<Context>.py`), `_workflow.py`, its `.json` files and the helper package `_shared/` (an `__init__.py` plus modules), which the framework never reads as commands, contexts, settings, previews or training inputs. Any other `.py` file whose name starts with `_`, directly in `_commands/` or in a context folder, and any other underscore folder of `_commands/`, is one workflow-wide load problem naming the file and `_commands/_shared/` (`command_directory.helper_file_problems`, read by `command_preview.load_problems`, so `fastworkflow run` exits 1 and the server refuses to start); a name close to `_workflow.py` or to a context's `_<Context>.py` gets a did-you-mean ("_commands/_worklfow.py: ... Did you mean _commands/_workflow.py?"), a misspelt settings or context class file was silently ignored before. `__init__.py` and `__pycache__` are allowed everywhere; a file that defines `class Context` keeps its own message. The messages that told an author to name a helper with a leading underscore now name `_commands/_shared/`. The library example's `Library/_wording.py` is now `_commands/_shared/wording.py`, and the tutorial test workflow's `_book_phases.py` is `_commands/_shared/book_phases.py`; editing their importers changes those command files' training fingerprints, so the library example retrains those commands on its next `fastworkflow train`. **Migration:** move each helper module to `_commands/_shared/<name>.py` (drop the leading underscore; add an `__init__.py`), and change `from ._x import Y` to `from ._shared.x import Y` in a root command file and to `from .._shared.x import Y` in a context folder; a helper that itself imports a command file or the application needs one more dot when it moves from `_commands/` into `_shared/` (`from .find_book` becomes `from ..find_book`).
- **The whole workflow is a context with its own settings file, `_commands/_workflow.py`, and `_commands/_split.py` is removed (bd fix-qjne.26; BEHAVIOUR CHANGE FOR AUTHORS: move the file; no behaviour change for a workflow that moves it, its splitter prompt, digest, identifier patterns, examples and subject hints identical; nothing retrains, no `_commands/` file of the framework edited, no shipped workflow has either file).** The workflow-level request-reading settings `split_examples`, `identifier_patterns` and `subject_hints` (same names, types and meaning) are now the class attributes of `class Context` in `_commands/_workflow.py`, beside the global commands; every reader keeps its function (`workflow_agent.split_settings`, `identifier_patterns`, `split_examples`, `split_prompt`, the referent step, the policy loader, the id widening, the split merge's callers): only where the settings are loaded from changed. A `_commands/_split.py` (or one in a context folder) is a workflow-wide load error naming both files (`_split.py is removed: move its settings (split_examples, identifier_patterns, subject_hints) to class Context in _commands/_workflow.py, as class attributes`); it is never read. New workflow-wide checks on `_workflow.py`: it must define `class Context`; a setting written at module level beside it is refused; a public member of `Context` that is not one of the three settings is refused, naming the closest setting, and a context hook (`get_parent`, `instance_label_attr`, ...) says the workflow is not a record context and has no parent; a `_workflow.py` in a context folder is reported as never read (and is not taken for a misnamed context class file). The checks of each setting are unchanged (patterns compiled, the whole-text-anchor check, the examples' shape and cap of 12, hints a `str`), and so are a `Signature` and `split_guidance`, now as members of `Context`. Like `_split.py`, the file starts with `_`, so it is no command or training input. A workflow with no `_workflow.py` keeps the built-in prompt byte for byte (digest `7d0cc28ae114`). Tests write the file through `tests/workflow_settings_file.py`.
- **The split merge's subject restore never drops a name the model's part carried (bd fix-ftdl.12, defect 2; no model call added; nothing retrains).** `split_merge._restore_cut_subjects` (rules 3b and 6, both branches) replaced a model-written part with the request sentence it came from when a subject of the sentence was missing; that sentence could lack a name the part carried from another sentence (an application named in a short sentence before it), so the part silently lost it and the plan asked for it. Now a rewrite must keep every subject (`subjects_in`) the replaced parts carried, else they stay as the model wrote them and `merge_subtasks(doubts=)` (optional, recording only) receives `{part, missing}`: the part's text and the sentence's names it does not carry. The trade: a silent repair that could drop a name becomes a part left as written with the doubt recorded, which also stops repairs where the model had invented a generic part (that part now runs beside the restored per-record parts). The doubt is not yet carried to the `subtask_split` record or shown in the review. On the 233 recorded benchmark splits 5 merges change: one keeps its application name (and is then joined whole by rule 3), four keep an invented generic part plus the restored ones.
- **The replacement splitter prompt is retired: a `class Signature` in the split settings (then `_commands/_split.py`, now `class Context` of `_commands/_workflow.py`, see the entry above) is a load error (bd fix-qjne.26; BEHAVIOUR CHANGE FOR AUTHORS; nothing retrains, no `_commands/` file edited, no shipped workflow has one).** The splitter's rules are the framework's and are not replaceable; a workflow shows its own way of splitting with `split_examples`. A `Signature` in the split file now stops the workflow with one line naming the file and what to write instead (`_commands/_split.py: a Signature (a replacement splitter prompt) is removed: write split_examples = [...] for the workflow's own examples; the framework's splitting rules are not replaceable`), as the removed `split_guidance` does. Removed with it: the reading of its docstring as the splitter's instructions, its `Input`/`Output` field descriptions (`SplitSettings.instructions`, `SplitSettings.field_descs`, `workflow_agent._split_field_descs`, `_SPLIT_INPUTS`, `_SPLIT_OUTPUTS`), the "defines both `split_examples` and a `Signature`" check, and `SPLIT_PROMPT_WORKFLOW`: `subtask_split.prompt_source` is `built_in` or `built_in+workflow`, never `workflow` (extending `SPAN_CONTRACT_VERSION` 62 and `fw.turn` v9 in place, both unreleased). `workflow_agent.split_examples` keeps its signature and return: the declared examples, else the built-in ones, and with `workflow_only` () when the file declares none. `identifier_patterns` and `subject_hints` are unchanged.
- **A one-job gate in front of the request splitter (bd fix-qjne.26; BEHAVIOUR CHANGE FOR USERS when `JEV_API_KEY` is set; one remote decision model call added before a split, one planner call saved when it says "one"; nothing retrains, no `_commands/` file edited).** With the remote decision model configured, `workflow_agent.split_into_subtasks` first asks it whether the request asks for one job or several (`OneOrSeveralJobs`: the request and the same job list the splitter is given, `_job_types_for`; as the splitter gets). A "one" with probability at or above `FW_SPLIT_GATE_THRESHOLD` (default 0.85; read like `INTENT_REMOTE_ACCEPT_THRESHOLD`, an invalid value warns once and means the default; `off` turns the gate off and makes no call) returns the request as one part, as a split the model left whole does, and the splitter model is not called; anything else, or a failed call (reported through `remote_outage` as `split gate`), runs the splitter as before. With no key nothing changes. `fw.turn` `subtask_split` gains `gate` = `{score, label, threshold, skipped}` (`score` the probability of "one") when the gate was asked (extending `SPAN_CONTRACT_VERSION` 62 and `fw.turn` v9 in place, both unreleased); a request the gate kept whole is recorded with `raw` empty, `merged` the request, `attempts` 0 and no `prompt_digest`/`prompt_source`. Tests turn the gate off by default (`tests/conftest.py` `split_gate_off`, autouse), so a test that scripts the splitter never meets the live remote model; `tests/test_split_one_job_gate.py` turns it on and scripts it. Measured on 167 labelled requests of one large private workflow (145 single-part, 22 multi-part), three asks each, with the job list: at 0.9, 83% of single-part asks skipped the splitter and no multi-part ask was skipped; zero wrong skips in 66 multi-part asks still allows a true wrong-skip rate up to about 14% at 95% confidence. A call took about 0.15 s and about 2,000 input tokens, against about 1.1 s for the splitter. The risky shape is one job plus a small add-on check (the highest "one" score a multi-part request got was 0.76). Asking without the job list was worse (a wrong skip at 0.9) and is not used. One workflow, one model: the bar should be re-checked on another workflow before relying on the numbers. **The shipped default is 0.85, not 0.9.** On that workflow's benchmark (168 tasks, two arms: with and without an agent model) the gate at 0.85 skipped the splitter on 128 and 130 turns and skipped no multi-part request (the highest score a multi-part request got was 0.69); it cut single requests over-split (after the code merge) from 7 and 5 to 2 and 2, questions by 9 and 5, and split input tokens (gate calls counted) by about 62 percent, with lines unchanged. The requests that scored between 0.85 and 0.9 were all single-part, and included the two over-splits that had cost lines, which 0.9 would have left to the splitter. The bar was chosen on the same tasks it was then tested on, from one workflow, so a workflow that sees a multi-part request kept whole should raise it.

- **A workflow's splitter examples are declared as data and REPLACE the built-in generic examples (bd fix-qjne.26 stage 3; no change for a workflow without `split_examples`, its prompt byte for byte and its digest `7d0cc28ae114`; nothing retrains, no `_commands/` file edited).** The workflow's settings (then `_commands/_split.py`, now `class Context` of `_commands/_workflow.py`, see the entry above) may set `split_examples = [("<request>", ["<part 1>", "<part 2>"]), ...]`, plain `str` and `list` of `str`. The splitter then reads the built-in rules alone as its instructions (`workflow_agent.SPLIT_RULES`; the built-in text is now two constants, `SPLIT_RULES` and `SPLIT_GENERIC_EXAMPLES`, and `SplitIntoSubtasks`' instructions are the two joined, unchanged) and each example as a DSPy demo before the real request (`workflow_agent.split_demos`), carrying the request, the SAME job list the real request of that call gets, and the parts as the numbered list a reply is read as; no reasoning text. In a replay of 61 recorded requests of a large private workflow, demos with the full job list beside them removed the parts that carried job-description wording or command names; demos without the job list, or with names or first sentences only, did not. Load checks (workflow-wide, one line naming the file): a non-empty list of at most `MAX_SPLIT_EXAMPLES` (12: each demo repeats the job list) `(request, parts)` tuples, a non-empty request, one to `MAX_SUBTASKS` non-empty one-line parts without a list number. `split_guidance` (added earlier in this release, never shipped) is removed with `SPLIT_GUIDANCE_HEADING`: the attribute fails the load naming `split_examples`. `subtask_split.prompt_source` is `built_in+workflow` for a workflow with examples and `prompt_digest` also covers each example's request and parts, not the job list (`fw.turn` v9, `SPAN_CONTRACT_VERSION` 62). `workflow_agent.split_examples` returns the declared examples, with or without `workflow_only` (they are the examples the splitter is shown); for no file it is unchanged. Known cost: every demo repeats the job list, so a workflow with six examples and a long job list sends about four times the splitter's input; provider prompt caching is a follow-up. Tests: `tests/test_split_examples_declared.py` (replaces `tests/test_split_guidance_adds.py`).
- **The split record names the splitter prompt that produced it (bd fix-qjne.26 stage 0; recording only, no behaviour change; nothing retrains, no `_commands/` file edited).** `fw.turn` v8 (`SPAN_CONTRACT_VERSION` 61) adds `prompt_digest` and `prompt_source` to `subtask_split`: the first 12 hex characters of the SHA-256 of the splitter signature's instructions and field descriptions as the call used them (the turn's `conversation` field excluded), and `built_in` or `workflow` (the workflow's `_commands/_split.py` replaces the instructions or a field description), so replays and benchmark rounds can tell which prompt produced a split. `workflow_agent.split_prompt(workflow_folderpath)` gives the same pair for the prompt in force now. Absent when the prompt was never built. The public reader of the splitter's examples already exists (`workflow_agent.split_examples`, bd fix-0iuo.23) and is unchanged. Tests: `tests/test_split_prompt_digest.py`; `tests/test_split_recording.py` and `tests/test_span_contract_versioning.py` expect the new keys and versions.
- **A review edit whose means names no command is a failed edit, never an ad hoc step (bd fix-ftdl.11; no model call added; nothing retrains).** The sub-task review's free-text reader could return an `add` whose goal line carried a means, or a `change` of a step's means, naming a command the workflow does not have (a name made up from the request's words); the add became an ad hoc step, which with no agent model is not run, and the change bound the step to a command that does not load. Such a means is now checked against the commands a step can be bound to (`review_proposals._known_means`, through the explicit switch's resolver `review_plan_switch.known_plan_names`: case, spaces, `_` and the context prefix ignored, so another spelling of a real command is resolved to it) and fails like an input the step does not have: read once more with the reason (`RepairSubTaskEdits`), then the user is told `'<name>' is not a command available here` with the commands (up to 12) and nothing of the reply is applied. A typed `change N: means=...` (and the structured fallback form) is held to the same rule (`review_proposals.edited_means`, `review_engine._known_means_edits`) and refused at once with the same message, with no model call. A means a step already holds is not checked again. An add with no means is decided as before. `tests/test_review_edit_unknown_command.py`.
- **A later part's validators read the user's words only (bd fix-ftdl.10; BEHAVIOUR CHANGE FOR AUTHORS; no model call added; nothing retrains).** When a later part of a turn is bound to a command, its guards read the request with the earlier parts' answers after it (a value an earlier part found counts as written), and that same text used to be the validators' `command_text`. A validator that reads the text for what the user asked ("without opening", "risk") could so be switched by a phrase of an earlier part's answer, a not-run listing or a command's description included. `command_arguments.checked_arguments` takes `user_text=`, and `review_proposals.reviewed_arguments` passes the user's request: the validators' `command_text` is what the user said. `tests/test_validators_read_user_text.py`.

- **One reader for every yes, a model's pick of an approval-only command is confirmed, and the approval gate fails closed (BEHAVIOUR CHANGE FOR USERS; no model call added; nothing retrains, no `_commands/` file edited).** `no_agent_mode.is_yes` is the one reader of a yes that consents or confirms: the whole reply, case and a trailing `.` or `!` ignored, is one of `yes`, `true`, `ok`, `agreed`, `accept`, `go` (owner decision). The approval question (both the agent's and the "/" form; it compared the raw text to `yes`, so `Yes` and `yes.` were asked again), the review's plain accept and its explicit yes on a turn that changes data (`yes`/`y`/`true`/`accept` before), the one-candidate "Did you mean the command 'X'?" question read it. `y`, `okay`, `run it` and `confirm` are no yes anywhere; the value a yes/no FIELD takes is unchanged (`parameters.read.YES_NO_VALUES`). `intent_loop.unconfirmed_write` is now `unconfirmed_pick`: a command that carries an approval mark (while the gate enforces) and that a model or a close spelling chose needs a yes like a command that writes, so on "/" and in assistant mode a model's pick of a `REQUIRED_UNTIL_DELEGATED` command asks "Did you mean the command 'X'?" instead of running unasked; when its approval question will be asked, that question is the yes. `approval_binding.gate` refuses, with a message, a call whose mark it cannot read (routing or a mark it cannot read, or a name that matches several commands one of which carries a mark) instead of running it (bd fix-ftdl.8.17); `FW_APPROVAL_BINDING` `off`/`shadow` is unchanged.

- **Small fixes of the idioms review (bd fix-ftdl.9.4; BEHAVIOUR CHANGE FOR AUTHORS; nothing retrains, no `_commands/` file edited, no shipped, test or private workflow gains a load problem).** The `Input` key rule is unchanged and now stated once (`check_field_keys`): an execution `Input` also takes the JSON Schema annotations because its parameter-example generator reads `description` and `examples` there. `fastworkflow build`'s inheritance regenerator merges: an entry keeps every base it lists and gains the bases found from the classes, analysing no classes changes no entry (before, it reset every folder's bases to `[]`), and each entry added or changed is printed. A retired key with no replacement says "leave the key out" (it said "write leave the key out"); the needs-agent reason names `classifier_confirms` / `classifier_decides`, not the retired `verify`; the pin warning for a missing or unstable locator pair advises `get_locator`/`find_by_locator`, not `get_state` or `EPHEMERAL`. The dead reader of `context_containment_model.json` (nothing writes one) is removed from `command_metadata_api`. 

- **Load-check sweep, batch 2: a declared not-given marker is a load error (BEHAVIOUR CHANGE FOR AUTHORS; nothing retrains, no `_commands/` file of a framework workflow edited (shipped examples gain one `@descends_to` line each, below), no shipped example or framework workflow gains a load problem).** An `Input` field whose declared default is the framework's not-given marker (`default="NOT_FOUND"`, the `NOT_FOUND` constant, or a number default equal to `INVALID_INT_VALUE` / `INVALID_FLOAT_VALUE`) fails that command's load (`not_given_default_problems`, read by `_command_class_problems`), as one `<command>: <file>: <message>` line saying to declare a required field with no default, or `<type> | None = None` for an optional one. Before, the spelling loaded with one WARNING (execution commands only; `command_routing._warn_default_not_found`, removed) and was required at the missing check but optional in the metadata, the JSON schema, the plan review's required list and a bare command. The framework's own use of the marker at run time (what the extraction model writes for a value it cannot find, how a missing value is held) is unchanged. Test workflows migrated to plain required fields: `tests/duplicate_capability_workflow` (4 commands, 8 fields), `tests/plain_required_workflow` `old_style_values`, and the temp workflow of `tests/test_field_sources.py`; the tests that pinned the warning now assert the load error. **Every context is a folder** (`command_context_model.context_folders`, the one definition read by `CommandContextModel.load` and `load_base_contexts`: a non-`_` directory of `_commands/`, of this workflow or a base workflow). A folder with no command file of its own now loads when it inherits at least one command through `context_inheritance_model.json` (directly or through its bases), and its `_<Context>.py` is read whether or not the folder holds commands; before, any commandless folder stopped the workflow ("Context folder 'X' exists but contains no command files"), so a context whose commands were all inherited could exist only as a key and could have no `class Context`. Nothing is logged for such a folder. Two workflow-wide load problems replace the old raise: a key of `context_inheritance_model.json` that is no context folder (it names the folder it probably meant and lists the folders; before, it silently made a context), and a folder that holds no command file and inherits none (one line per folder; it covers a folder with no key, a helper folder missing its leading `_`, and a chain that inherits only empty contexts). Command files count, loaded or not. `tests/test_training_determinism.py` (the inherited-command test's `Child` context gets a folder holding `_Child.py`) and the key test of `tests/test_one_rule_for_author_mistakes.py` (it now asserts the load problem) changed. **The settled list of `Signature` members** (`SIGNATURE_MEMBERS`, `signature_member_problems`, read by `_command_class_problems`): a command's `Signature`, read through its class hierarchy, may have only `Input`, `Output`, `plain_utterances`, `generate_utterances` and `template_utterances` as public members, plus `SlotInput` in the framework's own workflows; any other public member fails that command's load, naming the closest allowed name, and a helper's name starts with `_`. `template` on an execution command, and a declaration decorator (`@writes`, `@user_approval_for_execution`, `@descends_to`) put on `Signature` instead of the generator class, fail it too. Before, all of these were ignored without a message. `validate_extracted_parameters` and `db_lookup` keep their own messages. The MCP server's tool listing no longer treats a `NOT_FOUND` default as required (`mcp_server.FastWorkflowMCPServer.list_tools`): a command declaring one does not load, so it is never listed. **A command may move the session only onto a context it declares** (`command_executor._check_move`, BEHAVIOUR CHANGE FOR AUTHORS): a command moved the session when it assigned `workflow.record` while it ran (`Workflow._record_assignments`) and stands on another record when it returns; setting `workflow.root` (the startup command) is a different statement and no move, and a command that declares a move and does not make it has not moved. A move onto a record whose context is not the one its `@descends_to` names, nor one that inherits from it in `context_inheritance_model.json` (a PremiumUser is a User), fails the command with a message naming the decorator to write, and the record is put back; a move onto another record of the command's own context is a move like any other. The declaration is read from the generator class that ran, so a generator run inside another command with no command name is judged by its own class. The core commands (go_up, reset_context: `_core_command_names`) are the framework's navigation and are not checked against a declaration. Before, such a move was warned about once per process (`_UNDECLARED_MOVES_WARNED`, removed). A same-context mover is no edge and no entry-only command (`context_navigation.context_entry_commands` now counts only a command that enters a context other than its own), so declaring one hides nothing from the remote model. Migrated, one decorator each: `simple_workflow_template` WorkItem `go_to_workitem`, `move_to_first_child_workitem`, `move_to_last_child_workitem`, `move_to_next_workitem`, `move_to_previous_workitem` (`@descends_to("WorkItem")`, inherited by `extended_workflow_example`); `messaging_app_3` `initialize_user` and `messaging_app_4` `set_current_user` (`"User"`, which covers PremiumUser); `tests/todo_list_workflow` `create_todo_list`, `get_todo_list`, `add_child_todolist` (`"TodoList"`), `add_child_todoitem` and `get_child_by_id` (`"TodoItem"`, which covers a TodoList child: TodoList inherits TodoItem). **`get_parent`, one rule keyed on the root** (`Workflow.get_parent`, `Workflow.missing_get_parent`): with no root, no `_<Context>.py`, no `get_parent` or `return None` all mean the global commands; with a root, a non-root record whose context has no `_<Context>.py` or no `get_parent` raises `MissingGetParentError` on the climb, naming the context, the file and the method, and a command that moves onto such a record fails and the record is put back. `return None` is the explicit "go to the global commands" and is silent. The once-per-context warning (`_warn_no_enclosing_record`) is removed. No workflow needed a new method. Tests changed: `tests/test_one_climb.py`, `tests/test_descends_to_navigation.py` and `tests/test_author_mistakes_load.py` (the warnings they pinned are now the failure or the error).

- **Load-check sweep, batch 1 (bd fix-ftdl.8.22; BEHAVIOUR CHANGE FOR AUTHORS; nothing retrains, no `_commands/` file edited, no shipped example or test workflow gains a load problem).** Author mistakes that were silent or only logged now follow the one rule (bd fix-ftdl.2). A command fails to load, as one `<command>: <file>: <message>` line, when: its generator is imported or assigned rather than a class defined in the file; a non-`_` file in `_commands/` has no `Signature` and no generator ("name a helper module with a leading underscore"); `__call__` is `async def`; an Input model validator is `mode="before"` or `"wrap"`; a `ui` hint does not fit the field's type (`hero` on a list, `format` `percent` or `currency` on a non-number; `badge` on a number stays allowed); a field's `json_schema_extra` is not a dict; `@descends_to` names an `occupiable = False` context. The workflow stops, with one line naming the file, when a `_*.py` other than `_<Folder>.py` defines `class Context`, `class Context` has an unknown public member (a misspelt hook; a helper starts with `_`), or `startup_action.json` has a misspelt key. Messages: an import error raised in a helper module names the helper file and line. A bare `fastworkflow.Refused` in a `@field_validator` names that field, so it is asked again like a `ValueError` there (fix-ftdl.8.20). At run time a command that raises or refuses after moving `workflow.record` leaves the record where it was (an `ask_user` suspension keeps its move), and a move onto a record whose class is no context fails the command (`command_executor._check_move`); the move warning names a declared `@descends_to` target. With no root, a context class with no `get_parent` goes to the global commands instead of raising on the first climb.

- **A near-name is not a name, a fixed phrase is a whole reply, and a refusal that names no field is not re-read (bd fix-ftdl.9; BEHAVIOUR CHANGE FOR USERS; no model call added, one fewer on a fieldless refusal; nothing retrains, no `_commands/` file edited).** (1) The intent loop's fuzzy name layer and the which-command reply reader compare the WHOLE request or reply with each WHOLE command name (leaf or qualified; case, spaces and underscores ignored; `intent_clarification.misspelt`, bound 0.3). The earlier matcher scored a name on its first `len(request)` letters only, so "a" was `add_note`, "show me" `show_member` and "list" `list_branches`, decided by name with no model, no second opinion and, for a write, no yes. A request that only begins like a name now goes to the local model and the chain. A misspelt name still matches, but it is the closest command, not the user naming it (`BY_FUZZY_NAME` left `intent_loop.NAMED_DECIDERS`): one that changes nothing still runs directly, one that changes data is confirmed, reviewed on the plan path and asked "Did you mean the command 'X'?" on "/" (unless its approval question will be asked anyway). `FUZZY_MIN_LENGTH`, which only worked around the prefix scoring, is removed. The span's fuzzy signal version is now `levenshtein-whole/2`. (2) The framework's phrases of abort, you_misunderstood and what_can_i_do match a reply only as the WHOLE reply (case and a trailing `.` or `!` ignored), on the value questions of both paths (`parameters.reply.phrase_of`) and at the which-command question: "none" and "Change" are values, not "you misunderstood", and "Terminator" is not abort, so "no / none / neither leave an optional field empty" now applies. A one-word phrase of abort ("end", "exit", "stop", "quit") still aborts when it is the whole reply. (3) A guard or validator refusal that names no field no longer gets the one second extraction pass (`parameters.pipeline.extract`, both command kinds): its second answer was taken whole, so a call could run with values the model rewrote that nobody was asked about. The command ends with the refusal's message (execution) or the call is handed on (plan), as documented. An answer that did not parse keeps its one retry. Four rows of `tests/fixtures/parameter_pipeline_equivalence.json` re-captured (one model call where two were made).

- **The review's free-text reply reader asks fewer questions when a reply is clear (bd fix-ftdl.8.28; BEHAVIOUR CHANGE FOR USERS; one new model call only when the edit model's edits cannot be applied; the first call's prompt is unchanged; nothing retrains, no `_commands/` file edited).** (1) A reply that opens with an accept (`yes, but ...`, `looks good. Then ...`) and in whose rest the edit reader finds no edit, or only edits that change nothing, is an accept; edits that change nothing are never read back ("I read your reply as these edits"). Decided from what the reader returns (`review_engine._accept_lead`, `NoEditsRead`), not from a word list. A reply with no accept before it is asked again as before, and a turn with a part that changes (or may change) data still takes only the explicit `yes`. (2) When the edit model's edits fail the review's checks (an edit that names no field, an input its step does not have, a value outside an input's declared choices, a step number out of range) the reader is asked ONCE more with the edits and the reason (`review_proposals.RepairSubTaskEdits`, its span's input carries `refused`) before the user is; a second failure asks the user as before. A whole-input edit (`field="inputs"`) is now held to the step's input names as a one-input edit is (a bare value with no name is refused on a step whose inputs are known), and the one step a reply says it is about (`step 3's ...`, `change 3: ...`) overrides the model's step number. (3) An edit that copies one input's value into another input of the step that the reply never names is left out, and the read-back says so ("I left name of step 1 as it was: ..."). (4) `change N: inputs=key=` (an empty value) removes the input, as `key=none` does, and a field the duplicate rule leaves empty is shown removed beside its "left empty" note, as the run leaves it (before, the item still showed the value). Replayed offline on the recorded review conversations of eight internal benchmark rounds (1,394 replies, no model call; the unchanged code reproduces the latest two rounds' 349 next questions exactly): no conversation got worse or ended on another plan; two rider accepts end one question earlier, one moved-value read-back reaches the accepted plan a step sooner, and 17 replies now make the one repair read (not replayable). Tests: `tests/test_review_reader_repairs.py`; `test_review_reply_plain_cues.py` and `test_plan_reply_policy.py` expectations changed for (1) and (2).

- Docs only (bd fix-0iuo.20): command authors are told to declare `Field(examples=...)` (Input and Output), bounds, `pattern`, `Literal` allowed values and value shape in descriptions, what each is read by, the caveats (a bound refuses; an Input description is part of the extraction prompt; examples count toward the listing size) and the cost of `personas.json` (a global training input: every utterance regenerates); `.claude/rules/command-authoring.md`.

- **The parameter pipeline does only what a field's own declarations say, the same on both kinds of command (bd fix-ftdl.6.1 to .6.6, fix-qjne.20; BEHAVIOUR CHANGE FOR AUTHORS AND USERS: this batch changes extraction prompts and refusals and is measured in ONE benchmark round before release; nothing retrains, no `_commands/` file edited).** (1) Placeholders: the stand-in word list (`rules.PLACEHOLDER_WORDS`: John, Jane, Doe, Smith, foo, unknown, unspecified, ...) is gone, and the shape rule refuses only a value that is ENTIRELY one template token (`<name>`, `{name}`, `{{name}}`; `rules.placeholder_like(text)`, which no longer reads the request; see (8)): "Adam Smith", "John Doe", "unspecified_value" and `a<b` are values. The pronoun and vocabulary-word screen stays; a field's description no longer exempts words from it ("One of: a, b" and a description naming two kind words made a kind selector; now only the labeled examples do, `workflow_vocabulary.derive_kind_selectors`; the stored vocabulary is format 3, so a format-2 file is re-derived in memory until the next train). (2) The remote "was this value given" check (`signatures.fields_not_given`, `FW_JEV_FIELD_GIVEN`) is not asked about a field marked `copied_from_command_text` or `record_named_in_command_text` (the strict check decides it); unmarked fields are checked as before and still recorded as `fields_reset_not_given`. (3) One guard per marked field: the strict check of a marked field is `parameters.check.check_stated` (an execution command's marked fields reach it through `command_arguments.option_command` in `validate_parameters`); the check stage (`check_extracted`) only screens what needs no knowledge of the request. A marked value given and not written is refused, required or optional (an optional one used to be reset to its default silently, after a retry on the "/" path); one not given is not checked. `validate_parameters` runs the guard on every value given also when another is missing, so one question names both; the guard reads the request without the agent's own command word (`fill.without_own_command_word`), and a person reads the plan path's words for the refused value (`ask.refused_clause`: "the title 'Dune' is not in your request", "'Ann Lee' is the member in your request, not the branch"); an agent reads the guard's text. (4) `Field(pattern=...)` is a full match on every path (`rules.pattern_refusal`, `re.fullmatch`; a compiled pattern keeps its flags), checked after a marked id has been widened: by `validate_parameters` on the "/" path and the draft, for every value not already open. Its refusal is one sentence, "code 'bad' does not match the pattern ^[A-Z]{2}-\d+$ (e.g., XY-12)", in the question (no separate "Please use the format matching pattern" suggestion); an empty optional value is no longer checked against the pattern. The policy fallback takes the workflow's compiled `identifier_patterns`, flags kept (`policy_loader.with_workflow_identifiers`). (5) What the extraction model is told about a field comes from its declarations, from one builder (`command_arguments.option_sentences`, read by `create_signature_from_pydantic_model`): "Copy it exactly as the request writes it." only for a marked field, "True only when the request asks for it." (or "False only when the request asks against it." for a bool that defaults to true) for EVERY `bool` as a rule of the type (`BOOL_SENTENCE`, `BOOL_TRUE_SENTENCE`; `VERIFY_BOOL_SENTENCE*` are gone; `classifier_confirms` keeps its meaning), and the pattern sentence on the typed fill too. The typed fill's instructions no longer say "values exactly as the request writes them". (6) The strict `str` check matches at word boundaries (`rules.written`, `written_at`): the value's first and last characters must not continue into a letter or digit of the request, so "dun" is not written in "dune messiah" and "Ann" not in "Joanna"; dashes and case are folded as before; an id cut short inside one identifier match is still widened, and a record name cut short is still completed by the subject rule. (7) One duplicate rule, part of the strict check, on both kinds: two marked `str` fields may hold one value only when the user writes it at least as often ("stores in New York, New York" keeps the city and the state); otherwise the fields beyond that count give it up, one at a time (the first whose role the request does not write before the value, an optional one first): an OPTIONAL one is left not given with a visible note, not a refusal (see (20)), and a REQUIRED one, or a value the user does not write at all, is refused and asked. The silent reset of an optional `str` repeating another (`check.py`) is deleted: unmarked fields are never compared with each other. (8) No other list of stand-in words, and one template-token verdict on every path: an upper-case id with a number (`SKU_42`, `ORDER_123`, `NAME_1`) is a value (the `NAME_1` token is gone from `rules._TEMPLATE_TOKEN`; the "/" path's first fill refused "SKU_42" even when the request wrote it, while the plan path accepted it). `signatures._PLACEHOLDER_WORDS` (uid, id, key, code, value, name, placeholder, ...) and `_PLACEHOLDER_QUALIFIERS` (your, desired, new, the, ...) are deleted. A wholly bracketed or braced value is judged by its inner text's shape alone, one rule for `<…>` and `{…}` (`rules.placeholder_inner`; braces are never unwrapped, so `{"a": 1}`, `{Ann Lee}` and `{x1}` are values as written, while `{name}` and `{{repo_uid}}` are placeholders): a variable name in one case with no digit or space (`<name>`, `<code>`, `<repo_uid>`, `<ID>`, and now also `<date>` or `<payhub>`) is a placeholder, and anything else (`<Dune>`, `<Ann Lee>`, `<9a1b>`) is the value in brackets and is unwrapped; `classify_bracketed_value(value)` no longer takes the field name. Without brackets, an unwritten value is refused only when it echoes the field's own name (`signatures.is_ungrounded_placeholder`: all its words are the field's name words, `uid` or `item_uid` for `item_uid`, or one word before the whole name, `your_item_uid`, `desired-tag` for `tag`); a generic stand-in such as "value", "some-value", "new-name" or "your_uid" in an UNMARKED field is now the remote "was this value given" check's business (accepted with no key), and a marked field's strict check refuses it. ONE function decides the template token (`rules.placeholder_like`, through `signatures.classify_bracketed_value`), and `screen_parameter_values` now applies it too, so `{name}` is refused also on the "/" reply merge, the agent's typed call and every code-read form of an execution command (it was refused only on the LLM fill's check stage and the plan path); `check.placeholder_rule` is deleted. Verdicts that moved in the frozen check table: `NAME_1` for an unmarked execution field is accepted (was refused as a placeholder), and `<date>` for an unmarked field is refused as a placeholder (was unwrapped to "date"). The frozen tables (`tests/fixtures/parameter_check_equivalence.json`, `parameter_pipeline_equivalence.json`, `parameter_ask_read_equivalence.json`) are regenerated; their verdict changes are the ones above. Docs: `docs/parameter_pipeline_design.md`, AGENTS.md, the idiom pages e-input, e-words, c-identifiers and p-plan. (9) **A command that changes data runs only when the user named it, or after the user says yes to it** (bd fix-ftdl.8.3, fix-ftdl.8.4, fix-ftdl.8.5, fix-ftdl.8.8; the two marks of fix-qjne.24 stay two; BEHAVIOUR CHANGE FOR USERS: more review and "Did you mean" questions on writes; nothing retrains, no `_commands/` file edited). "Named": its exact or close name, a pick at the which-command question, a direct call. "Yes": the turn's review (explicit yes), the "/" path's "Did you mean the command 'X'?", or the command's own approval question when the gate will ask it. One predicate, `intent_loop.unconfirmed_write(workflow, intent, origin)` (a match decided by the local or remote model, of a command in `command_writes.write_commands`, whose approval question will not be asked: `approval_binding.would_ask`, the gate's own decision, now shared by `gate` through `_decision`). Plan path: `resolution.is_fast_path(intent, workflow)` is false for it, so a single part the local model alone chose that changes data is reviewed ("changes data", explicit yes); a command with both marks keeps the fast path and is asked once, by its approval; a standing grant is not consent to the model's choice, so it is reviewed; an unattended turn runs as drafted (`not_reviewed`). "/" path: `CommandNamePrediction.predict` turns it into the one-candidate question (`yes` or its name runs it; the span keeps the chain's decision). (10) An ad hoc part carries the badge `may change data` (`review_proposals.MAY_CHANGE_DATA_BADGE`) when the workflow has a command that changes data and an agent model is set; it counts for the explicit yes (`changes_data`, the payload's per-part `changes_data`), and the sentence is "This request may change data, so I need an explicit yes to run it." (`review_engine.MAY_CHANGE_DATA_SENTENCE`) when no part surely changes data. (11) Only a pick marks a part chosen: `none` or two unreadable replies at the plan path's which-command question leave the part ad hoc, so a one-part turn is reviewed instead of run by the agent unreviewed (`resolution._take_choice`). Tests: `tests/test_writes_are_reviewed.py`. (13) The ONE second extraction pass answers the refusal and nothing else, on both kinds of command: only the fields the first verdict left open (refused, reset by the not-given check, or missing: `pipeline.Verdict.open`) are taken from it, every other field keeps the first fill's value (`pipeline.answered`, merged into the first answer as the model gave it, then judged by every stage again); a refusal that names no field, or a first answer that did not parse, takes it whole. Before, the second answer replaced the whole first answer, so a name the first fill had right came back respelt and was refused. (14) A guard's refusal of one argument keeps its corrections of the others (a sure classifier verdict, a widened id, the request's spelling, a member's declared spelling): `Signature._check_option_arguments` writes the values of the guards run with the gaps left out (`command_arguments.checked_around_gaps`) and their notes. (15) A review item's check is worked out again from its inputs whenever they change (an edit, a reply to the values question), with no model call (`review_proposals.rechecked`: the guards on every argument, then the validators), so a cleared refusal goes and a new one shows; a refused argument's line names it and says "Reply \"change N: <field>=...\" to change it", also for a value the item does not show (`SubTask.check_refused`, hidden), which any revision rechecks. (16) A review edit whose field the reader wrote as a path (`sub_tasks[1].inputs.kind`) changes the input of its last piece (its item number, when written, must be the edit's); a field that names no input of the item's command is asked again with the valid names (`review_proposals._edited_input_name`, an `EditParseError`), never added as an input with no name. (17) A marked value a validator rewrote (a singular for a plural) is drafted as the checks accepted it (`ExtractedArguments.unvalidated`), so the values question and the run do not refuse the rewrite as not written; the run's validators rewrite it again. A default written as text ("0" for 0, "false" for False, how a review input holds every value) is not a given value (`check.is_given_value`), and a refused draft keeps no default as an input: a request that gives no number is no longer asked for a whole number with an empty value. (18) The remote "was this value given" check is not asked about a value the request writes at word boundaries (`signatures._written_in`, the strict check's `rules.written_at`). (19) The splitter: a reply cut off at its output cap is never parsed into a split; a complete reply is the split whichever adapter wrote it (DSPy's JSON fallback of a cut-off first reply included, as before); a call with no complete reply that parsed is retried once without the reasoning field (`dspy.Predict` of the same signature, the same instructions; the first call's prompt is unchanged), and a split whose every answer stopped at the cap (or whose call raised) is recorded: `subtask_split.failed` (`cut_off` or `error`) on the turn span (span contract v59, fw.turn v7) and a warning in the log. (20) The duplicate rule's optional loser is left not given WITH a note, `ask.left_empty_line` ("connected_name left empty: 'X' is written once in your request and is the name."): on the check's notes (`argument_notes`), on the extraction span (`argument_left_empty`, field names only; span contract v60, fw.nlu.param_extraction v15), as one plain line under the review item (`SubTask.check_notes`, hidden, drawn by the chat page's review form as `.reviewNote`) and before a parameter question (`Extraction.left_empty`). It is not a refusal, so there is no second fill and no "Cannot run as shown"; two required fields still refuse. The count reads the user's own request for the turn on the plan and agent path (`check.user_written`, bound by `WorkflowExecutionContext._execute_message` to the turn's message; `check.written_times`), so a split part that writes a name twice where the user wrote it once does not let two fields hold it; a value the user's request does not write is counted in the checked text. A person field holding a name written only inside the unit's longer marked name is NOT covered (it would need a new overlap rule). Before, such a draft cost a review round each time, and the run that followed was the one the earlier silent reset ran. (21) A draft that leaves a refused value out of its inputs no longer prints a refusal about it: `review_proposals.drafted_item` and the unreadable-reply re-show (`review_engine._structured_error_prompt`) work the check out again from the inputs (`rechecked`), so a required value refused and left out reads "Cannot run yet: the required value ... is missing". (22) The splitter's no-reasoning retry fires when ANY reply of the call stopped at the cap: DSPy's own JSON retry of a cut-off reply, made inside the same call, is no longer accepted as the split (prompt text unchanged). Tests: `tests/test_parameter_pipeline.py`, `tests/test_drafted_subtask_inputs.py`, `tests/test_review_reader_guards.py`, `tests/test_jev_field_given.py`, `tests/test_argument_checks.py`, `tests/test_text_planner_and_split.py`, `tests/test_split_recording.py`, `tests/test_duplicate_left_empty.py`, `tests/chatbot_review_form_dom.cjs`; the frozen rows `args-tl-optional-placeholder` and `typed-lg-count-replaced` (pipeline table) and the two `ExecOptions` named-Ann wordings (ask/read table) moved with (13) and (14), and the check table's `drift:optional-repeats-another:plan` and `extra:subject-other-repeat` with (20). (23) **A stopped plan's code-written answer shows what its steps read (owner decision 2026-11-23).** The statement that opens a no-agent stop (`no_agent_mode.ran_statement`) showed each step's result text cut at 300 characters, which hid the records a stopped plan had read. Now each step's text is shown in full up to `RESULT_TEXT_CAP` = 4,000 characters (every one of 330 step results in the stopped plans of the last attended round was at most 1,809; the longest the old cut hid was about 3,250), with `RESULTS_TOTAL_CAP` = 16,000 for all steps together (under the 20,000 characters the chat page's composer reads whole); a longer text is cut at a line and says how many characters were not shown and that the full text is in `fw_not_run` `results`. (24) **On the "/" path a reply to a parameter question read as a different request is not run (bd fix-ftdl.8.10; BEHAVIOUR CHANGE FOR USERS).** It was run as a fresh request although the question says only the answer is read; now, as on the plan path, it is a reply with no progress: the question comes back once under "Your reply was read as a new request, so it was not run ... To run it, reply cancel, then send it as its own message.", and a second one in a row ends the command as a failed output naming what is missing (`parameter_reply.read_reply`; the router's `different` action stays in the frozen vocabulary, returned by no reader, because `_commands/wildcard.py` imports it; no retrain). (25) **One rule for a field's `json_schema_extra` keys (bd fix-ftdl.8.22; BEHAVIOUR CHANGE FOR AUTHORS).** An unknown key on an execution command's `Input` field was kept silently unless it looked like a misspelt option, and an `Output` field was checked only for three removed keys. Now a key that is not an option of its position fails that command's load, on every `Input` and `Output` field, naming the key, the closest option and the valid keys (`command_arguments.check_field_keys`, `check_output_field_keys`, reported through `_command_class_problems` and `resolve_signature_field_sources`): an `Input` takes the option keys and the JSON Schema annotations (`examples`, `title`, ...), an `Output` field `ui` and those annotations; a retired or removed spelling (`in_request`, `verify`, `enum`, `db_lookup`, ...) names its replacement on an `Output` field too. No shipped example, test workflow or framework workflow has such a key. Tests: `tests/test_no_agent_code_written_answer.py`, `tests/test_jev_missing_value_reply.py`, `tests/test_cme_waiting_record.py`, `tests/test_one_reply_reader.py`, `tests/test_field_option_keys.py`, `tests/test_one_rule_for_author_mistakes.py`.

- **Two training-only author declarations on an `Input` field: `classifier_confirms` `words` and `examples_by` (bd fix-0iuo.16; nothing changes at run time; nothing retrains until a command file adds them).** `words`, beside `meanings` in the `classifier_confirms` dict of a `Literal` field, maps a declared value to the words users write for it (`{"identity": ["person", "employee"], "group": ["team"]}`); `{"words": ...}` without `meanings` is the check `classifier_confirms: True` gives. `examples_by`, a new top-level key (`field_options.EXAMPLES_BY`, `ExamplesBy`, in `OPTION_KEYS` and `FieldOptions`), on the field whose examples depend on a choice field of the same `Input`, maps that one `Literal` field's values to example values of this field. Both are read only by the synthetic utterance generator (not in this release); the extraction prompt, the command listing, the classifier check's `Param` and the command preview are byte-identical with and without them (`tests/test_training_only_field_options.py`); they appear in the field's JSON Schema (`GET /command_schemas`). Load rules (`check_confirms_words`, `check_examples_by`): `words` keys are declared values, lists non-empty text, no word twice in a value (ignoring case) or under two values, only on a `Literal`; `examples_by` names one other field of the `Input` that is a `Literal` (or `Optional` of one), its inner keys are that field's values, each list non-empty and each example valid for this field's type, `pattern` and bounds (strict pydantic validation; field validators are not run). Misspellings (`example_by`, `word`) are load problems naming the key. On an execution command, a JSON Schema annotation key in `json_schema_extra` (`examples`, `title`, `description`, ...) is never read as the misspelling of an option key, so an `examples` key there still loads now that `examples_by` exists.

- **Group 2's leftovers closed: the server's failed start exits non-zero, a policy on a workflow whose commands cannot be read fails to load, a direct action no longer re-reads every command file's timestamp, and the chat page reads only `badges` (BEHAVIOUR CHANGE FOR OPERATORS AND POLICY AUTHORS; nothing retrains, no `_commands/` file edited).** (1) `fastworkflow run_fastapi_mcp` exited 0 after "Application startup failed. Exiting." (uvicorn's server process exited 3, and the CLI wrapper dropped its code); it now exits with the server's code, for a workflow-wide load problem and a runtime startup problem (no agent model and no Jev key) alike. (2) `command_writes.write_commands` caught a failure to read the workflow's routing (not initialised, does not load) and returned no commands, so `policy_loader.load_policy` loaded the table with no writing commands and its write rules silently never fired; the failure now propagates, and the policy load raises a `PolicyError` that says why (a folder with no `_commands/` still has no writing commands: that is known, not unknown). No caller keeps the quiet answer: the review's badges, its explicit yes and the look-up-only guard all rely on it, and all run where the routing was already read. (3) `command_directory.compute_commands_source_fingerprint` (read on every direct action through `intent_loop.choose` -> `resolve_field_sources`) walked every command root with `pathlib` on each call; it now keeps what its last scan found (`_SOURCE_SCANS`: the stat of `workflow_inheritance_model.json`, of every directory under the roots, and the files found) and, while no directory changed (nothing added, removed or renamed), only re-stats those files. The fingerprint is the same value and still exact: an edit in place changes the file's own stat, an added or removed file its directory's, and either is picked up on the next call, with no time window. Median cost of `choose` over 200 direct actions on the library example: 1.57 to 1.68 ms before, 0.56 to 0.58 ms after. (4) The chat page's review form no longer falls back to `changes_data` when `badges` is absent (the server sends both; `changes_data` stays in the payload because the README documents it). (5) An execution part's run-time draft (`review_proposals.reviewed_values`) checks on the record its command will run on, as the gate's draft and the review's re-draft after an edit already did (pinned by a new test). (6) Two ways to bind the running command's record remain (`Workflow._command_context_for_response_generation`, set by the dispatcher, the scope walk and the frozen CME `wildcard.py`, and saved as the session's response slot; and the context-local `workflow.running_command(workflow, record)` for checks made outside a dispatch): the frozen file sets the attribute and the session blob carries it across requests, which a context-local binding cannot, so they were not merged. Tests changed because behaviour changed: five decision tests and one `step_with_value` case expect the quoted step value `run()` now writes (`add_note text="the cover is torn"`); `tests/chatbot_review_form_dom.cjs` sends `badges` as the server does.

- **A command with no `Signature` runs only as an action, a workflow-wide mistake stops every entry point, a command that does not load is not routable, and three validator edges (bd fix-ftdl.7.3, fix-ftdl.7.5, fix-ftdl.7.10, fix-apjz.9; BEHAVIOUR CHANGE FOR AUTHORS AND CLIENTS; nothing retrains, no `_commands/` file edited).** (2) `fastworkflow build` writes `startup_action.json` naming the `startup` command it generates (one already there is kept). A command with no `Signature` runs only as an action (the startup action, a direct action): no typed name, fuzzy name or remote candidate reaches it and no listing names it (`command_directory.declares_signature`, `CommandDirectory.runs_only_as_action`); typing `startup` no longer runs it again. The test is the missing `Signature`, not the name: `run_listing`, `review_plan_switch` and the build's file scans no longer test the name `startup` (`model_pipeline_training.py` still does: it is a training-signature input). When a process resolves no startup action at all and the workflow has such a command, `fastworkflow run` exits 1 ("startup has no Signature, so it runs only as the workflow's startup action, and nothing names it: write startup_action.json ...") and the server logs the line at startup (a session may pass its own startup action). (3) A `@field_validator` that raises is a refusal of its field (pydantic locates it), with the validator's own message: an execution command asks for that field again instead of ending, as `Refused(message, field=...)` does; it was "the arguments break a rule of <command>: <field>: <message>" with no field. `Refused(field=...)` raised from `ResponseGenerator.__call__` still asks nothing (the command ran) and now names the fields on the failed answer as the artifact `refused_fields` (they were dropped). `fastworkflow command preview` renders a combination whose `Input` validator raises with no workflow (it read `info.context["workflow"]`, which is None there) with a note that the validator did not run, instead of listing it as not reaching `steps()` with an `AttributeError`. (4) `command_preview.load_problems` returns `LoadProblem` lines (a `str` with `workflow_wide`): a workflow-wide problem (`context_inheritance_model.json`, a context class file, `startup_action.json`, `_split.py`, a retired `_skills` folder, no agent model and no Jev key) makes `fastworkflow run` exit 1 and the server refuse to start, naming the file; a command's own problem is listed as before. (5) An execution command that imports but fails a check is in no scope's command set (`RoutingDefinition.not_loading`, applied in `RoutingDefinition.build`), so no exact name, remote candidate or listing reaches it, and a trained head's answer naming it is "not here" (`ClassifierEngine`). (6) `tests/example_workflow/startup_action.json` is removed: it named a `startup` command the workflow does not have (its `_commands/` is what the build test generates, and its tests set the root themselves). Tests changed because behaviour changed: `tests/test_parameter_validate.py` (the `field_rule` case refuses its field), `tests/test_field_sources.py` (a command with a bad producer declaration is no longer in the listing), `tests/test_lookup_exact_names.py` and `tests/test_global_first_lookup.py` (their global probe commands get a `Signature`; the messaging example's only global command is its startup command, which no name reaches now). New: `tests/test_context_folders_and_startup.py`. Pages c-folder, e-root and e-hook say so.

- **The terminal asks what the chat page asks, a part that names a command is resolved at the gate, a pick reads only the name, a request for a moment repeats the question, and a part's validators read the record its command runs on (bd fix-ftdl.7.7, fix-ftdl.7.8; BEHAVIOUR CHANGE FOR USERS AND AUTHORS; nothing retrains, no `_commands/` file edited).** (1) `waiting.can_ask` required that no message queue was set, and the terminal's `ChatSession` always sets one, so `fastworkflow run` in agent mode asked no which-command question, bound no single candidate and asked no missing value before the run (an ambiguous part went to the review as ad hoc work), while it did show the review. Every question that rule governs suspends the turn on its waiting record and its reply is the next message, which the terminal reads from its queue like any line (and `//cancel` already cancels every kind), so the condition is gone: `can_ask` is "the turn is attended". Only the agent's own `ask_user` blocks on the queue, and it never read that predicate. (2) A single part that names a command exactly is drafted as a one-item plan and asked at the gate by the same values question a picked or matched command gets (`_subtask_gate`, `_fast_path_values_question`), then runs with no review; a value refused while a part runs is asked about only on a turn that did not pass the gate (`_open_parameter_loop`). (3) Words after a picked command name at the which-command question were the command's parameter text on the "/" path and ignored on the plan path; the question says only the answer is read, so both paths now ignore them and the request that was asked about is the parameter text (`intent_loop.answer`; `Answer.rest` is always empty and stays only because the frozen CME router reads it). (4) A reply asking for a moment to the "/" path's parameter question got "OK, take your time." and a line of missing names; it now gets that line and the question again, as a plan part's value question does (`parameter_clarification.wait_question`, one wording). (5) The plan path checked a part's arguments (the draft, the gate's values question and its reply, the run's check) with `workflow.record` the current position, so the validators of a command of an enclosing record or a global command read the wrong record; they now read the record the command will run on, as on the "/" path (`intent_loop.on_owner_record`; `workflow.running_command(workflow, record)` binds it context-locally, so the parts drafted side by side each see their own). New: the terminal test in `tests/test_resolve_before_review.py` and the record tests in `tests/test_plan_path_alignment.py`.

- **A part the user asked in the review only to look up never runs a command that writes (bd fix-ftdl.4.3; BEHAVIOUR CHANGE FOR CLIENTS; nothing retrains, no `_commands/` file edited).** "look up step N" re-picks that part's command from the commands that do not write (with drafting on); when none fits the part became ad hoc, and with drafting off nothing was re-picked at all, so in both cases the agent or code could run a write the user had just declined (reproduced: after "look up step 1" and `yes`, the library's `add_note` added its note). Now the reply marks the part's plan item `read_only` (`review_proposals.SubTask.read_only`, set in `review_engine.apply_edits` whatever the re-pick ends on, kept by later edits of the part, hidden in the review, saved with the turn's plan and absent from the serialized item when false), and the one dispatch of every command (`CommandExecutor._invoke_command_impl`, through `_look_up_only_refusal` and `WorkflowExecutionContext._running_part_item`, which reads the running part from the turn frame) refuses a command in `command_writes.write_commands` while that part runs: the agent's own call and the command the part is bound to. The refusal is a failed output marked `write_refused`, "Record/add_note was not run: it changes the application's data, and you asked for this part only to be looked up."; with no agent model the part ends as a not-run entry whose reason carries it. Code only, and only as complete as the `@writes` marks. The review says so: one definition, `SubTaskProposal.badges` (read by `changes_data`, the review text and the payload), shows such a part with " - look up only" (`review_proposals.LOOK_UP_ONLY_BADGE`) and never " - changes data", so a turn whose only writing part was looked up asks the read-only turn's question and needs no explicit yes, while another writing part keeps the yes rule; the review payload gains `badges` (one text per item: "changes data", "look up only" or "") and `changes_data` is false for such a part; the chat page draws the badge from `badges` ("Look up only"). A merge is look-up only when any merged part is, and every part of a split look-up-only part is. New: `tests/test_look_up_only.py`; `tests/chatbot_review_form_dom.cjs` checks the badge.

- **The retail example's commands carry `@fastworkflow.writes`, and the docs say what the group 2 changes made true (no framework code changed; the retail example retrains on its next `fastworkflow train`, because seven of its command files changed).** The seven retail commands that change the store (`cancel_pending_order`, `exchange_delivered_order_items`, `modify_pending_order_address`, `modify_pending_order_items`, `modify_pending_order_payment`, `modify_user_address`, `return_delivered_order_items`) carry `@fastworkflow.writes` on their `ResponseGenerator`, and the example's policy table no longer lists them (`WRITE_COMMANDS` and `FACTS.write_commands` are gone), so the table loads again and its rows read the marks. `tests/test_retail_policy_example.py` gives the table's rows the seven commands itself and checks that the loader reads exactly those from the marks. Docs: the README's approval payload has no `irreversible` key and the `aborted` artifact carries `waiting_for` (not `stage`); the approval ADR (EXP-025) notes that a call that cannot be asked is not queued and that the question no longer says "This cannot be undone"; the policy table skill and design doc say the loader fills `write_commands` from the marks; `.claude/rules/command-authoring.md` says a `ui` mistake on an `Output` field fails the load; the memory-bounds design doc no longer offers `_commands/_serialization.py`; `docs/design_idioms/c-base.html` says `occupiable = False` is all a base no object is needs; `docs/design_idioms/p-call.html` says a step written as text whose first word is the command's own name is a call of itself and fails the load. `tests/test_compose_trace.py` and `tests/test_fastapi_feedback_scope.py` collect again (they imported the `env_files` fixture, which lives in `tests/conftest.py`).

- **A command reached by name runs on the record of the scope that owns it, on every entry path, and the climb is one (bd fix-ftdl.3, fix-qjne.29, fix-84bk item 1; BEHAVIOUR CHANGE FOR CLIENTS AND AUTHORS; nothing retrains, no `_commands/` file edited).** (1) `CommandExecutor.perform_action` (an MCP tool call, a direct action over HTTP, the approval re-run, the review engine's calls) bound the record the workflow stood on for every command, so standing on a Member, `Library/count_overdue` got the Member (an `AttributeError`), and after opening a book the global `library_hours` got the Book. It now binds what a message's chosen command gets (`intent_loop.choose`): the record of the nearest scope of the lookup path that has the command, the root for a global command; the workflow does not move, the output is filed under that record (`context`, `ran_in_context_name`, `ran_in_context_clause`, as on the message path), and a command that moves the workflow without declaring `@descends_to` is warned about on this path too. A command on no scope of the path runs where the workflow stands, as before. (2) One generator of the live chain, `context_navigation.live_chain`, is read by every lookup (the walk of a request, the exact-name path, navigation's route plans): the root and a repeat are found by identity, so a nested record of the same class as an enclosing one (a list inside a list) keeps the rest of its chain (navigation lost the manager). (3) A context class on the path with no `get_parent` raises one `AttributeError` naming the context, its `_<Context>.py` and what to add, from every lookup; the typed-name lookup and navigation used to swallow it and stop climbing silently, and it no longer also logs the "no enclosing record" warning. (4) `workflow.record` read outside a running command (a test, a harness) is the current position; it returned whatever the last dispatch bound (None on a fresh workflow, and not the record just assigned). Inside a command, its validators included, it is the record the command was invoked on, as before. Tests changed: assertions that read `app.record` after a dispatch to see the walk's binding now read `app._command_context_for_response_generation` (`test_lookup.py`, `test_lookup_exact_names.py`, `test_global_first_lookup.py`, `test_root_context_without_get_parent.py`, `test_workflow_serialization_hooks.py`); validator calls made outside a dispatch run under `fastworkflow.workflow.running_command()` (`test_lookup.py`, `test_one_hook.py`, `test_workflow_record.py`); `test_author_mistakes_load.py` expects the error and no warning for a class with no `get_parent`; the stub in `test_context_navigation.py` names its class as its context. New: `tests/test_one_climb.py`.

- **One rule for an author's mistake (bd fix-ftdl.2; BEHAVIOUR CHANGE FOR AUTHORS: a workflow that loads today may lose a command; nothing retrains, no `_commands/` file edited).** A mistake inside ONE command file fails that command only: it does not load (an execution command whose file cannot be read is not registered, and one whose classes are read raises `CommandLoadError` with its load errors on every class fetch), `command_preview.load_problems` lists it as `<command>: <file>: <message>` saying what to write instead (so `fastworkflow run` prints it, `train` stops on it, the server logs it and `command preview --check` fails), and the rest of the workflow loads. Before, some such mistakes were only logged while the command still loaded, and others stopped the whole workflow. Newly a load error of that command (it was only logged, or not caught): a wrong `ui` hint or a removed key (`enum`, `used_by`, `pattern`) on an `Output` field, a hand-written `available_from` (on any field) or `from_command_output` on an `Output` field, a `@descends_to` target that is no context of the workflow (`@descends_to("Bok") names no context of the workflow; did you mean "Book"?`), a `ResponseGenerator.__call__` that does not take three arguments (it was raised only at the command's first use; a defaulted argument now gets its own message: `input has a default here, which it must not have`), an `approval_template` that names a field `Input` lacks or sits on a command with no approval mark. Newly that command only (it stopped the whole workflow): a file that does not parse or does not import, a retired class attribute (`writes`, `approval`, `descends_to`, `descend_parameter`), `when_parameter`, and a hand-written `__fw_*__` attribute. A mistake in something the whole workflow shares stops it with one message naming the file: an unknown base in `context_inheritance_model.json` is now checked when the file loads and names the file and the context that declares it (`context 'Member' declares the base 'Recrd', which is no context of the workflow (...)`; it said `Context 'Recrd' not found in model.`); a removed spelling in a context class file names that file; and a `startup_action.json` whose `command_name` is no command of the workflow, or names a command that does not load, is a load problem (nothing caught it). The error for an unqualified `from_command_output` found only in another context no longer says "qualify it (X/cmd)": it says the qualified name is right only when a user can be in that context first, which is not checked. `command_writes.check_write_declarations` and `command_declarations.check_command_spellings` no longer run at load (the checks moved into the per-command checks; `check_command_spellings` is removed). Of the shipped examples and test workflows, newly listed: `tests/example_workflow` (its `startup_action.json` names `startup`, which it does not have) and `tests/one_hook_workflow/_commands/two_arg.py` (a deliberate two-argument fixture). Tests changed because the behaviour changed: in `tests/test_command_decorators.py`, `tests/test_approval_annotation.py` and `tests/test_command_writes.py` a retired or hand-written declaration is asserted as that command's load problem instead of a raise from `RoutingRegistry.get_definition`; `tests/test_producer_declarations.py::test_a_call_cycle_behaves_as_before_the_commands_still_load_and_check_fails` became `test_a_call_cycle_fails_the_load_of_every_command_on_it`; `test_error_rows_output_field_and_facts_model_field_and_missing_target_field` asserts the commands are skipped; the unknown-base messages in `tests/test_context_model.py` and `tests/test_field_sources.py`; the producer-in-another-context messages; a two-argument fixture in `tests/test_author_mistakes_load.py` now takes three; in `tests/test_command_preview.py` the cycle test expects the previews not to render, the retired-declaration test expects the `startup` line and the `startup_action.json` line, and the single-member `-> FindBook.Output | None` union fixtures run `find_book` for every input; in `tests/test_field_sources.py` a command with a bad producer declaration raises on its parameters class too; `tests/test_workflow_record.py` expects the context file named. New: `tests/test_one_rule_for_author_mistakes.py`.

- **Approvals that are never asked are gone, the question says only what is true, and the policy reads the `@writes` marks; context state hooks that fail late now fail early (bd fix-ftdl.7.6, fix-ftdl.7.17; BEHAVIOUR CHANGE FOR AUTHORS AND CLIENTS; nothing retrains, no `_commands/` file edited).** (1) A call that needs approval and cannot be asked now (an unattended turn, or another approval already waiting) used to be "queued until it expires": a record nobody was ever asked about, which also made the session report an approval pending (`pending_kind`, `has_pending_state`). Now it is not run and not kept, one question being out at a time, and the caller reads "<command> was not run: it needs your approval, and no one can give it on this turn. Run it again when you can answer." or "... and another approval is already waiting for your answer. Answer that one first, then run it again." The decision is `Outcome.NOT_ASKED` (was `QUEUE`), the audit span's `approval_outcome` is `not_asked` (was `queued`), and `ReviewRecord.queued` is removed. (2) "This cannot be undone." is no longer in the `REQUIRED_ALWAYS` question, and the approval payload has no `irreversible` key (the chat page then draws no such line): the framework does not know whether a change can be undone; an author who wants the sentence writes it in `approval_template`. (4) A policy table's `FACTS.write_commands` is removed: the loader fills it from the `@writes` marks (qualified and leaf names), and a table that still lists its own fails the load naming the decorator. The retail example's table listed seven commands and failed to load until those commands carried `@writes` (now done: see the retail entry above). (5) The server's startup list of context classes with no `get_state` skips a class declared `occupiable = False`. A context class with `from_state` but no `get_state`, or one half of `get_locator` / `find_by_locator`, is a load problem ("Member: has get_locator but no find_by_locator; the two hooks come as a pair: write both, or neither"); a class whose `get_state` returns a dict but has no `from_state` is pinned and never saved (it used to be saved and fail at restore, losing the conversation). A session declared `EPHEMERAL` is no longer warned about. The unused `serialization_hooks.get_serialization_module` (`_commands/_serialization.py`) is removed with its design-doc section.

- **The command listing no longer shows Output-field `examples`, and the full-listing threshold is 8000 characters (bd fix-xj0x; CHANGES PROMPT TEXT: needs the next benchmark round; the framework change retrains nothing, the library example's edited command files retrain that example).** The listing the agent and the planner read (`CommandMetadataAPI.get_command_display_text` / `get_command_display_text_for_command`, also the `what_can_i_do` text and the MCP tool descriptions built from it) renders an Input field's `examples` as before and an Output field's not at all; the examples stay declared and in the structured metadata (`get_enhanced_command_info`, `get_params_for_all_commands`, the `what_can_i_do` data, `GET /command_schemas`). `run_listing.FULL_LISTING_MAX_CHARS` goes from 7000 to 8000: the bundled library example with declared input examples is about 7,700 characters (Output-field examples are no longer rendered), so it keeps the full listing. The library example's command files declare examples on most Input and Output fields, `ge=0` on the three `start` fields and the shape of each output in its description.

- **Design idiom pages and the docs they feed state what the code does (docs only; no behaviour change; nothing retrains).** An audit of the 23 idiom pages and the five reference pages against the code corrected the sentences that taught something the code does not do. The ones an author could act on: a `str` or `int` input is held to the user's words only when it carries `copied_from_command_text` (the plan page said every `str` was); a cut identifier is widened to the whole id only on a marked field; a removed field key (`enum`, `used_by`, `pattern`) is a load error on an `Input` field but only a logged error on an `Output` field; a producer your command cannot reach (a qualified `from_command_output`) do not stop the command from loading; the answer card still infers a table that the results panel never guesses; the review of a turn, the terminal's inability to ask the gate's questions, and the `--startup_action` / `--startup_command` precedence are stated as they are. The page on removed spellings gains the refused `enter_command` / `enter_commands` on a `Context`, and the extensionless context class file, and quotes each message as the code writes it. The always-on checks of an input (placeholder screen, pronoun and vocabulary-word screen, and the remote "was this value given" check that `FW_JEV_FIELD_GIVEN` turns off) are described on the input page and marked as under review. `.claude/rules/command-authoring.md`, the troubleshooting and refusal tutorial chapters and `AGENTS.md` follow.

- **A turn that changes data accepts only an explicit `yes` (BEHAVIOUR CHANGE FOR CLIENTS AND USERS; nothing retrains, no `_commands/` file edited).** Before, "dont change anything" was a code-read accept on every turn, and "do it", "go ahead", "no changes", "looks good" or an accept read by the review head ran a turn with a part that changes data. Now, on a turn with such a part, only `yes`, `y`, `true` or the word `accept` (the whole reply, case and a trailing `.` or `!` ignored) accepts. Any other reply that would have accepted is asked again: "This request changes data, so I need an explicit yes to run it. Reply yes to run it as shown, no to cancel it, or tell me what to change." The first review question of such a turn already ends with "This request changes data, so I need an explicit yes to run it." Replies other than yes are asked again up to the review's cap of 8 unresolved replies, after which the review expires and nothing runs. Decline, drop, look-up and edit replies are unchanged, and a read-only turn is unchanged (the chat page's accept sends `yes`). "dont change anything" is no longer an accept on any turn.

- **The capability listing prints the declared bases and always prints a command's docstring (behaviour change for clients and agents; CHANGES PROMPT TEXT: needs the next benchmark round; nothing retrains).** (1) The listing printed `Book: [base]` (it iterated the entry's keys); it prints the declared bases, `Book: [Record]`. `CommandContextModel.declared_bases` is the one reader of `context_inheritance_model.json`; `base: []` is valid and only a missing `base` key is an error. (2) A command's docstring was dropped from the capability listing and from the agent's and planner's command listing when the command's name in words appeared in it ("find book" in "Find books by title or author."). It is always printed now.

- **Records are compared by identity, and an extensionless context class file fails the load (behaviour change for command authors; nothing retrains, no `_commands/` file edited).** A record whose `bool()` is False (a collection, an empty object) is still a record: `workflow.record` and the context name no longer drop it to the global scope, `workflow.root` can be set once even when the object is falsy, and a record that merely compares equal to the root is not the root. A context class file named `_<Folder>` with no extension was read until now; the load fails with "the context class file is _<Folder>.py: rename _<Folder> to _<Folder>.py".

- **Validators and the parameter question: one reading of a validator's refusal, `X | None` read like `Optional[X]`, clearer check-option errors (behaviour change for command authors; CHANGES PROMPT TEXT for `X | None` fields: needs the next benchmark round; nothing retrains, no `_commands/` file edited).** (1) A `ValueError` or `AssertionError` raised by an `Input` validator is exactly `fastworkflow.Refused(message)` with no field: the user and the planner read the bare message, with no `validate_extracted_parameters:` prefix anywhere. Any other exception reads "Exception in X's validators: ...", and a validator's correction is noted "(validator)". (2) A pattern mismatch lists its field once, and its hint has no "(e.g., )" when the field has no example. (3) `X | None` is read exactly like `Optional[X]` everywhere: the extraction model is no longer told an `int | None = None` field is required, and a `str | None` field gets the bare-value binding. The spelling caveat is gone from the pages. (4) A check option on `Optional[int]`, `int | None`, `Optional[str]` or `str | None` (default `None`) loads on an execution command (an absent value is not checked, a given one is). 

- **Owner decisions recorded, no code change (bd fix-ftdl.4.4, fix-qjne.21).** On the "/" path a reply to a pending parameter question that is a different request goes through intent detection as a fresh request; the plan path sets it aside and never runs it. That stays as documented. `copied_from_command_text` is the one strict check: an unmarked `str` or `int` takes the extractor's value (the placeholder, pronoun, vocabulary-word and punctuation screens, and the remote "was this value given" check when `JEV_API_KEY` is set, still run; whether those stay is under review, bd fix-ftdl.6).

- **The "/" path and the plan path agree on the rest of their decisions (BEHAVIOUR CHANGE FOR CLIENTS; span contract 58; nothing retrains, no `_commands/` file edited).** (1) **Who replies decides, not the session.** A person's "/" message in an agent session is assistant mode: its parameter question is worded for the person (`ask.audience_of(context, assistant=...)`, the one definition), and the reply to it gets the one remote read (wait, abort, "you misunderstood", a different request), which the agent's own tool call still does not. The ambiguity question's wording (`wildcard.py`, frozen) and the `what_can_i_do` listing still follow the session. (2) **A part bound to an execution command that lacks a required value is asked for it on the plan path when no agent model is set** (it was reported "not run: required value(s) not given" with no question): the command the user named, the one the local model is sure of (asked before the run, no review after the reply), the one picked at the which-command question, and the one bound as the only candidate, all through one value loop (`command_arguments.stated_input`). With an agent model the agent finds the value, as before. (3) **A refusal that names no field** (a validator's `Refused(message)` with no field) is no longer asked as "your request does not give <every field>" on the plan path: with no agent model the part ends as not run and its `fw_not_run` reason carries the validator's own message; with an agent model the run hands it to the text planner or the agent. The sub-task gains the hidden `refused_without_field` (absent from the serialized item when empty). (4) **One success rule.** A turn that ran to its end is COMPLETED; whether a part did what was asked is said by that part's own entry (its command output's `success`, the `fw_not_run` entry); FAILED is only for a turn that could not be completed. **For a client:** an execution command whose own code raises on a "/" message used to make `process_turn` raise and the turn FAILED; it is now a COMPLETED turn whose command output has `success` False, the text `Execution error in <command>: <ErrorClass>('<message>')`, and the artifacts `error_type`, `error_message` and `traceback` (the traceback is in the artifact, cut at 4000 characters, and in the log and on the dispatch span; never in the text). And the CME's nothing-matched which-command question, and the listing after `/you misunderstood`, now have `success` False like the ambiguous one and like the plan path's question (they were True with the artifact `command_handled`, which they still carry); `question_kind` `command_choice` is how to tell a question from a failure. A stopped parameter loop is unchanged (failed output on "/", `fw_not_run` on the plan path: each says so in its own entry). (5) **The plan path writes the spans the "/" path writes** (`SPAN_CONTRACT_VERSION` 58): one `fw.nlu.intent` span (v13) per decision of a part and one `fw.nlu.param_extraction` span (v14) for the extraction of the part's own command (the draft's; not the review's re-drafts), from the same two writers (`intent_detection.traced_decision`, `parameter_extraction.traced_extraction`), with the new attribute `part` (the part's 1-based number; absent on the "/" path), including `argument_check_not_in_request`. Tests changed: `tests/test_parameter_request_artifact.py::test_agent_mode_has_no_parameter_request_and_the_same_text` (the "/" text in an agent session is no longer the agent's text) and the literal in `tests/test_span_contract_versioning.py` (57 to 58). New: `tests/test_plan_path_execution_values.py`, `tests/test_one_success_rule.py`, `tests/test_plan_path_spans.py`, and cases in `tests/test_plan_path_alignment.py` and `tests/test_jev_missing_value_reply.py`.

- **The "/" path and the plan path agree on five more things (nothing retrains, no `_commands/` file edited).** (1) A reply to the CME's nothing-matched which-command question, and to the listing after `/you misunderstood`, is read as the reply in an agent or no-agent session (with or without a leading "/"): the handled output no longer ends the "/" round while the CME's intent or parameters record is out (`command_executor._invoke_command_impl`), and `cancel_pending` ends the round with the question. Before, the message started a plan turn. (2) A part whose execution command refuses (`fastworkflow.Refused`) or fails as the step of a single part, with no agent model, is a not-run entry whose reason carries the command's own message, not only "step 1 failed". (3) The CME's parameter question carries `question_kind` `parameter` beside `parameter_request` (the chat page's "/" form still draws it: it skips a tagged prompt only on an `awaiting_user` turn), and the re-ask of an approval asked on "/" after an unreadable reply carries the `approval`, `awaiting_user` and `question_kind` artifacts of the first ask. (4) The plan path's which-command question reads the plain utterances of `you_misunderstood` as `none` and those of `abort` as cancel, as the CME does (`intent_loop.core_aliases(listing=False)`); `what_can_i_do` stays the CME's alone. (5) A plan part's parameter question says why a pronoun or a word of the workflow's vocabulary was not taken as the value ("the title 'it' is a pronoun, not a value"), as the "/" question does (`Extraction.screened`; the sub-task gains the hidden `check_screened`, absent from the serialized item when empty). Tests: `tests/test_cme_question_keeps_round.py`, `tests/test_plan_path_alignment.py`, `tests/test_command_choice_question.py`, `tests/chatbot_parameter_form_dom.cjs`.

- **Five author mistakes that passed the load silently are now load problems, and one logs a warning (bd fix-qjne.16; behaviour change for authors; nothing retrains, no `_commands/` file edited).** Each is one `<command>: <reason>` line of `command_preview.load_problems` (what `fastworkflow run`, `train` and the server print); the command it names is unavailable and the rest of the workflow loads. (1) A command file with a `Signature` and no `ResponseGenerator` (misspelled or missing; a generator imported by name counts, a file with a generator and no `Signature` is not reported). (2) A context callback file `_commands/<Context>/_<Context>.py` that defines no class `Context`. (3) A `_split.py` anywhere but directly in `_commands/` (it was ignored). (4) An `identifier_patterns` entry in `_split.py` anchored with a leading `^` or `\A`, or a trailing unescaped `$` or `\Z`, and not compiled with `re.MULTILINE` (reported; the settings still load). And a run-time warning, once per context class per process (`Workflow.get_parent`): the workflow has a root, the record is not it, and no enclosing record is found (no callback class, no `get_parent`, or `None`), so the enclosing commands are not offered and the lookup goes to the global commands; a workflow with no root is not warned about, and routing is unchanged. Tests: `tests/test_author_mistakes_load.py`; `tests/test_example_context_hooks.py` now leaves `startup_action.json` out of its library copy (the server runs it since fix-qjne.10, so the test set the root twice).

- **A root object's context class needs no `get_parent`; `@descends_to` loses `when_parameter` (bd fix-qjne.8; behaviour change for command authors; nothing retrains: the callback files `_commands/<Context>/_<Context>.py` are not inputs of the training signature, and no command file was edited).** (1) `Workflow.get_parent` answers the root itself before it asks any context class, and `go_up`, the lookup path, the live context chain and the intent walk all stop at the root, so the framework never calls or requires `Context.get_parent` for a root. The `return None` `get_parent` is removed from the root contexts of the shipped examples (`library` `Library`; `messaging_app_2` `User`; `messaging_app_3` `User` and `PremiumUser`; `messaging_app_4` `ChatRoom`) and of `tests/todo_list_workflow` (`TodoListManager`); a `get_parent` with real logic is untouched, and a root class that still has one keeps loading. (2) `when_parameter` on `@descends_to` is removed with everything that existed only for it (`DescendEdge.required_to_enter`, `NavStep.required_to_enter`, the "required to enter" notes and the "Without <field> it does not enter" sentence of the navigation messages). A `@descends_to` always declares an unconditional move, so plans and the agent assume the command enters its context whenever it runs; a command that moves only sometimes still declares it and assigns `workflow.record` only on the runs that move (the undeclared-move warning compares only the target context and is unchanged). `@descends_to("X", when_parameter=...)` fails the load of that command with `when_parameter is removed from @descends_to (it was given ...): @descends_to always declares an unconditional move; ...`, and the retired class attribute `descend_parameter` fails the same way (`command_declarations.check_command_spellings`). Docs: `c-parent`, `c-folder`, `e-object`, `removed`, the `design-context-models` skill and the troubleshooting tutorial.

- **`from_command_output` is written `"<command>.<field>"` only, and a declaration that does not resolve now fails the load of its command (bd fix-qjne.4; behaviour change for command authors; nothing retrains except the retail example, whose command files were edited).** (1) The bare spelling, a command name with no field (`"find_book"`, alone or inside a list), is gone: it could not be type-checked, could not name the field code picks a row from, and only produced an `info:` line (that line and `FieldSourceResolution.infos` are removed). A bare name now fails the load of the command that wrote it: `Input.x (from 'find_book'): a bare command name is not accepted; write "<command>.<field>", an Output field of find_book that fits str: find_book.book_uids, ...` (or says the producer has no Output field of a fitting type). `"Context/command.field"` and a list of `command.field` entries are unchanged. The hand-written `available_from` message now teaches the one spelling. (2) A `from_command_output` that names a command that is not there or not on the consumer's lookup path, a field the producer's Output lacks, an Input field, or a field of a type that does not fit used to be logged once and dropped at load, with the command still running without the edge (only `command preview --check` failed). It now fails the load of that command, as a command file that does not import does: `command_preview.load_problems` lists `<command>: <file>: Input.<field> (from ...): <reason>` (printed by `fastworkflow run` before its first prompt, stopped on by `fastworkflow train`, logged by the FastAPI server at startup); an execution command raises it from the load of its `Input` (`FieldSourceProblem.declaration`, `FieldSourceResolution.declaration_errors_for`, `command_directory.producer_declaration_errors`) and the rest of the workflow loads. A hand-written `available_from` and a producer on an Output field are other errors and behave as before (logged, the command still loads, `--check` fails). The retail example's 17 bare declarations named producers whose Output is one block of text (`user_details`, `order_details`, `product_details`, `status`), with no field that carries an id, so the retail producers gained typed id fields beside their text (`get_user_details`: `order_ids`, `payment_method_ids`; `get_order_details`: `item_ids`, `product_ids`, `payment_method_ids`; `get_product_details`: `item_ids`; `list_all_product_types`: `product_ids`; each returns `CommandResponse(response=<the same text as before>, output=...)`, so what a user or an agent reads is byte-identical) and the 17 declarations name them (`"get_user_details.order_ids"`), so the missing-value question still names the producer; editing the retail command files retrains only the retail example.

- **One result rule: a command that declares `Signature.Output` must return exactly that Output (bd fix-qjne.12, fix-u9rc; nothing retrains).** `command_executor.command_response_of` judges what `__call__` returns: the Output, directly or in `CommandResponse(output=...)`; a `str` or a `CommandResponse` without it is an error (the once-a-process warning `turn.warn_on_missing_declared_output` is removed). A subclass instance of the declared Output is refused in `CommandResponse(output=...)` too, as it already was returned directly.

- **Validators: `fuzzy_match_with_request` removed, one order for the roles guard, one skill for an `Input`'s validators (bd fix-qjne.13; nothing retrains, no `_commands/` file edited).** (1) `DatabaseValidator.fuzzy_match_with_request` is deleted with everything that existed only for it (`VALUE_PICK_THRESHOLD`, the `FW_JEV_VALUE_PICK` switch, the remote-model value pick, `tests/test_jev_value_pick.py`): nothing used it. `fuzzy_match` is unchanged. A setting `FW_JEV_VALUE_PICK` left in an env file is simply unread. (2) The roles guard (two inputs given one value) now runs AFTER the `Input`'s validators on the turn-frame path (`validate_parameters`): a validator that corrects one of the two inputs is no longer refused first. The frozen case `args-tl-role-conflict` of `tests/fixtures/parameter_pipeline_equivalence.json` moved by one key (its diagnostics now carry `validation_hook`, because the validators ran before the refusal). (3) The skill `resolve-parameter-values` is merged into `validate-command-parameters` (section "Resolve a value against live keys") and its folder removed; the skills that linked to it point at the merged one.

- **`REQUIRED_ALWAYS` now asks every time; a standing approval no longer runs it (bd fix-qjne.11; behaviour change; nothing retrains, no `_commands/` file edited).** Before, an `always` reply recorded a standing approval that ran the command unasked for either `UserApproval` value, so `REQUIRED_ALWAYS` did not always ask. Now `approval_binding.decide` ignores a grant for `REQUIRED_ALWAYS` on every surface (an attended call asks, an unattended or behind-another-question call queues, as it does with no grant); the question reads "Reply yes to approve or no to decline. You are asked every time." and the payload's `can_always` is false for it (the chat page hides "Always allow"); a typed `always` is not read as `yes`, records nothing and gets the question again ("This command asks every time, so there is no always"); a grant recorded earlier is not deleted: `/approvals` lists it marked as ignored and `/revoke_approval` removes it. `REQUIRED_UNTIL_DELEGATED` is unchanged. The `UserApproval` docstring, `docs/design_idioms/e-writes.html`, the approval skills and the README say so.

- **A workflow folder's `startup_action.json` now runs without a flag (bd fix-qjne.10; behaviour change for the entry points; nothing retrains, no `_commands/` file edited).** `fastworkflow run`, `fastworkflow run_fastapi_mcp` (so the chat page's server too, which gave a workflow such as the `library` example no root object) use the file when neither `--startup_command` nor `--startup_action` is given, exactly as if `--startup_action <that file>` had been passed; a flag still wins, and a session's own `startup_action` or `startup_command` in the `/initialize` request wins over the file (precedence, top wins: the request's field, the process flags as before, then the file, which applies only when none is given). One reader, `fastworkflow.workflow_startup_action(folder)` (an invalid file is a `ValueError` naming it); `fastworkflow.resolve_startup_action` is the entry points' rule. `ChatSession` and `WorkflowExecutionContext` built directly get no implicit startup.

- **Only a field marked `copied_from_command_text` is checked against the request; examples are no longer shown to the extraction model, a pattern is (bd fix-qjne.21; BEHAVIOUR CHANGE FOR COMMAND AUTHORS; nothing retrains unless you edited an example's command file, which retrains only that example; needs a benchmark round before release).** Until now every `str` or `int` the extractor filled had to be written in the request unless the field was converted or had a pattern. Now the extractor's value STANDS by default, on both kinds of command: an unmarked field is not compared with the request. Mark a field `json_schema_extra={"copied_from_command_text": True}` (or `record_named_in_command_text`) to require the user's own words: a `str` must be written in the request and takes its spelling; an `int` must be a number the request writes, and is now refused even when the request writes no number (the "no number read, no check" condition is gone). Still refused on every `str` field because they need no knowledge of the request: a bracketed placeholder, a template token, an invented stand-in name (John Doe, foo ...) and a value of only punctuation. `converted_from_command_text` is deleted (it was the opt-out of the old default; a leftover key is an unknown option like any other), and a `Field(pattern=...)` no longer exempts anything (it only validates; on a marked field the copy check applies as for any marked field). The example check is deleted with its cause: a field's `examples` are no longer put in the extraction prompt (`signatures.create_signature_from_pydantic_model` dropped the ". Examples: ..." text), so nothing refuses a value equal to an example (the two leftovers went too: the extractor's reward step, which ran up to two more attempts when a value equalled an example and now does one, and the readers of an agent's own typed text, `fill.from_xml`, `from_key_values` and `from_positional`, which treated such a value as not given and fell through to the model and now take it); `examples=` still feeds the generated few-shot parameter examples, the "(e.g., ...)" hint after a pattern mismatch and the JSON schema. A declared pattern is now sent to the model, in the same place, as `Must match the pattern <regex>` (`rules.pattern_sentence`, one helper for both kinds of command). This changes the extraction prompt of every command with `examples` or a `pattern`, so it belongs in the same benchmark round as the rule change. Recording only: `argument_check_not_in_request` (span contract v57: `fw.nlu.param_extraction` v13, `fw.planner.plan` and `fw.planner.replan` v10) lists, sorted and as names only, the unmarked `str` / `int` fields whose value the request did not write, so an author can see which fields may need the strict check. Example commands that relied on the old rule now carry `copied_from_command_text` where the user must write the value (library `find_book.query` and `find_member.query`; retail `address1`, `address2`, `city`, `country` of `modify_user_address` and `modify_pending_order_address`; test workflow fields), which retrains only those examples. Also fixed: an invented-name check no longer refuses a value that differs from the request only by a Unicode dash (an en dash in "Ann Lee-Smith").

- **A number the request writes is a whole number or nothing (bd fix-9c0z; nothing retrains, no `_commands/` file edited).** `rules.written_numbers` read each word on its own, so "page twenty five" wrote {20, 5} (a correct 25 refused, a wrong 20 accepted), "twenty-one copies" {20, 1}, "one hundred" {1} and "last 3.5 days" {3}. Number words that sit together are now one number: a tens word (twenty to ninety) alone, or followed by a unit 1 to 9 after a space or hyphen ("twenty five", "thirty-one" read 25, 31); any other stretch containing number words ("one hundred", "two dozen", "two three", "twenty ten") reads nothing. Words separated by a comma, "and" or "or" stay separate numbers. A digit run followed by a dot and a digit (3.5, 3.0, v2.1, 1.2.3, an address) reads nothing; "show 3." still reads 3. With no number read the unchanged rule makes no check. Comma groups, ordinals, "a dozen", "a couple" and digits glued to letters are as before.

- **One spelling each for a field's allowed values, producer hint and pattern (bd fix-qjne.3; behaviour change for command authors; nothing retrains unless you edited an example's command file, which retrains only that example).** `json_schema_extra={"enum": [...]}`, `{"used_by": ...}` and `{"pattern": ...}` on an `Input` or an `Output` field now fail the load of either kind of command, naming the replacement (`field 'x': enum: ["a", "b"] is removed: write the field's type as Literal["a", "b"]`; `used_by: [...] is removed: delete it (nothing reads it)`; `pattern: "^a$" is removed: write Field(pattern="^a$")`; `REMOVED_FIELD_KEYS`, `check_removed_field_keys`). Allowed values are the `Literal` type only: the `json_schema_extra` `enum` reader and the `One of: a, b` description parsing are gone (`rules.literal_values`, `allowed_member` and `not_allowed_why` now read the type), so such words are prose and a `str` field that carried them is held to the grounding rule only; only `Field(pattern=...)` exempts a `str` from grounding. A `Literal` loses nothing against the removed key: the extractor's adapter (`signatures._TextLiteralsAsText`) parses a text `Literal` as the text written (the model is still shown the allowed values), so one value outside it no longer fails the whole answer and loses every other field; the guard refuses that one field by name with its allowed values (`check._execution_allowed`; the one second pass and the asking rule apply as for any refusal), and a member in another case or spacing takes its declared spelling, recorded as a respelling. A wrong type in another field (text for an `int`, a non-text `Literal`, an `Enum`) still fails the whole answer, and `pipeline.unparsed_refusal` now names only the `Enum` and non-text `Literal` fields of such an answer. Equivalence fixtures moved for `Literal` cases only. The retail example's `cancel_pending_order.reason` is a `Literal` and its `Output` fields no longer carry `used_by`. See `docs/design_idioms/removed.html`.

- **The turn span records the split of a split turn (bd fix-hfqv; recording only, no behaviour change; nothing retrains, no `_commands/` file edited).** `fw.turn` v6 (`SPAN_CONTRACT_VERSION` 56) carries `subtask_split` = `{request, raw, merged, attempts, changed_by}` for a turn whose request the model was asked to split: the request as the splitter saw it, the model's sub-tasks of the attempt used before any code rule, the list the turn runs with, the model calls made, and, when present, the code steps that changed the list in order (`split_merge.merge_subtasks` gained an optional `applied` out-list that names each rule whose step changed the list; its result is unchanged; plus `reduced_to_cap` and `whole_if_placeholder`). A single-part result is recorded. Texts are capped like `user_message` and stored, redacted and erased with the turn. `tests/test_span_contract_versioning.py`'s emission scanner now reads both branches of a conditional `**` expansion (it could not be collected before). Tests: `tests/test_split_recording.py`.

- **Review: a quoted name in a reply that is already a value of the step is no longer written into another input; a model edit with an empty field no longer discards the edit of the same value that names its field.**

- **A value question no longer stays open on endless requests for a moment (bd fix-b3w2; behaviour change; nothing retrains, no `_commands/` file edited).** The first reply in a row that the remote model reads as "give me a moment" still leaves the question out and counts nothing; each further consecutive one now counts as a reply with no progress, so the asking rule's two-in-a-row limit ends the question at the third wait, with the stop a no-progress stop has on each path (a plan part is not run and names what is missing, or the agent hand-over; an execution command ends as a failed output naming what is missing). Any other reply starts the count again. The count is kept in the turn's waiting record (payload key `waited`, `parameter_clarification.waited_of`), not in the loop state, so it is saved with the question and ends with it. Who sees it: a client that answers a value question with a request for a moment three times in a row.

- **The unreachable plan review round 2 is gone (bd fix-3rsq.plan-review.7; developers only, no behaviour change; nothing retrains, no `_commands/` file edited).** Nothing opened the plan review of `review_plan`; removed `PlanProposal`, `PlanGoal`, `KIND_PLAN`, the `round` input and output of the `review_proposal` framework command (it reviews sub-tasks only), the `review_plan` framework command file and the round-2 entry of `PROPOSAL_KINDS`. Framework commands are not inputs of any training signature (`compute_command_fingerprints` skips them, `compute_commands_source_fingerprint` reads only `_commands` roots), so no trained head changes. The sub-task review and its typed `step N: use NAME` switch are unchanged.

- **Server-layer tests no longer skip or run on empty config when an env file is absent (bd fix-xd2s, fix-iq53.1.17, fix-iq53.1.19, fix-iq53.1.20; tests only, no product code).** One shared `env_files` fixture (`tests/conftest.py`, writer `tests/fastapi_hermetic.write_placeholder_env`) builds a temp env from the tracked template plus placeholder keys and never reads `env/.env` or `passwords/.env`; the 23 test files that carried their own skip guard, and `tests/test_command_executor.py`, use it. `requires_llm_key` now skips unless a real key is configured (`llm_credentials.real_llm_credentials_available`); the four streaming-ownership tests of `tests/test_manager_shutdown_matrix.py` run on the scripted model seam. A test that asks for `env_files` or `app_module` and skips without `requires_llm_key` is reported as a failure. Seen by contributors and CI: the server tests run on a clean checkout.

- **In agent mode a single fast-path command is run bound to its part, as in no-agent mode (bd fix-jj3k; behaviour change for agent-mode turns; nothing retrains, no `_commands/` file edited).** `WorkflowExecutionContext._subtask_gate` drafts the one-item plan for a single part that names an execution command or that the local model is confident of in both modes, no longer only with no agent model, so `_run_entry` runs it through `_run_plain_means` (code runs it when its values are drafted; the agent's listing is narrowed to that command, as it already was for a bound part of a reviewed turn) instead of the agent choosing the command freely; the narrowing is the listing, not a refusal of other command calls. The review rules are unchanged (none for such a part), a part the local model was not confident of, a multi-part turn and a turn with a pending question run as before, and a bound plain command's answer is still written by the agent. A confident local pick that is wrong is now run as picked instead of being corrected by the agent. One drafting extraction call may be added on such a turn when drafting is on.

- **The split keeps a name with an "and" whole and collapses a stuttered one (bd fix-26pf, fix-hia1.38; nothing retrains).** `split_merge`: a request name that contains "and" (a company chain, a quoted name) counts as named in a sub-task only when written whole, so a name the model cut in two ("Baker" and "Sons and ...") puts the request's sentence back; a name repeated at its own tail ("Blake and Sons and Sons") that the request never writes that long is collapsed to the request's spelling. No model call or review question was added.

- **A split sub-task with a square-bracket placeholder or an invented numbered opener is not kept as a job (bd fix-hia1.41; nothing retrains).** `[Person 1 name] starts on the roster` and `Control 1: who is in it`, when the request does not hold the same text, are visibly broken like a brace placeholder: one retry, then the request runs whole.

- **"The same treatment" and "the same look" are no longer leftover references (bd fix-jtxv; nothing retrains).** They are a request's own wording; `each of them`, `both of them` and `all of them` still flag a split.


- **The observability store's vacuum runs to completion (bd fix-slz6; nothing retrains).** `prune`'s diagnostics cleanup, `forget_channel` and `clear_conversations` ran `PRAGMA incremental_vacuum` without fetching its rows, which frees one page per call; they now fetch them, so the freelist is empty afterwards and the file shrinks as intended.

- **A refused run's `None` is no longer joined into a fact list as `[None]` (bd fix-3rsq.facts-join-none; nothing retrains).** `observation_offloading.facts._join_list` skips `None` values and returns `None` when every run gave `None`.

- **A failed command dispatch records `success=False` on its span (bd fix-zl5b; nothing retrains).** The exception path of `CommandExecutor.invoke_command` ended the dispatch span with only `error_type`; it now adds `success=False`. Control-flow signals (an `ask_user` suspension, a cancel) are not failures and record no `success`. The issue's other half, the "context handles", no longer exists in the code (the span already carries the command and context), so nothing changed for it.

- **An experiment created without a `workflow_name` records its folder's name, not NULL (bd fix-75ex; nothing retrains).** `ExperimentController.create_experiment` defaults the name from `benchmark_setup.workflow_name_for(self.workflow_folderpath)`, the same helper registration uses, so the comparison group recognises the experiment.

- **Internal tracker tags are gone from the chatbot server's comments and two log lines (bd fix-jo9h; no behaviour change, nothing retrains).** The refused-Host and refused-Origin log lines no longer end in a bracketed tag; a test scans `run_chatbot/server.py` for the tag pattern.

- **`make` targets no longer fail when `.env` is absent (bd fix-d7m2; developers only).** The makefile uses `-include ./.env`, and `publish` and `publish-testpypi` check that their token is set and stop with a message when it is not.

- **`fastworkflow command preview --check` notices a command with more utterances than the matcher shows (bd fix-bh1e.16; output only, `--check` exit status unchanged).** The remote matcher lists the first `MATCHER_EXAMPLES` (9) `plain_utterances` of each candidate; the rest still train the local model. `check_matcher_example_notices` prints one `notice:` line per command with more, next to the ungrouped-list notices.

- **`cancel_pending` drops a question the deterministic path holds, and the refusal text names it (bd fix-u9as; behaviour change for HTTP/MCP clients; nothing retrains).** `WorkflowExecutionContext.cancel_pending` (HTTP and MCP `cancel_pending`) now silently drops every kind of pending question: besides the agent's own and approvals it ends a parameter or which-command question the deterministic path (or a "/" message) holds, returning `cleared: true`; before, it returned false and the next message was read as the answer. `AWAITING_ANSWER_REFUSAL_MESSAGE` names `cancel_pending` and says a reply "cancel" to the agent's own question is only an answer to it.

- **A value only the command word spells is no longer "written in the request" (bd fix-2juj; behaviour change for agent-typed commands; nothing retrains, no `_commands/` file edited).** The grounding guard of an execution command's extraction reads the command text without a leading token that is the command's own name (`fill.without_own_command_word`), so `query=Application` is refused for `find_application SCOM`; the parsers still read the text whole. The issue's integer-sentinel and missing-span observations are not covered.

- **A reply that is already a valid number, allowed value or yes/no for the open field is no longer sent to the remote decision model (bd fix-iw13; behaviour change only with a remote model key set; nothing retrains, no `_commands/` file edited).** `parameters.read.fits_constrained` and one condition on the reader's remote gate (`parameters.reply.read_reply`): a reply that fits every open field, each a number, an allowed-value or a yes/no field, is read in code, so it costs no model call and can never be read as a different request. A free-text field, or a reply that does not fit, keeps the remote read.

- **A running part's "you misunderstood" returns to the which-command question; the second home of a running part's loop is gone; the refusal text says how to cancel (bd fix-fpyb.12 and fix-fpyb.11; behaviour change for the first and third; saved-state format change: `SCHEMA_VERSION` 8; nothing retrains, no `_commands/` file edited).** (1) When the value question a running part put (asked before anything of the part ran) is answered with "you misunderstood", the part goes back to the which-command question exactly as it does at the gate (every command the plan can run, `command_choice` with `misunderstood`), from a one-part resolution built with no model call (`resolution.ask_misunderstood_running_part`, `ask_misunderstood` made public); a pick then asks its values and runs with no review, and `cancel` drops the part as not run. It used to end the part as not run ("you said it was not the command you meant"); a different request and a declined question are unchanged. (2) `WorkflowExecutionContext._part_loop` and the blob key `part_loop` are deleted: the re-run of the part that a reply starts reads the loop from `_rerun_loop`, set and cleared inside that one call, and a re-run that asks again puts a record that carries the whole loop; the asking rule (never asked a third time after two replies in a row with no progress) is unchanged. Old saved sessions are not supported. (3) `AWAITING_ANSWER_REFUSAL_MESSAGE`, what `process_action` gets while a question is out, now says how to drop it: reply `cancel` (`no` for a review or an approval), or `//cancel` at the CLI prompt.
- **The agent's own question and an approval move onto the turn's one waiting record, and one function decides what a message, a cancel and a restore do to it (bd fix-fpyb.8, step 9; saved-state format change: `SCHEMA_VERSION` 7, old saved sessions are refused; nothing retrains, no client-visible shape changes).** `WorkflowExecutionContext._awaiting_user` is a read-only property derived from the record (`Waiting.rides_suspension`: true for every question that rides on the agent's suspension, false for the CME's open command and for an approval raised outside the agent's loop until a reply to it is not understood); nothing sets it. The agent's `ask_user` is the record of kind `agent` (its message in the payload), an approval is the record of kind `approval` pointing at the approval store's record (put by `approval_binding.gate` through the store's owner, `ReviewStore.owner_ref`), and the store ending a record by itself (`review_engine.transition`: accepted, declined, expired, cancelled) ends the turn's record with it, in one place (`_store_record_ended`); `waiting.derive`, `waiting.STRICT` and the autouse test fixture that set it are gone (two questions out at once cannot exist: one slot, `put` replaces). `waiting.step(record, event, facts)` is the transition table of the design note as code (events message, cancel, restore; the "/" message is a message): `_execute_message` runs its move (begin a turn or not, the text the stages read, which stage takes it), `_resume_agent_message` reads the reader from the kind table, `_pending_prompt_kind` the question kind from it (the payload builders moved to `fastworkflow/prompt_payloads.py`), and `ChatSession._pending_cancel_reply` is its cancel event. The saved blob no longer has `awaiting_user`, `suspended_user_message`, `pending_clarification_request` or `assistant_command` (the question is the record; the "/" round is `waiting.assistant`), and a parked conversation parks ONE thing: the record carries the approval store's record it points at (`approval_binding.take_record` / `restore_record` replace `park_reviews` / `unpark_reviews`). A CME open command displaced by an agent's `ask_user` in an agent session is dropped (its stall count restarts).

- **The sub-task review moves onto the turn's one waiting record (bd fix-fpyb.8, step 8; saved-state format change: `SCHEMA_VERSION` 6; nothing retrains, no `_commands/` file edited, no client-visible shape changes).** A pending review is the turn's `Waiting` record of kind `review` (payload `record_id`, `gate`, `slot`; it points at the approval store's record, which the store keeps), and the review's own slot question is a nested record in its payload (`waiting.SlotPort`, the plan CME's port): `WorkflowExecutionContext._review_slot` and the blob keys `review_slot` and `subtask_review_open` are gone, with the `"open"` marker of `_turn_subtask_review` (the turn span still says `open` while the gate's review is out). A running part's "you misunderstood" still ends the part as not run, saying you said it was not the command you meant (a which-command question for a running part needs a continuation for a pick that does not exist). `WorkflowExecutionContext._part_loop` stays. `derive` no longer reads the approval store for a review.

- **A plan part's value question understands the same replies as an execution command's (bd fix-fpyb.8, step 7; behaviour change for people who answer a plan's questions; one more model call per free-text reply when a remote decision model key is set; nothing retrains, no `_commands/` file edited).** One reader, `parameters.reply.read_reply`, reads a reply to a value question on both paths; `parameter_reply.read_reply` (the deterministic path) is now a thin adapter from its result to the six actions of the dispatcher. A plan part's value question (at the gate before the review, and the question a running part puts) now understands: a request for a moment (the question stays, nothing is counted as a reply without progress), "you misunderstood" (the part goes back to the which-command question, offering every command the plan can run; a running part, which has no resolution to go back to, ends as not run saying so), a different request (the part is set aside as not run, its entry saying the reply asked for something else, and the reply is NOT run as a new request), and `abort` as well as `cancel`. On the deterministic path `cancel`, `stop` and `never mind` now end the command like `abort`. The remote model's read is made at most once per reply, never for `name: value` lines or a fixed phrase, and never when no key is set. `command_choices(core=False)` leaves the CME's navigation commands out.

- **One asking rule for a missing or refused value, in every session (bd fix-fpyb.8, step 6; behaviour change for people and agents who answer parameter questions; saved-state format change: `ParameterLoop` loses `policy` and `pending`; nothing retrains).** The three policies are gone (`ParameterLoop.policy`, `POLICY_BOUNDED/ONCE/UNBOUNDED`, `advance(fallback_runs=)`, `WorkflowExecutionContext._parameter_question_asked`). A question is asked again while each reply makes progress (it fills or fixes a value the question listed; one definition, `parameter_clarification.made_progress`), a reply with none is asked once more, the second one in a row stops it (`ParameterLoop.stalled`), and `cancel` always ends it. What changes per session: a human session on the deterministic path (a `/` message, or no agent model) no longer sees an execution command's value question repeat for ever: after two replies in a row with no progress the command ends as a failed output naming what is missing, with no question pending (`abort` still ends it at once; a reply that makes progress starts the count again); an agent session (the client is an agent) gets the same stop on the same path, where a failing call used to be left to the agent's own iteration limit; with an agent model set, a plan part's value question is asked again after a reply that made progress but left a value open (it went straight to the agent or text planner), every reply is read by the shared extractor (one more model call per reply), `cancel` sent to it cancels the part (it was read as the part's text), and after two replies in a row with no progress the agent or text planner takes over with the refusal, never asked a third time; with no agent model nothing changes (a plan part still asks while replies make progress and then ends as not run naming what is missing).

- **The plan path's which-command and values questions move onto the turn's one waiting record (bd fix-fpyb.8, step 5; saved-state format change for the plan path, no client-visible shape changes, nothing retrains, no behaviour change).** A plan part's which-command question and its values question (at the gate, or asked while a part runs) are `WorkflowExecutionContext._waiting` records (owner `plan`, kinds `intent` and `parameters`; `payload.part`, and for `parameters` `payload.after` = `resolve_next` or `resume_part` and `payload.loop`). `resolution.PlanResolution` lost `pending`, `asking`, `choice`, `loop` and `at_gate` and `run_time` / `question` / `prompt` (now `resolution.prompt(record)`): it holds the resolution's progress only. `resolution.Turn` carries the record's `port`. `waiting.derive` no longer reads the plan resolution. The saved `waiting` section holds the question and `plan_resolution` the progress; a new key `part_loop` keeps the loop of a running part's last question (read by the once-only rule and by the progress rule when the part re-runs). Old saved sessions are not supported.

- **The deterministic path's pending question moves onto the turn's one waiting record (bd fix-fpyb.8, step 4; saved-state format change: old saved sessions are refused, `SCHEMA_VERSION` 5; the built-in workflow needs ONE retrain because `wildcard.py` changed).** A which-command question and an execution command's parameter question are no longer keys (`intent_loop`, `parameter_loop`) of the built-in workflow's context: they are `WorkflowExecutionContext._waiting` (`fastworkflow/waiting.py`, kinds `intent` and `parameters`), and the built-in commands reach it through a port under `context["waiting"]` (`waiting.Port`, `OwnerPort`; a context built without an execution context gets a `Holder`). `intent_loop.INTENT_LOOP_KEY` and `parameter_clarification.CME_LOOP_KEY` are gone; read through `intent_loop.pending_record`, `waiting_for`, `parameter_clarification.pending`. The session blob's `cme` and `plan_cme` sections are replaced by `waiting` and `review_slot` (the record's saved form; the CME's `command` and `command_name` ride in its payload), there is no reader for the old keys, and `waiting_for` no longer raises (one slot cannot hold two). The "/" round flag leaves the context (`is_assistant_mode_command`): it is `WorkflowExecutionContext.assistant_round` and `Waiting.assistant`, ended in one place (`end_round`). The reply to a pending parameter question is read outside `_commands/` (`command_metadata_extraction/parameter_reply.read_reply` returns a `Reply`: an action of the frozen vocabulary `run`, `wait`, `different`, `replace`, `merge`, `stop`) and `wildcard.py` only dispatches it; behaviour is unchanged.

- **A `/` message sent while a question is out is the reply to it (bd fix-fpyb.7, step 2 of fix-fpyb.8; behaviour change for clients and for `/` users; nothing retrains).** One function, `WorkflowExecutionContext._route_message`, decides what an incoming message is. While ANY question is pending (an agent's `ask_user`, a plan's which-command or value question, a sub-task review, an approval, or the deterministic path's own question) a message that begins with `/` is read as the reply with the leading `/` removed. Before, it was run as a deterministic command beside the question and its output was appended to the suspended turn, which stayed pending with no sign that anything had intervened, while the same message on the deterministic path was read as a reply, so the two paths disagreed. `POST /invoke_assistant` and the MCP `invoke_assistant` tool keep the `/` and the context removes it, as `/invoke_agent` always did. `/approvals`, `/revoke_approval` and `/cancel_pending` keep their meaning. With nothing pending a `/` message is a deterministic command as before. `process_action` sent while a question is out is refused with one text (`AWAITING_ANSWER_REFUSAL_MESSAGE`, reworded to "reply to it before sending a request, an action or a plan"). The decision-step question no longer says that a separate command can be sent to the assistant meanwhile. Internal: the five "can anyone answer" predicates are two (`waiting.can_ask`, `waiting.can_review`); `_prepare_message_routing` and `_subtask_no_answerer` are gone.

- **`//cancel` ends every pending question (bd fix-fpyb.6, step 1 of fix-fpyb.8; behaviour change, nothing retrains, no client-visible shape changes).** A session's one pending question is now read in one place: `WorkflowExecutionContext.waiting` (`fastworkflow/waiting.py`), a read-only view derived from the existing flags and records, with one kind table (`question_kind` and the cancel reply of each kind) and a check that at most one question is out (the test suite fails on two; a live session logs one error naming the kinds and acts on the one the earlier code acted on: approval or review, plan resolution, decision, then the CME). `ChatSession._pending_cancel_reply` and the pending-prompt-kind lookup (`question_kind` of an awaiting output) are lookups on it. `//cancel` used to end only an approval, a plan review and the CME's open command; it now also ends a plan's which-command question, and a plan's value question (reply `cancel`, as typing it does). A suspended `ask_user` is still ended by the blocked read's own cancel. `docs/pending_state_design.md` is the agreed design of the whole migration (this is its step 1).

- **The review reply guards read input names from the workflow, not from fixed lists (bd fix-exvh; behaviour change on workflows that do not use the old nouns, nothing retrains).** `review_proposals._ENTITY_INPUT_KEYS`, `_GENERIC_INPUT_NAMES`, the noun branches of `_infer_kind_from_clause` and `review_engine._KNOWN_SUBTASK_INPUT_KEYS` (names of one application) are removed. `ProposalReplyPolicy.decide` opens `review_proposals.workflow_scope(folder)` and the guards read what the workflow's commands declare (`declared_params`, `declared_input_names`, `entity_input_names`: a str input with `copied_from_command_text` or `record_named_in_command_text`): a `change N: field=value` on a declared input becomes an inputs edit; a declared entity input is the one a quoted name completes and its bare name never selects a step; a clause that names exactly one value of an enum input the step's command declares sets that input (the synonyms the old list mapped, such as organization to unit, are gone). Without a declared name each of these is off, as before on a foreign workflow. `_NO_EFFECT_OBJECT` is English grammar (what "do not run any actions" negates), not application data, and is unchanged.

- **The commit-threshold calibration judges the wrong share of the band, not of all confirmed rows (bd fix-1y36; behaviour change for `fastworkflow learn` and the stored calibration, nothing retrains).** `intent_learning.calibrate` lowers the threshold to the smallest candidate with at least 200 confirmed rows, at least `CALIBRATION_MIN_BAND` = 100 rows in its band and at most `CALIBRATION_MAX_WRONG_SHARE` = 2% of that band wrong (was 30 rows and 1% of ALL confirmed rows, so 2 wrong of a 30-row band, 6.7% of the requests it would newly answer, passed). The evidence entries carry `wrong_share_of_band` (was `wrong_share_of_confirmed`) and `fastworkflow learn` prints the best candidate's wrong count and share. The refit gate's comment now says 19 of the 21 rejected attempts (of 26) failed the base rows condition.

- **One parameter pipeline (bd fix-qoyz; behaviour change for command authors and for the people and agents who answer parameter questions; no `_commands/` file edited, nothing retrains).** `fastworkflow/parameters/` holds the rules once (`rules`, `validate`, `check`, `fill`, `pipeline`, `ask`, `read`); `check_arguments`, `utils.argument_checks`, `extract_arguments` and the CME's parameter stage are callers of it, and no rule differs by kind of command any more. What a user or a command author can see: (1) **reply reading**: one reader for both kinds. `name: value` lines set a field the question listed; with one value open the whole reply is the value (commas included, `Smith, John` is no longer cut to `Smith`); with several open, comma parts fill them in order only when the count matches and each part fits its field; a reply never fills a field the question did not ask for; `no`, `none` and `neither` are the value of a yes/no field or an allowed value, leave an optional field empty and are unclear for a required plain field (they were read as "you misunderstood"); `you misunderstood` is read only by its own phrases; `yes` accepts only a question that showed every parameter. Known limit: prose with a matching comma count sent to several plain-text fields still fills them. (2) **Plans: an `int` the request does not write is refused**, never replaced by the one number it does write; an absent one is not checked; **a `str` or `int` must be written in the request** unless its field is converted or has a pattern (it was opt-in through `copied_from_command_text`); a value of only punctuation or an unwritten description example is refused on both kinds; guards read only values the extractor gave. (3) **A refusal that names no input is not asked**: an execution command ends as a failed output with the validator's message and no pending parameter loop (it used to open a question with nothing to ask); a guard refusal always names its argument, so it is asked like any refused value. (4) **One second extraction pass, the same on both kinds**: only when a guard or a validator refused a value the model produced (or every answer failed to parse), never for a value that is simply missing (a plan used to read a missing value twice); when the second pass fails the first answer stands. Execution commands now get that second pass after a validator's refusal too (it was after the guards only). (5) **Validators see the request plus the replies** as `command_text` on both kinds; a validator's rewrite is kept when it passes and dropped when it refuses. (6) **Wording**: a person gets one plain sentence for a missing or refused value on both kinds; the text an agent reads is unchanged; an agent session is decided by the value of `run_as_agent`, not by the key's presence. (7) `SubTask.check_missing` (additive, absent when empty) carries the names the review line asks for instead of reading them back from `SubTask.check`'s text; `argument_gaps` and the refusals carry `Gap` records, so a refused value containing ` is ` is no longer reported with a garbled reason. Removed: the aliases the two guard modules re-exported while the rules moved (`command_arguments._clean_str`, `_fold`, `_written`, `_placeholder_like`, `NUMBER_WORDS`, `PLACEHOLDER_WORDS`; `argument_checks.written_numbers`, `allowed_values`, `is_grounding_exempt` and the like: import them from `fastworkflow.parameters`), `input_validation.ValidationTrace` and the `trace` argument of `validate_input`, and `pipeline.Retry`. `docs/parameter_pipeline_design.md` has the rules.

- **A reply to a pending question is never cut into an answer and a new request (bd fix-rpio; behaviour change, removes artifacts and a state key).** `fastworkflow/reply_request.py` (`split_reply`) is removed with `WorkflowExecutionContext._cut_reply` and `_cut_cme_reply`, the `reply_parts` state, the parts a reply added to a turn (`PlanResolution.added_from`, `start_added`, `add_parts`), the `from_reply` mark of `fw_sub_tasks` entries, the `fw_unhandled_request` artifact and the reply-with-request benchmark and its tests. The cut invented parts from ordinary replies: a value that begins with a verb (`Get Out`, `Dune and Show Boat`) was split into an answer and a request. Now each reply reaches its question's reader whole, which reads its answer and ignores the rest; the which-command, parameter and decision-step questions say so in one sentence ("Only your answer is read; anything else in the reply is ignored."). The turn's review reader is unchanged.

- **A reply to the agent's own `ask_user` question is no longer cut into an answer and a new request (bd fix-o1lg.8, fix-yu3l.7; behaviour change).** `reply_request.split_reply` returns None for `KIND_FREE` and the rule that a plain yes, no or cancel head is a strict answer to a free question is removed. On a benchmark run on a large private workflow, "Yes, open whatever you need so you can give me the full list ..." was cut after the yes and its rest became an invented second part that needed three review edits. The agent now gets the whole reply and no part is added. The which-command, parameter, review and decision-step replies are still cut. The experiment script's strict numbers are unchanged (dev 0/84 false cuts, 41/56; confirm 2/80, 29/52).

- **A reply to a pending question can carry a new request (bd fix-o1lg S9, fix-yu3l.7; behaviour change for every reply of that shape, additive artifacts).** `fastworkflow/reply_request.py` `split_reply` cuts such a reply in code (the strict setting of the benchmark in `docs/reply_with_request_benchmark.md`; no model call) before the question's reader reads it, so a reader that took the whole reply (`book_loans. Then count the overdue loans`, `title: Dune. Also count the overdue loans`) no longer drops the request. Plan path (no-agent and agent mode; the which-command and planning-parameter questions, a refused typed call's question, the turn's review, the agent's `ask_user`): the answer part is applied as the whole reply would have been and the request becomes new part(s) of the turn, after the existing ones, through the split, `resolution` and a review before they run (in the turn's one review while it is ahead, else a review of their own after the earlier parts ran; declining drops only them; a surface that cannot answer a review does not run them and says so); `fw_sub_tasks` entries of such a part carry `from_reply: true`; the saved state gains `reply_parts`. Deterministic path (the CME: assistant mode and `/` messages): the request is NOT run (no split or review there); the answer part is applied, the response ends with one sentence quoting the rest and the artifact `fw_unhandled_request` (`{text, answer}`) carries it. 

- **Background refit of the intent head is now on by default (bd fix-qcjo; behaviour change).** `INTENT_LEARNING_REFIT` defaults to `background`: after `INTENT_LEARNING_REFIT_EVERY` (25) new confirmed rows one daemon thread per workflow refits the embedding head behind its gates, and the running process picks the new head up without a restart. The live path is covered by `tests/test_learning_live_refit.py` (off-turn thread, gates, file lock, failed gate keeps the head, agent picks teach). Set `INTENT_LEARNING_REFIT=off` to turn it off.

- **The consultation workflow is the plan metadata extraction workflow, and the NLU stage enum is gone (bd fix-o1lg S8 and S10; behaviour change for embedders and clients).** `fastworkflow/_workflows/consultation/` is `fastworkflow/_workflows/plan_metadata_extraction/` (`get_internal_workflow_path("plan_metadata_extraction")`, `is_plan_metadata_extraction_folder`; the test marker is `requires_plan_head`; the session blob keys `consultation_cme` and `consultation_nlu_stage` are `plan_cme` and gone). A head trained in the old folder is retrained in place with `fastworkflow train` (no model call from the utterance cache; the same head). The pending plan resolution lives in the plan workflow's context under `plan_resolution`. `fastworkflow.NLUPipelineStage`, the CME context key `NLU_Pipeline_Stage` and the blob keys `nlu_stage` and `plan_nlu_stage` are deleted: `intent_loop.waiting_for(context)` reads the pending records (`intent`, `parameters`, None), and the `aborted` artifact carries `waiting_for` in place of `stage`. `FW_UTTERANCE_CACHE_SCOPE` (inert) and `resolution._decide` (a one-line wrapper of `intent_loop.resolve`) are removed.

- **One intent loop for the plan path and the deterministic path (bd fix-o1lg S7, the intent half; behaviour change for clients of a failed "/" command and for saved CME sessions).** `fastworkflow/intent_loop.py` is the one decision (`resolve`: exact name, foreign-name guard, fuzzy name, the local model over the whole walk first, then the chain with the remote model, a local plan pick needing remote confirmation) and the one reader of a reply to "which of these is meant?" (`read` / `answer`), used by `CommandNamePrediction` and the `wildcard` router and by `resolution.part_intent`; `resolution.PartIntent` is `intent_loop.Intent`. Client-visible: (1) an ambiguous "/" command no longer carries `intent_choices`; it carries `question_kind` `command_choice` and `artifacts.command_choice` (`request`, `sub_task`, `choices`, `none_reply`, `decline`, plus `ambiguous` and `misunderstood`), the shape the plan path already used, and the chat page draws both with one renderer (the pills, "See all commands" and the old label are gone; `none` shows every command, `cancel` ends it); (2) the question text is one function (`intent_clarification.command_choice_question`), so the ambiguity message reads "More than one command fits ...: Which one is meant?" with numbered, described candidates, and one candidate is "Did you mean the command 'X'?" answered by its name, `yes` or `cancel`; (3) a reply picks by name, leaf, spaced name, number, `none`, `cancel`, or a first word that names a candidate followed by that command's parameter text, and two close misspellings are unclear (the first of a tie is no longer taken); (4) a reply that cannot be read is asked once more and then the CME ends the question with the `what_can_i_do` listing (the plan path drops the part); (5) the plan path gains the fuzzy command-name layer and the foreign-name guard, and the CME stops running the chain scope by scope: a confident local answer anywhere on the walk decides with no remote call, the global scope is on the remote model's list, and a command that only enters a context is no longer offered to the remote model on the deterministic path; (6) a pick runs on the record of the scope that has the command (`chosen_command_elsewhere` on the span), and a reply that names a real command owned off the path gets the routing hint; (7) the typed name of a core command (`abort`, `what_can_i_do`, ...) is matched by name in the intent stage. Removed: the suggested-commands store (`___convo_info/cache.sqlite3` is no longer written), `CommandNamePrediction._predict_impl(context, ..., stage)` and the per-scope `predict(context, command, stage)` (now `predict(command)`, one `fw.nlu.intent` span per decision: span contract v54, `fw.nlu.intent` v12), the plan CME's `convo_path`, `intent_learning.evidence_of_trace`. The pending question is one JSON record under the CME context key `intent_loop`, saved with the session.

- **One result contract for every extractor, and the CME parameter stage on the shared loop (bd fix-o1lg S6 and S7 parameters; behaviour change for saved sessions, none for a live turn).** `parameter_clarification.Extraction` is the values of a command given some text and each parameter's state (given, missing, invalid with the reason, from an earlier part); the plan side (`argument_gaps`, `refusal_gaps`) and the execution side (`parameter_extraction.extraction_of`) both produce it, and the `parameter_request` artifact, the question and the progress rule read only it (`Extraction.request`, `from_earlier`, `record_round`). It replaces `ArgumentGaps`, `parameter_clarification.without` and `parameter_extraction.parameter_request_for`; `extract_arguments` returns `ExtractedArguments(params, extraction, retried)`. The CME's pending parameter question is one `ParameterLoop` (kind `execution`) under the context key `parameter_loop`; the keys `stored_parameters`, `stored_parameter_round` and `missing_value_question` are gone, as are `ParameterExtraction._get_stored_parameters`, `_get_stored_round`, `_store_parameters`, `_clear_parameters`, `_extract_missing_fields`, `_merge_parameters`, `missing_value_question` and `pending_missing_fields`, and the model dump and rebuild in the session serializer (the loop is plain data and saved whole, as `cme.parameter_loop`; a session saved with the old keys is not supported). Two small changes follow: the extraction round (`retry_round_ordinal`) now survives a restore (fix-7gp9), and the Jev read of a reply to a missing-value question is given the question as the user saw it (it was a reconstruction of its first lines). The question text, the artifacts and the reply merge are unchanged. The intent half of S7 is not done (see the bd notes of fix-o1lg S7).

- **Learning from use: the refit gate has two tolerances, and training signatures no longer depend on how the workflow path was spelled (bd fix-o5wi.6; behaviour change for `fastworkflow learn` and the background refit, no signature input changed, nothing retrains).** `head_refit.py`: the base rows' cross-fit accuracy may fall by `GATE_BASE_TOLERANCE` = 1.5 points (was 0.5); on the held-out learned rows right outright must not fall and wrong confident must not rise, except by `GATE_WRONG_TOLERANCE_ROWS` = 1 row when right outright rose by at least `GATE_WRONG_TOLERANCE_NEEDS_RIGHT_ROWS` = 3 rows. The gate report keeps its fields and adds `rule` and `baseline_cached`; the base rows' cross-fit without the learned rows is kept in the learning store (`base_crossfit`) and reused. On a large private workflow right outright rose from 64 to 111.7 of 282 (first gate 82.3), wrong confident fell from 11 to 2.7 (first gate 7.7), 5.7 of 8 refits published (first gate 1.7 of 8.7); on the library example 50.0 to 70.7 percent right outright and wrong confident 3.5 to 3.9; on retail 38.0 to 68.8 and 2.2 to 1.1 (first gate: 0.0). A set of wrong confirmations that costs the base rows under 1.5 points is now published (seed phrasings plus one word, confirmed as another command); seed phrasings confirmed outright as another command still fail by over 20 points. `CommandDirectory.load`, `train_workflow` and the signature functions in `selective_training.py` resolve the workflow path with `os.path.abspath` first: a relative path used to bake relative command-file paths into `command_directory.json` and the training signature, so a later `fastworkflow train` from another directory wanted a retrain and failed importing command files. Signatures of absolute paths are unchanged.

- **Learning from use (bd fix-o5wi.6; additive, recording on by default; a train writes one more file).** Every resolved request is recorded in `<workflow>/___convo_info/intent_learning.sqlite3` (`fastworkflow/intent_learning.py`; `INTENT_LEARNING_RECORD`, default on): the request, context, resolved command, how it was settled (`local`, `remote`, `name`, `user_choice`, `agent_choice`, `review_accept`, `review_switch`), whether a person or agent confirmed it, the local head's facts at decision time and the remote answer, and the answer a switch or a you-misunderstood replaced. It is written from one place per path (the CME's wildcard command, and where the resolution path runs a plan or takes its fast path) and never fails a turn. `fastworkflow learn <workflow> <env>` refits the embedding head with the confirmed rows (`fastworkflow/train/head_refit.py`): the train now stores the vectors it computed (`rows.npz` beside `head.npz`, about 1 MB for the library example), so a refit embeds only the learned texts, and it publishes a new version only when a cross-fit gate passes (the base rows lose at most 0.5 points; the learned rows are no worse right outright and no more often wrong with confidence than without them). The same command calibrates the commit threshold from the recorded requests and can only lower it (0.60, 0.55 or 0.50, with at least 200 confirmed rows, 30 in the band and at most 1% of all confirmed rows wrong; `INTENT_COMMIT_THRESHOLD` set in the env always wins), and the threshold in force and why are in the head's details, the detection span and the startup notices. A server picks up a newly published embedding head within a few seconds without a restart (`intent_detector.refresh_stale_head`). `INTENT_LEARNING_REFIT=background` (default `off`, `INTENT_LEARNING_REFIT_EVERY` default 25) refits on a daemon thread. `fastworkflow learned list|remove|stats` reviews and deletes rows. **The training signature of every embedding-layout workflow changes** (the head's trainer module is a signature input and now writes `rows.npz`): the next `fastworkflow train` retrains them, the built-in plan and command-metadata workflows included (their heads are deterministic from the same rows), and a head trained before has no stored rows and is not refittable until then. Also: a which-command question that would list ONE candidate is no longer asked: the candidate is bound and the turn's one review confirms it (bd fix-o5wi.12; the CME's one-candidate message reads "Did you mean the command X?"), and a list of one never says "More than one command fits".

- **The remote decision model's two bars are 0.9, an outage of it is visible, and the deterministic path reviews a local plan pick (bd fix-o5wi.11; behaviour change: the chain asks the user more often and acts on a wrong remote answer less often).** (1) `intent_detector.DEFAULT_REMOTE_ACCEPT_THRESHOLD` and `DEFAULT_REMOTE_DECLINE_THRESHOLD` are 0.9 (were one 0.5 `MATCHER_MATCH_THRESHOLD`, removed); `INTENT_REMOTE_ACCEPT_THRESHOLD` and `INTENT_REMOTE_DECLINE_THRESHOLD` override them in the workflow env, read in one place (`remote_accept_threshold`, `remote_decline_threshold`). A remote answer below the accept bar is not an answer: the candidates go to the question. The `fw.nlu.intent` `matcher.threshold` is now the accept bar and `matcher.decline_threshold` is new. Measured on 1,102 stored answers (`docs/remote_link_worth.md`). (2) `fastworkflow/remote_outage.py`: a failed remote call (the command match, the reply-intent classifier) logs one WARNING with the error class and status code, then at most one per 5 minutes with a count, and the `fw.nlu.intent` span carries `remote_failed` (span contract v53, `fw.nlu.intent` v11); the fallback is unchanged. (4) The review's `drop` command has three more seed utterances and the built-in plan head is retrained (held-out 31/36 as before); "cancel the third one" is now a confident `drop`, "we do not need the joke" is no longer a confident `decline`.

- **The local intent model as chosen: a base encoder, description rows, it never passes a request up alone, a fixed threshold (bd fix-o5wi.9; behaviour change for every `embedding`-layout workflow, retrain to get it).** From `docs/local_intent_model_levers.md`. (1) The default encoder is `intfloat/e5-base-v2` (frozen, mean pooling, the prefix `query: `; one shared download of about 418 MB), `INTENT_EMBEDDING_MODEL` still overrides it; the prefix is recorded in `scopes.json` (`encoder.prefix`). (2) Each command's humanised name and the first sentence of its description are rows, and seed utterances weigh three times a generated row. (3) The head never answers a lone "not here" because a command outside the context is ahead (the pass-up margin and `INTENT_FALSE_ESCALATION_TARGET` are gone): it is not confident and hands the request on, and `ClassifierEngine(router, reachable=...)` puts the best commands of the scopes on the lookup path among the candidates (`details["handed_on"]`; the vague-reply class and the bare-value label keep their meaning). In the ambiguity stage the scope declines a chosen command it does not have, so choosing an ancestor's command runs it on that scope's record. (4) The commit threshold is `INTENT_COMMIT_THRESHOLD`, default 0.65, not a cross-fit calibration (`INTENT_WRONG_COMMIT_TARGET` is gone); `intent_model_layout.calibrated_commit_threshold` is the place a later calibrated value is read. A removed setting left in an env file is ignored with one warning. (5) The training report lists the head's cross-fit accuracy and the ten most confused pairs of commands. Heads trained before this (`scopes.json` `schema_version` 1) are read with the rule they were trained with until retrained. The framework's own workflows keep the pinned encoder `BAAI/bge-small-en-v1.5` (`FRAMEWORK_ENCODER`): the default encoder scored 30 of 36 on the review reply corpus with `look_up` at 2 of 6 and answered "hmm" with `confirm`, under the test gate; bge-small with the new rules scored 31 of 36. Span contract v52 (`fw.nlu.intent` v10: `chosen_command_elsewhere`; the local model's facts carry `outside_labels`, `outside_scores`, `handed_on`). Measured on the library and retail examples through the product trainer (development benchmarks 1 to 3, pooled): 59.6% right outright, 1.8% wrong confident, the ancestor's command among the candidates for 117 of 120 escalation requests; fourth benchmark, scored once: 45.8% right outright and 3.0% wrong confident (the previous head: 60.2% and 10.2%), 45 of 46. A request takes about 25 to 32 ms on CPU (10 threads), up from about 10 ms.

- **The similarity cache is removed from intent detection (bd fix-o5wi.8; behaviour change: a clarification no longer teaches later requests).** `CommandNamePrediction.predict` is now exact name, fuzzy name, local model, remote model, question. Removed: `fastworkflow/cache_matching.py` (`cache_match`, `store_utterance_cache`, the sentence-vector helper), `kvstore.UtteranceCacheStore`, `sentence_embedding` on the embedding head, the store write after an ambiguity or "you misunderstood" answer, and the span attributes `cache_similarity` and `cache_similarity_threshold` (span contract v51, `fw.nlu.intent` v9; `matcher_layer` is never `embedding_cache`, and `RoutingTier` keeps the name so a stored record still loads). Measured in `docs/learning_from_corrections.md`, at cosine 0.85 it added nothing on unseen requests and 21 to 58 percent of its answers there were wrong. Learning from corrections is planned as recorded rows plus a background refit of the head (fix-o5wi.6). An existing `___convo_info/cache.sqlite3` is no longer read for this; its `utterance_cache` table is dead and the file may be deleted (the suggested commands of an ambiguity question live in the same file).

- **The framework's own workflows use the `embedding` intent head (bd fix-o5wi.3; behaviour change for the plan review's reply head).** `intent_model_layout.FRAMEWORK_LAYOUT` is `embedding` (was `per_context`); `fastworkflow train` on the plan and command_metadata_extraction workflows writes one 15 KB and one 12 KB head in seconds, from the utterance cache, instead of a 288 MB classifier pair each; their embedding settings are the defaults, not the application's (`embedding_settings(workflow_folderpath)`, `is_framework_workflow`). Why: a per-context retrain of the review head did not reproduce the previous head (17 of 43 recorded replies answered differently after one retrain). On the review workflow's held-out corpus (36 replies) the new head names the right command first for 31, against 28 for the 13 and 17 November per-context heads, with every `confirm` reply a confident accept and no confident wrong answer; the built-in vague replies are still its "not here" class ("hmm", "not sure" are answered `wildcard`, never a command). `per_context` and `workflow` still train and read when an application asks for them by name. The recorded review-router answers were re-recorded (12 of 43 replies changed: `hmm`, which the old head answered with a confident `confirm`, and `just do it`, a confident `decline`, are now `wildcard` and a confident `confirm`). `train` of the package no longer reports a framework workflow in a one-model layout as untrained (`_internal_workflow_trained`). Tests: the framework-layout test is rewritten for the embedding layout; the plain-cue tests no longer treat `just do it` and `hmm` as head errors; `test_a_correct_reading_of_a_possessive_is_applied` is now `test_a_possessive_the_head_reads_as_a_drop_is_asked_about_and_the_plan_is_unchanged`.

- **Every part of a turn is resolved before the turn's one review; the pending state is `plan_resolution` (bd fix-o1lg.2; behaviour change, both modes).** `fastworkflow/_workflows/plan_metadata_extraction/resolution.py` (`PlanResolution`, `start`, `step`, `take_reply`, `finish`) resolves the parts in order: which command or plan (asked only when `part_intent` is ambiguous, the candidates being the choices; with no agent model also when nothing serves the part), then the values a bound command lacks (asked only when it lacks one; once with an agent model, where the inputs were drafted; a value an earlier part produces is never asked for). A question can be cancelled, which drops that part and the later parts go on. Then ONE review of the whole turn, then the run, which asks no more intent or parameter questions . Before this, the review came first and the questions after it, the review offered the other plans of an ambiguous part, and a reply could switch to one: those alternatives are not offered in the review any more. No review for a single part that names a command, that the local model is confident of for an execution command, or whose command the user chose by answering. The state is one JSON record saved under `plan_resolution`; the keys `command_choice` and `parameter_loop` are gone and old saved sessions are not supported. Client-visible shapes are unchanged (`question_kind` `command_choice` and `parameter`, `artifacts.command_choice`, `parameter_request`). In no-agent mode a part dropped by `none`, `cancel` or unreadable replies is a `fw_not_run` entry with `request` (and `available_commands` for an ad hoc part) with `sub_task` null, and a turn whose every part was dropped answers with those entries' explanations. A `part_intent` rule: commands that only enter a context are not offered to the remote model. Not done here (later steps of fix-o1lg): one extractor contract, the CME wildcard on the shared loops, renaming the plan metadata extraction workflow, replies that carry a request, deleting the unreachable alternatives code (`SubTask.alternatives`, `PlanAlternative`, `review_engine` and `review_plan_switch` switch paths).

- **Which command or plan a part gets is one decision (bd fix-o1lg.1; behaviour change).** `fastworkflow/_workflows/plan_metadata_extraction/resolution.py` `part_intent(workflow, text, *, exclude=())` decides it for the turn's gate, the review's draft, look_up and add, the part's run and the no-agent plan list: an exact command name, then the detection chain (`intent_detector.detect`) over the commands of the part's scope path (the global scope asked last when the walk does not ask it), so the local model decides when it is confident and the remote decision model (Jev) only when it is unsure. Memoised per part and turn: at most one matcher call per part per turn. Deleted from `review_proposals`: `fast_path_for` and `FastPath`, `_candidates_for_subtask` (the larger of the local and Jev scores per name), `build_round1_proposal`, `plan_alternatives` and `PLAN_AMBIGUITY_CLEAR_MARGIN`, `confident_pick`, `confident_means`, `jev_says_none`, the `none_veto` of `draft_round1_proposal`. What a draft binds is `resolution.draft_choice`: a match always; an ambiguity's best candidate, with the other plans of the ambiguity as its alternatives, only where somebody reviews the draft; a draft nobody judges (no agent model, or an unreviewed agent-mode draft) leaves an ambiguous part ad hoc. A match has no alternatives. Measured on a new held-out fixture (`tests/planning_test_sets/library_plan_intent_heldout.json`, 137 parts; `scripts/experiments/score_plan_intent.py`, recorded answers): requests a plain command answers given a plan fell from 26 to 0 (no agent model) and from 30 to 0 (agent model), right plain command from 15/42 to 42/42; plan requests 60/60 to 58/60 (two requests a confident local plain command now takes). Also: old saved sessions are no longer converted (`parameter_clarification.loop_from_old_state` deleted; owner ruling). Tests: `tests/test_plan_intent_fixture.py`, rewritten `tests/test_unreviewed_none_veto.py`, and the matcher seam of the review tests is now `script_matcher` / `script_plan` (`tests/conftest.py`).

- **CLI: stop waiting on a turn, a per-turn limit, and `//cancel` (fix-1ma8, audit gaps a to c; additive, with no Ctrl-C and no limit the turn path is unchanged).** (1) Ctrl-C while `fastworkflow run` waits on a turn returns to the prompt with one line; `--timeout_seconds N` (default off; the name and meaning of the server's request field, a delivery deadline that does not abort) does the same after N seconds. The engine cannot abort a turn in flight (the server's turns engine does not either: "wait-or-defer, never wait-or-abort"), so the guarantee is: the wait ends; what the turn already put on the transport queues is cleared and what it puts later is dropped, so nothing of it reaches a later prompt; the turn runs to its end in the worker thread (its commands' side effects happen); an abandoned turn that reaches `ask_user` is ended through the engine's own `CommandCancelledError` (the failed "Command cancelled" output, suspension cleared) instead of blocking for an answer nobody wants; the next message is queued and runs after it, in order; Ctrl-C at an idle prompt exits as before. When the turn had just ended (its sentinel already queued) nothing is abandoned and the result is shown. (2) `//cancel` cancels what is pending with the replies the chat page's Cancel sends: a blocked `ask_user` question ends through `CommandCancelledError`; an open review or approval is answered `no`; an open command (missing value, ambiguous command) is answered `abort`; "Nothing to cancel." otherwise. A plain `cancel` or `abort` typed at a prompt is not intercepted (the review's decline set and the abort command already accept those words). New `fastworkflow/turn_gate.py` (`TurnGate`, `GatedQueue`, `MessageQueue`: the three `ChatSession` queues; one uncontended lock per put), `fastworkflow/run/turn_wait.py` (`wait_for_turn`, the loop `run` always had plus a clock comparison per tick and no watcher thread), `ChatSession.abandon_turn`, `.cancel_pending_prompt`, `.interrupted_turn_running`; the worker loop also ends a cancelled question inside a startup/queued `Action` instead of dying. An abandoned turn that ends with a pending approval, review or open command has it cancelled in the worker (`ChatSession._cancel_unseen_prompts`, classified by `_pending_cancel_reply`, the same classification `//cancel` uses) before the next queued message is taken; its cancel output is dropped and the next prompt says a question from the interrupted turn was cancelled. The messages say the turn is still finishing and its commands may still take effect. Also fixed: a `yes`/`no` reply to an approval or review (and `/approvals`) put no output or sentinel on the queues, so the CLI waited forever (`ChatSession._deliver_if_unsent`; the FastAPI path does not use `ChatSession._run_workflow_loop`). `fastworkflow run` end to end over piped stdin is tested. Not done: printing structured data and conversation resume/listing in the CLI. Tests: `tests/test_cli_turn_control.py`.

- **Progress of a running turn over MCP: polling made first-class (fix-1ma8, audit gap 5; additive).** MCP `notifications/progress` cannot be delivered before the result with the installed mount: fastapi-mcp 0.4.0 runs `StreamableHTTPSessionManager` in JSON-response mode (`mount_http` has no switch), where the SDK drops every notification of a request, and even in SSE mode its `handle_fastapi_request` buffers the whole response and returns it after the request ends (checked on a scratch app; details in `run_fastapi_mcp/README.md`). Nothing was hacked around the library, so no notification is sent and a call with a `progressToken` is answered as one without. Instead a running turn read with `get_turn` / `get_latest_turn` (and the 202 body of an early-returning `invoke_assistant`) carries a new `progress` object `{elapsed_seconds, frames, last_frame?: {type, seq, label?, seconds_ago}}`, read from memory with no store, session or model work: for an `invoke_agent` turn the latest `progress`/`trace`/`timeout` frame (label from the frame's stage label or `<direction>: <command_name>`, never answer text), for an `invoke_assistant` turn only the elapsed time. It is declared in `TURN_RESULT_SCHEMA`, absent once the turn is done, and the final result is unchanged. `TurnStreamChannel.on_frame` feeds `turns.note_stream_frame` (failures swallowed). The `get_turn` and `invoke_agent` tool texts say so. Measured (median of 65 model-free `invoke_agent` calls through `/mcp`): 57.8 ms without a progress token, 58.2 ms with. Tests: `tests/test_mcp_progress.py`.

- **MCP tool results: `structuredContent`, an error flag, an output schema, strict arguments and agent-facing text (fix-1ma8; additive for text readers, no HTTP response the chat page reads changed).** `run_fastapi_mcp/mcp_specific.py` mounts a `FastWorkflowMCP` (a fastapi-mcp subclass overriding its one execution seam). (1) Every tool result keeps its text block unchanged and adds `structuredContent`: the parsed body for a JSON route, `{"result": [...]}` for a list body, and for `invoke_agent` (whose text is the NDJSON/SSE stream) the terminal frame as the same turn object `invoke_assistant`, `get_turn` and `get_latest_turn` return, with `turn_key` the execution key and `logical_turn_key` the stored one; only the last frame is read, so the cost does not grow with the traces. The four turn tools declare that object as `outputSchema` (`TURN_RESULT_SCHEMA`). The two HTTP body shapes are deliberately not unified on the wire (the chat page and HTTP clients read them); `structuredContent` is the one shape. (2) `isError` was already true for an HTTP status of 400 to 599; it is now also true for a turn that ended in failure, defined on existing fields only: an `error` on the turn object (the execution raised, or a stream ended with an `error` frame or no terminal frame), `status` `failed` (a raised turn, or `max_iters_exhausted`), or `exec_state` `lost`. A `running` turn, `awaiting_user` (a question, review or approval), a completed turn with `success: false`, and `cancelled`/`abandoned` are not errors. An HTTP error result gains `structuredContent {http_status, detail, ..., retry_after_seconds?}`. (3) A call with an argument the tool does not list is refused before anything runs, naming it and listing the accepted ones (until now it was ignored). Two schema defects found on the way are fixed: `end_session` advertised no `discard_pending` argument although its route and text have it (the generated schema dropped the optional body), and an explicit `null` for an optional argument (`use_dspy_cache`, `approval_token`) failed the SDK's check because of a leftover `type` beside `anyOf`. (4) Tool and argument descriptions are rewritten for an agent reader (what the tool does, when to call it, the `running` / `awaiting_user` / `done` states, how to answer a pending question, how to recover a timed-out turn, the session limits) and no longer carry internal ticket ids or probe prose; the HTTP OpenAPI text is unchanged. The stale claim that MCP prompts (`format-command`, `clarify-params`) are registered is removed from the READMEs and the spec summary: none ever was. Measured over the in-process MCP route (median of 40 calls, before then two runs after): `invoke_assistant` 22.7 then 23.2 / 22.8 ms, `invoke_agent` 64.4 then 65.4 / 64.4 ms, `get_latest_turn` 3.76 then 3.93 / 3.82 ms, `liveness_probe` 2.08 then 2.18 / 2.10 ms: within noise (at most 0.2 ms). New `tests/test_mcp_structured_results.py`.

- **Plan review: plain-English corrections are applied to the steps the user named (fix-1e5c; the accept path and every typed edit are unchanged).** In a benchmark of 840 runs, 38 plan reviews began with a correction in plain English and 22 of them were misapplied at least once. Four mechanisms, each generic. (1) `drop steps 2, 3 and 4 and keep only step 1` removed step 1: the one step-number reader (`_item_validation.extract_step_numbers`) kept only the first and last of a list of three or more (`2, 3 and 4` read as 2 and 4), and a step named in `keep only step 1` or `steps 1 to 4 are fine` counted as named, so a drop of it was never refused. The new `review_step_refs` module reads step lists whole (`2, 3, 4 and 6`, `2 and 3 and step 5`, `5 to 9`) and what a reply does with them (`removal_reading`: steps to remove, steps to keep, a negated removal is a keep). The reader's guards and the routed `drop` command are held to it: a drop of a step the reply says to keep is not applied, a step the reply asks to remove that the reader or the parameter extractor left out is dropped, and a reply that removes and keeps one step asks again with the removal it read shown back. No new model call. (2) `Item N is named by more than one edit`: a merge plus a drop of one of its members (`make it a single step ... and drop the second step`), or a drop plus a clear of an input of the same step, are now one removal; an input both cleared and set by one reply is set. (3) The reader's completion of a name cut short (`_repair_goal_value`) replaced the whole goal sentence by the quoted name when the two shared two words; it now replaces only the run of words that is the cut-short name, in a change, a merge or an added step, and an input the reader cut short (`name=Kline`) is completed from the quoted name. A quoted piece of a name (`'Sons Ltd' is part of the name in step 1`) is no longer set as the whole name: the user is asked for the whole name. (4) The plan `edit` command passed the reader a stand-in proposal when the session gave it no reader, which silently turned every deterministic guard off; it passes the real proposal. A reply that names its steps by number is no longer asked `Which of the N steps do you mean?` by the `drop` slot. A removal verb is a certain removal only when the step list is its whole object (`remove step 2 entirely`, `... because it repeats`): `remove step 2's filter`, `cut step 3 down to five`, `skip step 2 if ...`, `drop step 3 into step 2` and `remove the date filter in step 2` are uncertain, never overridden, and a reader drop of such a step asks again; `do not keep step 2` is a removal. New: `fastworkflow/review_step_refs.py`, `review_proposals.reconcile_dropped_items`, `certain_removals`. Tests: `tests/test_review_plain_corrections.py`.

- **The MCP session manager starts with the server, not on the first request (`run_fastapi_mcp/mcp_specific.py`, `__main__.py` lifespan; no API change).** fastapi-mcp 0.4.0 starts its StreamableHTTP session manager lazily and marks it started before its task group exists, so several clients sending their first `/mcp` call at the same moment could get HTTP 500 ("Task group is not initialized"; the call never reached the workflow). The lifespan now starts it (`start_mcp_transport`, which returns only when the task group exists) before readiness and stops it at shutdown (`stop_mcp_transport`), so entering the lifespan of the same app again also works. It relies on `FastApiMCP._http_transport`, `_ensure_session_manager_started`, `shutdown` and `_session_manager._task_group`; a library version that changes them fails at startup with a message naming what moved. Tests: `tests/test_mcp_concurrent_first_requests.py`.

- **A hard bound on live sessions, for every workflow (`run_fastapi_mcp/utils.py`, `turns.py`, `session_notices.py`; additive, defaults keep a deployment within its soft target unchanged).** The live-session cap `MAX_LIVE_SESSIONS` (50) is only a soft target: a session whose state cannot be checkpointed (no `get_state` hook, `EPHEMERAL`, a failing hook) is never evicted, so a client opening many channels grew the process without bound. Now: (1) `MAX_LIVE_SESSIONS_HARD` (default 4 x the soft target; below the soft target is a startup error) is a ceiling enforced in `ChannelSessionManager.admit_new_session`, called by `ensure_user_runtime_exists` before anything is built: at the ceiling it retires an idle evictable session, then expires an idle pinned one, then refuses with `503`, `Retry-After: 30` and a message naming the ceiling (the MCP tool result carries the same). Concurrent creators are counted (`_creating`), and a "nothing releasable" verdict is reused for a second so a refusal storm does not rerun every `get_state` hook under the lock. (2) Expiry only above the soft target: `PINNED_SESSION_IDLE_TTL_SECONDS` (1800, 0 never) for a pinned idle session, `PROTECTED_SESSION_IDLE_TTL_SECONDS` (86400, 0 never) for one with a pending question (discarded as `end_session(discard_pending)` does); never a session with a lease or running turn, and never a registered experiment channel (its attempt claim lives on the session and a pinned session has no checkpoint to carry it; reported as `experiment_exempt`). The 5-minute reaper also expires under pressure, at most 25 per pass. (3) Never silent: expiry, and `end_session` of a pinned session, record a notice (`run_fastapi_mcp/session_notices.py`, one small file per channel, reaped after 30 days, fails open); the channel's next session shows `session_notice: {code: "context_dropped", reason, message}` once in its first turn result (all turn endpoints, the `output` frame of `invoke_agent_stream`) and in the `/initialize` response (`InitializeResponse.session_notice`). (4) `/probes/readyz` `sessions` adds `hard_ceiling`, `at_ceiling`, `refused_total`, `expired_total` and both TTLs; `?sessions=true` adds `pending_protected`, `experiment_exempt`, `trace_events_dropped`; the pod is not made unready at the ceiling. Startup logs all four limits and their sources. (5) Per-session retained data: the trace queue is now `BoundedTraceQueue` (10,000 events, oldest dropped and counted; the server drains it every turn, but a turn that failed before its drain left its events behind, now discarded in `_run_turn`), and the deferred conversation-window trim is capped at twice the window. New env: `MAX_LIVE_SESSIONS_HARD`, `PINNED_SESSION_IDLE_TTL_SECONDS`, `PROTECTED_SESSION_IDLE_TTL_SECONDS` (process environment first, as `MAX_LIVE_SESSIONS`). The shipped examples that had no hook now have one: library (`Library`, `Book`, `Member` snapshot the whole library as JSON-native data with `get_locator`/`find_by_locator` for a current book or member; `Record`, which no object is an instance of, returns `fastworkflow.EPHEMERAL`) and messaging_app_4 (`User`, `PremiumUser` snapshot the user with its room; the `ChatRoom` root already had one). `Library.to_state_dict`/`from_state_dict` and `Library(populate=False)` are new. `fastworkflow train` retrains nothing because of these files: its decision reads per-command source hashes (`selective_training.compute_command_fingerprints`), and a context class file is not a command file (the training signature of the library computed before and after the edit is identical). They do change the commands-source fingerprint (snapshots, checkpoint namespaces) and the workflow content hash, as any edit under `_commands` does. tests/todo_list_workflow keeps its hook-less `TodoItem`/`TodoList` on purpose. Tests: `tests/test_session_hard_ceiling.py`, `tests/test_example_context_hooks.py`. Tests: `tests/test_session_hard_ceiling.py`.

- **`use_dspy_cache` on the turn endpoints no longer changes the process-wide DSPy cache by default (`run_fastapi_mcp/utils.py`, `server_memory.py`; the chat page and its request are unchanged).** One client sending `use_dspy_cache=false` rebuilt the shared cache, changed every other channel and made `/probes/readyz` return 503 "DSPy memory policy drifted". Now a server ignores the argument and names a disagreeing value in the `X-FW-DSPy-Cache` response header; the cache is chosen at start with `FW_LM_CACHE=0`. New `fastworkflow run_fastapi_mcp --allow_request_cache_toggle` (default off, forwarded by the CLI) restores the toggle for a single local user: `run_chatbot`'s launcher passes it, so the page's "LLM cache" checkbox works as before, and the toggle re-applies the memory bound so readiness stays ready (a cache a request turned off is shown as `checks.dspy_response_cache`). Retained-turn memory was already bounded (chat turns are dropped on completion, startup turns capped at 20); a test now pins it.

- **An explicit way to end a session: `POST /end_session` and the MCP tool `end_session` (fix-1ma8; additive, nothing the chat page reads changed).** The server kept one live session per channel and nothing ended one: a session whose state cannot be checkpointed (a context class with no `get_state` hook) is pinned and never evicted, and the cap (`max_live_sessions`) is only a target, so a client that opens a channel per job grew the process without bound. `end_session` acts only on the token's own channel, is refused (409) while a turn runs or the channel is in use, and while a question is pending (named in the message) unless `discard_pending: true`; it saves a checkpointable session as an eviction does (the channel restores it on its next call), drops a pinned one's in-memory state (`pinned: true` in the response), evicts the app workflow from the process registry, releases the channel's turn pointer, and touches no stored turn, conversation or observability row (`get_turn` and `get_latest_turn` keep working). Idempotent (`ended: false`). Response `{channel_id, ended, pinned, pending_discarded}`. `ChannelSessionManager.end_session` does the work under the manager lock; `WorkflowExecutionContext.discard_live_pending` is a new public method (approvals, the suspended turn, review and CME run; parked state of other conversations is kept); `TurnRegistry.release_channel` forgets the pointer. `evict_live_session` no longer cancels pending approvals (its docstring said it did not; it delegated to `remove_session`, which does). The tool descriptions of `invoke_assistant` and `invoke_agent` say to call it when finished. Visibility: `GET /probes/readyz` carries `sessions: {live, max_live, over_target}` (and, with `?sessions=true`, `pinned`, `busy_unassessed`), and startup logs one WARNING naming the context classes without a `get_state` hook (read statically from the context model; `checkpoint.startup_pinning_warning`). Eviction policy unchanged: no automatic eviction of pinned sessions, no refusal of new channels at the cap. Tests: `tests/test_fastapi_end_session.py` (including 60 channels opened and ended in a row on a pinned workflow, live count never above 1).

- **Long turns over MCP: an explicit time-out policy and a way to read a turn back (fix-1ma8; additive, no HTTP response the chat page reads changed).** (1) Measured: a turn of 11.5 s completes in full through the mount's own `/mcp` route on both tools (`invoke_assistant` and `invoke_agent`); the 10 s `timeout` of fastapi-mcp's default in-process client is not enforced by httpx's ASGI transport, so this was not a defect. `setup_mcp` now passes its own client (same transport and base URL) with no read time-out (`MOUNT_HTTP_TIMEOUT`), so the behaviour no longer depends on that library detail. (2) The tool descriptions of `invoke_assistant` and `invoke_agent` say what `timeout_seconds` does (a delivery deadline: 202 with `turn_key` for the assistant, a non-terminal `timeout` frame for the agent; the turn keeps running), and that resubmitting re-runs a finished request; the HTTP OpenAPI text is unchanged. (3) `get_turn` is no longer excluded from the MCP tools, and a new `GET /turns/latest` (`get_latest_turn`, the caller's running turn, else its last stored one) serves a client that timed out before it had a key. Both are scoped to the JWT's channel exactly as `GET /turns/{turn_key}` is. Edited: `test_compose_operations_are_excluded_from_mcp` no longer lists `get_turn` as excluded (it asserts it and `get_latest_turn` are not). Tests: `tests/test_mcp_long_turns.py` (one test runs two 11.5 s turns at once, about 24 s for the file).

- **A context built without `__init__` reads safe defaults (fix: pre-commit sweep).** The per-turn attributes added to `WorkflowExecutionContext` (`_turn_not_run`, `_turn_plan_previews`, `_ask_user_rounds`, `_turn_parts_of_answer`, `_last_nested_stop`, `_pending_refusal_request`, `_planning_command_refusal_request`) have class-level defaults, so a restored or test-built context finalises a turn instead of raising `AttributeError`.

- **BREAKING: the results panel draws parallel lists as a table only for a declared `table` group (fix-sush step 3, `254-chat-results.js`).** A field's name never decides how it is drawn, and the panel no longer reads a field named `total`: an output with an integer `total` beside list fields of one length used to be drawn as one table (a "page"); now those lists are plain lists unless the author puts the fields in one `ui` `table` group. A list of records is still a table, a declared group is unchanged, and a count/total scalar is shown as before. `fastworkflow command preview <folder> --check` prints a notice for each output with two or more visible scalar lists in no group, which is the list of outputs to hint. The answer card and the composer still infer a table from a `total` plus equal lists until step 4 (it changes what the model reads and needs a live measurement).

- **A capability turn carries its data to HTTP and MCP clients (additive; the answer text is unchanged).** The `capabilities` artifact was only on the final answer's own output, which is not in `TurnOutput.command_outputs`. The turn now also carries it on one synthetic output marked `framework` (the chat page leaves such outputs out of cards and the results panel), with or without an agent model. The synthetic output that carries `fw_not_run` for a turn that ran no command is marked `framework` too. Edited: the assertion at the end of `test_a_capability_turn_carries_the_data...` (added earlier the same day, pinned the interim state).

- **No-agent mode: run without the ReAct agent model (fix-rn9p, first part; additive, with `LLM_AGENT` set nothing changes).** For a server whose client is itself an agent. `LLM_AGENT` unset or empty (`no_agent_mode.agent_model_specified()`, the one decision; execution contexts that serve users opt in with `detect_no_agent_mode`: `ChatSession` and the FastAPI session) puts the framework in no-agent mode: routing, parameter extraction, `LLM_PLANNER` and Jev stay in use; Jev is mandatory (neither set is a startup problem through `command_preview.load_problems(folder, runtime=True)`, which `fastworkflow run` and the server use and `fastworkflow train` does not; `fastworkflow run` prints it and exits 1, the server refuses to start, with a RuntimeError at startup; both only at the real entry points, never for a context a test builds). (1) No agent LM is built and no model step is taken (`fastWorkflowReAct.no_model`); a part that is not run ends as a COMPLETED turn carrying a stop, the artifact `fw_not_run` (a list, one entry per part not run: `kind` `not_run_here`, `command`, `suggested_plan`, `means`, `sub_task`; plus `reason` when it applies). The turn's answer is a short explanation written in code. (2) An ad hoc part (no command matched, a refused or unbound bound command) is not run: it comes back as the same entry with the planner's text plan (`LLM_PLANNER`, as before) as `suggested_plan`; a multi-part turn runs the runnable parts and is COMPLETED. (3) A single plain command inside an agent-endpoint turn answers from its own response. (5) `fastworkflow run` with no agent model starts in assistant mode and says so; the server names the mode once at startup. No `TurnOutput` field, no new status, no span change. Tests: `tests/test_no_agent_mode.py`, fixture `no_agent_model` in `tests/conftest.py`.

- **The core carries data; every code-written part of the answer text is also available as data (fix-szfq, additive: no answer text, heading, label or prompt changed, no `TurnOutput` field, no status, no span change).** (1) A capability answer written in code (`capability_answer.py`) carries the artifact `capabilities` (`capability_data`: the current context's commands, the other-context lines with the commands they name and the count they leave out), built from the same arguments as the text, on the answer's own `CommandResponse` (the `CommandOutput` that `process_message` returns and the CLI shows). That turn has no entry in `TurnOutput.command_outputs`, so an HTTP client does not receive it: carrying it there needs a new `CommandOutput` in the turn's outputs, which changes `command_outputs` for clients, the results panel and tests, and was not done (open). (2) A part continued after a step-cap hand-off gains `runs` in its `fw_sub_tasks` entry (`[{index, of, start, end}]`, offsets of each run's answer after its "Part i of n:" label, same convention as `start`/`end`; absent for a part not continued); the composer's `PartData` accepts it and never discards parts for a malformed one, and the model's input is byte-identical. (3) The `review` artifact gains `reply_forms`, the replies the shown hint promises (`REPLY_FORMS_OF_HINT`, one table per hint constant); the reply reader's own cues are separate and wider and were not unified with it. (4) `what_can_i_do` gains `output` (`CapabilityListing`) and the artifact `capabilities` (workflow, contexts, per command: name, context, approval marker, description, parameters, outputs, sample utterances, as the text prints them); `abort` gains `aborted` (the stage and command it ended) and `you_misunderstood` `command_choices`. They are attached in `command_executor.py`, not in the built-in command files, because the internal workflow's training fingerprint is a hash of those files: no retraining, no change in routing. Tests: `tests/test_cme_replies_as_data.py`, `tests/test_review_reply_forms.py`, additions to `tests/test_capability_answer.py`, `tests/test_subtask_parts.py`, `tests/test_composer_turn_parts.py`.

- **BREAKING: an un-hinted `status` or `state` field is plain text in the chat; a badge needs `format: badge` (`254-chat-results.js`).** A field's name never decides how it is drawn: type and shape give the plain default, and everything else is a hint the workflow author declares. The old rule badged any short string in an `Output` field named `status` or `state`. Add `json_schema_extra={"ui": {"format": "badge"}}` (and `tones` for a known set of values) where a badge is wanted; the bundled examples needed none (their `status` fields carry JSON text or error sentences). The answer card and the results panel share the same drawing. The page rule for tables (an integer `total` beside list fields of one length) still applies and is scheduled for removal, so `fastworkflow command preview <workflow> --check` now prints a `notice:` (never an error; the exit status is unchanged) for an `Output` with two or more visible list-of-scalar fields in no `table` group (`check_ungrouped_list_notices`). The library example's `find_book`, `find_member`, `list_member_loans` and `list_loans` now declare their parallel lists as `table` groups, which changes those four command files' fingerprints (counted as changed at the next training run).

- **A split turn also returns its parts as data; the composer reads them instead of re-parsing the headings (`workflow_execution_context.py`, `run_chatbot/composer.py`, `258-chat-card.js`, `250-chat-artifacts.js`).** The boundary rule is that rendering intelligence lives in `run_chatbot/` and the core carries data. The core joined the part answers into one text with `### N. <title>` headings and the composer parsed them back. Now, for a turn of two or more sub-tasks, the core ALSO records the parts of the turn, next to the answer text, which is unchanged (the CLI output, the HTTP `answer`, conversation history and the chat bubble are exactly what they were). Where: the artifacts of the turn's last command output (key `fw_sub_tasks`, `TURN_PARTS_ARTIFACT`), the entry `TurnOutput.command_outputs` ends with and the one `_describe_pending_prompt` already tags; no `TurnOutput` field, so no contract or shape-pin change. The final answer's own response is not in `command_outputs`, which is why it is not there. A turn with no command output carries nothing, and a turn whose answer was cleaned afterwards (a DSPy field marker removed) carries nothing, because the offsets would be wrong; both fall back to the headings. Shape: a list with one entry per sub-task in order, answered or not: `number` (1-based, the heading's and `CommandOutput.sub_task`'s number), `text` (the sub-task's request, uncut), `title` (the heading's text, from `_heading_title`), `answered`, and `start` / `end` (offsets in the answer text of the part's own answer, the text after its heading; `null` for a part that gave no answer and so has no heading). Offsets rather than the answers, so a long answer is not stored twice: an artifact over the observability store's inline limit (256 KiB) is offloaded to a reference, and a duplicated 150,000-character answer would be. No status is carried (not run, suspended, failed): at that point the core only knows whether a part gave an answer, anything finer would be a guess. A single sub-task turn has no entry. The page forwards the list as `parts` in the compose request when the last command output carries it, draws nothing from it and does not show it in the artifacts panel. `AnswerCardRequest.parts` is optional and lenient (not a list, fewer than 2 or more than 24 parts, numbers out of order or range, text over 20,000 or a title over 200 characters, or offsets that do not match the answer's own heading lines mean "no parts", never a refused request). With parts the composer reads the answered parts for `sub_tasks`, the section cap, the block cap, the token budget and the long-answer excerpt, and the model's input is byte for byte what the heading parse gives for every answer with well-formed headings (pinned for 2, 9 and 7 long parts, titles cut at 80 characters, a part with no answer and a single answered part of a split turn); the diagnostics (`parts=`, `parts_uncovered=`) also count a part that gave no answer, by its request's title. The one intended difference: a part whose own answer holds a line that looks like `### 3. x` is no longer read as a new part. Without `parts` (an old record, another client) the headings are parsed as before. Tests: `tests/test_subtask_parts.py`, `tests/test_subtask_parts_numbering.py`, `tests/test_composer_turn_parts.py`, `tests/chatbot_turn_parts_dom.cjs`.

- **The core names no client, and the compose 422 text is the real limit (`approval_binding.py`, `run_fastapi_mcp/__main__.py`).** The `/approvals` reply says "on this channel" and "Approvals made on another channel are not shown or revoked here." instead of naming the chat page or the CLI. The OpenAPI 422 descriptions of `POST /compose_answer_card` and `POST /compose_question_form` are built from the composer's own constants (60 results, 150,000 answer characters, 20,000 question characters); the answer card's text said 20,000. The `ui.tones` comment describes the hint's meaning, not the page's files.

- **The answer-card composer keeps two kinds of card part it used to throw away, so fewer cards need the second model call (fix-weih.35, `run_chatbot/composer.py`).** Replaying the saved raw outputs of 28 many-part passes through the validator (no model), the two commonest triggers of the correction call were a `table` block over a result that is one flat record (`not_a_table`, then `stats_empty` / `empty_section` for the section it emptied) and a lead dropped whole for numbers coordinated before one noun. (1) A `table` block whose ref is one flat record (a non-empty dict of single values only) is now shown as a `record` block, counted in `repaired=` and not a drop; it then passes exactly the checks a model-written record block passes (fields that do not exist are ignored, none left shows the whole record). A list, a dict with a list field or unequal lists, a nested dict, an empty dict and a scalar stay dropped as before. (2) The number check reads numbers joined by `and`/`or` or by commas before one noun (`477 and 513 holders`, `4, 9 and 5 holders`, also in number words) as each counting that noun, then applies the existing anchoring rule to each; every one must anchor, so `4 and 9 holders` (9 is no holder count) and `5 and 2 open findings` (5 is not the open count) are still rejected. The answer's own numbers are not read this way. Replay: first passes that still trigger a correction 11 of 15 before, 9 of 15 after (all 28 passes 19, 17); `not_a_table` drops 11 to 7, `lead_number_unanchored` 2 to 1, `empty_section` 9 to 7, `stats_empty` unchanged at 7 (stats over a `.total` that does not exist are not repaired).

- **The answer-card composer and the chat page read the recorded request part of each result (fix-2nsr piece 2, `run_chatbot/composer.py`, `254-chat-results.js`, `258-chat-card.js`).** Each result the page sends may carry `sub_task`, the `CommandOutput.sub_task` of its recorded output (1-based, as the answer's `### N.` headings; absent when the turn was not split, for framework commands and for old records). The request accepts it as optional and bounds it to 1..24 (anything else is "no part", never a refused request). **With numbers:** the union of the heading numbers and the result numbers (a part's title is its heading's, else the code-written label of its first primary result) is used for the log diagnostics only; what the model reads (`sub_tasks`) and the section, block and token caps come from the answer's headings alone, exactly as without numbers, and a section with an empty heading falls back as it did before (the answer's heading at its position, then the command's name); the digest, the prompt and the section order are NOT changed by the numbers (a blind measurement, 3 runs per arm, 2026-11-13, found the model writes worse cards when the part lines, the `part` / `parts` marks and the prompt sentence are in its input, and ordering sections by part was switched off with them, so the model's order stands; the code was removed, not flagged). The part number reaches the composer for diagnostics only: after validation, a part with a primary result that no kept section binds a block to is counted as `parts_uncovered` (it does not trigger the correction pass, whose triggers are the ones it had), and the INFO line gets `parts=N parts_uncovered=M` (and `cross_part=K`, only when K > 0; `parts_uncovered2=` for the second pass). A section with no usable heading takes the title of the part it binds. A block bound to another part than the rest of its section, in a section whose text names its own part's title and not the other's, is only counted (`cross_part_blocks`); nothing new is dropped. **Without any number nothing changes**: the digest, the prompt, the section cap and the INFO line are what they were (pinned against the pre-change digest). The page (`tmPartOf`, `tmCardSelect`) reads `sub_task` from the last page of a result and sends it only when it is a positive integer; over 60 results the selection is fair across parts (the first primary result of every part is kept first, then the rest in send order; supporting results of a part go before it loses its only primary one; this is the page's choice of what to send, not what the model sees), and without numbers it is the first 60 as before. The footer of results not shown is unchanged (it groups by command), and no span attribute was added (the compose span's attribute set is pinned by the span contract; a bump was not worth it). The number rule for a lead or verdict also reads a count the request enumerates: the length of a list of capitalised names in the message or the answer ("Five people on the list need a check: Ann Lee, Bo Chan, ...") supports a number whose sentence names a word said before that list, so "the five exception holders" is no longer dropped as a number nothing states when the user wrote "Five people" and the data gives "holders" to another number (found as the cause of lost leads on a recorded 9-part turn; the qualifier rule and numbers found nowhere are unchanged). Tests: `tests/test_composer_parts.py` (37) and a DOM block in `chatbot_answer_card_dom.cjs`.

- **The composed answer card replaces the text answer in the chat bubble (fix-weih.36, `258-chat-card.js`, `010-style.css`).** A drawn card with an empty lead was appended below the plain text, so the bubble held both (a card with a lead already folded the text behind a "Show full answer" toggle that opened it under the card). Now every drawn card replaces the text: the bubble holds `div.answerCard`, the full answer in a hidden `div.answerRest` (kept in the DOM, nothing reads it but the toggle; the card request body is built from the turn output and is unchanged) and one quiet `button.answerToggle` under them ("Show full text" / "Show summary", `aria-expanded`, `aria-controls` naming the card and the text, outside the footer row), which swaps the two. Its state is per turn (`dataset.cardText`) and survives a repaint, a cached card and the results panel opening and closing; the default is the summary. While composing, and whenever no card is drawn (skipped, failed, not needed, a lead alone over a results panel, a card with no drawable block, Rich answers off, "/" turns, question and approval turns), the text and the notice are as before. Switching Rich answers off leaves a card on screen alone; the next repaint shows the text. Focus that sat in the replaced text moves to the bubble; the log keeps following only if it was following. Tests: new `tests/chatbot_answer_replace_dom.cjs` (`tests/test_chat_answer_replace_dom.py`). Edited expectations in `tests/chatbot_answer_card_dom.cjs`: the toggle's wording, aria-controls and behaviour (it hid and showed the text under the card; now it swaps card and text), and the empty-lead case (it asserted the text stayed and the card sat after it; now the card comes first and the text is hidden behind the toggle). `tmAnswerToggle` in `254-chat-results.js` is no longer used by the card.

- **The compose span carries the answer and excerpt sizes (fix-weih.35, span contract v45, `run_fastapi_mcp/compose_trace.py`, `tracing.py`).** `fw.compose` gains two integer attributes, `answer_chars` (the answer's length) and `excerpt_chars` (the length of the excerpt the model read; 0 when it read the whole answer), the numbers the composer's INFO line already held. Null for a question form. Purely additive: composing is unchanged. `SPAN_CONTRACT_VERSION` 44 to 45; `fw.compose` v1 to v2, no other span changes. Existing expectation edited: `tests/test_span_contract_versioning.py::test_the_aggregate_number_moves_only_on_purpose` now pins 45 (was 44). New: `tests/test_compose_trace.py` (short and long answer).
- **Long answers get a summary card: an excerpt for the model, a 150,000-character limit, and no cap of 8 sections (fix-weih.34, `run_chatbot/composer.py`, `258-chat-card.js`).** The whole answer text was the only unbounded input of the composer prompt (78% of it for a 9-part turn of 41,800 characters) and its limit, 20,000 characters, stopped such a turn from getting a card. (1) Up to 20,000 characters the model is shown the whole answer, byte for byte as before. Above that it is shown an excerpt of about 12,000 (`answer_for_prompt`): the text before the first heading (at most 1,200), every `### N.` heading in order, and for each part its opening cut at a line or sentence end (a fair share, at least 300 characters, what a short part leaves over going to the long ones), each cut part ending with a marker that holds no number and is in no answer; an answer without headings keeps its head and tail. Every check (headings and their cap, numbers anchored, quotes grounded, label words, the "lead adds something" test) still reads the full text. The INFO line gains `answer_chars=N excerpt_chars=M` when an excerpt was used. The compose span carries them from fix-weih.35 (span contract v45). (2) `AnswerCardRequest.answer` and the page's `TM_CARD_MAX_ANSWER` are 150,000 characters (a test pins the pair); the question form keeps 20,000. The "too long" notice fires only above that. (3) The section cap is the number of parts of the request, at least 5, at most a safety ceiling of 24 (`MAX_SECTIONS`; was 8; the page's `TM_CARD_MAX_SECTIONS`), and blocks are 2 per section up to 48 (was 16; `TM_CARD_MAX_BLOCKS`). The output budget scales with the cap: 1800 tokens up to 5 sections, 250 more per section after (9 sections 2800, 14 sections 4050, 24 sections 6550), clamped to the model's own output limit, with the cut-off retry adding 2400 to that. Tests: `tests/test_generative_ui.py` (`test_w34_*`), `tests/test_compose_endpoints.py`, `tests/chatbot_answer_card_dom.cjs`. Edited expectations: the answer limit 20001 to 150001 (two tests), the section-cap cases for 9 and 12 parts (8 to 9 and 12) and `MAX_SECTIONS == 8`, the instruction text for 12 parts, the token budget of an 8-part card (1800 to 2550), and in the page test the too-long cases (20,001 to 150,001 characters) and the section ceiling (9 sections drawn as 8, now 25 drawn as 24). Live check, 5 composer calls of the configured model on a 9-part turn (41,808 characters) and a 14-part synthetic one (74,746): the prompt fell to about 11,000 tokens (answer excerpt 11,374 characters), 9 of 9 sections kept, first pass 6.2-7.1 s, none cut off.

- **The review reader no longer reads "nah" as an accept or "do it" as a decline: plainer cues, and a polarity guard on the classifier's answer (fix-blui, `review_engine.py`).** Measured with the real reader and the trained review head on 74 natural replies: "nah" accepted the plan (the head routes "nah" and "nope" to confirm), "do it" and "no changes, go ahead" declined it, and "k", "go", "run it", "ship it", "lgtm", "all good", "please proceed", "let's go", "make it so", "nothing to change", a thumbs-up, "nope", "I'll pass" and "scratch that plan" were asked again. (1) New deterministic cues decide before the classifier. Accept, as the whole reply (case, punctuation and apostrophes ignored, a thumbs-up emoji counts as a word): do it, run it, ship it, go, go for it, let's go, let's do it, proceed, continue, carry on, make it so, lgtm, all good, that works, works for me, fine, k, kk, nothing to change, no change(s), no edits, no objections, no problem, as is, run (it, the plan) as is, don't change anything, and a thumbs-up, each with an optional "please" in front and courtesy or go-ahead words behind ("please proceed", "no changes, go ahead", "all good, proceed", "k thanks", "lgtm 👍"). Decline, as the whole reply: no, nope, nah, nay, no thanks, cancel, stop, abort, don't, do not, don't run (this, it), I'll pass, pass, not now, never mind, scratch that (plan), forget it, reject, decline, discard, with "please", "thanks", "this", "the plan", "for now" and the like behind. A cue is the whole reply, never a word found inside a longer one: "go back and change step 2", "pass the id to step 3", "stop after step 2", "fine, but drop the last one", "no, change the second one to weekly" (a comma after "no" makes "change" an edit) and "do it later" are no cue and go on to the classifier and the edit reader as before. There is no typo matching ("proced" asks again). (2) The polarity guard: when the classifier routes `decline` and the reply holds an accept word, routes `confirm` and it holds a decline word, holds both, hedges or defers ("hmm", "maybe", "not sure", "later", "hold on"), or routes `decline` on a reply that names one step, the reader does not act: the reply takes the path of an unrouted one (the edit reader, then ask again), and the decision's new optional `ReplyDecision.note` (and one INFO log line) says "polarity guard: ...". A reply with no polarity word keeps today's behaviour, and typed edits, the reprompt cap, the messages and the `review_engine.render` hash are unchanged. Existing expectations edited: none. New: `tests/test_review_reply_plain_cues.py` and ten recorded head answers added to `tests/fixtures/review_reply_router_answers.json` (nothing re-recorded).

- **A stalled parameter-extraction call no longer holds a turn for two minutes: its own timeout and retries, and the timeout and outcome on the model-call span (fix-vdaj, span contract v44, `utils/dspy_utils.py`, `utils/extraction_attempts.py`, `utils/dspy_logger.py`).** A recorded 9-sub-task turn waited 118 s of its 130 s to the review form for two extraction calls of about 122 s (the model timeout of 120 s, then a retry that answered at once); the other calls took under 2 s. (1) Every role had the one `LLM_TIMEOUT_SECONDS` (default 120). `get_lm` now reads `LLM_TIMEOUT_SECONDS_<ROLE>` and `LLM_NUM_RETRIES_<ROLE>` (`<ROLE>` is the name after `LLM_`), and parameter extraction has built-in limits of 20 s and 2 retries; every other role keeps `LLM_TIMEOUT_SECONDS` (default 120) and DSPy's 3 retries unless its own setting is given. The timeout is per attempt; DSPy makes up to retries + 1 attempts and waits 1 s, then 2 s between them, so one extraction call waits at most 20 x 3 + 3 = 63 s. A bad value logs a warning and the default applies. (2) `FirstAttemptGreedy` (the extractor's three sampling attempts) stops at an attempt whose call timed out after its retries: it used to start the next attempt, which would have made the longest wait three times as long. A timed-out extraction leaves every parameter not given, the handling of an extraction that raised: a required argument is asked for. (3) The `fw.llm.call` span (v2) records `role`, `timeout_s`, `num_retries`, `outcome` (`ok`, `timeout`, `error`), `timed_out` and `exception_type`. The attempts actually made are not recorded: DSPy retries inside one call and does not expose the count. Existing expectation edited: `tests/test_span_contract_versioning.py::test_the_aggregate_number_moves_only_on_purpose` now pins 44 (was 43). New: `tests/test_model_call_timeouts.py`.

- **The chat page says when it skipped the summary card (fix-weih.34, `258-chat-card.js`, `010-style.css`).** A 41,000-character answer got no card and no word about it: the page does not ask for a card over 20,000 characters (the server refuses one) and the user could not tell a skip from a failure. Where the "Composing answer..." line sits, a short muted line (`span.cardNotice`, reason code in `data-reason` and the tooltip, never in the text) now says why: "Summary card skipped: the answer is too long to summarise." (no request is made), "Summary card unavailable (composer model not configured)." (also on later turns while the page remembers it, with no request), "Summary card could not be composed in time." (server or page timeout), and "Summary card could not be composed." (failed, HTTP error such as 422, or a card the page cannot draw). Silent by design: Rich answers off, a "/" turn, a page not connected, a turn ending in a question, a turn that needs no card (one short result, short answer, the composer's `not_needed`). One notice per bubble: a repaint replaces it, a card clears it, and a restored turn decides again when its record loads. The plain answer and the results panel are unchanged. Tests: `tests/chatbot_answer_card_dom.cjs` (two existing expectations changed: the no_model case now expects the notice, and the not_needed check is scoped to its own bubble).

- **Two optional `ui` options: `tones` for a badge and `currency` for a number (fix-weih.29, fix-weih.30; `field_options.UiOptions`, `check_ui_option` and `check_ui_value_options`, `254-chat-results.js`, `258-chat-card.js`).** `ui: {"format": "badge", "tones": {"delivered": "good", "cancelled": "bad", "on hold": "warning"}}` lets the author tone a badge (good, warning, bad or neutral; keys match case-insensitively after trimming; the author's tone wins, any other value keeps the generic vocabulary); `ui: {"format": "currency", "currency": "EUR"}` makes the page format the number with `Intl.NumberFormat` and that code (a code the browser rejects falls back to today's plain grouped number). Both are validated at load with the other ui options (so `run`, `train`, the server and `command preview --check` report them): `tones` needs `format` badge on a `str`, `Literal` or `Enum` field (or a list), a non-empty map, only the four tones, and on a `Literal` or `Enum` every key must be a declared value; `currency` needs `format` currency on an `int` or `float` field (or a list) and exactly three letters (either case; no list of currencies is kept). Neither is allowed on an `Input`. Additive: a workflow that declares neither renders as before; the options travel in the command schema listing unchanged and the answer card draws them wherever it draws a badge or a currency value. Adding the hints edits a command file, so the command snapshot is rebuilt on its next load (its source fingerprint changes). Tests: `tests/test_ui_tones_currency_option.py`, `tests/test_chat_badge_currency_dom.py`. Follow-up: a currency code held in a sibling field.

- **The chat answer footer is one line (fix-weih.32, `250-chat-artifacts.js`, `255-chat-results-panel.js`, `240-chat.js`, `010-style.css`).** The results link (left), the turn status with "view trace" (centre) and the artifacts toggle (right) share one `.turnFooter` grid row per answer (three slots that keep their place when empty); below 560px they stack in the same order.

- **The plan review form shows "1. Goal:" on one line and a goal that wraps and grows (fix-weih.31, `262-chat-review.js`).** The item number used to sit alone on its own line above the "Goal" label, and the goal was a one-line text field that had to be scrolled sideways. The number now belongs to the goal's label ("1. Goal:", one `<label>` for the field, so a screen reader says the same), the other field labels read "member:" / "member (drafted):" without a number, and the goal is a one-row `<textarea>` that wraps to the form's width and grows with its content up to 12 lines, then scrolls vertically; it is measured on first render, on typing and paste, on a repaint, on a window resize, and when the form's width changes or it is shown after being hidden. A goal is still one line: Enter inserts nothing, and a newline that arrives by paste is turned into a space (anything else is removed as a text input removed it), so the reply the form composes, and what counts as an edit, are unchanged.
- **Free-text fields of the "/" parameter form, the question form and the review form's input values wrap and grow in height too (fix-weih.33, `256-chat-forms.js`).** An ordinary text value was a single-line `<input>` that had to be scrolled sideways. It is now the same one-row `<textarea>` as the review goal (one shared helper, `tmGrowingLine`, in `256-chat-forms.js`; up to 12 lines, then it scrolls). It is still one line: Enter adds nothing and sends nothing, a pasted newline becomes a space, and the reply each form composes is byte-identical. Numbers, dates, choices, secrets (not collected) and the explicit `textarea` widget (4 rows, resizable) are unchanged.

- **Tests: the plan review-reply reader no longer needs a trained head (fix-1gq5).** The reader tests (`test_plan_reply_policy.py`, `test_round1_handoff.py`, the reader half of `test_built_in_vague_replies.py`) run on the head's recorded answer for each reply (`tests/recorded_router.py`, `tests/fixtures/review_reply_router_answers.json`, re-recorded with `pytest --record-review-router`), so they run on a clean checkout and a retrain cannot turn them red. The tests of the head's own quality carry one shared marker, `requires_plan_head`, which skips as before and fails when `FW_REQUIRE_HEADS=1` is set; a drift test fails, naming the replies, when the current head answers a recorded reply differently. Test-only; no product change.

- **BEHAVIOUR CHANGE: an unattended run never uses a channel-surface standing approval, and a channel grant remembers where it was made (fix-d6no).** Affects anyone who answered `always` in the CLI or the chat page and then ran the same workflow unattended (an experiment or benchmark task with `unattended`, or an HTTP call with `unattended: true` on a `--chat_approval_surface channel` server): the gated command now queues with "Approval required ... no user is available" instead of running on the old grant; attended turns are unchanged, and a verified host surface's per-end-user grant still runs. A channel grant is now keyed `channel:<os user>:chat` when made on the chat server's channel surface (set by the server, from `approval_surface_for(..., scope="chat")`, never by a request) and keeps the legacy `channel:<os user>` key in the CLI, embedding hosts and experiment runners, so every stored grant still works there and nothing is migrated or deleted; a chat grant does not apply in the CLI and the reverse (the chat re-asks once). `/approvals` and `/revoke_approval <command>` list and revoke only the caller's own origin and say so. The reply to `always` now names both commands. `Surface` gained an optional `origin` field (default `""`); under `--chat_approval_surface channel` the chat endpoints now pass that surface instead of none, and no token travels with it.

- **Compose calls are traced: one `fw.compose` span per answer-card or question-form call (fix-weih.28, span contract v43).** `POST /compose_answer_card` and `POST /compose_question_form` wrote one INFO log line and nothing to the observability store, so a composed answer could not be inspected next to its turn. The server (`run_fastapi_mcp/compose_trace.py`, called from `_compose_response`) now writes one `fw.compose` span per call, after the response is built and off the request path, carrying the log line's counts and reason codes as attributes (kind, outcome, results, model, duration, digest, sections, blocks, lead, drops, retry, repairs, truncation, the correction pass's tally) and no user text, answer text, result values or raw model output. Both requests take an optional `turn_key` (the page sends the one it holds); the span is filed under that turn, as a child of its root, when the store holds the turn for the caller's channel, and under its own `compose-<id>` trace otherwise. A tracer that fails is one log line, never a failed response. `SPAN_CONTRACT_VERSION` 42 to 43; `fw.compose` v1 is new, no other span changes. The composer's model call does not produce an `fw.llm.call` span (no trace host is bound in the request), and none was added, because that span would store the prompt and the raw output.

- **A recorded command output says whether the command is the framework's own: `CommandOutput.framework` (fix-2nsr).** Additive and optional (`None` = recorded before the field existed, the `ask_user_entry` convention; appended last to the `CommandOutput` field pin). `WorkflowExecutionContext.append_turn_output` sets it from the command's metadata (`CommandMetadata.framework`, the files of `fastworkflow/_framework_commands`): `True` for `review_plan`, `review_proposal` and `review_subtasks`, `False` for every other output, including an application command of the same leaf (qualified by its context). It is a semantic fact about the command, not a display instruction, so any client may read it; it travels in `command_outputs` of the turn record, the stream and turn JSON, and the store unchanged. No span contract or record version changes. The chat page hides an output on `framework: true`, shows it on `framework: false`, and only for a record without the key falls back to the bare names `review_plan`/`review_proposal`/`review_subtasks` (`TM_LEGACY_FRAMEWORK_COMMANDS`, to be deleted with its pin test once no stored turn predates the key). Wording only (no behaviour change): the `ui` option docs and `ui` load messages, the `--chat_approval_surface`, `--cors_loopback_only` and `--parent_pid` help and comments and the compose-operation exclusion comment no longer describe a hint or an option as an instruction to one named page or launcher.
- **A recorded command output says which request part it was produced for: `CommandOutput.sub_task` (fix-2nsr).** Additive and optional (`None` = the turn was not split into several sub-tasks, the output belongs to no part, or the record was written before the field existed; appended last to the `CommandOutput` field pin). `WorkflowExecutionContext.append_turn_output` sets it from the turn's execution state, never from text: the 1-based number of the sub-task the framework is executing, the same number the answer's `### N.` heading gives that part (so after a review edit or drop it is the number in the accepted plan). the plan and sub-task review commands, single-command turns and `/` turns carry `None`; a value already set is kept. Execution is sequential, so the number is read from the turn frame with no shared "current" marker, and it survives a review reply turn, a session save and restore and a resume after `ask_user`. A sub-task that itself covers several items is one part. Nothing reads the field yet: the answer text, its headings, the composer and the chat page are unchanged. A `sub_tasks` list on the turn (index, title) was left as a design note.

- **The chat page keeps no domain vocabulary, no currency symbol (fix-2nsr, `254-chat-results.js`).** (1) The framework-command name list stays (a review checked it): the schema listing omits the framework's commands but also the internal metadata-extraction commands and child-workflow commands, whose outputs are real, and no field of a recorded output marks a command as the framework's, so absence from the listing cannot mean "framework". An additive marker (for example `framework: true` on the recorded command output) would let the page drop the list. (2) Badge tones use only a generic vocabulary: good is success, successful, ok, done, active, enabled, passed, approved, complete, completed; warning is warning, pending, waiting, in progress; bad is error, failed, denied, blocked, expired, rejected; every other value is neutral. Removed: delivered, paid, processing, overdue, cancelled, canceled. In the bundled retail workflow `delivered` and `cancelled` order statuses now show a neutral badge (`pending` keeps its warning tone). (3) `format: currency` formats the number with the browser's locale, grouping and two decimals, and no symbol (it was a hard-coded `$`); the bundled examples declare no currency format, so they are unchanged. A currency code on the hint would let the page show a symbol.

- **The answer-card composer, round 4 (fix-weih.25, `fastworkflow/run_chatbot/composer.py`): false or misleading statements are repaired out, never rewritten.** Each check removes a sentence, label or title and writes nothing in its place; none decides layout or wording for the model. (C1) The state-word rule of round 3 now also covers stat labels and block titles: a label or title carrying open, closed, active, pending, failed, new, critical, high, overdue, unresolved, expired or resolved is kept only when the bound field's key, title or description (or the command or context name), or the answer's words beside that same value, carry the word (a table title also when its rows do); otherwise the code-written label replaces the label (`stat_label_unsupported`) or the title is dropped (`title_unsupported`). (C2) A lead, verdict, heading or block title that claims completeness (all, every, each, entire, complete, full, in full, with a word such as listed, shown, below, table) about a table the page caps (`TABLE_ROWS_SHOWN`, 8 rows, mirrored by the page's `TM_CARD_ROWS_SHOWN` and pinned by a test) or about data that says more exist (a `total` above the rows, a not-shown or remaining count above zero) loses that sentence (`completeness_unsupported`); a sentence that says it is partial (first, only, of, page...) and a table whose rows are all the rows are left alone. (C3) A lead or verdict sentence that points at content ("listed below", "shown below", "as follows", "see the table", "are listed") in a section that ends with no block, or a lead on a card with no block, is dropped (`dangling_reference`); a section left with neither verdict nor block is dropped as `empty_section`. (C4) A block ref that is the digest's hint pasted whole (`r14 fields=[labels]`, `table ref=r14 fields=[a,b]`, `record ref=r2 fields=[notes]`) is read back into its ref and fields and counted as `repaired=N`; a hint that does not parse cleanly is dropped as before. The digest's `show` entry is now a list of ready blocks in the output schema's names (`[{"kind":"table","ref":"r14","fields":["a","b"]}]`) instead of one string, and the instructions say to use the result's `show` entry as the block. (C5) A lead, verdict, heading or title using the composer's own words (digest, payload, schema, ref, a result id such as `r12`, primary or supporting result, stats or table block) that the answer, the message and the data do not themselves use is dropped (`internal_wording`); the instructions and field descriptions no longer say "digest" (the wire format is unchanged), and the worked example no longer teaches "every one of them is listed below". (C6) An evaluative adjective (high, low, critical, severe, elevated, moderate...) within three words before risk, level, score, severity, priority, rating, exposure or impact is dropped with its sentence (`judgement_unsupported`) when no text of the turn (answer, message, data, schema titles and descriptions) uses the adjective at all. (C7) A stat label with a word the field does not carry, that the answer does not put beside this value, and that it puts beside another number ("intrinsic score" over the aggregate score's field) is replaced like any unsupported label. The four new codes are not correctable (no second model call). Known limit: a number in prose that shares a modifier word with another stated number ("four intrinsic defects" where the answer gives 4 to "intrinsic risk level") is still kept.

- **The answer-card and question-form composer lives in `fastworkflow/run_chatbot/composer.py` (fix-2nsr).** It moved out of the core package (it was never released as `fastworkflow.generative_ui`); no behaviour change. `run_fastapi_mcp` imports it for `POST /compose_answer_card` and `POST /compose_question_form`; `fastworkflow.run_chatbot` and `run_chatbot.server` do not import it.

- **The answer-card composer stops dropping true statements and scales with the request (fix-weih.25, owner-approved model comparison).** Six generic changes in `fastworkflow/run_chatbot/composer.py` and `258-chat-card.js`. (R1) A number in a lead or verdict is kept when the answer or the user message states it (digits or the number words one to twenty, the tens and `thirty-two`; "four" is 4) and no OTHER number owns the same noun there, so "167 people" stays over an answer's "167 holders" and "four level-4 defects" stays (a hyphenated token such as `level-4` is a label, not a quantity; a written "one thousand fifteen" is not checked); it is still dropped when the answer gives the noun a different number ("32 findings" over "4 findings", or a swapped noun) or states the number nowhere (reason codes unchanged). (R2) `title_unsupported` drops a title only when it misleads: a title that shares no word with the data is kept unless more than half of its words name another result, command or unshown field of the turn; the strict test stays for a stat block whose label code replaced and for a title holding a digit or a qualifier (`not`, `other`, `hidden`...). (R3) The correction pass now triggers only on a lost section, a lost table, record or stats block, or a lost lead (`CORRECTABLE_DROPS`); a dropped title, verdict, quote or a relabelled stat is only a hint to a pass that runs anyway (`CORRECTION_HINT_DROPS`). (R4) The section cap is the number of `### N.` sub-tasks of the answer clamped to 5..8 (`section_cap`; the card block cap is 10, or 2 per section up to 16), the instructions and the `sections` field description state it, and over the cap sections that show a result no earlier section shows are verified first, the cut ones are the repeats; the page mirrors the ceilings (8 sections, 16 blocks). (R5) A footer line names a group by its command and the record it ran for (the result's context, as the results panel shows it; `global` is no label). (R6) Every result line of the digest carries a `label` (context and the first scalar inputs, at most 80 characters, never a hidden field's key or value) so two results of one command can be told apart; a block bound to a sibling result of the same command whose label the section does not name, when the section names exactly the other sibling, is dropped as `sibling_mismatch` (correctable only when it was the section's only block).

- **The answer-card composer, round 3 (fix-weih.25, `fastworkflow/run_chatbot/composer.py`): reasoning models, repaired refs, merged sections, a clearer digest and one example.** (T1) A model that thinks (`lm.supports_reasoning`) is asked not to (`thinking={"type": "disabled"}` when it takes `thinking` and `reasoning_effort`, else the lowest `reasoning_effort` the LiteLLM model map lists) and gets `REASONING_HEADROOM_TOKENS` (3000) more completion tokens, never past its `max_output_tokens`; a temperature of 0 is sent only when the model map and parameter list allow it (no refused call to learn it); a refused reasoning switch is retried once without it and remembered. A cut-off answer (finish reason `length`, completion tokens at the limit, or JSON cut mid-string) sets `truncated` on the diagnostics and the INFO line and earns one second call with `TRUNCATION_RETRY_TOKENS` more room when the model has it and time allows; never a third call. (T2) A ref the model wrote as an index or as the digest's own nesting (`r1.labels.0`, `r2.page.sample.0`, `r2.sample`) is mapped to the list or page it meant when that is unambiguous, a `record` over a list or over two or more page columns becomes the table, and a stat over a list becomes the count only when its label says count, number or total; counted as `repaired=N`, never a drop or a reason to retry. (T3) A section over the cap, or made only of tables and records, about the result an earlier section shows is merged into it instead of dropped (`merged=N`). (T4) The digest collapses supporting results first and primary results last (a collapsed primary line keeps its label, `show` line, first rows and one or two main values); a list result carries `show: table ref=r2 fields=[a,b]` in the syntax the validator accepts, and the nested `page.sample` record is flat `rows` and `first_rows`. (T5) The instructions say a list is a table by ref, a heading states the finding, a verdict is one full sentence, every numbered part is covered or merged, and carry one worked library example whose ids (`r901`, `r902`) cannot occur; a block that points at them is dropped as `example_copied`. (T6) A state word attached to a counted noun (open, closed, active, pending, failed, new, critical, high, overdue, unresolved, expired, resolved) keeps the number only when the answer or a field's key or title pairs that number with the same word ("five open findings" over 5 findings and 2 open is dropped). (T7) A stat label or title made of the words the answer puts right after that same value ("32 rights" on the field that holds 32) is supported, unless the answer also gives the value a name of the field's own (then the field's title is shown).

- **The answer-card composer repairs six habits of small models that a live check found (fix-weih.25).** (1) A `sections` value nested one list level too deep (`[[{section}, {section}], ...]`, with stray `''` or `[['']]` elements) is flattened by exactly one level before validation; stray empty elements are ignored, a non-dict left after flattening is still a `section_not_a_dict` drop, and the repair is counted as `unnested=N` on the composer log line (`ComposeDiagnostics.sections_unnested`), not as a drop, so it never starts the correction pass. (2) A stat label that shares a word with its field but reverses or drops a qualifier of it (not, no, non, without, excluding, missing, remaining, other, hidden) is `stat_label_unsupported`: "Shown" over a field titled "Holders not shown" gets the code-written label; a plain shortening ("Holders") still passes. (3) A number in a lead or verdict that is the length of a list or page in a result ("60 shown") is anchored when the sentence names a word of that result's field keys, titles or descriptions; an integer field's value anchors the word written next to it; a number found nowhere in the data is still dropped. (4) A stats block whose label the code had to write must have every content word of its title supported by the data (same qualifier test), else the title is dropped (`title_unsupported`). (5) A record block on the chat page shows a list-valued field as its first five items and "+N more", or as a count of items for a list of objects, never as raw JSON. (6) A quote block that holds an identifier (a long hex, UUID or prefixed random key, or the value of a field the schema marks `hidden`) is dropped with the new reason code `quote_identifier` (not correctable: it does not start a second model call).

- **A `ui.table` option declares which list fields of an output are the columns of one table (fix-weih.23).** The chat results view tables several list fields only for a page (an int `total` and lists of one length), which loses the table of an output that is two parallel lists with no total, and of an output with two groups of parallel lists of different lengths. Equal length alone cannot tell parallel lists from independent ones, so the chat never infers columns: an author writes `json_schema_extra={"ui": {"table": "<group>"}}` on each column of a `Signature.Output` (a short identifier, columns in field order). Load check (reported like the other `ui` problems by `run`, `train`, the server and `command preview --check`): a list of `str`, `int`, `float`, `bool` or `Literal` values (`Optional` allowed, lists of objects refused), not with `hero`, a group of at least two fields and at least two not `hidden` (a `hidden` member still counts for alignment and is not drawn). At render time declared groups win over the page rule; a group tables only when every member is present with one length of at least 1, otherwise its lists render as bullets, never trimmed or padded; lists outside any group follow the page rule among themselves. An output with no declaration renders as before. The library example's `library_hours` declares its `branches` and `hours`.

- **BREAKING: `--chat_approval_surface` now defaults to `host` (fix-rkr1, step 2).** `POST /invoke_agent_stream`, `POST /invoke_assistant` and so the MCP `invoke_agent` and `invoke_assistant` tools now apply the same strict approval rule as `/invoke_agent`: an approval-gated command needs a signature-checked JWT with a `user_id` (`--expect_encrypted_jwt`), the approval token is delivered in the response and must come back as `approval_token`. On a server without signed JWTs these commands are refused instead of asked, a plain `yes` on the stream endpoint no longer approves, and an unattended HTTP run on an unsigned server gets the refusal instead of a queued record. Migration: pass `--chat_approval_surface channel` to keep the old behaviour; use signed JWTs for approvals over HTTP/MCP. `fastworkflow run_chatbot` already starts its loopback server with `channel`, so the chat is unchanged. The default changed in the server option, the `fastworkflow run_fastapi_mcp` wrapper, and the in-process default used when the app is built without `main()`. Also fixed: a duplicate request that rejoined a running `/invoke_agent`, `/invoke_assistant` or `/perform_action` turn (after a 202) could replace the approval token's delivery with an empty one, so no response carried the token; the executing turn now hands it to the execution.

- **A head with no foreign command gets a "none of these" class from a built-in list of vague replies (fix-1hs8).** A single-context workflow with no core commands (the built-in plan review-reply head) had no wildcard class, so a vague reply such as "hmm" or "it depends" was routed confidently to the nearest command and the review reader acted on it (accepted or declined). Such a head is now seeded with `BUILT_IN_VAGUE_REPLIES` (nine domain-neutral vague replies, used as written, repeated `BUILT_IN_VAGUE_WEIGHT` = 4 times; recorded under the source `built_in/vague_reply` in its not-here samples, signature and fingerprints, so editing the list retrains the head). Heads that already have foreign seeds are byte-identical, and the internal CME still has no class. The per-context held-out report records `wildcard_seeded_from_built_in_vague_replies` and the weight; the "at floor without a wildcard class" warning no longer applies to such a head. Two runtime fixes: a wildcard answer flagged routed with no command name is treated as unrouted (the reply "nope" raised `ValueError`), and the plan metadata extraction workflow's review record is now its root (a wildcard answer made the CME walk to a parent and raised `AttributeError`). Existing plan heads need a retrain to get the class.

- **The train log's reason for a context with no wildcard class names the usual cause (fix-1hs8).** It used to say only "the internal CME has no wildcard class" for any context without foreign commands; it now also says such a context has no foreign commands to supply "not here" rows. Training is unchanged.

### Added

- **A '/' parameter round keeps its deterministic routing when it is parked or rebuilt from saved state** (fix-icce). The serialized session state and the parked pending snapshot now carry `assistant_command`, the flag a failed '/' command sets, and restore it with the round, so a bare reply (`abort`, a value) after returning to the conversation or after a restart stays off the agent in an agent session. The flag never leaks into the conversation that parked it, and state saved before this change (no key) loads exactly as before. Test: `tests/test_slash_round_routing_survives_restore.py`.
- **`--chat_approval_surface {channel,host}` on `run_fastapi_mcp` chooses the approval surface of the stream and assistant endpoints** (fix-rkr1, step 1). `POST /invoke_agent_stream` (the MCP `invoke_agent` tool) and `POST /invoke_assistant` passed no approval surface, so they fell back to the channel surface (a plain `yes` approves, no token), while `/invoke_agent` and `/perform_action` are always the host surface (signed JWT with a `user_id`, a token, refused otherwise). **The default is `channel` and nothing changes at the default**: those two endpoints pass exactly what they passed before. `host` is the documented intent for a standalone server: the two endpoints then apply the `/invoke_agent` rule, deliver the approval token in the stream's `output` frame (`data.approval`) or the `/invoke_assistant` body (live only, never in a `TurnOutput`, a stored record, an observability row or `GET /turns`), and read `approval_token` from the request. `/invoke_agent` and `/perform_action` are never loosened by it. One helper, `run_fastapi_mcp.utils.approval_surface_for`, now builds the surface for all four endpoints. `fastworkflow run_chatbot` starts its loopback server with `--chat_approval_surface channel` explicitly, so the chat does not change when the default later moves to `host`. The chat page sends an `approval_token` back on the reply that answers an approval prompt when one was delivered, and never renders, logs or persists it. Tests: `tests/test_approval_endpoint_surfaces.py` (the endpoint x JWT mode x option truth table) and `tests/chatbot_approval_card_dom.cjs`.
- **The answer-card composer is diagnosable from the server log** (fix-weih.25, `ComposeDiagnostics` in `run_chatbot/composer.py`). The `compose answer_card:` INFO line now also carries `digest_chars`, `collapsed`, `sections=kept/proposed`, `blocks=kept/proposed`, `lead=kept|dropped|none` and `drops=<reason>:<count>,...` (counts and stable reason codes only, never text). At `LOG_LEVEL=DEBUG` the raw model `lead` and `sections` (first 4000 characters) and each drop's reason with the offending ref or first 80 characters are logged too. The response to the page is unchanged.
- **A composed answer card no longer attaches a label to data that does not match it** (fix-weih.25, `run_chatbot/composer.py`). A stat label is kept only when it shares a content word (case-insensitive, plural/singular, no stop words or generic words such as total, count, list, items) with the field's key, schema title or description, the command name or the result's context; otherwise code writes it: the field's schema title when specific, else `<Command>: <Field>` (`List Orders: Total`). A table, record or stats title that the data does not support is dropped. Both are counted in `drops=` as `stat_label_unsupported` and `title_unsupported`; the `ComposeAnswerCard` instruction now says a stat label must name what its ref holds.
- **A composed answer card no longer lets a number in prose attach to the wrong thing** (fix-weih.25, `run_chatbot/composer.py`). A quantity in the `lead` or a section `verdict` is kept only when the answer or the user message states the same number with a content word that the number owns in the answer and in the model's sentence too (a word belongs to the nearest number within 3 words, a tie going to the number before it, and clauses end at `. ; | ,` and line breaks, so `4 control findings and 32 rights` does not anchor `32 findings`) (`4 findings were proposed` is anchored by `4 control findings` or `findings: 4`, not by `32 rights` or by a total that exists only in the data). A number that is part of a name copied whole from the answer, message or data (`Administrator 1`), an ID (`#A1`, `user_88`, `3rd`) and a date copied whole stay allowed; written numbers are not read. A dropped verdict keeps its section's heading and blocks; a dropped lead leaves the existing lead-less card rules. Counted in `drops=` as `verdict_number_unanchored` and `lead_number_unanchored`; the `ComposeAnswerCard` instruction now says to state outcomes in words and put counts and amounts in stats blocks.
- **A composed answer card gets one correction pass when validation dropped something a second look can fix** (fix-weih.27, `run_chatbot/composer.py`). After the first pass, if the tally holds a reason in `CORRECTABLE_DROPS` (unresolved refs, not a table/record, unsupported labels and titles, unanchored or ungrounded lead/verdict/quote, empty or unparseable sections; never caps, duplicates or a failed call) and the first pass took at most 17.5 s, the model is called once more with a `corrections` input (at most 800 characters of plain facts built from the recorded drops: `ref r1.owner does not exist; r1 has fields: ...`). The second answer is validated with a fresh tally and kept only if strictly better by (sections kept, blocks kept, lead kept, fewer correctable drops); a failed second call is ignored; never a third call. The first call's prompt is unchanged (the second uses a separate signature). The INFO line gains `retry=none|used|kept_first|failed|skipped_slow` and, after a retry, `drops2=`, `sections2=` and `blocks2=`.
- **Short sub-task headings** (fix-weih.26, `_heading_title` in `workflow_execution_context.py`). A multi-part answer's
  `### N.` heading is the sub-task's first clause (at most 80 characters, cut at a word with an ellipsis) instead of the
  whole sentence; a short text is unchanged. No model call; the sub-task still runs with its full text.

- **The live panel shows the running stage and the elapsed time** (fix-kq49, `fastworkflow/turn_progress.py`, part `261`).
  A turn that carries a multi-part request now announces the start of each model-backed stage (split, referents, match,
  draft, review, with "i of n" for the per-sub-task ones) as a `progress` frame on `/invoke_agent_stream`, and the chat
  shows the stage and a timer that ticks each second from the send. No added model call; a payload is a stage key, a
  generic label and counts. Additive: a client that does not know the `progress` frame ignores it, the polling and
  non-stream endpoints drop it, and the CLI spinner shows the label. `run_process_message_with_trace_stream` takes an
  optional `on_progress`.
- **`run_chatbot` draws a command's result as a card, with no model call and no author hint** (fix-weih.3, fix-weih.4,
  `static/src/252-chat-schemas.js`, `254-chat-results.js`). A command's `command_response.output` and `GET /command_schemas`
  give a stat strip for up to four short scalar fields, tables for lists of records and for same-length arrays, a badge for
  a `status` or `state` string, labels from `Field(title=...)` (else the field name made readable, acronyms kept), JSON
  strings and one-key wrappers decoded (up to 5 levels), a result that a later command reads through `from_command_output`
  folded under "Supporting lookups". The whole answer stays in the bubble; the results sit in a panel to its right (below it on a
  narrow window) behind a "Show results (N)" link under the answer, closed by default (fix-weih.24). The schema listing is cached per
  connection.

- **`ui` hints on `Output` and `Input` fields** (fix-weih.14, `field_options.UiOptions`, `check_ui_option`).
  `json_schema_extra={"ui": {...}}` or `FieldOptions(ui=UiOptions(...))`: `hidden`, `hero` and `format`
  (`currency`, `percent`, `code`, `badge`) on a `Signature.Output` field, `widget` (`textarea` on a `str`, `radio` on a
  `Literal`) on a `Signature.Input` field. `UiOptions` is exported from `fastworkflow`. A hint
  is presentation only; a wrong one is a load error on an `Input`, and a field-source error (read by `fastworkflow command
  preview --check`) on an `Output`.

- **Waiting turns say what they wait for** (fix-weih.7, `WorkflowExecutionContext._describe_pending_prompt`). The last entry of
  a waiting turn's `command_outputs` carries `artifacts.question_kind` (`agent`, `parameter`, `approval`, `review`,
  `unknown`) and, for three kinds, a payload: `approval` (`command`, `parameters`, `origin`, `irreversible`, `can_always`),
  `review` (`kind`, `title`, `revision`, `items`, `changes_data`) and `parameter_request` (`command`, `missing`, `invalid`,
  `values`). A user-typed `/` approval has `status` `"completed"` and `artifacts.awaiting_user` true; both shapes are tagged.
  No field of `TurnOutput`, the span contract or the store schema changed.

- **A failed `/` command carries `parameter_request` or `intent_choices`** (fix-weih.2). In assistant mode only, a parameter
  failure that names fields adds `artifacts.parameter_request`, and an ambiguous command name adds `artifacts.intent_choices`
  (the qualified candidates). The text of the messages is unchanged and the agent never sees either key.

- **`run_chatbot` forms for every question it asks** (fix-weih.5, fix-weih.11, fix-weih.12, fix-weih.13, parts `256` to `262`).
  A `/` command's missing or rejected parameters become a form (**Run** sends `/command name=value ...`), an ambiguous `/`
  command becomes buttons, an agent's refused command input becomes a form of the asked fields (sends
  `<field name>: <value>` lines), an approval becomes an Approve / Always allow / Decline card (sends exactly `yes`, `always`,
  `no`), and a sub-task or plan review becomes an editable form (sends `yes`, `no` or edits in the `review_engine.parse_edits`
  grammar). None calls a model. The server's text stays under **Details**. Limits: a password field's value on a `/` form
  is sent as chat text and recorded in the transcript, and the review form refuses edits the server grammar would
  misread. The chat's artifacts link no longer lists the prompt keys.

- **`POST /compose_answer_card` and `POST /compose_question_form`, and `run_chatbot`'s "Rich answers"** (fix-weih.8, fix-weih.9,
  fix-weih.10, fix-weih.11, `fastworkflow/run_chatbot/composer.py`). A small model on `LLM_RESPONSE_GEN` writes a short lead and
  chooses blocks for a non-`/` turn with more than one primary result or an answer over 400 characters (the chat requests it
  by itself once per eligible turn, shows the whole plain answer and a "Composing answer..." line meanwhile, caches the card by
  turn, and for a reopened conversation asks only for turns whose record is loaded; fix-weih.24), and turns an agent's
  `ask_user` question into a form. The model only chooses: blocks are bound to the turn's data by reference, a lead with a
  number or ID not in the data is dropped, a quote must be in the answer, and a form option must be a value or dict key in the
  results or appear in the question. The form is built by tuned instructions (a `known_values` input, yes/no questions as one
  boolean, a list in the results as options) and guards that drop a field restating result data, require one field only on a
  one-field form, and, last, a precision gate: a form with no pick of two or more options, boolean or date is not shown. The
  card repairs a record or table pointed at one value (a stat bound to it) and a list-index path (a table over that list), shows
  all columns of a table that names fewer than two, builds a combined table only from a page as the server defines it
  (`output_page`: an integer `total` and lists of one length), and is not shown when it is only a lead restating the answer.
  Both endpoints answer `200` with the value, or `null` and `reason` (`no_model`, `failed`, `timeout`, or `not_needed` when the
  composer chose the plain view; the client treats it like any null); `422` over 60 results (was 20) or 20000 characters; neither is an MCP tool. The **Rich answers** checkbox
  (on by default) turns the composed card and form off; the deterministic card and forms do not depend on it. Counting
  the questions asked per logical turn: the query in the README ("Counting clarification rounds").

- **The composed answer card is summarized, complete and organized** (fix-weih.25, steps 1 and 2). The compose request takes
  up to 60 results (was 20) and each carries `descriptions`, `hints` (a `hidden` key never reaches the model) and `supporting`;
  the model is shown a 9000-character digest (was 6000) that puts primary results first, shares the budget fairly between
  commands, writes a page as one line of column keys with 3 sample rows and "60 of 167", collapses a group over its share to
  one line, and names what is left as `also: <command> xN`. The answer's `### N.` headings are sent as `sub_tasks`. The model
  now writes `lead` and `sections` (`{heading, verdict, blocks}`; at most 5 sections, 4 blocks each, 10 in all); heading and
  verdict go through the same number-and-ID grounding as the lead, a section needs a verdict or a surviving block, and a
  heading that is dropped becomes the matching sub-task title or the command's name. The response is `{v: 2, lead, sections,
  blocks}` where `blocks` repeats the sections' blocks flat, so an older page still works, and a page without `sections` in
  the reply draws the flat card as before. A card table shows 8 rows and then "+M more - open in results"; the card ends with
  one page-written line per primary result group that no block shows (a button that opens the results panel). The model
  output field `blocks` is replaced by `sections` (a model that wrote flat blocks is no longer read). Timeouts: page 25 s
  to 35 s, server compose 30 s to 40 s (shared with the question form); `max_tokens` 1024 to 1800 for the card.

### Changed
- **Assistant mode binds `name=value` in code** (fix-weih.1, `ParameterExtraction._extract_impl`). `/add_two_numbers first_num=2
  second_num=3` is now parsed by code before any model, in a `/` command as it already was in agent mode: one LLM call
  fewer, and a `/` message that happens to have that shape is no longer read by the model. XML and positional forms still
  go to the model in assistant mode. The one existing test that pinned the old behaviour,
  `test_assistant_mode_does_not_parse_in_code`, was replaced by `test_assistant_mode_parses_only_key_value_in_code`.

- **A leading `/` is stripped before the exact command-name match** (fix-weih.2, `CommandNamePrediction`). A first message
  `/what_can_i_do` now exact-matches a core command instead of going to the fuzzy and classifier layers, and `/<command>`
  for a command owned by another context returns the same routing hint as the bare name.

- **`LLM_RESPONSE_GEN` is an active model role** (fix-weih.8, `observability.provenance.LLM_ROLE_VARS`). It was recorded but
  read by nothing. `run_chatbot/composer.py` now reads it (key `LITELLM_API_KEY_RESPONSE_GEN`), it is no longer in
  `ORPHAN_ROLE_VARS`, and `config_hash` in model provenance includes the role, so a hash stored before this release will
  differ from the same configuration's hash now. The shipped `fastworkflow.env` sets it to `mistral/mistral-small-latest` (the repo's `env/.env` uses `bedrock/nvidia.nemotron-nano-3-30b`, which needs no `LITELLM_API_KEY_*` entry); the code has no fallback, so unset it turns the composed card and form off.

- **"Rich answers" sends command outputs to `LLM_RESPONSE_GEN`** (fix-weih.10). With the switch on and the variable set (the shipped template sets it), a
  composed card sends the user's message, the answer and each result's command, parameters and output to that model. This
  includes a long (over 400 characters) non-`/` answer in an assistant-mode session, whose command outputs no model had
  seen before. The model is called automatically, once, on an eligible turn (fix-weih.24); a `/` turn
  never composes. Uncheck **Rich answers** to keep the plain answer and send nothing.

- **The final answer of a turn no longer carries an answered prompt's description keys** (fix-weih.7,
  `_without_prompt_description`). `question_kind`, `approval`, `review` and `parameter_request` on an answered `ask_user`
  entry are not merged into the turn's final artifacts; any other artifact still is. The entry keeps `question_kind`.

### Fixed
- **An agent's command text escaped once too often is read as meant (bd fix-1x9s).** A call such as `find_member name=\"Ann Lee\"` (every quote escaped, seen when DSPy retries in JSON mode) bound `Ann Lee\` (the key=value reader kept the escaped quotes and the guard of a `record_named_in_command_text` field then completed the value against the still-escaped text). Where the agent's text arrives (`execute_workflow_query`) one escape layer is now undone when every quote in it is escaped (`rules.without_extra_escape_layer`: a backslash before a quote or a backslash is dropped, any other backslash stays; a text with any unescaped quote is unchanged), so the readers and the guards read one text. A step code writes now quotes a text value `None` or `null` (`finish_check.quote_step_value`), which the key=value reader took as no value when unquoted.
- **An approved command the agent calls again with the same values in the same turn is neither asked again nor run again (bd fix-75nj).** Each such call asked the approval question again and each yes ran the command again (one write was measured running five times in a turn), and with a standing grant the repeats ran silently. The approval gate now answers an agent's call of a binding that already ran successfully after approval in the logical turn (same command, same validated values, same record, same person) with what it returned (`MSG_ALREADY_RAN`, artifact `already_ran`); other values, a declined or failed approval, a new turn, a person's own call and a client's MCP call are asked as before. The run a yes starts now gets the bookkeeping of any agent command run (the `run_observation` handle line, the action-log record, `policy.record_command`, the repeat guard's memory) and its own `fw.command` span (`resolved_by` `approval`; span contract 68, `fw.command` v7); the step that waited runs the end-of-step hook; and an approval reply no longer restarts the agent's step budget, so `max_iters` still ends a run that keeps calling approved commands.
- **A write the agent makes that nobody confirmed is asked at call time, and a write runs once per turn for the agent (bd fix-71h4).** Inside a part bound to a command, an agent's call of a command that changes data (`@writes`) ran with no question: after the user said yes to the review's values and code's dispatch failed or was refused, the agent could run the command again with values nobody was shown (with `FW_DRAFT_ARGUMENTS=off` code never ran it, so the agent's values always ran), and a write of another command the agent called on its own (a part bound to `open_book` that ran `report_damage`) was neither reviewed nor asked. Under the enforcing gate, on a turn somebody can answer, such a call is now asked through the approval card naming the command and its values, as an ad hoc part's write already was (`approval_binding.unconfirmed_write`, which replaces `ad_hoc_write`), unless it is the part's own bound command with the values the review showed and the user accepted (`review_proposals.runs_as_shown`: validated values compared, a validator's rewrite of a shown value counting as that value); a part nobody reviewed is held to the values the gate settled. Code's own dispatch of a bound part, a person's own call, a command with an approval mark (its own rule), a composite's siblings, unattended turns (they run as drafted) and the `shadow` and `off` gate modes are unchanged, and the happy path asks nothing new. The per-turn "already ran" answer of bd fix-75nj now covers every agent call of a command that changes data, not only approved ones: a second call with the same validated values (however it is typed) after a successful run in the same logical turn is neither asked nor run, code's own dispatch of a bound part counting as a run; `MSG_ALREADY_RAN` no longer says "after approval"; `note_granted_run` is `note_agent_run` and `ReviewStore.granted_call` is `run_to_note`. A bound part's binding record still carries `agent_ran` when the agent's run waited for the yes. No span key or value changed.
- **The parameter extractor reads each answered field by its key (bd fix-sem2).** A field named like a member of a DSPy prediction (`items`, `keys`, `values`, `get`, `copy`, `labels`, `inputs` ...) no longer reads as the bound method, so the review's `drop` command gets the steps the model named, not the text `<bound method Example.items ...>` (`dspy_utils.output_field`).
- **The large tier's ambiguity threshold no longer drops to the 0.5 floor when the model makes few or no test
  errors (fix-1hs8, `fastworkflow/model_pipeline_training.py`).** It was the mean confidence of the large model's
  misclassified test rows, so a better in-distribution fit gave a looser threshold. With fewer than 5 misclassified
  rows it is now the 10th percentile of the correct rows' confidences (clamped to [0.5, 0.99]); with 5 or more it is
  the failed mean as before. `analyze_model_confidence` adds `count` and `low_quantile`, and
  `heldout_evaluation.json` records `large_ambiguity` (failed rows, rule, threshold, wildcard presence) per context.
  `write_ambiguity_thresholds` takes an optional `has_wildcard_class`; `False` with a large threshold exactly at
  the floor logs one WARNING naming the context (the thresholds are still written, because raising would abort
  training for every later context). `train()` passes it (the head has an escalation class) and the per-context
  `large_ambiguity` record gains `at_floor_without_wildcard`. The warning is meant to become an error once a retrain
  shows the built-in heads do not trip it. Retrain to pick up the new thresholds.

- **Typed review edits are no longer silently lost or misread** (fix-2vyv). Several `change N: name=...` edits of one
  step are merged by applying them in order over the step's inputs; when the merge cannot be written back as one text
  without losing a part, the edits are now applied as written instead. Before, `change 1: inputs=check=strict; change 1:
  member=Zed` applied `member` and dropped the `check` edit (a goal, outcome, means, check or desired_outcome input, a
  cleared input, or a quoted value that split again were all lost), and `change 9: a=1; change 9: b=2` raised
  `IndexError` instead of saying there are only N steps. A reply that holds a `change N:`, `drop N` or `add after N`
  clause is no longer an acceptance: `change 1: goal=Run it as shown` sets that goal (before, the phrase accepted the
  plan and the edit was dropped), and `change 1: goal=X; run it as shown` is asked again instead of accepting and
  dropping the edit. A quoted `"none"` or `"null"` is refused with a message (before, it cleared the input; unquoted
  `none` still clears), `change 1: goal=none` says why it is refused, and a quoted value that holds its own quote mark
  and a `, name=` separator (`book='it's "a", b: 2'`) is refused with a message (before, it split into a stray input).
  The chat review form now composes the cases the server reads exactly (an input named check, goal, outcome, means or
  desired_outcome beside another input edit, a quoted value beside another input edit, accept-sounding wording in a
  value). A plain `yes` or `run it as shown` is accepted as before. Limits: the literal words none and null cannot be
  set as an input value from typed text, and an unquoted `, name=` still starts another input.
- **A packed `inputs=` edit no longer drops an input named like a step field** (fix-j6xa). `change 1: inputs=member=Z,
  check=x` applied `member` and silently dropped `check` (also `goal`, `outcome`, `means`); it is now refused, naming the
  part and saying how to write it (`change 1: inputs=check=x`, one input per edit, or `change 1: check=x` for the step's
  field). The path that turns a model's reading of a plain-language reply into edits merged several one-input edits of a
  step into one text and lost the part named like a field; it now keeps those edits as written. A packed part in a
  model's reading is still dropped as before: the model echoes a shown step's means and outcome into its inputs text, and
  dropping that echo keeps the reading correct. Every other reading is unchanged.
- **`fastworkflow run_fastapi_mcp` forwards `--expect_encrypted_jwt`, `--cors_loopback_only` and `--enable_admin_endpoints`** (fix-qavj). The wrapper had no such arguments, so the signed-token setting and the other two server options were reachable only through `python -m fastworkflow.run_fastapi_mcp`. Each is a flag with the server's own default (off) and is appended to the server command line only when given, so leaving it out is exactly the server's default. The server reads none of the three from an environment file, so there is no env value for the flag to override. `tests/test_cli_run_fastapi_mcp_forwarding.py` also compares the two parsers, so a public server option the wrapper cannot take fails a test.
- **The chat `/` parameter form no longer collects a password parameter** (fix-weih.16). A `string` parameter with
  `format: password` or `writeOnly` (what a pydantic `SecretStr` gives) used to get a masked input, but **Run** sent
  `/command name=value` as ordinary chat text, so the secret was echoed in the user bubble and recorded in the
  transcript and the observability store. The form now shows a labelled notice row in place of the input ("Not
  collected here: ... Supply it another way, or type the command yourself if you accept that."). **Run** and **Edit as
  text** leave the parameter out; when it is required, **Run** is disabled and a status line names the parameter.
  The question form and the approval card already refused or masked it, and now share the one detector
  (`tmIsSecretProperty`).
- **A `/` command held for approval no longer leaves later messages on the deterministic path** (fix-weih.15). A user-typed
  `/` command that waited for approval left the session in assistant mode, so the next agent message was routed as if it
  were a `/` command.

## 4.0.0 — unified command architecture

### Upgrading to the design idioms (BREAKING: every old spelling fails the load)

Every BREAKING item below gives the old form and the new one. Each old form fails the load, or the call, with a
message that names the replacement. Nothing is kept for compatibility. The release is 4.0.0 (see "Version").

1. **BREAKING: field options are keys of `json_schema_extra`, one per behaviour (spec 2).** Plain pydantic
   `Field(..., json_schema_extra={...})`; there are no helper functions. Optional TypedDicts (`FieldOptions`,
   `CopiedOptions`, `RecordNamedOptions`, `ConfirmsOptions`) give IDE completion and are exported from `fastworkflow`
   and `fastworkflow.planning`. The keys are named "command text" where they used to say "request".

   | Old (in `json_schema_extra`) | New | Notes |
   |---|---|---|
   | `{"in_request": True}` | `{"copied_from_command_text": True}` | the text must be written in the command text |
   | `{"in_request": {"ignore": [...]}}` | `{"copied_from_command_text": {"ignore": [...]}}` | `ignore` strips before the verbatim match |
   | `{"in_request": "subject"}` | `{"record_named_in_command_text": True}` | names a record already written in the command text |
   | `{"subject": True, "ignore": [...]}` | `{"record_named_in_command_text": {"ignore": [...]}}` | |
   | `{"verify": True}` on a `bool` or `Literal` | `{"classifier_confirms": True}` | |
   | `{"verify": {value: meaning}}` on a `Literal` | `{"classifier_confirms": {"meanings": {value: meaning}}}` | keys must be the enum's values |
   | `{"verify": True}` on a subject `str` | `{"record_named_in_command_text": True, "classifier_confirms": True}` | a model re-picks a record name only with `JEV_API_KEY` |
   | `{"means": {...}}` | `{"classifier_confirms": {"meanings": {...}}}` | |
   | `{"verify": "alone"}` | `{"classifier_decides": True}` | |
   | `{"positional": True}` | `{"command_text_after_command_name": True}` | at most one per `Input`; execution commands only |
   | `{"from": "cmd.field"}` / `from_("cmd.field", ...)` | `{"from_command_output": "cmd.field"}` (or a list) | `from_` is removed: importing it fails |
   | `{"strip": [...]}` with a check | `{"copied_from_command_text": {"ignore": [...]}}` | a field with no check: `strip_words(...)` in a `field_validator` |
   | `{"in_request": False}` on an execution command's `Input` (a value converted from the text, e.g. a date) | `{"converted_from_command_text": True}` | |

   Load rules: an old key fails naming the new key; an unknown key suggests the closest; a value must be `True` or a
   dict of known options (`False` is rejected); conflicting pairs fail (`copied_from_command_text` with
   `record_named_in_command_text`, `classifier_confirms` with `classifier_decides`); a wrong type fails naming the
   accepted types; a hand-written `available_from` fails.

2. **BREAKING: one validation mechanism, `@model_validator(mode="after")` on `Input` (spec 3).**
   `Signature.validate_extracted_parameters` is removed; a `Signature` that still defines it fails the load, and the
   message shows the validator form. `db_lookup` (the field key and the `Signature.db_lookup` method) stays retired.

   | Old | New |
   |---|---|
   | `@staticmethod def validate_extracted_parameters(workflow, command, input)`, `return None`; corrects by assigning `input.<field>` | `@model_validator(mode="after") def <name>(self, info)`, corrects by assigning `self.<field>` and `return self` |
   | `raise fastworkflow.Refused(message, field=...)` from the hook | the same raise, from the validator; a plain `ValueError` is a refusal with no field |
   | `workflow` argument | `info.context["workflow"]` (`None` while a planning command's template renders) |
   | `command` argument | `info.context["command"]` (the qualified name) |
   | the raw text (`command_text` parameter) | `info.context["command_text"]` (`""` while a template renders) |

   - **Upgrade step: declare the moved validator first.** The old order was option checks, then the hook (which could
     correct fields), then the `Input`'s own model validators, then roles. Pydantic runs model validators in declaration
     order, so a validator moved from the hook must be declared before the `Input`'s existing model validators. Otherwise
     an existing check sees the uncorrected value. (In one workflow, a kind-fit check refused before the kind resolver ran.)
   - `field_validator` is for one field's cleanup; `strip_words` stays public. A validator cannot replace "required" or
     `ignore`: a missing required field fails before the validators, and `ignore` strips before the verbatim match.
   - Order now: extraction, option checks, model validators (in declaration order), role checks.
   - Building an `Input` directly (`Signature.Input(...)`) without a context fails with a clear message. In tests use
     `Signature.Input.model_construct(...)` or `Input.model_validate(values, context={...})`.
   - Known false positive: the library's `note_member` refuses a note that repeats the member's own name ("Mia Chen to
     call back"). Document it or reword the note.

3. **BREAKING: command class declarations are decorators (spec 4).**

   | Old (class attribute) | New (decorator, from `fastworkflow`) |
   |---|---|
   | `approval = "mandatory"` | `@user_approval_for_execution(UserApproval.REQUIRED_ALWAYS)` |
   | `approval = "delegatable"` | `@user_approval_for_execution(UserApproval.REQUIRED_UNTIL_DELEGATED)` |
   | `writes = True` on `ResponseGenerator` | `@writes` on the execution command's `ResponseGenerator` (on a `PlanGenerator` it is a load error) |
   | `descends_to = "X"` | `@descends_to("X")` |
   | `descend_parameter = "p"` | `@descends_to("X", when_parameter="p")` |

   The old attributes fail the load naming the decorator. Hand-written private attributes fail too. `always` remains
   the reply that records the delegation for that user, workflow and command. `command_directory.json` stores
   `"required_always"` and `"required_until_delegated"` (it stored `"mandatory"` and `"delegatable"`).

4. **BREAKING: the record names (spec 5 and 6).**

   | Old | New |
   |---|---|
   | `workflow.command_context_for_response_generation` (read) | `workflow.record` (the record this command acts on) |
   | `workflow.current_command_context = x` (move) | `workflow.record = x` |
   | `workflow.root_command_context` | `workflow.root` (set once, in the startup command) |
   | `workflow.is_command_context_for_response_generation_root` | `workflow.is_record_root` |
   | `workflow.current_command_context_displayname` | `workflow.record_displayname` |
   | `command_context_object` parameter of `get_parent`, `get_displayname`, `get_state`, `get_locator` | `record` |
   | `instance_label` classmethod on a context class | a property on the record, named by `instance_label_attr` (a context that defines `instance_label` fails the load) |

   `find_by_locator(anchor, locator)` and `from_state(state, workflow, *, state_version)` are unchanged. "Context" still
   names the kind of object (the folder, `base`, `class Context`). `get_displayname` and `instance_label_attr` are kept
   side by side; see `docs/planning_command_file_layout.md`, "Naming a record".

5. **BREAKING: planning step helpers (spec 7, section 13).**

   | Old | New |
   |---|---|
   | `pick("cmd", named=n, item_uid=u)` | `run("cmd", named=n, item_uid=u)` (the command's own input name; `named` and `all_pages` are reserved input names) |
   | `full_list("cmd", ...)` | `run("cmd", ..., all_pages=True)` (reads pages until the rows reach `Output.total`, up to `CODE_MAX_PAGES` = 20) |
   | `listed(...)` | `count_and_names_read(...)` (same behaviour) |
   | `num(...)` | an inline f-string, or `count(n, noun, plural=None)`, which is placeholder-safe (use it rather than an inline `n == 1`) |
   | `from_(...)` | `json_schema_extra={"from_command_output": ...}` |

   Removed: `pick`, `full_list`, `listed`, `num`, `from_` (importing them fails, the first four naming their replacement).
   The paging parameter is `start` only. `run` takes `named=` and `all_pages=`, and a `None` value is left out.
   `when`, `do_not_run`, plain strings and `@phase(...)` are unchanged. Skip a phase with `return []`. `__phases__` is
   only for shared phases.

6. **BREAKING: "request" is "command text" in every author-visible name.** The validation context key `"request"` is
   `"command_text"`. The option keys, load errors and documentation say "command text". Text a model reads is unchanged:
   the sentences the framework appends to field descriptions, refusal messages and step wording. A validator that still
   reads `info.context["request"]` (or `.get("request")`) fails the call with `raised KeyError` and the message
   `'request' is removed from the validation context: read info.context['command_text']`.

7. **Diagnostics: SPAN_CONTRACT_VERSION 41.** The `validation_hook` record keeps its keys (`ran`, `is_valid`, `message`,
   `changed_fields`, `refused_fields`), but its facts come from the `Input`'s model validators: `changed_fields` are the
   fields a validator wrote back, and `refused_fields` the fields of a `fastworkflow.Refused` a validator raised. The
   record is always emitted when the validation step runs, with `ran=False` when the `Input` declares no validator.
   A span recorded before version 41 carries the same keys with the hook's meaning.

8. **Binding and direct construction (`fastworkflow/utils/input_validation.py`).** A `name=value` binding whose value
   fails its type or a field validator is dropped: the binding is no binding, and the LLM extracts the value instead.
   A model validator runs later, with the context. Direct construction of an `Input` without context gives a clear
   error naming the validator, not `'NoneType' object is not subscriptable`.

9. **Retired spellings name their replacement in the load error.** For example:
   `field 'who': in_request: "subject" is removed: write record_named_in_command_text: True`. Each old spelling in
   the tables above fails the load in the same way; the planning-command troubleshooting tutorial
   (`docs/tutorials/planning_commands/15-troubleshooting.md`) shows the load error for each.

**Version.** 4.0.0. The change removes the authoring spellings every workflow uses, so it is breaking for every
planning command and every command with an `Input` validator. The change-control skill reserves a major for the
breaking wire/model collapse, and its version rules predate 3.x (it still says 2.22.2). The major is the team's call
to confirm; the bump follows semver for a breaking public contract.

### Upgrading from copy edges (fact_from, "from" on a facts field) to typed facts (Phase 15)

1. **BREAKING: copy edges are retired (design 2.33, 3.12).** `fact_from` is removed from
   `fastworkflow.planning` and `fastworkflow.planning_phases`, and a `"from"` key on a facts model's
   field is no longer read. A facts field typed with anything other than a command's `Output` or
   `Input` is a load error, and copy fields fail with the message that copies are no longer read.
   `facts.fact_sources` no longer resolves copies, and `check_phase_sources`, `facts_from_runs`,
   `facts_from_archive`, `check_fact_sources`, `FactSourceError` and `AmbiguousFactSourceError` are
   removed. `from_` on a command's `Input` field (a producer edge) is unchanged.

   | Old (copy edges) | New (typed facts) |
   |---|---|
   | `class Found(BaseModel): book_uids: list[str] = fact_from("find_book.book_uids")` with `def find(self, input) -> Found` | `def find(self, input) -> FindBook.Output` (`from .find_book import Signature as FindBook`) |
   | `class Book(BaseModel): name: str = fact_from("show_book.title")` | `class Book(BaseModel): show: ShowBook.Output`, with `@property def name(self) -> str: return self.show.title` |
   | `total: int = fact_from("list_loans.total", min_length=1)` | the field typed `ListLoans.Output`, its check in a `@model_validator` or the phase method |
   | a value a copy computed by name (`count: int = Field(json_schema_extra={"from": ...})`) | a property or method of the facts model, over a field typed with the command's `Output` |

   A value a copy renamed, filtered or joined across commands is a property or method of the facts model,
   over the fields typed with the commands' `Output`s. The previews show each field's origin.

   `over=` may name a property as well as a field: `over="roster.identity_uids"` reads a property of the
   facts model an earlier phase outputs, and `over="roster.unit.identity_uids"` reads a property of a typed
   field's model (`unit`). The load checks each name as a field or a property; a property's return
   annotation types the names after it (a list's items are its element type), and a property without one
   is read at run time, unchecked past it. A name that is neither a field nor a property still fails the load.

2. **Nested lists and joined pages (Phase 15 follow-ups).** A list a nested Output of a facts model holds is
   read by the same rule, each nested model its own column scope: a nested list that drops a row fails the
   check, and a nested complete list passes. A phase's joined pages keep every key an earlier page carries,
   so a key the last page omits survives; a scalar takes the last page that gives a value.

3. **Plain names in types (Phase 15 follow-up).** Types in previews, load messages and the command-error
   text are written by plain class name (`Optional[X]` as `X | None`), with no module path or path-derived
   digest. Two copies of one workflow at two paths give the same previews.

4. **Previews: a fan-out over a property shows its later items.** A `@phase(over="unit.identity_uids")`
   whose path ends in a property over a typed field now renders the "For each later item" block, as a
   fan-out over a field does. This changes the preview text only, not the run.

### Upgrading from Phase 11 (check options, one hook, short forms, plain required fields)

Every BREAKING item below gives the old form and the new one. Each old form is a load error or a call
error that names the new form; there is no legacy support, except where an item says a form still works.

1. **BREAKING: the check options are two (fix-3rsq.two-options).** The Phase 11 options `subject`,
   `means` and `strip` are retired. Each one that is still declared fails the load, and the message
   names the new spelling. Migrate each declaration as the table says:

   | Old (Phase 11) | New | Notes |
   |---|---|---|
   | `subject: True` on a `str` | `in_request: "subject"` | same check; it implies `in_request` |
   | `means: {v: text}` on an enum, with `verify: True` | `verify: {v: text}` | the dict is the check; each key must be a value of the enum, else a load error |
   | `strip: ["group", "unit"]` on a `str`, with a check (`in_request` or `subject`) | `in_request: {"ignore": ["group", "unit"]}` (or `{"subject": True, "ignore": [...]}`) | the same cleanup, before the match, as before |
   | `strip: [...]` on a `str` with no check | `strip_words(name, ("group", "unit"))` in the field's validator or in `validate_extracted_parameters` | the field had no check, so `in_request` would add one; the cleanup is code |
   | `verify: True` on a `str` with `subject` | `verify: True` on a `str` with `in_request: "subject"` | unchanged meaning |

   - `in_request: {"ignore": [...]}` runs the cleanup that `strip` ran: before the match, on the
     extracted value. The outcomes match the old `strip` on the cases checked (required, optional and
     `subject` fields alike).
   - The rule sentences the extractor reads are the same. The previews show the new spelling: the
     column `in_request` holds `yes` or `subject`, followed by `ignore` and the words, and a `verify`
     dict's meanings are the preview's notes.
   - Each field a check was declared on needs the option now: a `str` or `int` is checked only when it
     carries `in_request` or `subject`. A field with neither is taken as the extractor gives it.

2. **BREAKING where it changes a value: Input validators write back.** A value that an `Input` validator
   returns instead of its input is written back to the arguments, for both kinds of command. Before
   this release the returned value was checked and then discarded. Inventory: no `Input` validator in
   the app, the bundled examples, the test workflows or the tests returns a different value, so none
   changes its behaviour. A validator that refuses still refuses. The Facts models of the app's
   `_phase_facts.py` are outputs, not inputs.
   A validator's wording is the hook's: a `fastworkflow.Refused` is `validate_extracted_parameters: <message>`
   (with its `field`), and an exception is `validate_extracted_parameters raised <Type>: <text>` on the planning
   path, `Exception in <command>'s validate_extracted_parameters function: <text>` on the execution path.
   A plain `ValueError` or `AssertionError` is a refusal with no field, worded the same way; any other exception
   is the call error `validate_extracted_parameters raised <Type>: <text>`.

3. **BREAKING: short forms only.** Each old form is a load or call error that names the new form.

   | Job | Old form | New form |
   |---|---|---|
   | Call a command | `def __call__(self, workflow, command)` | `def __call__(self, workflow, command, input)`; `input` is the Input, or `None` for a command with no Input |
   | Return a result | `return CommandOutput(command_response=CommandResponse(response=X))` | `return X` (a `str`), or the command's `Signature.Output` instance |
   | Return with artifacts or next actions | `return CommandOutput(command_response=CommandResponse(response=X, artifacts=...))` | `return fastworkflow.CommandResponse(response=X, artifacts=...)` |
   | Refuse a call | `return CommandOutput(command_response=CommandResponse(response=M, success=False))`, or a `CommandResponse(..., success=False)` return | `raise fastworkflow.Refused(M)` |
   | Refuse one value | `return (False, M)` from `validate_extracted_parameters`, or a `db_lookup` rejection | `raise fastworkflow.Refused(M, field="name")` (the field is reset and asked for again; `field=` takes a list too) |
   | Accept | `return (True, "")`, `return True, ""` | `return None` (or fall off the end) |
   | Generated command file | `_process_command` plus a `CommandOutput` `__call__`, and a `validate_extracted_parameters` stub | one `__call__(self, workflow, command, input) -> Signature.Output` (regenerate) |

   - `CommandOutput` is not a return value. Commands that return one fail with an error naming the
     command. A handled-but-not-successful router answer is the routing `Signature.Output` (handled and
     routed flags); the framework builds the turn's `CommandOutput` from it.
   - A call error names the command and the value it returned, for example "... returned a
     CommandResponse with success=False ..." or "must return None to accept and raise
     fastworkflow.Refused(message, field=...) to refuse; it returned tuple".
   - The bundled simple workflow template raises `Refused` for a failed create. The Phase 10 item
     "Check command return values" is superseded by this item.

4. **BREAKING: one validation hook; `db_lookup` is retired.** `validate_extracted_parameters` is the
   one hook for checks that need the workflow, the request text, several parameters together, or
   suggestions. Its return is `None` (accept). A non-None return is a `TypeError`. An exception other
   than `fastworkflow.Refused` becomes a call error that names the command, so raise `Refused` for any
   refusal the user should see. Pydantic `Input` validators are for self-contained per-value rules
   (format, range) that need no context.

   | Old | New |
   |---|---|
   | `json_schema_extra={'db_lookup': True}` on a field, or a `Signature.db_lookup` method | a lookup in `validate_extracted_parameters`: `matched, corrected, suggestions = DatabaseValidator.fuzzy_match(...)`; assign `input.<field> = corrected`, or `raise fastworkflow.Refused("... Did you mean ...?", field="<field>")` |
   | a `*_uid` field corrected from a display name | map the label back to the uid yourself: `input.user_uid = uid_of[corrected]` |

   - A lookup that matches nothing and offers no suggestion returns `None`: the value is accepted.
   - The param-extraction span no longer writes `db_lookup`. A value the hook rewrites is recorded as
     the slot binding `validation_hook`, and a refusal with `field=` is recorded as an invalid field.
     Span contract v32 (`fw.nlu.param_extraction` v8); the decision signal contract is v2. A span
     recorded before this carries `db_lookup` and no change list.
   - Planning commands follow the same hook rule. Their `__result__` forms are unchanged: a `str`, the
     `Output`, or a `CommandResponse`.
   - The bundled `messaging_app_4` example's `set_current_user` does its lookup in its hook.
   - The coding skills (`resolve-parameter-values`, `validate-command-parameters`,
     `integrate-chat-agent`) teach only these forms. Projects that copied the old forms migrate by the table.

5. **BREAKING: required fields are plain fields (fix-3rsq.plain-required).** A field with no default and
   no `Optional[...]` is required. Write it plainly:

   | Old | New |
   |---|---|
   | `name: str = Field(default="NOT_FOUND", description="...")` | `name: str = Field(description="...")` |

   - The framework supplies `NOT_FOUND` (or the field type's own sentinel) internally while the value is
     missing, so the Input can be built, then asks the user as before. Both command kinds, and the
     str, int, float and list fields, work this way.
   - `default="NOT_FOUND"` still loads but logs one WARNING at load for each field that declares it.
     Planning commands are exempt from that warning.
   - A direct call (MCP, REST, `perform_action`) that omits a required field now gets the same ask as the
     chat path, not a raw pydantic `Field required` error. The MCP tool schema lists plain required fields
     under `required`.
   - Editing a command's source changes its fingerprint, so the next `fastworkflow train` retrains that
     command.

6. **Environment sentinels are constants, not env keys.** `NOT_FOUND`, `INVALID`,
   `MISSING_INFORMATION_ERRMSG`, `INVALID_INFORMATION_ERRMSG` and `PARAMETER_EXTRACTION_ERROR_MSG` are
   constants in `fastworkflow.utils.signatures`. The framework does not read them from the environment,
   so delete any such line from `fastworkflow.env`. Import the constant where a command needs it. The env template
   lists `FW_TURN_MAX_STEPS` (commented; default 400).

7. **No generated utterance boilerplate.** A generated command file no longer contains
   `generate_utterances` or `template_utterances`. The framework default generates the synthetic
   variants from `plain_utterances`, so a file needs only the seed list. Files that already define them
   keep working; delete them when you next touch the file. The stub's zero-argument
   `generate_utterances()` that returned `[]` is gone.

8. **Paging recognises only `start`, and a paged command declares `total`.** A paging field is named
   `start` and is `int` or `Optional[int]`; `offset` and `skip` are no longer paging names. A command with
   a paging field whose Output has no `total: int` is a load error that names the field. A field that is
   not a page (for example a `datetime` named `start`) is an ordinary field. Rename a paging field that is
   not a page.

   | Old | New |
   |---|---|
   | `offset: Optional[int]` on Input | `start: Optional[int]` on Input |
   | Output without a total | `total: int` on the Output |

   - When rows remain, the response text ends with a paging line, for example
     `Rows 1-20 of 57; next page: start=20.` **Clients that parse the response as JSON must read
     `structuredContent` instead** (MCP), which carries the Output without that line.

9. **Schemas for clients (additive).** `GET /command_schemas` (operation `get_command_schemas`) lists
   every listed command with its kind and schemas; framework commands and the internal command-metadata
   commands are hidden. A per-command MCP tool declares `outputSchema` for a command that has an Output,
   and returns `structuredContent` (the Output as JSON) beside its text content. The REST turn body keeps
   `next_actions` and `recommendations` in each `command_response`.

10. **The Input is named `input`.** Docs, the scaffold and the bundled examples name the Input instance
    `input`. The framework passes it positionally, so a command that names it differently still runs. New
    code uses `input`.

11. **BREAKING: a declared Output must be returned (fix-3rsq.declared-output-required).** Before this
    release, a command that declared `Signature.Output` but returned a `str`, or a `CommandResponse`
    without that output, only logged a warning, and its MCP tool advertised `outputSchema` with no
    `structuredContent`. Now it is a call error that names the fix. Return the Output, or
    `CommandResponse(response=<the same text>, output=<Output>)` when the response text must stay as it
    was. A command that declares no Output is unchanged. Planning commands are not affected: their
    `__result__` fallback still writes text without an output, and that is still only logged.

12. **BREAKING: a last phase of 'say that' lines is a load error (fix-3rsq.p14.1, Phase 14).** A planning
    command whose last phase is made of `say that` lines (and guards) no longer loads: its message reads
    `phase '<name>' writes the answer as 'say that' lines, which code no longer copies; return the text from
    __result__(self, input, <phase facts...>) instead`. Return the answer from
    `__result__(self, input, <phase facts...>)` (a phase's name is a parameter, its facts the value). A flat
    planning command whose answer is `say that` lines is refused the same way, at load where the load check
    can see its steps and at run time otherwise (fix-3rsq.p14.6). A non-last phase made only of `say that`
    lines is skipped: no model call, and its text reaches the answer only through `__result__` (fix-3rsq.p14.6).
    `__result__` returning `None` means no code-written answer on that path (fix-3rsq.p14.6): the answer is
    written as if the command had no `__result__`, with no warning. A flat call's agent answers. A phased
    call's last phase runs its steps only, and its answer is one model call with the phases' facts (a span
    `fw.skill.answer`, span contract v34).

### Upgrading to Phase 11 (check options, one validation step)

1. **Declare the checks a field needs.** The framework no longer checks a `str` or an `int` by its
   type alone. A `str` or `int` field is checked only when it carries `in_request` (the value must be
   written in the request) or `subject` (a `str` naming a record the request names). Add those options
   to each field that needed the check before. A field with neither is taken as the extractor gives it.
2. **Call one validation step.** `validate_call` is removed. A caller runs
   `check_arguments` and then the command's `validate_parameters`, which is the only validation step
   for both kinds of command. Replace each `validate_call` call with those two.
3. **Fix any check option on the wrong type.** A load error names the command, the field and the
   option. `in_request` takes a `str`, an `int` or a `list[str]`; `in_request: "subject"` takes a `str`.
   `verify` takes a `bool`, an enum, or a `str` with `in_request: "subject"`; on an enum it may be
   a dict of each value's meaning (see Upgrading from Phase 11, item 1).
4. **Check the defaults of `bool` fields with `verify`.** A `bool` may now default to true. The
   extractor is then told "False only when the request asks against it."
5. **Check the previews.** An open-ended type (such as a `float`, a `list[str]` or a `str`) shows one
   sample value in the preview.

### Upgrading to Phase 10 (matching contract, approvals, return forms)

1. **Retrain every workflow that has planning commands**, with `fastworkflow train`. Their
   earlier artifacts refuse to load and say to retrain. The first train after the upgrade is a
   full retrain, and it **generates** training utterances for each planning command, because
   planning commands are now ordinary classifier labels. That is an LLM cost earlier releases did
   not incur. Later trains reuse the generated utterances. A workflow without planning commands
   needs no retrain for this change.
2. **Declare navigation on the command, not the context.** Delete `enter_command` and
   `enter_commands` from each context class, and set `descends_to = "<Context>"` on each
   `ResponseGenerator` or `PlanGenerator` that enters that context. A context class that still
   declares either one is a load error. It names the file, the command and the fix. A command that
   moves the workflow into a context it does not declare logs one warning per command and target.
3. **Review `approval` annotations.** Before this release the attribute was declared and shown but
   not enforced. Now `approval = "mandatory"` asks before every run, including a run you typed
   yourself, and `approval = "delegatable"` asks unless a standing approval is recorded. Tell users
   that the prompt takes `yes`, `no` or `always`. `FW_APPROVAL_BINDING` takes `off`, `shadow` or
   `enforce` (the default). `off` restores the earlier path, and `shadow` records each decision
   without asking.
4. **Check command return values.** A command may return its own `Signature.Output`, a `str`, or a
   `CommandResponse`. Phase 12 removed `CommandOutput` as a return value (see Upgrading from Phase 11,
   item 3). Any other type fails that call with an error that names the command. A command with no
   `Input` receives `None` as its parameters when its `__call__` declares a third argument.
5. **Assistant mode** runs a planning command only when you name it exactly and it is mechanical.
   Any other planning command is refused, with the reasons. Direct API and MCP calls still refuse
   planning commands.
6. **Known issue:** `fastworkflow command preview --check` looks for the bundled examples' previews
   in `fastworkflow/examples/docs/planning_command_previews`, a folder that is not committed. It
   exits 1 for the library example. That exit does not mean the output is stale.

### Upgrading to Phase 9 scoped lookup

1. Retrain every workflow with `fastworkflow train`. Old artifacts refuse to load until you do,
   and the first train is a full retrain.
2. Delete `context_hierarchy_model.json` from each workflow, if it is still there.
3. Review one-word command names of each context. A request that starts with a name that
   matches a command of an enclosing context now reaches that command.

### Added

- **`writes = True` declares a command that changes data; a planning command's phases make only the writes
  their steps name** (fix-fixv). An execution command's `ResponseGenerator` declares `writes = True`; a planning
  command writes when its steps reach such a command and is read-only otherwise (`command_writes.write_commands`).
  Inside a planning command's phase, a write command no step of the phase names is left out of the phase's
  listing and refused unrun by the executor, before the approval gate. `writes` on a `PlanGenerator`, or a value
  that is not a bool, is a load error. Outside a phase nothing changes. The library example declares it on
  `Record/add_note` (its one write): `author_books` no longer adds notes to the books it opens.

- **A drift test keeps the planning and execution argument checkers in agreement** (fix-48np.3,
  `tests/test_argument_checker_drift.py`). One table of argument cases (the typed-call strictness corpus, the
  execution checks' cases adapted to fields both checkers read, and cases per deliberate difference) runs
  through `planning_commands.checked_arguments` and `argument_checks.check_extracted_values` on the same
  `Input`s, and their verdicts (accepted, accepted as another value, refused, not given) must be equal, except
  on a documented list of deliberate differences (an int the request does not write, an absent int, exemptions,
  which values are checked, planning-only concepts), each of which a case must show exactly. A new disagreement
  fails the test; the fix is to align the checkers or to add a list entry by an explicit decision.

- **A planning command's `str` argument with a `One of: a, b` description list must be one of them** (fix-48np.3,
  the first rule both argument checkers share). The allowed-values rule (`argument_checks.allowed_member`: a
  case-insensitive match, the declared spelling taken, a value outside the list refused) now runs in
  `planning_commands.check_arguments` as well as on execution commands; the drift test found the planning path
  did not check the list. A refused value is refused like any other (an optional argument takes its default, a
  required one fails the call); the planning checks after it are unchanged. A planning command's choice declared
  as a `Literal` is checked as before. Execution commands are unchanged.

- **Sub-tasks are reviewed before a multi-part request runs** (fix-3rsq.plan-review.2, round 1). In agent mode,
  a request split into several sub-tasks, or a sub-task with no confident match, is shown as a proposed plan
  before anything runs. Each sub-task has its goal, its inputs (values, or `from sub-task N`) and its means: a
  planning command, a plain command, or build from scratch. The proposal is drawn from the head candidates
  (execution and planning top-k), the shortlist and, with `JEV_API_KEY`, Jev's planning match. Replies are
  `accept`, `no` (the turn ends and nothing runs), typed edits (`change N: means=...`, `change N: inputs=...`,
  `drop N`), or free text: one model call reads the free text into structured edits, which are shown back for
  confirmation. A review admits 8 replies or 15 minutes.
- **Fast path.** One sub-task with a confident head match, or an exact command name, runs directly, with no review.
- **No answerer runs the draft.** An unattended turn, or a host surface (MCP/REST, agent-to-agent), runs the draft
  plan as proposed and marks it `not_reviewed` (span attribute `subtask_review`). Commands with an approval
  annotation still need their approval.
- **Hand-off of the reviewed plan.** Each sub-task runs with its means: a planning command through the phase runner
  with its checked arguments, a plain command with a listing narrowed to it (its producers and the navigation to its
  context included), or build from scratch. A `from sub-task N` input takes N's typed Output when N produced one,
  and N's answer text only when it did not. An accept after a restart resumes the review.
- **Goals complete only through the finish check.** A successful command does not complete its sub-task's goal.

- **`fastworkflow command run-code`, and `fastworkflow.planning.run_code`** (fix-3rsq.17.1). One call of a command,
  run with no model: a planning command phase by phase, as the tutorial's runs show it, stopping at the first
  open step with exit 0; `--start-with` puts the workflow on a record first; a step naming a planning command
  runs it indented; an execution command runs and prints its `CommandOutput`. A hook that raises exits 1, naming
  it. The steps are the workflow's real commands on a real session, so the help says to use a development
  instance. The tutorial test's `dry_run` is now a call to `run_code`, and the pages' traces are unchanged except
  the open-step line, which now reads `step <n> is open: the agent would run it and the rest`.
- **Load problems where developers look** (fix-3rsq.17.3). `fastworkflow run` prints the command files that do not
  load before its first prompt, `fastworkflow train` stops with them before training, and `run_fastapi_mcp` logs
  them at startup. All three use `command_preview.load_problems`.
- **Jev chooses among an ambiguous intent's candidates** (fix-jd9o.1). When the intent classifier
  returns several candidates, Jev picks one before the "command is ambiguous" prompt is shown. The
  turn routes to Jev's pick when Jev is at least 0.9 sure (`INTENT_TIEBREAK_THRESHOLD`); otherwise the
  prompt is shown as before. A confident `wildcard` takes the existing not-here path to the parent
  context. Jev's pick is never written to the utterance cache, and the span records it under
  `jev_tiebreak` with `matcher_layer` set to `jev_tiebreak`. It runs only with `JEV_API_KEY`; set
  `FW_JEV_INTENT_TIEBREAK=off` to turn it off.
- **Jev checks the fields an LLM extraction filled** (fix-jd9o.3). After LLM parameter extraction,
  Jev decides for each filled field whether the request gives that value. A field Jev is at least 0.9
  sure is not given (`FIELD_GIVEN_THRESHOLD`) is reset to its not-given value: an optional field takes
  its default, and a required field is asked for. Values the extractor invented, such as
  `filter='Jane Doe'` from a bare `show_group_members`, are therefore no longer run. The deterministic
  forms (tags, `name=value`, positional) are not checked. The reset fields are in the extraction span's
  diagnostics as `fields_reset_not_given`. It runs only with `JEV_API_KEY`; set `FW_JEV_FIELD_GIVEN=off`
  to turn it off.
- **`DatabaseValidator.fuzzy_match_with_request`: Jev picks among close values** (fix-jd9o.5). The helper
  returns the same three-tuple as `fuzzy_match`, and a unique fuzzy match still stands. When fuzzy
  matching leaves several candidates, Jev reads the request and each candidate's description. It
  returns the intended value when Jev is at least 0.9 sure (`VALUE_PICK_THRESHOLD`); otherwise the hook
  asks as before. The helper takes the request from the hook's `command_text` parameter and a
  `{value: description}` dict. Descriptions are required, and with none Jev is not called: from bare
  names, Jev picked wrongly. In the pre-registered test it made 97 confident picks with 1 wrong, and
  unnecessary questions fell from 89 to 41. It runs only with `JEV_API_KEY`; set
  `FW_JEV_VALUE_PICK=off` to turn it off.
- **Assistant mode reads the reply to a missing-value prompt before merging it** (fix-jd9o.6). Jev
  decides what the reply does. An answer is merged as before. A request to stop runs the existing
  abort, and a "wrong command" reply runs the existing "you misunderstood". A request for something
  else leaves the pending command and runs as a new request. A hesitation ("hmm, hold on") gets
  "OK, take your time." and the missing fields; the pending command and its values stay as they
  were. A non-answer needs probability 0.5 (`MISSING_VALUE_REPLY_THRESHOLD`). Measured on 280
  persona replies to real prompts: 0 of 130 answers diverted, 30 of 30 hesitations recognised. A
  question back is, for now, treated as a request for something else. It runs only with
  `JEV_API_KEY` and only in assistant mode; set `FW_JEV_MISSING_VALUE_REPLY=off` to turn it off.
- **Agent mode: a hesitation in reply to `ask_user` keeps the question open** (fix-jd9o.11).
  `classify_user_reply` has a fourth intent, `wait`. On a hesitation the agent does not replan;
  it says it will wait and asks the same question again, and `ask_user` stays available. Before
  this, 23 of 30 hesitations were read as "stop asking", which removed `ask_user` for the rest of
  the turn. Set `FW_JEV_REPLY_WAIT=off` to keep the three earlier intents.
- **Check options on any command's `Input`** (fix-3rsq.11). `in_request` and `verify` apply to an
  execution command's `Input` field as well as a planning command's. Each option is checked by the same
  rule for both kinds. (Phase 12 cut the five Phase 11 options to these two; see Upgrading from Phase 11.)
- **Typed inputs `float` and `list[str]`** (fix-3rsq.11). A planning command's `Input` takes a
  `float` or a `list[str]`. A `list[str]` with `in_request` keeps only the items the request writes.
  A `bool` may default to true.
- **Planning commands are ordinary classifier labels** (fix-3rsq.10.12). A planning command is a
  label of every classifier whose scope holds it, so a request reaches it the way it reaches an
  execution command. The experiment switch `PLANNING_HEADS_LABELLED` remains for
  re-measurement. Old artifacts of such a workflow refuse to load (see the upgrade checklist).

- **Approval annotation, enforced** (fix-3rsq.10.13, fix-3rsq.10.14). A command class may declare
  `approval = "mandatory"` or `approval = "delegatable"`. Absent means the agent decides, with no
  gate. The annotation is not a read/write gate. Each approval is bound to the exact parameters it
  was asked for. A reply is single-use and expires after 2 turns or 15 minutes, and a changed
  parameter invalidates it. A reply of `always` records a standing approval for that user, that
  workflow and that command. `/approvals` lists standing approvals, `/revoke_approval <command>`
  revokes one, and `/cancel_pending` cancels the pending approval. A host receives the approval token
  in the live response only, and it is never stored or logged. Intent confirmations and plan review
  are not approvals. The listings mark annotated commands: "(needs your approval before it runs)" for
  `mandatory` and "(may need your approval)" for `delegatable`.

- **Command return forms** (fix-3rsq.12.early). A command returns its own `Signature.Output`, a
  `str` or a `CommandResponse`. The framework fills the envelope, so the command does not build a
  `CommandOutput`. (`CommandOutput` was removed as a return value in Phase 12.) `fastworkflow.Refused(message)` gives `success=False` with that
  message. A command with no `Input` receives `None` as its parameters when its `__call__` declares a
  third argument.

- **Full run listing by default** (fix-3rsq.10.15). A sub-task's run is shown the full listing of
  commands. A size-based command shortlist exists for a larger workflow, above
  `FULL_LISTING_MAX_CHARS` (7000 characters). Round 1 of plan review switched production to the shortlist
  above that size (see the production listing entry under Changed).

- **The library example has eight seeds per command** (fix-3rsq.10.17). Its
  `plain_utterances` are the worked example for the seed count. Follow it, and keep each command's
  seeds distinct from its neighbours' and from its callees'.

- **Scoped lookup: a request finds its command along the live chain** (fix-3rsq.9).
  A command is found on the path a request walks: the current context and its bases, then
  each enclosing record on the live object chain and its bases, then the global commands.
  The first scope that recognises the request wins, and the command runs on that scope's
  object; a run of an enclosing record's command is filed under that record. The same path
  serves a command named exactly. A qualified name must name a context on the path.
  Upgrade checklist below.

- **Not-here seeds are recorded per head** (fix-3rsq.9.8, `docs/tutorials/planning_commands/14`).
  Each classifier records which seed it used for each command that is not one of its labels.
  Editing one command's seeds retrains only the classifiers that hold that command (and any
  that recorded its seed); adding or removing a command retrains every classifier.
  `fastworkflow train --regenerate-utterances` chooses the seeds again.

- **`fastworkflow command preview` renders a union-typed phase output as variants** (fix-3rsq.phase7-union-preview). A phase whose output is a union of models (`FindBook.Output |
  FindMember.Output`) is rendered as one variant per member instead of failing.


- **A migration guide for app workflows** (fix-3rsq.8,
  `docs/migrating_skills_to_commands.md`): moving `_skills/` into
  `_commands/`, keeping an app's own generator from deleting planning
  commands, import depth, `from_`, `__phases__`, the step helpers, the field
  options, and the renames below.

- **The build generator protects planning commands** (fix-3rsq.7,
  `fastworkflow/build/command_file_template.py`). Every file `fastworkflow
  build` creates starts with `# fastworkflow:generated — regenerate with
  fastworkflow build; edits may be overwritten`. The build will not write over
  a file that defines a top-level `PlanGenerator`, even with
  `overwrite=True`; it logs a warning naming the file instead. The check reads
  the file with `ast` and falls back to a line check when the file does not
  parse. The build validator checks only `Signature` on a planning command.

- **Policy verifiers** (`docs/policy_verifiers_design.md`). A workflow can ship a
  versioned table of deterministic rules in `_policy/table.py`; a workflow that
  has one has its rules enforced, with nothing to configure. The rules are checked:
  - before a command the model chose runs, on its real name and validated
    parameters;
  - before a question goes to the user;
  - before the answer is given.

  A rule that fires replaces the step's result with its own text, and the agent
  carries on. Rules that need to know what the user asked for read it from one
  model call per user message (`LLM_POLICY_INTENT`, else `LLM_AGENT`). A workflow
  without a table runs unchanged. `fw.agent.step` v8 (span contract v38) records which rule fired; the
  debug UI shows it on the step. Worked example:
  `fastworkflow/examples/retail_workflow/_policy/`.
- **`fastworkflow policy replay`**: replays a recorded experiment through a policy
  table and reports every step it would block, with the totals on passing and on
  failing attempts. This is the audit a table must pass before it is turned on.
- **`fastworkflow distill --self` and `--pool-students/--pool-teachers`**: distil
  failing trials against a passing trial of the same model, or against a passing
  teacher trial when no student trial passed. `--max-pairs-per-task` caps the pairs;
  `--provenance FILE` writes which pair produced which insights.
- **Coding skills `distill-policy-verifiers` and `insights-to-failure-modes`**: the
  end-to-end loop for any workflow, and clustering distilled insights into a
  failure-mode taxonomy (with a checker).
- **Sealed experiments can be selected and acted on together** (Tools → Sealed
  experiments). Select all, or pick rows, to seal complete experiments, delete
  sealed ones, or release invalid ones in one confirmation. A released
  experiment can be deleted the same way; the page calls that removal delete.

- **Skills are written as `Signature` + `PlanGenerator`** (`fastworkflow/skill.py`,
  `docs/skill_file_layout.md`). A skill file reads like a command file: `class
  Signature` declares it as a command's does, and `class PlanGenerator` generates its
  plan. Each public method is a phase in the order written (`_name` methods are
  helpers); its parameters name `input` and earlier phases; its return annotation is
  the facts model it fills; it returns its steps as text, and `return []` skips it
  (decided when the phase is reached). `@phase(over=..., max_items=..., until=...,
  noun=..., optional=...)` for fan-outs and optional phases; `pick` and the filters
  `num`, `count`, `listed` for steps. Skills are unreleased, so the old form is gone.
  A step naming a command or parameter the workflow lacks is a load error.
- **`fastworkflow.Refused(message)`** (commands): raised from a `ResponseGenerator.__call__` or from a
  `validate_extracted_parameters` hook it is a failed answer with that message. `Refused(message,
  field=...)` also names the refused field. The Phase 10 `(False, message)` return is retired. A `Signature` without `generate_utterances` gets the standard body as a
  default; a defined or inherited one wins.
- **`fact_from("<command>.<field>")`** (fix-ajir.15, `docs/skill_phases.md`):
  the field of a facts model copied from a command field,
  `Field(json_schema_extra={"from": ...}, **kwargs)`, in place of the `_from`
  helper each skill file wrote. `fastworkflow command preview --check` now fails
  on a `"from"` naming a command or field the workflow does not have (at load
  it stays a warning, so a command's `Output` can come later).

- **Phase facts: stand-in openers, re-bind to the planned record, plainer
  step values; `name=value` parameters parsed in code** (fix-hia1.10).
  In agent mode a command written as `cmd key=value key2=value2`, every key a
  field of its Input, is parsed before the LLM fallback: a value runs to the
  next ` key=` or the end, quotes and a trailing "(...)" note go, types come
  from the Input model; any doubt falls back as before (the span records it as
  `xml_regex`, so no contract changes). A plan step's value also ends at ", " prose, and
  an identifier value at its first token (`step_arguments`). A planned opener
  with concrete values (`list_x x_uid=U`) is done by a successful run of
  another command that entered the phase's record with the same value under
  the same name (`runs_standing_in_for_openers`); facts from the planned
  command's Input take it. A non-fan-out phase whose step commands all ran on
  one record, and that ended elsewhere, is filled on that record
  (`planned_record`).
- **A plural noun for a fan-out's items** (fix-hia1, `docs/skill_phases.md`).
  `Phase(..., over=..., noun="people")` makes the answer's notes count in that
  noun and leave out the internal phase name: "Note: only the first 3 of 5
  people were covered." and "Note: the work stopped after 3 of 5 people
  because its stop condition was met." (`cap_note` / `fan_out_note` take
  `noun`). Without a noun the wording is unchanged. A noun on a phase that
  does not fan out, or one that is not a non-empty str, fails the load. Skill
  previews show it in the "fans out" column. A note already in the answer is
  not repeated (two fan-outs over the same items with one noun say it once).
- **Skill phases: flat for some inputs, conditions on earlier facts, fan-out
  that stops on a condition** (fix-hia1.9, `docs/skill_phases.md`). `plan()`
  may return `None` or `[]` to run that call flat, from the file's own
  `steps()` (`is_flat_plan`; `phases_for` returns `None`). `Phase.when` may
  be a callable bound by name to earlier outputs, decided when the phase is
  reached (`runs_now`); a skipped phase counts as not run.
  `Phase(..., over=..., until=callable)` stops a fan-out once the outputs so
  far (its parameter named after the phase) meet a condition (`stops_after`);
  `max_items` still caps, and `fan_out_note` says "stopped" or "capped".
  `fw.skill.phase` v3 (span contract v18) adds `skipped` and
  `stop_condition_met`. Skill previews show a callable `when` / `until` by its
  source (`condition_text`), add a "fans out" column, mark phases whose steps
  read earlier facts as rendered with placeholder facts, render a flat
  variant's `steps()`, and pass a fan-out phase's output on as a list.
- **Answer-only skill phases** (fix-hia1.7, `docs/skill_phases.md`). A phase
  whose steps name no command (`skill_phases.is_answer_only`: no command,
  conditional or navigation step as `finish_check.parse_plan` reads them) is
  not an executor run: one model call with no tools (`write_answer`) writes its
  answer from the request and its steps, told "Do not run any command; write
  the answer from these facts only." It cannot call a workflow command. New
  `facts_text(model)` (`observation_offloading.facts`, re-exported from
  `skill_phases`) renders a facts model as `field: value` text for steps.
  `fw.skill.phase` v2 (span contract v17) adds `answer_only`.
- **Fan-out skill phases with record binding** (fix-hia1.3).
  `Phase(..., over=<list> | "<phase>.<field>", item="item", max_items=None,
  bind=True)` runs the phase once per item, each its own sub-plan; a later
  phase gets the list of per-item outputs. At most `max_items` /
  `FW_SKILL_FANOUT_MAX_ITEMS` (default 10) items run, and the answer says when
  it was capped. Each item is bound to the record that names it: its output
  is filled there, and its finish check flags a step on another item's record
  and an item never opened (`item_record_issues`; span `record_issues`).
  `fw.skill.phase` v2 adds `item`, `item_index`, `item_count`, `items_total`,
  `record_issues`.
- **Skill previews and a skill-file layout convention** (fix-553q,
  `fastworkflow.skill_preview`, `docs/skill_file_layout.md`).
  `fastworkflow command preview <workflow_folder> [--out <dir>] [--check]` loads
  every skill with the skill loader and writes `<dir>/<skill>.md` (default
  `<workflow_folder>/../docs/skill_previews`): description, inputs (type,
  default, sample value, `verify` / `subject` flags, description, other
  options), `plain_utterances`, and the steps for sample inputs, rendered once
  per combination of the inputs that change them; a phased skill also lists
  its phases, when each runs, and the facts each output holds with their
  `"from"` sources, with earlier facts rendered as placeholders
  (`<find.item_uids[0]>`). Byte-stable; `--check` writes nothing and exits 1
  when a preview is stale, missing or extra. The layout doc fixes one order
  for a skill file (docstring, `Signature`, fact models, `plan()` / `steps()`
  as the table of contents, then the step functions), naming, plain-string
  steps, no step logic in helpers, and conditions in `plan()`.
- **Skill previews that read alone** (fix-553q follow-up). Each different plan
  is rendered once, titled by the fewest inputs that decide it ("Plan when
  compare = true"); the "runs" column names the deciding input, and one line
  says when `plan()` returns phases at all. Output models, `when` and fan-outs
  that differ by input carry the inputs that give them. Past 16 plans, a
  pairwise cover of the inputs plus one plan per phase layout is rendered.
  Int inputs are varied (the sample and 0 or 3), and samples respect `ge` /
  `le`. A fan-out renders each listed item (never `None`), or the first and a
  later item of an earlier phase's list; an empty list says it runs nothing.
  Placeholder facts are consistent (a uid fact is the entry of the earlier
  uid list, a fan-out item's output carries its item), str placeholders
  survive `split`, and a float fact is 999999 in arithmetic so `int()` /
  `float()` never print a plausible 0. A callable `when` shows its closure
  values and parameter defaults, joined without "( " gaps.
- **Skill phases: a skill run as bounded sub-plans** (fix-hia1.2,
  `fastworkflow.skill_phases`, `docs/skill_phases.md`). A skill file with params
  may define `plan(input) -> list[Phase]`, with `Phase(name, steps_fn,
  output=None, when=True)`; a skill without it is unchanged. `steps_fn`'s
  parameters are bound by name to earlier phases' filled outputs (typed facts
  models); `when=False` leaves a phase out; `steps(input)` stays the flat
  concatenation (`concatenated_steps`) that matching and the template read, and
  a file with only `plan()` gets it. The loader runs `plan()` on the placeholder
  inputs: bad phases, unbindable parameters or a malformed `"from"` fail the
  load; a `"from"` naming a command field the workflow lacks is a logged warning
  (`check_phase_sources`). A skill call of a phased skill runs each phase as a
  fresh executor run with a step budget of `FW_SKILL_PHASE_MAX_STEPS` (default
  15), its own steps (not rewritten by the planner) and its own finish check;
  after it, the phase's output is filled in code from the phase's own command
  runs on the record it ended on (plus the run that entered that record). Only
  runs that do one of the phase's own steps count (fix-hia1.5,
  `runs_on_plan`, `finish_check.satisfies`): a step giving a concrete value
  (`find_x query=Ann`) takes only runs carrying that value, after
  normalisation, and each page of that query; a placeholder or prose argument
  keeps the looser match. An off-plan lookup of another value never fills the
  fact; with only that run, the fill fails saying the planned run was not
  found. A planned opening step the workflow was already on (refused unrun
  with "You are already in context ...", which archives no run; e.g. an
  earlier phase opened the record) is done by the turn's earlier run that
  satisfies the step, entered the phase's record, and whose parameters are
  words of the record's clause (fix-hia1.6, `runs_that_entered_record`); the
  opening command's Input and Output facts come from that run, and a run
  that only read the record, or entered another one, never counts.
  A phase's finish check applies the same value rule to its steps
  (`values=True`); the finish check of any other run is unchanged. A
  missing fact stops the call: no later phase runs, and the answer is what the
  phases that ran found plus a line naming the failed phase and field. The
  sub-task's answer is the last phase's. A phased skill is never handed off
  (`_hand_off`); other sub-tasks keep the hand-off and the 25-step cap. A phase
  suspended on ask_user resumes and the rest run (the call's state rides the
  session state, `skill_phase_run`). New span `fw.skill.phase` (contract v1;
  aggregate span contract 16) per phase run. `SkillCallPlan` gains `phases`,
  `steps_before`, `steps_after`.

- **Command outputs archived as JSON; facts filled from them** (fix-hia1.1,
  `CommandResponse.output`, `observation_offloading.facts`). A command may
  return its `Signature.Output` as `CommandResponse(response=..., output=...)`;
  the field is optional and appended (default `None`), and the agent's
  observation and prompt are unchanged. Each command an archived execute step
  ran is stored beside the step's text in the new additive
  `offload_command_runs` table (name, success, record context, parameters and
  Output as JSON, redacted like the text), read with
  `RuntimeHandleArchive.command_runs`; older stores gain the table on open and
  their rows read as before. `facts_from_runs` / `facts_from_archive` fill a
  pydantic model whose fields declare `json_schema_extra={"from":
  "<command>.<field>"}` from the Output or Input of successful runs, with no
  model call: latest run for a scalar, runs joined in order for a list, a
  missing required field is a `MissingFactError`, an unknown or ambiguous
  source a `FactSourceError` (`check_fact_sources`, `workflow_signatures`). A
  plain command name resolves against the record's context; `Context/command`
  is accepted. A scalar comes from the latest run of the broadest query (fewest
  given parameters, page position ignored), as list pages do, so a later
  filtered read no longer replaces the whole list's `total`.

- **Finish check: every command step of the plan ran** (fix-3xts,
  `observation_offloading.finish_check`). When the agent picks `finish`, the
  run's initial plan is read against the outputs it archived, in code (no model
  call): a command step whose command never ran successfully is unmet. Unmet
  steps become one note (at most 1 KB, "Step N (cmd) was not run: run it now.")
  that replaces the finish observation, once per agent run and only with two or
  more iterations left (`fastWorkflowReAct.finish_reviewer`). Every checked
  finish records a `finish_check` offload event. It fails open: no plan, no
  archive or an error means no note.

- **Split settings as one command-form file, `_skills/_split.py`**
  (`workflow_agent.split_settings`, `SplitSettings`): the split stage's
  per-workflow settings are one Python file written like a command file, every
  attribute optional (absent file: the built-in defaults). `class Signature`'s
  docstring (`inspect.cleandoc`) replaces `SplitIntoSubtasks`'s instructions;
  optional pydantic `Signature.Input` (`job_types`, `user_query`) and
  `Signature.Output` (`subtasks`) give a splitter field a new description (a
  field the splitter does not have fails the load); `identifier_patterns` is a
  list of compiled patterns (`[re.compile(r"\bacct_[0-9]+")]`) for the split
  merge and skill-call arguments; `subject_hints` is the referent step's text.
  The file is imported as a skill file is (package-relative imports work); the
  leading `_` keeps it from being loaded as a skill. A file that does not
  import (an invalid pattern raises in `re.compile`) or declares a malformed
  attribute fails the load with a `SkillFormatError` naming it, logged; an
  invalid pattern is no longer skipped with a warning.

- **The skill matcher reads a skill's `plain_utterances` as examples**
  (`workflow_agent._matcher_job_types`, `MATCHER_EXAMPLES = 9`): in the
  `MatchSkill` job-type listing a skill's line is followed by
  `e.g. "...", "..."` with its first nine `Signature.plain_utterances`
  (whitespace collapsed); a skill that declares none keeps its plain
  `- name: description` line, and the `job_types` field description mentions
  examples only when some skill has them. Skills without params now carry
  their utterances too (`SkillFile.plain_utterances`;
  `workflow_agent.skill_utterances(folder)` gives them by name). The
  splitter's job types (`_job_types_for`) stay description-only. No span
  fields change. Nine, not four: measured offline on an 18-skill workflow
  with nine utterances each, nine shown matched 0.863 of a tuning set against
  0.834 with four (skill sub-tasks right 562 vs 552 of 567), for about 1.4k
  more prompt tokens.
- **Skills as Python skill files** (`fastworkflow/skill_commands.py`,
  `workflow_agent.load_skills`): a skill is now a file `_skills/<name>.py`,
  laid out and written like a command file at the root of `_commands`: the
  file stem is the skill's name, so it is a Python identifier (snake_case; a
  stem that is not one fails the load with a `SkillFormatError`), a `.py` file
  whose name starts with `_` is a helper the skill files import
  (`from ._kinds import ...`), not a skill, and a subfolder of `_skills` is
  reserved for a future skill context (like `_commands/<Context>/`): it is
  logged and skipped, its files not loaded. `class Signature` carries the description (its
  docstring, what the skill matcher and the text planner read), a pydantic
  `Input` (`str`, `bool`, `int`, `Literal[...]` for an enum; `Field(default=...,
  description=...)`; the check options `in_request` and `verify` in
  `json_schema_extra`; the Phase 11 options were cut to these two), and optionally
  `plain_utterances`, a `template` (the text the planner falls back to) and
  `validate_extracted_parameters(workflow, command, cmd_parameters,
  command_text=None)`. A module-level `steps(input) -> list[str]` returns the
  steps, written with Python f-strings, `if` and `for n in repeat(input.count)`
  (`repeat` refuses more than `REPEAT_LIMIT`); lookup tables are plain dicts; a
  step `@<skill>` includes a skill without params. A skill
  without params is a file whose `steps()` returns its fixed lines. Without a
  declared `template`, the template is `steps()` rendered on placeholder inputs
  (`skill_commands.placeholder_template`): every combination of `<name>` for a
  str (and "" when that is its default), true and false for a bool, an int's
  default and each enum value, merged into one list where a step not every
  combination writes ends with `(only when ...)` (`person is given`,
  `kind is group`, `not flag`) and the steps of an enum's values are joined
  (`<find_group or find_unit, by kind> query=<name>`); a repeated part shows
  its steps for the int's default, so a skill declares `template` when the
  planner should see how it repeats. The file is imported like a command file
  (package-relative imports work); one that fails to import is logged and
  skipped. The one file replaces SKILL.md (see Removed).
- **Skill arguments go through the command parameter screen**
  (`utils.signatures.screen_parameter_values`, factored out of
  `InputForParamExtraction.validate_parameters`, which calls it unchanged): a
  skill call's `str` and `int` arguments lose quotes and angle brackets around
  the whole value, a placeholder or an out-of-range number (a negative count,
  a declared `ge`/`le` bound) is refused (an optional argument takes its
  default, a required one fails the call), and the extractor's "not given"
  number or a made-up extreme counts as not given. A str argument is found in
  the request with Unicode dashes (a non-breaking hyphen) folded to `-`. A skill
  file's `validate_extracted_parameters` sees the checked arguments
  (`skill_commands.validate_call`; `plan_skill_call` takes `workflow=`) and can
  refuse the call (the planner falls back to the template) or correct a field.
  An argument that only applies when other arguments take some value is reset
  there (`if not cmd_parameters.include_risk: cmd_parameters.owner = ""`); skill
  files have no condition option of their own, and a field declaring `requires`
  in `json_schema_extra` fails the load with a `SkillFormatError` pointing to
  the hook. The rendered template runs the hook on each placeholder combination
  and leaves out the ones it changes, so its `(only when ...)` conditions follow
  the hook; a combination the hook refuses is left out too.
- **Skill-call argument checks** (`fastworkflow/skill_commands.py`), all optional
  per parameter (in a skill file, an `Input` field's `json_schema_extra`), so a
  skill without them plans as before:
  - `verify: true` on a `bool` or `enum` parameter: when Jev is configured, the
    planner path (`plan_skill_call(..., check_lm=...)`, passed by
    `build_query_with_next_steps`) has Jev decide that argument again from the
    request alone (one `Choice` call per verified parameter, in parallel with the
    planner's typed call); a verdict at or above `VERIFY_THRESHOLD` (0.65)
    replaces the planner's argument and stands in for a missing or invalid enum.
    An enum's `verify` dict (a `{value: meaning}` map) gives Jev each value's meaning (`"group": "a
    group, which people are members of"`). A failed check leaves the planner's argument.
    This targets a wrong record kind for a name ("Payroll" planned as a feed) and
    flags set or left unset against what the request asks.
  - `in_request: true` on an `int` parameter: when the request writes numbers
    (digits or the words zero to twenty) outside the other arguments' text, the
    argument must be one of them, else it takes the only one written (or its
    default when written) and with several others the call falls back; "the
    first two" no longer runs as the default 3.
  - The model's `steps_before` / `steps_after` lose `<...>` placeholders (with
    the `key=` holding one): `list_logins login_uid=<Ann Lee's uid>` becomes
    `list_logins`, which the agent runs on the record in context instead of
    passing the placeholder on as a value. A step holding a uid-shaped token the
    request does not write is dropped; their descriptions now say so.
  - `in_request: "subject"` on a `str` parameter: the argument must name a record of
    the request: hold one of its subjects (`split_merge.request_subjects`, with
    the workflow's identifier patterns) whole, or a name-like word, and cut no
    subject. "I" of "Before I approve" or "Payroll" of "Payroll_Approver" is
    refused (an optional argument takes its default, a required one falls back);
    a name cut short mid-word or at a space at a subject's start or end
    ("Payroll_Admin", "Ann" of "Ann Lee") becomes the whole subject. `verify: true` on a subject has Jev choose among the
    request's subjects or "none" (a name/person swap, a right's name planned as
    a group's).
  - Any `str` argument inside a match of the workflow's identifier patterns
    becomes the whole match ("4421" of "acct_4421"); commands loaded by
    `load_skill_commands` carry the patterns (`SkillCommand.identifiers`).
  - An extra step naming a command outside the expansion is kept only when a
    part of the request the expansion leaves open asks for it: a word of the
    command's name (not `open`, `list`, `find`, `uid`, ...) shares a stem with a
    request word no word of the expansion's text shares one with. Navigation and
    lookup steps the model adds around the expansion are dropped.

- **Skills as parameterized commands** (`fastworkflow/skill_commands.py`): a
  skill may declare typed parameters (its skill file's `Input`: `str`, `bool`,
  `int` or an enum, with a default, a description and, for a string, the words to
  ignore in `in_request`) that `steps(input)` expands into its steps. The
  description is still what the skill matcher sees; a skill without parameters
  is read as before. An `@<skill>` include is plain text and cannot name a skill
  with params. A malformed skill fails the load with a `SkillFormatError`
  naming its file. On a turn's initial plan, when the sub-task's matched skill
  has params, `build_query_with_next_steps(..., skill_command=...)` asks the
  planner LM for the skill's typed arguments (one `ChainOfThought` over a
  signature built from the params, plus `steps_before` / `steps_after` for parts
  the skill does not cover; same adapter and catalog as the text planner),
  applies the argument guards and expands the skill in code into the numbered
  plan. Guards: a string argument loses quotes and its strip words (a kind word
  appended to a name: "NORTHFEED feed" -> "NORTHFEED", "Ann Lee's login" ->
  "Ann Lee") and must then be written in the request (case-insensitive; the
  request's spelling is used) or the call falls back (an optional one takes its
  default); an optional string repeating another argument takes its default; a
  bool always defaults to false and the signature tells the model to set it only
  when the request asks; an enum must be one of its values; extra steps naming no
  available command, naming the skill, or naming only commands the expansion
  already runs are dropped; a repeat is capped at `REPEAT_LIMIT`. Any failure
  (bad arguments, a guard, an exception) falls back to the text planner with
  the skill's template; replans and hand-off continuations are unchanged.
  `_call_agent_for_query` gets the template and the command from one skill
  match (`workflow_agent.planner_skill_for`; `plan_template_for` is its
  template half). Whether a chosen record kind fits what the find command
  returns is not checked at execution time.
  Span contract: `fw.planner.plan` / `fw.planner.replan` v4 (aggregate 14) add
  `skill`, `skill_args` and `skill_fallback`; `plan_source` may be `skill_call`.

- **Deterministic split merge** (`fastworkflow/split_merge.py`): the
  splitter's sub-tasks now go through `merge_subtasks(user_query, subtasks)`,
  code only, after the model (and its one retry). It drops meta lines ("(No
  tag action is requested.)") and sub-tasks contained in another, joins a
  sub-task that names no subject, or the same subjects as the one before it,
  to that one ("How risky is Ann Lee?" + "Which findings are driving that?"),
  and joins per-record sub-tasks that the request asks to compare ("the
  riskier of Billing and Shipping") into the request's own sentence. When one
  job is left, the request itself runs, verbatim, so qualifiers the model
  dropped ("Do not apply anything") are back. Subjects are found in the text
  alone (names, quoted and back-ticked spans, uids, and the identifiers the
  workflow declares in an optional `_skills/identifier_patterns.txt`, one
  regular expression per line, since identifier formats are the workflow's
  own; "X and Y Ltd" is one unit). A failing merge keeps the model's split.
  Limits on the request that the model dropped ("Apply none of them.", "I do
  not need the full population.") are appended to the sub-tasks they apply to
  (all of them, or the ones carrying the sentence a pointing-back limit
  qualifies), and a name extending another name of the request
  ("Payroll_Approver" of "Payroll") joins that name's sub-task when it points
  back ("among them", in the sub-task or in the request sentence naming it,
  since the model may drop it). A sub-task naming part of the subjects before
  it joins them when it checks a change ("Show me the tags on Ann Lee before
  and after" after "Put `on-leave` on Ann Lee").

- **Split merge, more clean-ups** (`split_merge.py`, code only): a sub-task
  quoting a value the request never gives ("Apply the tag 'offboarding'") is
  dropped; a request sentence naming a record no sub-task names (a job the
  model dropped) is put back, verbatim, in place; a name of a sub-task that is
  a run of words of exactly one request name ("Sons" of "Hart and Sons and
  Sons") stands for that name.

- **Referents written into sub-tasks** (`workflow_agent.resolve_referents`):
  after the merge, a sub-task that leaves some of the request's records
  unnamed gets one Jev call choosing which of them, if any, its "it", "its",
  "that team" or "the customer" stands for, told what the workflow counts as a
  record by its optional `_skills/subject_hints.md` (natural language). The
  choice is written in (`split_merge.with_referent`): the one pointing phrase
  is replaced ("its holders" -> "Payroll_Approver's holders"), or the record is
  appended ("(for Ann Lee)") when there are none or several. Without a Jev key
  nothing changes.

- **Referents next to their description, and cut subjects put back**
  (`split_merge.py`, `workflow_agent.resolve_referents`): when Jev has chosen
  the record a sub-task points back to and the sub-task holds a description
  of it ("the customer `on-leave`"), a second Jev call picks that phrase and
  the record is written right after it ("Tag the customer Ann Lee
  `on-leave`"), instead of only into "its tags". A sub-task taken from a
  request sentence that lost one of that sentence's subjects is replaced by
  the sentence itself, even when another sub-task names the subject.

- **Placeholder arguments refused** (`utils/signatures.py`,
  `InputForParamExtraction.validate_parameters`): a parameter value that is
  one bracketed token is unwrapped when it holds a real value
  (`<9a1b2c3d...>`) and refused, with an error telling the agent to pass the
  real value from an earlier output, when it is only a placeholder
  (`<item_uid>`, `<uid>`). Every way a command gets its parameters passes
  through this check.
  - A value wholly inside one quote pair (straight, typographic, guillemet or
    backtick) loses the quotes: a filter of `"Ann Lee"` runs as `Ann Lee`.
    Quotes the request itself writes inside quotes are kept.
    `unwrap_quoted_value` is public for other callers.
  - A placeholder-shaped value without brackets (`desired-tag`, `your_uid`,
    `uid` for an `item_uid`) that the request never writes is refused the same
    way. In agent mode it is checked against the user's message, not the
    agent's command.
  - The extractor's "not given" marker for an int (`-sys.maxsize`) no longer
    reaches the command on a field with a default or an Optional one: the
    field gets its default (`None`). The same goes for a number the model
    made up (int32/int64 limits, beyond 2**53, inf/nan); on a field with no
    default it is a parameter error. Declared `ge`/`gt`/`le`/`lt` bounds are
    enforced, and a field named as a position, count or size (`start`,
    `offset`, `limit`, `page_size`...) with no declared lower bound may not
    be negative.
  - `fw.nlu.param_extraction` v4 records `unwrapped_quoted_values`,
    `defaulted_sentinel_values` and `out_of_range_values` (aggregate span
    contract 15).

- **The repeat block covers the same call only**: a command that returned
  the same result twice in a row is refused in the next step only when it is
  sent with the same text again; it stays in the available commands, and with
  other arguments (`start=42`, the next page) it runs. Before, the whole
  command was blocked for that step, so its next page could not be read.

- **Composite skills**: a step that is exactly `@<other-skill>` is replaced,
  when the skills load, by that skill's steps (recursively, in order; its
  description is not included). The
  splitter's job types, the skill matcher and the planner template see only
  the expanded steps. An unknown skill or a cycle raises `ValueError` naming
  the include chain. A skill without `@` lines loads as before.

- **Planning commands can run other planning commands** (fix-3rsq.5,
  `fastworkflow/workflow_execution_context.py`). A planning command's step may
  name another one. `run_planning_command` runs it as a nested frame, and the
  calling step gets the child's whole run back as one run. A command already
  running is refused: "<name> is already running; call its steps directly."
  A call cycle is a load error (see below).
  - Nested calls share one turn-wide step budget, `FW_TURN_MAX_STEPS` (default
    400), which is now enforced. Once it is spent, a nested call returns "The
    step budget for nested commands is spent; continue with the remaining steps
    directly."
  - `ask_user` inside a nested call suspends the turn with its stack intact.
    The user's reply resumes it there, also after the session is restored.

- **Planning commands are in the executor's and planner's catalogs**
  (fix-3rsq.5, `fastworkflow/workflow_agent.py`). They are listed by the same
  context rule as execution commands, and an agent step that calls one from
  another context is refused, as it is for an execution command. MCP
  `list_tools`, the capability answer and training still leave them out.

- **Load errors for call cycles and for `from_` on a callee** (fix-3rsq.5,
  `fastworkflow/skill_commands.py`). The loader builds a graph of the planning
  commands each one's steps call. A call cycle is a load error for every
  command on it. A producer `from_` on a planning command's Input that names
  one of its own callees is also a load error; the message says to write
  `Field(description=...)` instead.

- **A refused planning-command call is asked as a question** (fix-3rsq.6,
  `fastworkflow/workflow_agent.py`). When the planner's typed call of a
  matched planning command is refused, an attended turn that has not yet asked
  or run a command puts the refusal to the user, e.g. "I can't run member
  report yet: your request does not say which member to use. Which member
  should I use?", and suspends on it; the reply completes the call. An
  unattended turn plans from the command's template as before. The planner
  span records `skill_refusal_asked`.

- **`fastworkflow train` writes the workflow's vocabulary** (fix-3rsq.6,
  `fastworkflow/utils/workflow_vocabulary.py`). `___command_info/
  workflow_vocabulary.json` is a top-level, unversioned file derived from
  command metadata (kind words, field names, kind selectors), keyed by a source
  fingerprint. The runtime reads it while the fingerprint matches and derives
  it in memory otherwise. Intent detection and the DSPy examples do not read it.

### Removed

- **`enter_command` and `enter_commands` on a context class** (fix-3rsq.10.4). A context class that
  declares either one is a load error, which names `descends_to` and the command. Declare the move
  with `descends_to` on the command that makes it.

- **`context_hierarchy_model.json`** (fix-3rsq.9). The file is no longer read. A workflow
  that still has one loads, logs one warning that the file is ignored and can be deleted,
  and routes the same way. Parents come from each context's `get_parent`, read from the live
  object chain. `fastworkflow build` does not generate the file.


- **`fastworkflow.skill`** (fix-3rsq.8): the module planning commands import
  is `fastworkflow.planning`; there is no alias.

- **`FW_SKILL_PHASE_MAX_STEPS`, `FW_SKILL_FANOUT_MAX_ITEMS`,
  `FW_SKILL_FACTS_MAX_LIST_ITEMS`** (fix-3rsq.8): no longer read. They are
  the constants `PHASE_MAX_STEPS` (15), `FANOUT_MAX_ITEMS` (10) and
  `FACTS_MAX_LIST_ITEMS` (100) in `fastworkflow.planning_phases`. Remove them
  from env files.

- **`_skills/`** (fix-3rsq.7): a workflow that still has a `_skills/`
  folder fails to load with "_skills/ is no longer read; move these files into
  _commands/ (first make sure any script that regenerates _commands/ preserves
  them; see docs/migrating_skills_to_commands.md)". The checks that existed
  only while two trees did (a skill named like a command, a skill folder for an
  unknown context, the nested-folder warning) are gone with it.

- **Skill `repeat()` / `REPEAT_LIMIT` and `@<skill>` include lines**
  (fix-ajir.18): a skill file's `steps()` loops with `range()` (bound the int
  field with `le`) and shares steps through a helper module
  (`_skills/_<name>.py`). A step written `@<name>` is now plain text.

- **`run_fastapi_mcp --keep_dspy_history`** (fix-50pd): the bounded-history
  "inspect mode" of the server's DSPy memory policy is gone, with
  `install_policy(keep_history=..., history_entries=...)`,
  `INSPECT_POLICY_SETTINGS`, `BoundedHistory` and `SERVER_DSPY_HISTORY_ENTRIES`.
  `fw.llm.call` usage, cost and cache status come from each call's own result
  (fix-sgsp), so DSPy history is now off in every server, the chatbot's
  included; the chatbot no longer passes the flag, and passing it is an error.

- **`FW_SPLIT_REQUESTS`**: request splitting is always on. The switch already
  defaulted to `1` and was on in every evaluation run; `"0"` no longer turns
  it off (the variable is not read), and the commented line is gone from
  `examples/fastworkflow.env`.

- **The finish check's model pass and its switch** (fix-3xts follow-up,
  fix-uyab): the one model call that judged whether each executed step's
  output held what the step asked for is gone, with its filters, prompt and
  "Step N asks for ..." note lines. In a live run it helped alone 3 times, was
  ignored as a false alarm 19 times and led to 1 made-up answer. Gone with it:
  `FW_FINISH_CHECK` (the command check is always on when a run has a plan; no
  `commands`/`full` modes and no off switch), the `LLM_FINISH_CHECK` model
  role and `LITELLM_API_KEY_FINISH_CHECK`, and the `context_budget.FINISH_CHECK`
  budget (`finish_check_max_bytes`, `FW_FINISH_CHECK_MAX_BYTES`), which sized
  only that model's prompt. `finish_check` events no longer carry
  `unmet_by_model`, `vetoes`, `model_called`, `prompt_bytes`, `error` or
  `usage`.

- **The split stage's text files**: `_skills/split_instructions.md`,
  `_skills/identifier_patterns.txt` and `_skills/subject_hints.md` are no
  longer read (nor `workflow_agent._skill_file_text`); their contents go in
  `_skills/_split.py` (`Signature` docstring, `identifier_patterns`,
  `subject_hints`), word for word.

- **SKILL.md skills**: `_skills/<name>/SKILL.md` is no longer read; a skill is
  the file `_skills/<name>.py` only. This covers the plain form of 3.6.0 (the
  description on the first line, one step per line), which becomes a file with
  `class Signature` (the description as its docstring) and
  `def steps(): return [...]` (the step lines), and the front-matter form with
  its `{param}` / `[if]` / `[repeat]` step language, which was never released.
  A folder under `_skills` is not a skill (see the skill-context note above).

### Changed

- **The first parameter-extraction attempt now runs at temperature 0 (greedy); retries keep temperature 1.0** (`FirstAttemptGreedy`, `FIRST_ATTEMPT_TEMPERATURE` in `fastworkflow/utils/extraction_attempts.py`; under test). Before, `dspy.BestOfN` ran every attempt, the first included, at temperature 1.0 with a fresh rollout id. Retries (reward 0 or an exception) still use temperature 1.0 and distinct rollout ids.
- **A DSPy field marker in the splitter's reply is not part of a sub-task** (`workflow_agent._split_items`): a `[[ ## completed ## ]]` the model carried into a sub-task's text is cut before the plan review shows it.
- **A record name with extra words run on is trimmed to the record** (`planning_commands._subject_without_extra_words`, in the `record_named_in_command_text` check): "snapshot of IT Support" and "X: what it exposes, ..." become the name the request writes. A value the request quotes whole, a subject inside a longer identifier, and a sentence-case title opening with one capitalized word are kept.
- **A split longer than `MAX_SUBTASKS` is reduced, never run whole** (`split_merge.reduce_to_cap`): exact and contained copies are dropped, then near-copies (Jev, pairs sharing subjects, probability >= 0.9), then the existing merge joins, then adjacent items of the same planning command (or most similar) are joined until the list fits. Jev calls are bounded (`REDUCTION_JEV_CALLS`). The request runs whole only when the splitter listed nothing usable. A joined item keeps its parts (`JoinedSubtask`): the review shows it as one item, and unless the review edits it, each part runs as its own job (`review_proposals.expand_joined_parts`). Splits at or under the cap are unchanged.
- **Review reader guards** (`review_proposals`, `review_engine`): deterministic checks on the reader's edits. A drop that names a setting of the step clears that setting instead of removing the step; a change is moved to the one step that has the named input; drops the reply did not ask for are not applied (the user is asked); a ruled-out quoted name is not applied; `name=none` clears an input; "yes, but do not apply anything" is an accept.
- **The finish check reviews up to two finishes per run** (`react.FINISH_REVIEWS_PER_RUN`, `finish_check`): a second note reopens the loop once more, a third finish ends the run; the note's closing line tells the agent to run an unmet step, and to report one not done only when its command ran and failed.
- **Drafting is on by default, and a bound sub-task runs with the inputs its review showed** (fix-48np.1).
  `FW_DRAFT_ARGUMENTS` now defaults to on; `FW_DRAFT_ARGUMENTS=off` (or 0, false, no) restores the previous
  behaviour exactly. `resolve_inputs` no longer skips drafted inputs. Measured before the flip (24 multi-sub-task
  requests on the library example and the planning tutorial, 2 fresh unattended runs per arm, Bedrock
  `nvidia.nemotron-nano-3-30b`, blind-judged): task success on 38/48 against off 35/48, about 2.2x faster (median
  turn 8.5 s against 18.9 s) at about a quarter of the model cost; shown == run for 80 of 83 bound sub-tasks, the
  rest an id input drafted with a title (fixed below) and one refusal the agent handled.
  - The library example and the planning tutorial now declare the format of their id inputs (`open_book.book_uid`,
    `open_member.member_uid`, and the tutorial's `show_book`, `list_loans` and `list_member_loans`: `pattern`
    `^b[0-9]+$` / `^m[0-9]+$`, the ids their applications mint). A title drafted into a uid now breaks the
    field's declared rule, so the draft leaves it unbound and the run finds the id as it did before. No framework
    change was needed: a declared constraint was already enforced on drafted values (`validate_parameters` for an
    execution command, `check_input` for a planning command). The validate-command-parameters skill says to
    declare id formats, and why.
  - A sub-task bound to a planning command runs its phases with the reviewed inputs (drafted, edited by the user, or
    `from sub-task N`) as its arguments (`review_proposals.reviewed_arguments`), never extracted again but still
    checked as a typed planning call checks them (`planning_commands.checked_arguments`: `check_arguments`, the
    `validate_extracted_parameters` hook, the `Input`'s rules).
  - A sub-task bound to an execution command runs that command with its reviewed inputs: code runs it as the plan's
    one step (`planning_phases.CodeSteps`, through the agent's command tool and the CME parameter path and its
    validation), and the agent only answers from its output. A `from sub-task N` input whose field declares its
    producer field (`from_("find_book.book_uids")`) takes that field of N's typed output, not the whole output.
  - Reviewed inputs that are refused, or that leave a required field unbound, are handled as before: the agent runs
    the sub-task, with the refusal in its context. Only a sub-task the draft never drafted for its means
    (`SubTask.drafted_means`) has its unbound values drafted at run time, by the draft's own function.
  - Every bound sub-task's shown and run values are recorded on the turn span as `subtask_bindings` (fw.turn v4,
    `SPAN_CONTRACT_VERSION` 37), with the reason for any deviation (refused or unbound so the agent ran it, drafted
    at run time, a value other than the one shown).
  - The review re-drafts a sub-task's inputs when an edit changes its means (`Proposal.revised`), so it never
    shows inputs drafted for another command. `drafted_means` is bookkeeping: it is not rendered, not listed in
    the review's field errors and not editable (`review_engine.shown_fields`, `review_hidden`).
  - The draft runs the same typed fill fallback as `typed_planning_call` for a planning command whose required
    value the extractor leaves missing or refused (`planning_commands.typed_fallback_arguments`, one planner call).
  - Measured latency (Bedrock `nvidia.nemotron-nano-3-30b`, `FW_LM_CACHE=0`, library example): drafting adds a
    median 1.2 s per sub-task (one extractor call in 19 of 22 drafts), 4.3 s median per request; a sub-task that
    reaches the typed fill fallback costs three calls, 2.6 to 3.8 s.
- **Library example and planning tutorial workflow: `overdue_summary` takes an optional `branch` and its answer
  names the branches** (fix-1744). The input (`in_request`, ignoring "the"/"branch"; words for every branch mean
  the whole library; a name that is no branch is refused with the branches) is passed to `count_overdue`, and the
  `branches` phase hands `list_branches`'s `Output` on to the answer step. Tutorial page 1 is updated. No
  `plain_utterances` changed, so no utterance is generated again; the `Signature` docstring (a seed row of the
  Library planning head) did change, so the next `fastworkflow train` retrains that head selectively. The
  current heads keep working until then.
- **Library example: `note_member.text` is `in_request`, and a note that names the member is refused**
  (fix-46mm). An invented or paraphrased note is refused and extracted once more; a text that holds the request
  around the note ("Note on Mia Chen's record that ...") is refused by an `Input` validator. Tutorial page 2 is
  updated. The `author-planning-commands` skill has the lessons of all three fixes.

- **A planning command's arguments come from the shared parameter extractor, not the planner's typed call** (fix-48np,
  stage 2). `typed_planning_call` now fills a planning command's arguments with `extracted_arguments` (the extractor
  execution commands use, on `LLM_PARAM_EXTRACTION`, with the copy-verbatim sentence for `str` fields) and runs them
  through the same `check_arguments`, `validate_extracted_parameters` hook and `Input` rules as before; a refusal is
  extracted once more with the refusal appended. The planner call now only proposes `steps_before` / `steps_after`
  for the filled call, and `check_verdicts` is unchanged. When a REQUIRED argument is still missing or refused after
  that retry, its value is taken from the planner's typed fill (`_typed_fallback`) and checked the same way; the
  fallback never overrides a value the extractor gave, never adds a value the checks refuse, and records a
  "typed fill fallback" note in the plan span's `skill_notes`. Measured (pre-registered noise-aware gate, Haiku 5.5
  on Bedrock, 149 planning requests, two fresh runs per arm, hand-judged references): arguments right 199 and 198 of
  205 against 192 and 196 for the typed call; right->wrong changes 0 and 2, within the typed call's own run-to-run
  noise (6), and in a class the typed call produces itself (a value where the request gives none); no bare surname
  dropped (14 per run); nothing the planning checks refused is accepted (38-case strictness corpus). The fallback
  fired on 6 of 149 requests per run. Tests that script the planner's typed answer now script the extractor too
  (`tests/scripted_extractor.py`).

- **The sub-task review's draft shows each sub-task's arguments, from the shared parameter extractor** (fix-48np,
  stage 1: display only). `draft_round1_proposal` fills each sub-task's inputs with the values the shared extractor
  gives on the sub-task's text (`parameter_extraction.extract_arguments`: the LLM extractor execution commands use,
  with their checks, and for a planning command `check_arguments`, its hook and its `Input`'s rules, as
  `typed_planning_call` checks them; a refused or missing planning value is read once more with the refusal after the
  text). A field whose declared producer (`from_`) an earlier sub-task runs, as its command or as a step of its
  planning command, is shown as `from sub-task N` instead of being extracted. A refusal is shown on the line as
  before. The drafted inputs (`SubTaskInput.drafted`) are shown and not run: `resolve_inputs` skips them, so the
  sub-tasks run as they did. **Off by default**: `FW_DRAFT_ARGUMENTS=on` turns it on. While `typed_planning_call`
  still produces the values that run, the two disagree on about 1 argument in 20, so the review could show a value
  other than the one that runs; stage 2 (the typed call takes the drafted values) is not landed. An extraction that
  fails leaves the inputs empty and logs a warning. Measured (gate 1b, Haiku 5.5 on Bedrock for both arms, no Jev, 149 planning requests
  from the tutorial and library test sets, two runs, hand-judged references): the shared extractor agreed with the
  reference on 403 of 410 scored arguments, `typed_planning_call` on 389 (discordant 19 vs 5; exact McNemar
  p=0.146 and 0.039 per run). The typed call accepted deictic values ("this book", "the books") that the
  extractor leaves missing; the extractor missed a bare surname twice and paraphrased a free-text note three times
  (the typed call tells the model every `str` is copied verbatim; the extractor said so only for `in_request`).
  The extractor now tells the model that each `str` field of a planning command's `Input` is copied exactly as the
  request writes it (`signatures.planning_verbatim_sentences`, the `IN_REQUEST_STR_SENTENCE`), as the typed call
  did; an execution command's fields are unchanged. Re-measured the same way: 405 of 410 against 392 (discordant
  16 vs 3; per run p=0.109 and 0.039); the paraphrased notes are gone, and the extractor still misses "Austen" in
  "list every Austen book we own" (answers it not given about one time in three).

- **Production listing is the shortlist above 7000 characters** (fix-3rsq.plan-review.2.10). The agent's listing
  uses the threshold arm: the full list up to 7000 characters, and the shortlist of the matching commands with their
  producers and navigation above it. A workflow with no trained heads falls back to the full list at every size.

- **`verify` on a bool that defaults to true asks which value the argument takes** (fix-jd9o.9).
  Before, the check asked "Does the request ask against this?". Jev read that double negative close
  to a coin flip: 0.47 on one field, and 0.70 across bools that default to true. The check now asks
  "Which value should the argument take?", with the options "true: the request does not mention
  it, or says or implies it" and "false: the request says not to, or says the opposite". On a fresh,
  blind-labelled set that scored 0.97, and no field got worse. A bool that defaults to false keeps
  its wording, because neither form won there: each failed a different kind of case.
- **Navigation warns once when a command moves the workflow into a context it does not declare.** A
  warning names the command and the target, and says to declare `descends_to`. It is logged once per
  command and target in each process (fix-3rsq.10.4).
- **Assistant mode uses the same rule for planning commands** (fix-3rsq.10.8). An exactly named
  planning command that is mechanical runs. One that needs the agent is refused with the reasons,
  such as a step the agent carries out in prose, a branch decided at run time, or a `verify` check.
- **Planning commands in the listings** name their approval marker, and a planning command's
  template shows the annotated commands it calls.

- **Every trained workflow must be retrained** (fix-3rsq.9). A workflow trained by an
  earlier release refuses to load and says "retrain with `fastworkflow train`". The first
  train after upgrading is a full retrain.

- **The reserved "not here" class is one seed per foreign command** (fix-3rsq.9.6). Each
  context's `wildcard` (not-here) class is built from one hand-written seed of every command
  that is not one of the context's own or inherited labels, planning commands included.
  Ancestor sampling and the ratio fill are gone. The internal CME workflow has no not-here
  class. `--regenerate-utterances` chooses the seeds again.

- **Confident global commands run first for natural language** (fix-3rsq.9). For a request
  in natural language, the global scope is asked before the current context. If it names one
  command with confidence, that command runs, bound to the root object. Otherwise the
  context's own scope is asked and the climb continues as before. Exact command names are
  unaffected: they take the nearest scope.

- **A bare value ends the lookup** (fix-3rsq.9). When a context answers `parameter_value`, no
  enclosing scope is asked about the request.

- **The planner and executor listings show enclosing and global commands** (fix-3rsq.9). The
  planner's list shows the commands of enclosing contexts and the global commands as callable
  here, each with its scope. A plan never names a command the executor would refuse.

- **Navigation messages name the root context** (fix-3rsq.9). A message about going back
  up names the root context on the way back, for example when a record was opened under the
  root.

- **Re-issuing "open this record" from inside that record runs in place** (fix-3rsq.9). A
  command that opens the record the workflow already stands on runs there, instead of being
  refused "already in context".

- **Authors: one-word command names reach across the path** (fix-3rsq.9). The first word of
  a request is matched against command names along the whole path. A one-word command name in
  an enclosing context can capture a request that starts with that word. Review such names.


- **Skills are planning commands, by name** (fix-3rsq.8). Modules:
  `skill_commands` → `planning_commands`, `skill_phases` → `planning_phases`,
  `skill_preview` → `command_preview`. Classes: `Skill*` → `PlanningCommand*`
  (`SkillFormatError` → `PlanningCommandFormatError`, `SkillCommand` →
  `PlanningCommand`). Functions: `load_skills` → `load_planning_commands`,
  `warm_skills` → `warm_planning_commands`, `match_skill` →
  `match_planning_command`, `plan_skill_call` → `typed_planning_call`.
  Folders: `docs/tutorials/skills/` → `docs/tutorials/planning_commands/`,
  `docs/skill_*.md` → `docs/planning_command_*.md`, the
  `author-workflow-skills` coding skill → `author-planning-commands`. Log,
  error and CLI messages say "planning command". Span names, span attributes
  and saved session keys keep their `skill` names.

- **`PlanGenerator.__call__` is `__phases__`** (fix-3rsq.8): the method that
  orders a planning command's phases is `__phases__`, and a `PlanGenerator`
  that defines `__call__` fails to load with "PlanGenerator defines __call__;
  rename it to __phases__".

- **Planning commands live in `_commands/`** (fix-3rsq.7,
  `fastworkflow/workflow_agent.py`, `fastworkflow/command_directory.py`,
  `fastworkflow/skill_preview.py`). A planning command is a file in
  `_commands/` (root or one context folder) with a top-level `PlanGenerator`,
  beside the execution commands; the split settings file is
  `_commands/_split.py`. To migrate, move each `_skills/` file, with the `_`
  helpers it imports, to the same place under `_commands/`, make sure any
  script that regenerates `_commands/` preserves them, and regenerate pinned
  previews (`fastworkflow command preview <workflow> --out <dir>`), whose
  source line names the new path.

- **A step may run a planning command at load** (fix-3rsq.7,
  `fastworkflow/workflow_agent.py`). The load-time step and phase-source checks
  read the signatures of planning commands as well as execution commands, so a
  planning command whose step runs another planning command loads.

- **A prompt stored as pieces is no longer also kept as a 16 KB prefix**
  (fix-ajir.37): an `fw.llm.call` that records `prompt_slots_ref` keeps only
  the cut envelope of `messages` (`value: ""`, `replaced_by:
  "prompt_slots_ref"`; length and sha256 unchanged), as a call blanked by the
  trajectory manifest already did. The prompt is read from the pieces
  (`prompt_as_sent`, `/api/prompt/…`, "LLM input as sent"). About 5% of a
  heavy store's file. When two enrichers blank one envelope, the first keeps
  its `replaced_by`.

- **Skill API surface** (fix-ajir.19): `fastworkflow.skill_phases.__all__` is
  the author-facing API (`Phase`, `concatenated_steps`, `fact_from`,
  `facts_text`, `PhaseError`, and the helpers a workflow's tests use to check
  its skills without a model); the other names stay importable but are the
  framework's. A skill `Input` field may be `Optional[str] = None`: the planner
  sees a str that defaults to empty, and `steps()`, `plan()`, the hook and the
  validators get None when the request leaves it out. A `str` default such as
  `"NOT_FOUND"` is still a value written into the steps (now documented).

- **The finish check runs on every run that has a plan** (fix-3xts follow-up):
  it no longer waits for `FW_FINISH_CHECK`, and it reads plan steps against
  their commands' runs only. A run with no durable archive gets no note
  (`reason: "no archive"`) instead of every step reported as not run.

- **Finish check: fewer false "not run" notes** (fix-uyab, part):
  an archived run counts for the command its text resolved to, read from the
  session's action log (`resolved_command_names`; `check`, `attribute_rows`
  and `review_finish` take `resolved=`), so an alias satisfies its command's
  step; a step with "(skip when ...)", "(skip if ...)" or "(skip unless ...)"
  after its command is conditional; and a step that writes an argument right
  after its command (`command key=<...>`) is not satisfied by a run of the
  command with no arguments at all.

- **A skill call's extra step is kept for a synonym its command uses**
  (`fix-9x93`; `skill_commands.command_texts`, `command_descriptions`,
  `command_utterances`): `filter_extra_steps` (`texts=`) matches the request's
  open words against a command's name and the words that recur in at least two
  of its texts (the first sentence of its catalog description and each of its
  `plain_utterances`; a command with one text gives that text's words), not
  the name alone, so "every invoice" now keeps `list_bills` whose utterances
  say "invoices". `plan_skill_call` builds the texts from the catalog and the
  workflow's routing definition (no model call). "please", "want", "need" and
  "has" joined the filter's stop words.

- **Every experiment pins a benchmark version** (`fix-ujat`): the store and
  `ExperimentController.create_experiment` refuse an experiment without
  `benchmark_id`, `benchmark_version` and `benchmark_digest_sha256`
  (`MissingBenchmarkPin`). An unpinned experiment could carry any task ids
  and sat in the Benchmarks tab beside the real benchmarks, with a contest
  and a winner of its own. Ad-hoc work is plain conversations (`/initialize`
  with no experiment bootstrap), listed under **ad-hoc conversations**.
  Removed: the "Experiments without a benchmark" rail branch and the
  ad-hoc comparison group (`selection.GROUP_ADHOC`);
  `comparison_group_identity` refuses an unpinned row. An older store's
  unpinned experiments are left off the rail and their turns list with the
  ad-hoc conversations.

- **Experiments driven by a user simulator** (`fix-va9v`): an experiment can
  be created with `user_simulator: true` (UI registration
  `POST /api/benchmarks/<id>/experiments`, duplicate, or
  `ExperimentController.create_experiment(user_simulator=True)`). Its
  simulator turns each task prompt into its own utterances, so its runs'
  first messages are not checked against the prompts: validity reads
  `simulated_user` instead of valid | invalid. Completeness is still checked.
  The flag is set once, at creation; a registered experiment takes it from
  its registration. It shows read-only on the experiment and registration
  pages and in their API responses. **Schema v10** adds
  `experiments.user_simulator` and `experiment_registrations.user_simulator`.
  A v9 store is refused, as with every older schema, and is not migrated.

- **Benchmark experiments are checked against their version** (`fix-mgoi`):
  every experiment that names a benchmark version must declare exactly that
  version's task IDs, whether or not it was registered in the UI (before, only
  UI-registered ones were checked). Each recorded experiment now reports two
  verdicts, derived from its attempts and recorded turns: **complete |
  incomplete** (every benchmark task got its declared runs) and **valid |
  invalid** (every run's first message matched its task's saved prompt; tasks
  without a saved prompt are not checked). Both show on the benchmark page's
  experiment cards with "N of M tasks", and on the experiment page with the
  runs that are short or that sent another prompt. A store verdict of
  `invalid` for missing runs (`attempt_shortfall`, `never_completed`) now
  reads "incomplete" in the UI.

- **Experiments and winners are partitioned by benchmark version**
  (`fix-873a`): each version of a benchmark is its own contest, so the Studio
  lists one version's experiments at a time (rail: benchmark → version →
  experiments) and each version has its own winner. The winner is now plain:
  `POST /api/experiments/<id>/winner` sets it, `DELETE` removes it, and having
  no winner is normal. Removed: the automatic first-experiment winner, the
  `keep`/`undecided` decisions and `expected_selection_id` on the winner,
  `POST .../winner/decisions`, `GET /api/benchmarks/<id>/experiments` (now
  `.../versions/<v>/experiments`), and the refusal to delete the current
  winner (deleting it leaves the version with no winner). Existing live DBs
  are not migrated: experiments already in a cross-version group stay there.
  `create_experiment`'s
  `initialize_winner` is renamed `join_comparison_group`. Per-task best runs
  are unchanged.

- **The observability record bounds itself in long-lived servers**
  (`fix-nczr`): the writer re-runs the retention prune hourly instead of only
  at recorder startup, and once only turn records are left over
  `FW_OBS_DB_MAX_BYTES` the oldest finished non-experiment turns are evicted
  whole, so the cap is a real bound. No new settings. A malformed `FW_OBS_*`
  integer now logs a warning, and so does an unsealed experiment holding the
  file over the cap.

- **`fastworkflow skill preview` is now `fastworkflow command preview`**
  (fix-3rsq.5, `fastworkflow/cli.py`). There is no `skill preview` alias. Every
  app workflow's pinned previews go stale, so regenerate them with
  `fastworkflow command preview <workflow_folder> --out <dir>`.

- **Planning command previews show calls and depth** (fix-3rsq.5,
  `fastworkflow/skill_preview.py`). A preview adds a `Calls:` line (the commands
  its steps call, or `none`) and a `Depth:` line: the longest chain of
  planning commands from it, a lower bound while open steps name no command.
  The `Kind:` line is gone.

- **`process_action` refuses while a question waits for the user** (fix-3rsq.5,
  `fastworkflow/workflow_execution_context.py`). A direct action sent while
  `ask_user` waits for the reply returns "A question is waiting for the user's
  answer; reply to it before running an action." The suspended turn is left as
  it was; the user's reply resumes it.

- **The typed planning call is shown a trimmed list of commands** (fix-3rsq.6,
  `fastworkflow/workflow_agent.py`). Each command appears with its name, the
  first sentence of its description and its `parameters:` line, which cut the
  call's prompt by about 79% with no measured loss. The text planner still
  sees the full list.

- **Parameter extraction treats placeholder values as not given**
  (fix-3rsq.6, `fastworkflow/utils/signatures.py`). A value that is the name
  of a command (the called one's, or another's in identifier form), the string
  `None`, or a free-text value that is only a pronoun or only a kind word or
  field name of the workflow counts as missing, so the missing-parameter path
  asks for it. A field whose description lists its choices ("One of: ...") or
  whose labeled examples hold kind words is exempt from the word screen.
  `fw.nlu.param_extraction` records `command_name_values` and
  `word_screen_values`.

- **A planning command typed by name is matched by name** (fix-3rsq.6,
  `fastworkflow/_workflows/command_metadata_extraction/intent_detection.py`).
  Planning command names join the exact-match set and the cross-context
  inventory, so they no longer fall to the classifier, which has no labels for
  them.

- **Span contract v30** (fix-3rsq.6, `fastworkflow/tracing.py`):
  `fw.planner.plan` / `fw.planner.replan` v8, `fw.agent.execute` v3 and
  `fw.nlu.param_extraction` v7.
- **`@phase` with both `output=` and a return annotation is a load error** (fix-3rsq epic note, D). The error names the phase: use the return annotation when the facts type is fixed (or a union), and `output=` only when the type depends on the input.
- **`fastworkflow command preview --check` warns on a `str` input whose description lists kind words** (fix-3rsq epic note, H). A warning, not a failure; if the set of kinds is fixed, type the field as a `Literal`.

### Fixed

- **FW_LM_CACHE=0 also turns off the Jev classifier's response cache** (`dspy_utils.lm_cache_enabled`, `workflow_agent._jev_lm`). Jev's LM was built with `cache=True` regardless, so repeated experiment attempts replayed earlier Jev answers (937 of 1,233 Jev calls in one three-run benchmark were cache hits) and run-to-run variance was understated.

- **A split whose sub-tasks field has no numbered item is retried once, not taken as the request** (fix-variance, `workflow_agent.split_into_subtasks`): a visibly broken reply gets the existing retry at temperature 0.7; two such replies leave the request whole, and a genuine one-item split is still returned verbatim.
- **A planning command call whose first phase's lookup finds nothing is planned again once** (fix-variance, `workflow_execution_context._restart_after_empty_first_phase`, `planning_commands.reextracted_arguments` / `replanned_call`, `argument_checks.PHASE_FAILED_EXTRACTION_NOTE`): the arguments are extracted again with the phase's observation after the request, and the call restarts only when they differ; the restarted phases carry `reextracted` (span contract v40).
- **Verify options with duplicate labels build, so the check runs** (fix-variance, `planning_commands._distinct_labels`, `_check_one`): the first option of each label is kept, and a check that is still skipped (`check_verdicts`) is logged at INFO with its reason.
- **A backslash escape of punctuation in a key=value value is read as the character** (fix-variance, `parameter_extraction.unescape_punctuation`, `ParameterExtraction._extract_parameters_from_key_values`): `\@` reads as `@` and `\_` as `_`; other backslashes are kept.
- **Verify classifier calls are traced under the turn, and their verdicts are on the planner span** (fix-verify-finish, `planning_commands.check_verdicts`, `typed_planning_call`): the worker threads run under the submitter's context, so each call leaves an `fw.llm.call` span; `skill_notes` lists each verdict read (span contract v39).
- **A request split is cleaned before it runs** (fix-5kz5, `workflow_agent.split_into_subtasks`, `split_merge.without_repeated_clauses`): a numbered list written inline after the model's reasoning gives one sub-task per item, a clause the model wrote twice inside a sub-task is written once, a sub-task the model listed twice is one job, and a request that comes back as one job is returned as the user wrote it.
- **The agent's command tool refuses a blank command, or one that names the tool itself, unrun** (fix-wfxt, `workflow_agent.execute_workflow_query`, `command_executor.invoke_command`, `run_listing.head_answers`). Blank text reached intent detection, whose predict raises `Input text cannot be empty` and ended the turn, and `execute_workflow_query` as a command was classified as an utterance; both now return a failed step that tells the agent to name a workflow command.

- **A facts field typed with a command's `Input` fills from the run's input** (fix-3rsq.15.5, `typed_phase_facts._role_for_model`). The run-time fill passes no command signatures, so such a field was filled from the command's Output and failed validation, breaking the phase. A command's `Signature.Input` is now known by its class name.

- **A planner that takes only one temperature now splits requests** (fix-z62t, `dspy_utils.call_dropping_rejected_params`, `workflow_agent.split_into_subtasks`). The splitter calls the planner at temperature 0.0 and retries at 0.7. Bedrock Claude Haiku 5.5 takes only `temperature=1`, so litellm refused both calls before sending them. The error was caught, every request ran whole, and each turn logged the same warning. Nothing set `litellm.drop_params` outside `ChatSession.start_workflow`, so the FastAPI server and other direct `WorkflowExecutionContext` users always hit this. Now a call that litellm refuses for a parameter (`UnsupportedParamsError`) is sent once more with `drop_params=True`, and later calls on that model in the process are sent with it from the start. A model that takes the temperature is called exactly as before, with no `drop_params` added (adding it to every LM would move native `openai/` and `anthropic/` models onto LiteLLM). When the temperature is left out, the splitter's retry skips the response cache so it is a fresh answer. The observation search (`search_memory`, temperature 0) uses the same fallback. A split that fails is logged at WARNING once per process for each planner model and root cause, and later at DEBUG. Live: 5 two-job library requests with Haiku 5.5 as planner, 0/5 split before and 5/5 after, for $0.0016.

- **A plain `str` field that declares a default takes it when the extractor leaves it unstated**, instead of being reported missing and asked for. `default_unfilled_optional_strs` gave defaults only to `Optional[str]` fields, and the missing check counts only `Optional[...]` fields as optional, so `reason: str = "ordered by mistake"` (retail `cancel_pending_order`) or `branch: str = ''` (library `overdue_summary`, `count_overdue`, `library_hours`) asked the user when the model answered NOT_FOUND. A field whose default is the NOT_FOUND marker itself (the old required idiom) is still reported missing. Planning commands already gave a missing argument its default.

- **Two independent jobs in one request are no longer joined back into one sub-task** (fix-bydz, `split_merge.merge_subtasks` `same_job`, `workflow_agent._same_request_check`). The split model returned "Who wrote Dune?" and "Who has Dune out?" for "Who wrote Dune and who has it out?", and the merge's rule 3 (a part naming no subject, or the same subjects as the part before it, is no new job) joined them, so only one job ran. With `JEV_API_KEY` set, rule 3 now asks Jev whether the two parts are separate requests or steps of one, and joins them only when Jev says one request with probability at least `SAME_REQUEST_THRESHOLD` (0.2); "find X, then open it" is still joined. Without the key, or when the Jev call fails, rule 3 joins as before. A limit sentence ("Apply none of them.") is joined without asking. `split_merge` itself still makes no model call: the decision is passed in as a callable.

- **The conversation summary is no longer part of the request the splitter splits and the merge returns** (fix-bydz, `split_into_subtasks(..., conversation=)`, `merge_subtasks(..., context=)`). The earlier turns' summaries were prepended to the request ("conversation summary: ... new_user_query: ..."), so when the merge joined everything back it returned that whole text as the one sub-task, and the summary's names changed how a request merged. The splitter now gets the user's new message as the request and the earlier turns as a separate `conversation` input (present only when there are earlier turns, so a first turn's prompt is unchanged), which it uses to resolve words such as "its loans" after a turn about Dune. The merge treats only the new message as the request; it reads the conversation only so that a name a sub-task takes from it is not dropped as an invented record. An unsplit request still runs with the summary, as before.

- **Parked pending state of a deleted or archived conversation is dropped** (fix-ayez, `WorkflowExecutionContext.drop_parked_pending`, `run_fastapi_mcp/utils.py` `prune_parked_pending`). The state is pruned against the observability store when it is saved, before a conversation id is minted, and when a saved blob is restored, so a reused id cannot pick up a deleted conversation's state. The archive and delete routes live in the separate chatbot server, so the prune runs at save time rather than at the delete.

- **A new conversation no longer answers a previous conversation's paused question or approval** (fix-newconv-pending). Questions and reviews are parked with their conversation and come back when it is active again; approvals are cancelled.

- **An execution command's extracted values are checked against the request, as a planning command's arguments are** (fix-qjf4, `fastworkflow/utils/argument_checks.py`). When the LLM extractor fills an execution command's parameters, each value it gives is checked against the command text it read (the user's message in assistant mode, the agent's command in agent mode; earlier user messages are not counted, since the extractor never sees them): a `str` must be written there, ignoring case and Unicode dashes, and takes the request's spelling; punctuation alone, a template token (`{name}`, `NAME_1`, "unspecified"), an invented example value ("John Doe" the request does not write) or a copied description example is refused; a `str` whose allowed values live in `json_schema_extra={"enum": [...]}` or in a `One of: a, b` description must be one of them (the declared spelling is taken, and a `json_schema_extra` enum is now listed to the model as its valid values: fix-1pfu.enum-in-extra); an `int` must be a number the request writes, when it writes any. A refused value sends the extraction back once with the refusal appended (as `typed_planning_call` does with `REFUSED_CALL_NOTE`); a value still refused is treated as not given, so a required field is asked for and an optional one takes its default. A value that is not given (including an absent `Optional[int] = None`, which the planning rule refused when the request wrote two numbers) or equal to its default is not checked, and an `int` is refused, never replaced by the one number the request writes. Exempt from the request check: types other than `str` and `int` (dates, floats, lists), a field with a `pattern`, and a field marked `json_schema_extra={"in_request": False}` for a value converted on purpose (a date from "next Monday"). Planning commands keep `check_arguments`; `FW_EXTRACTION_ARGUMENT_CHECKS=off` turns the checks off. Span contract v36: `fw.nlu.param_extraction` v10 records `argument_check_refusals`, `argument_check_retry`, `argument_check_refusals_final` and `argument_check_respelled`. Measured offline on the app's extraction replay: 0 of 1,189 values refused in passing Haiku runs (0 of 974 calls would retry); on 468 Nemotron cases, 32 of 107 wrong values caught with 0 correct values refused; retries on 101 of 738 Nemotron calls.

- **An HTML-escaped `&lt;UNKNOWN&gt;` from the extractor is the not-given marker too** (fix-3koe). Claude on Bedrock sometimes writes the fix-1pfu marker with its brackets escaped; the value is now HTML-decoded (repeatedly, at most three rounds, so `&amp;lt;UNKNOWN&amp;gt;` counts) before it is matched as the marker or as a bracketed placeholder, for a string and for list items. A value with entities but no bracket shape (`AT&amp;T`) keeps its text.

- **Two workflows in one process no longer share command classes or modules** (fix-3rsq.phase10-routing-class-cache). The command-class cache is keyed by workflow folder and command, and each folder's command modules load under a namespace from its resolved path, so two same-named folders no longer share modules or relative imports. Persisted parameter-example cache keys are unchanged.

- **Parameter extraction maps `<UNKNOWN>` to "not given", so unstated arguments are asked for** (fix-1pfu). A `<UNKNOWN>` (or bracketed unknown variant) from the model now becomes "not given" (`NOT_FOUND`, or `[]` for a list), instead of running as the value `UNKNOWN`. The JSON schema is kept for its type checks. Measured on Bedrock: retail 96.6% exact cases vs 71-76% before; airline 96-97%.

- **Held-out planning requests no longer repeat training rows** (fix-3rsq.10.17). The test-set
  builder for planning-command matching dropped held-out requests that matched rows the trained
  version was built from. Its measurements were optimistic before this fix.

- **Live distillation's student pass no longer starts from the teacher's end
  state.** The workflow snapshot shared the live context dict, so restoring it
  restored nothing. The student's commands are also kept off the command-trace
  queue, so a host reading it sees one trajectory, not two interleaved.

- **A clarification reply fills the field it was asked for** (fix-mbkw).
  When parameter extraction asks for a missing or invalid field, the reply is
  merged into the asked fields (stored as `NOT_FOUND`, or a required field
  still unset) before any unset Optional field: "Ann" for a missing `name` no
  longer lands in an Optional `filter` declared before it while `name` is
  asked again. A comma-separated reply with one part per asked field fills
  those fields. With no Optional field unset, the merge is unchanged.
- **An unmentioned `Optional[str]` reaches the command as its default**
  (fix-3t6p, the str analogue of fix-7t0q). On the LLM path an `Optional[str]`
  field the request does not give came back as the text `NOT_FOUND` (or
  `None`) and reached the command as that value, while the key=value and XML
  paths gave the default. `validate_parameters` now gives such a field its
  declared default (None when it declares none;
  `signatures.default_unfilled_optional_strs`). Required fields are unchanged:
  `NOT_FOUND` there is still reported missing and asked for.
- **A misspelled phase parameter with a default fails the load** (fix-ajir.11).
  A `steps_fn`, `when` or `until` parameter defaulting to `None` must name an
  earlier phase with an output in at least one plan the placeholder inputs
  give; `lambda find, recrod=None: ...` no longer loads and silently takes the
  "not found" branch. A parameter with another default (`kind=kind`) keeps its
  value and is not checked. `check_bindings` returns what it saw of them.

- **An answer-only reply that cannot be parsed twice no longer fails the turn**
  (fix-ajir.8): `answer_only_answer` writes the answer from the steps
  (`answer_from_steps`), as it does for an empty reply; the list check and the
  code-written layout (`bulleted_answer`) apply to it.

- **One malformed skill file no longer fails every turn** (fix-ajir.3). A skill
  file whose declaration is malformed (or whose name is not an identifier) is
  logged as an error and skipped, as one that does not import already was; the
  workflow's other skills load, and the result is kept for the process instead
  of every skill being imported again on each turn. `fastworkflow command preview`
  (with or without `--check`) fails naming each skipped file and its error.

- **Command modules that import other command modules load safely from
  several threads** (fix-nhhq, `python_utils.get_module`). Loading a command
  file by path always executed a fresh copy and swapped it into `sys.modules`
  without Python's import lock, so a concurrent `from ..Ctx.mod import X` in
  another command module could get the half-executed copy ("cannot import name
  X"); and a load that failed left its broken module in `sys.modules`, so every
  later import of it failed the same way for the rest of the process. The
  loader now takes the module's import lock, reuses a module already imported
  from the same file (re-executing it in place only if the file changed on
  disk), marks a fresh module initialising while it runs, and removes it from
  `sys.modules` if it fails.

- **The size-cap prune no longer deletes a running turn's offload evidence**
  (fix-q2fy, `ObservabilityStore.prune`). A turn's record is written when it
  ends, so the cap now evicts offload evidence only of turns with a finished
  turn record; evidence of a turn that may still be running (or suspended)
  goes only by the age horizon, which also clears a crashed turn's orphans.
  The bytes it holds while the DB stays over the cap are reported as
  `in_flight_bytes` in the `prune_over_cap_bound_bytes` diagnostic. No schema
  change.

- **A question back or a hesitation no longer reads as stop_asking** (fix-jd9o.12, `workflow_agent.classify_user_reply`, `ClassifyReply`). `stop_asking` now needs Jev's reading and an explicit request to stop being asked ("stop asking", "just do it", "don't ask me again", "never mind"), so `ask_user` stays available for the turn after a question or a hesitation.
- **A near tie between two values is no longer auto-applied** (fix-jd9o.10, `DatabaseValidator.fuzzy_match`, `near_tie_margin`). A unique match is applied only when no other candidate scores within 0.08 of it (edits / length); otherwise the result is a suggestion list with every candidate within the margin, so the hook asks the user to choose. A clear winner still applies.
- **`--startup_action` is a JSON file path, or an inline JSON object** (fix-3rsq epic note, F). The help and the server comment said "JSON string"; `fastworkflow.load_startup_action` reads a path, or an object when the value starts with `{`, for `run` and `run_fastapi_mcp`.
- **Planning number reading matches the execution side** (fix-3rsq epic note, numbers). `"1,000"` was refused for 1000 and `"-5"` was read as 5; the planning check now uses `argument_checks.written_numbers`.
- **The turn-frame path refuses one value given to two required str inputs of a planning command** (fix-3rsq.check-roles-one-step). `validate_parameters` runs the role check the typed call already runs, with the same rule: every required `str` input.
- **Dependencies** (Dependabot): black 26.5.1 → 26.10.1 and setuptools 83.0.0 → 84.2.1 in `poetry.lock`; the resolver also moved urllib3 2.8.0, httpcore2/httpx2 2.13.1, litellm 1.95.1 and typesafe-sdk 0.7.4.

## 3.6.0 — DSPy 3.4, request splitting, workflow facts on classes

### Added

- **Request splitting** (`b647f25`): the agent splits a request into
  independent sub-tasks (workflow skills from `_skills/` as job types,
  optional `_skills/split_instructions.md`) and runs them one by one; the
  25-step cap hands a sub-task to a fresh executor (at most 2 hand-offs).
- **Execution guards**: multi-command calls are refused, a command that
  returns the same result again is blocked for a step, and unparsable
  replies and LLM timeouts are recovered as bad steps.
- **`LLM_TIMEOUT_SECONDS`** bounds each LLM call (default 120); parameter
  validation hooks may declare `command_text` to receive the command as written.

### Changed

- **dspy is required at `>=3.4.0,<3.5`** with the `typesafe` extra. Every
  module imports litellm before dspy, and `import fastworkflow` repairs
  DSPy's lazy `openai` stand-in when dspy was imported first, so a bare
  `import fastworkflow` no longer loads litellm. Provider cache misses are
  recorded as misses again (DSPy 3.4 flags only hits).
- **`workflow_runtime.json` is retired** (`c4c901b`): a context's callback
  class declares `occupiable = False`, a command's ResponseGenerator declares
  `descends_to` / `descend_parameter`; workflow identity is the
  framework-computed content hash.
- **Observation offloading is simplified** (`4257d2a`): observations are
  saved once per step and offloaded when the whole executor prompt exceeds
  `FW_TRAJECTORY_MAX_BYTES`. **Observability schema v9**: offload rows lose
  `scope_id` / `offload_order`, `offload_subjects` is dropped.
- **The initial planner gets every prior turn summary** instead of the last
  trajectory; the planner and agent tools get prescriptive context navigation.
- `POST /post_feedback` and `GET /feedback` accept a retired execution key
  ([R9]); `/post_feedback` returns the turn's comments.
- **Observation handles use the ReAct step index** (`O0`, `O1`, …): execute ordinals,
  `ordinal_offset`, forced-replan continuation segments, and `alias_conflict` are
  removed; max-iters exhaustion follows the base ReAct loop.

### Security

- Floors: `transformers>=5.17.0` (CVE-2026-75104, CVE-2026-80047; pulls
  tokenizers 0.23.3), `anyio>=4.14.2` (CVE-2026-63374, CVE-2026-64847),
  `fsspec>=2026.6.0` (CVE-2026-104851), `multidict>=6.9.1` (CVE-2026-104874).
- OpenVEX v7 (`security/vex/fastworkflow.openvex.json`) marks not_affected:
  litellm CVE-2026-12772/12795/12796 (proxy-only, fixed after 1.82.2), the
  transformers ZDI checkpoint batch CVE-2025-14921/14924/14926–14930, and
  torch CVE-2026-4538, CVE-2025-3000/3121/3136/4287/55554.

Releases before 3.4.0 were announced in their merge-commit subjects
(`feat: v3.2.0 — observability store, chatbot debug UI, …`) and are recoverable
with `git tag` and `git log --first-parent main`. This file starts at 3.4.0; it
does not backfill them.

## 3.5.1 — agent observation and tool-selection fixes, exact prompts in the debug UI

### Added

- **The exact prompt of an over-cap LLM call** (`fix-ra63`): an `fw.llm.call`
  whose `messages` exceed the 16 KB attribute cap is split at its DSPy field
  markers and each distinct piece is stored once per turn in a new
  `prompt_slots` table (additive; no schema version bump). The span carries a
  `prompt_slots_ref`, `ObservabilityStore.prompt_as_sent` rebuilds the messages
  and checks them against the recorded digest, and the debug UI shows them
  under "LLM input as sent" (`/api/prompt/…`).
  Pieces are credential-scrubbed and removed by prune,
  forget-channel, clear-conversations and restart-attempt.

### Changed

- **Capture profiles and context handles are gone**: `FW_OBS_CAPTURE_PROFILE`
  and the manifest `capture` field are removed (a manifest that still declares
  `capture` or `handle_projector` fails validation); recorded values get the
  credential scrub only. Span contract 10 (`fw.command.execute` v4,
  `fw.agent.tool_call` v2) records `context_before` / `context_after` as the
  plain context type name instead of a handle mapping. **Observability schema v8**: `experiments` and
  `offload_evidence` lose `capture_profile` / `capture_policy_version`, and the
  `sealed_turn_comments` control table is dropped (see Removed); a v7
  store is refused on open like every older one (a one-off
  `migrate_obs_v7_to_v8.py` at the repo root converts existing stores).
- **The observation line says where a command ran and whether it moved the
  context** (#86): `Observation O3 (execute_workflow_query ran in Directory)`,
  with `; and resulted in a context change` when it did. The root context
  prints as `global`, and a command rejected before dispatch still gets its
  clause.
- **dspy is required at `>=3.3.0,<3.4`** (`fix-5sm7`, `fix-cbjx`): 3.3.0 added
  the JSON-retry hook that keeps the available commands in the agent's retry
  prompt, and 3.4.0's lazy `openai` import breaks `import dspy; import litellm`.

### Removed

- **The workspace viewer and the blinded review sidecar** (`fix-0gh0`):
  `run_chatbot --workspace-manifest`, the picker's workspace-manifest list,
  `/api/workspace/*`, `/api/select_workspace`, `/api/review/*`, `/trace`,
  `fastworkflow/review/` and `observability/workspace.py` are gone, as are the
  navigation nodes' `source` field and the feedback response's `read_only` /
  `annotated` flags. Comments always go to the workflow's live database, so
  the `sealed_turn_comments` table that only workspace mode wrote is dropped.
  Experiment sealing is unchanged: `seal_workspace_evidence` still writes
  `sealed_archives`, and `selection.store_for` still reads a sealed member's
  archive.
- **`fw.agent.step` contract v4**: adds `repaired_tool_name`.

### Fixed

- **A workflow command named as the agent's tool runs** (`fix-8q7a`): when the
  model writes `next_tool_name: open_directory` and that command is listed for
  the current context, the step runs as the `execute_workflow_query` call it
  meant instead of becoming an invalid-tool step (three of which end a turn).
- **A moved or reinstalled fastworkflow no longer breaks every turn**
  (`fix-u2zw`): a persisted `command_directory.json` whose recorded module
  paths no longer exist is rebuilt instead of failing with "Could not import
  module from path".
- **`finish` called with arguments finishes** (`fix-njhf`): arguments the model
  passes to `finish` (`analysis=...`, `command=...`) are ignored instead of
  raising "Arg X is not in the tool's args", so the finish check runs.

## 3.5.0 — observability debug UI hardening and winner-selection fixes

The adversarial review of the `run_chatbot` observability UI (`fix-hzux`) is
resolved, and experiment winner selection no longer has a dead end on deletion
or recovery.

### Added

- **Process logs in the UI** (`fix-hzux.3`): the spawned FastAPI server's and
  training's logs are reachable from the debug UI instead of "the terminal".
- **Parent watch for the FastAPI child** (`fix-hzux.4`):
  `run_fastapi_mcp --parent_pid` exits when `run_chatbot` dies uncleanly
  (SIGHUP, SIGKILL, crash), so the next launch no longer finds an orphan on its
  port.
- **Derived-turn cache** (`fastworkflow.observability.derived_cache`,
  `fix-hzux.1`): `/api/turns` reuses per-turn derivations keyed on span count
  and last row, so a warm scan recomputes only turns that gained spans.
- **`fastworkflow.observability.turn_derivations`** (`fix-cnoc`): the pure turn
  derivations (`execution_ledger`, `turn_decision_signals`,
  `is_low_confidence`, LLM-call cost helpers) live in core observability, with
  no dependency on the debug UI. `cost_rollup` lives in
  `fastworkflow.observability.comparison`. The old `run_chatbot` import paths
  re-export the same objects.

### Changed

- **`run_chatbot` split into per-domain modules** (`fix-hzux.11`): `server.py`
  and `selection_api.py` become `handler_*` modules behind one route table and
  one auth chokepoint (`fix-hzux.10`).
- **The SPA ships as ordered source parts** (`fix-hzux.12`):
  `run_chatbot/static/index.html` is replaced by `static/src/*`, concatenated
  at serve time; the wheel includes `static/src/*`.
- **The "stdlib-only" chatbot is stdlib-only** (`fix-hzux.17`): `fastworkflow`
  and `fastworkflow.experiment` import their heavy members lazily (PEP 562), so
  starting the chatbot no longer loads dspy, litellm or fastapi.
- **Navigation and the workflow picker are lighter** (`fix-hzux.6`, `.7`):
  `/api/navigation` sends summaries with an ETag, and the picker stops polling
  when it is not shown.
- **Workflow activation no longer blocks a request for seconds** or mutates
  session state other threads read without a lock (`fix-hzux.5`).
- **Initial winner election picks the group's oldest member** (`fix-kkod`), not
  whichever registration happens to trigger it.
- **A group's sole experiment can be deleted even when it is the automatic
  winner** (`fix-65ik`, part): the pointer is withdrawn with an ordinary
  `retire` decision, and the next experiment of the group is elected
  automatically. A winner whose group has other members is still refused (409).
- **Clearer selection errors**: `ExperimentSelected` and `NoCurrentSelection`
  say why and what to do.

### Fixed

- **Deleted unused experiments stay out of winner selection** (`fix-jfy5`).
- **FastAPI feedback enforces channel ownership** on reads and writes; an
  unknown turn and another channel's turn get the same 404 (`fix-bnym`).
- **FastAPI feedback resolves recorded pass selectors** and refuses spans
  outside the named pass (`fix-jxkk`).
- **Paired task feedback filters on the queried side's attempt** (`fix-ptu1`).
- **Leaked SQLite connections**: per-request observability store connections
  are closed deterministically instead of by cyclic GC (`fix-hzux.8`).
- **Request bodies are size-capped**, and a negative `Content-Length` no longer
  reads to EOF (`fix-hzux.9`).
- **`run_chatbot` reports its own failures**: access log restored,
  `logger.exception` on 500s (`fix-hzux.2`); the SPA no longer swallows errors
  in empty catches (`fix-hzux.15`).
- **Trace view and transcript stay bounded**: multi-MB span payloads render
  lazily and superseded fetches are cancelled (`fix-hzux.16`).
- **The debug rail is keyboard-operable** (`fix-hzux.14`).

### Known limits

- A permanently lost evidence store still leaves new comparison groups in its
  workflow without a winner, and a winner-less group cannot be promoted into
  (`fix-65ik`, open).

## 3.4.0 — observation offloading and search

**Observation offloading and answer-time rehydration become the framework's
behaviour for every workflow.** They are no longer modes a deployment opts into.
A fastWorkflow tool agent compacts its trajectory, keeps every observation
reachable, and answers over the evidence behind its labels rather than over the
labels themselves.

### Added

- **Observation offloading** (`fastworkflow.observation_offloading`): canonical
  `O{n}` aliases on every execute observation, an eager SQLite archive, a packed
  trajectory target with offload labels, `search_memory` over one stored
  observation, and segmented continuation with forced replans.
- **Context-instance line** (`fastworkflow.context_identity`): every execute
  observation names the context instance the command ran in, so a listing
  produced inside a context is still attributable to that instance by a reader
  that cannot use the order of the commands.
- **Answer-time rehydration** (`fastworkflow.answer_rehydration`): the extract
  call is given its own copy of the trajectory with the evidence behind offload
  labels put back, under a byte budget, so the answer is written over evidence
  rather than over pointers.
- **Finish reminder**: a `finish` action that never opened a named item of the
  request goes back to the loop once, and only while iterations remain.
  (Replaced in this release by the finish-time execution check below; the
  roster nudge that implemented it, `fastworkflow.answer_coverage`, is removed.)
- **Finish-time execution check** (`observation_offloading/finish_check.py`,
  fix-4dsr): when the agent chooses `finish`, a decision model judges, for
  every step of the turn's initial plan and every subject the request names,
  whether the turn's record shows the step carried out; unexecuted steps are
  named in one note and the agent returns to the loop -- once per turn, only
  with iterations left, and it may finish anyway. It checks execution, not
  whether the request was answered. Off unless `FW_FINISH_CHECK=jev` and
  `JEV_API_KEY` are both set (it sends the request, the plan and a redacted
  summary of every step to TypeSafe); fails open to an unchecked finish; one
  `finish_check` offload event per finish and an `fw.finish_check` span.
  Measured offline on 82 recorded downstream-workflow attempts it was not tuned on (910
  labelled step x subject pairs, pre-registered): precision 0.77, recall 0.89.
  Install with the `jev` extra.
- **Structured plan** (`fastworkflow.turn_plan`): with the finish check on, the
  planner returns its steps (commands, sub-steps, optional and user-gated
  flags) and the request's subjects as data, and the agent still reads a
  numbered list. A plan that does not parse falls back to the plain-text
  planner. Without the check the planner is unchanged, because the structured
  call is slower (median 12.1 s against 3.7 s on three todo-list requests with
  `cerebras/gpt-oss-120b`).
- **Context budgets** (`fastworkflow.context_budget`): one input — the model's
  context window — and every byte budget derived from it as a fixed fraction.
  `budget_provenance()` returns the input, its source and every budget.
- **Searches answered without the search model.** An archived observation of at
  most 256 bytes is returned verbatim with up to three better-matching handles
  of the turn (status `short_verbatim`). A request for every row of a listing is
  answered by copying the rows (`observation_offloading/listing.py`: aligned,
  markdown and tab-separated listings, served only when the parse is provably
  complete), cut at the answer bound with a line saying how many were shown
  (status `rows_served`).
- **Optional search router** (`observation_offloading/search_router.py`, the
  `jev` extra; `router` is kept as a deprecated alias of it): a decision-model call (TypeSafe Jev) that decides whether a
  search over a listing wants every row. Off unless `FW_SEARCH_ROUTER=jev` and
  `JEV_API_KEY` are set; what it sends is redacted by the capture policy; one
  attempt, a 2-second timeout, and it fails open to the search model. Every
  search event records its verdict. A workflow may add examples in
  `search_router_examples.json`.
- **`fw.search.route` span** (contract v1) for each routing call under a traced
  turn: the verdict, latency and tokens, never the question or the evidence.

### Changed

- **Structured planning is disabled** (2026-09-28, owner decision; supersedes
  the "Structured plan" entry under Added and the later structured-planner
  notes in this release). The planner always makes a plain-text plan, with the
  finish check on or off; with it on, the check's plan is `parse_text_plan`'s
  (`source="text"`, no subjects). The structured signatures, the
  `STRUCTURED_PLAN_GUIDE` prompt, `turn_plan.render`, the structured adapter,
  the zero-steps / parse-error fallback and the planner span's subject
  redaction are commented out, not deleted, and not behind a flag: nothing
  re-enables them. `fw.planner.plan` / `.replan` keep contract v2 (and
  `SPAN_CONTRACT_VERSION` 8): `plan_source` is only `text` or `none`, and
  `subjects` is always `[]`. The `TurnPlan` / `PlanStep` / `PlanSubject`
  models, the plan's persistence across a resume (fix-ju1v) and the
  adapter's `use_json_adapter_fallback` parameter (fix-6jzi) are unchanged.
  The tests of the structured path are skipped, not removed.
- **Known-name guard**: a known command name is never answered by a context
  that does not own it; the declining prediction carries a hint naming where the
  command lives. When no context on the chain owns it, that hint is the whole
  response and the next message goes through ordinary intent detection, rather
  than `you_misunderstood` and its clarification stage, which only matches the
  current context's commands and so could not route the command the hint names.
  The guard also covers a reply to `you_misunderstood`, which is matched against
  the same full command set; the ambiguity stage, which matches a short
  suggestion list, is still excluded. With several owners, the hint names each
  entering command beside the context it enters.
- **Threshold separation**: `write_ambiguity_thresholds` is the single writer
  for both ambiguity files and establishes a non-empty ambiguity band where the
  artifacts are produced, with `TIER_AMBIGUITY_MIN_SEPARATION` and
  `SINGLE_LABEL_RESOLUTION_FLOOR`. A tier threshold of exactly 1.0, which a
  float32-saturated sweep can pick, publishes the flat 0.99 cap instead of
  aborting the workflow's training run.
- **Workflow fingerprint scope rule v2**: a root `benchmarks/` tree and the
  runtime observability store leave `workflow_content_entries`.
  `WORKFLOW_SCOPE_RULE_VERSION` 1 → 2, so a v1 declaration reads as
  `incomparable`, not stale.
- **Synthetic utterance generation** sends `temperature` only; `top_p` is gone,
  because current Bedrock Claude models reject both together and every
  generation call was a hard `BadRequestError`.
- `fw.nlu.intent` span contract v2 → v3.
- `fw.command.execute` span contract v2 → v3: the four auto-navigation
  attributes are gone with the two-step dispatch that wrote them.
- The aggregate span-contract version is 5. Version 4's note named
  auto-navigation keys that `SPAN_CONTRACTS` does not contain; 5 is the number
  that matches those contracts. It became 6 when `fw.search.route` was added
  (no existing span changed), 7 with `fw.finish_check` and `fw.agent.step` v3,
  and is now 8: `fw.planner.plan` / `fw.planner.replan` v2 (fix-3x76).
- **Offload labels say the evidence comes back.** A label reads "Offloaded
  observation O… returned by … It is restored in full when the final answer is
  written, so search it with search_memory only for a value you need for your
  next step", and the agent's instructions say the same. The earlier wording,
  which opened with an instruction to search, is still recognised. In recorded
  runs this cut requests to search whole tables by 70-95%. (Since fix-2hxv a
  label ends with the short "Restored in full for the final answer."; the
  promise and the search guidance are stated once, in the agent's instructions
  and the `search_memory` description. Both earlier wordings still parse.)
- **Answers about an incomplete listing name a real narrowing input.** The
  search signature gains a `narrowing` input listing the producing command's
  optional, non-selecting inputs; an answer that needs rows not shown ends with
  `To reach them: <command> <input>=<value>`, or says a narrower re-run is
  needed when the command declares none.
- **Continuation allows 3 forced replans** (4 segments, a 100-step ceiling),
  up from 2 (3 segments, 75 steps). `FW_MAX_FORCED_REPLANS` moves it (see
  below).
- **Intent `signal_version`** no longer carries a threshold-semantics segment.
  It now reads `intent-classifier/<artifact version>/...`, so a version string
  identifies the artifact behind a signal and nothing else.
- **Offloading evidence lives in the observability store.** Archived
  observations, their subjects and the offloading runtime's diagnostic events
  are rows of `offload_evidence`, `offload_subjects` and `offload_events` in the
  workflow's `observability.sqlite3` (feature markers `offload_evidence_v1`,
  `offload_events_v1`; no schema-version bump). They are keyed by turn, and
  `forget_channel`, Clear conversations and retention pruning delete them in
  the same transactions that delete the turn record. Events are read back with
  `ObservabilityStore.offload_events(...)`.
- **Evidence is redacted when it is written.** With
  `FW_OFFLOAD_EVIDENCE_REDACTION=on` (the default) responses and event text are
  stored as the trace sink's credential scrub and capture policy leave them;
  `off` stores them verbatim for development. The process running a turn keeps
  the raw text of its redacted observations in memory until the turn is over,
  so the agent's own reads stay exact; a turn resumed in another process reads
  the redacted text.
- **Observability recording is always on**, for fastWorkflow's entry points and
  for programs that embed the library alike. The database is owner-only (0600
  file, 0700 directory) and pruned by `FW_OBS_RETENTION_DAYS` and
  `FW_OBS_DB_MAX_BYTES`. `get_observability_sink()` no longer takes
  `entry_point`, and returns `None` only when the store cannot be opened.
- **An execution context opens its own sink.** A `WorkflowExecutionContext`
  given no sink opens the bound app workflow's sink in `bind_app_workflow()`,
  and follows a rebind to another workflow's database. A sink passed to the
  constructor or to `set_trace_sink()` is never replaced, and an explicit
  `tracing.NoOpTraceSink()` records no spans or turn records;
  `set_trace_sink(None)` returns the context to its automatic sink. Offloading
  evidence is written to the workflow's database whatever the sink, and the
  offloading archive prunes that database once per process when it opens it.
- The `search_memory` input bound has no tuning override; it is derived from the
  search model's context window only. It is a quarter of that window (131,072
  bytes at the reference window), up from 3/128 (12,288 bytes). (Superseded
  in part by fix-deus below: the derived value is now capped at 131,072 bytes
  and `FW_SEARCH_OBSERVATION_MAX_BYTES` overrides it.)
- **An observability database from an older schema version is replaced, not
  refused.** The store has not shipped in a release before, so such a file can
  only be a local development database: opening it with the writer deletes it
  (and its `-wal`/`-shm`) and creates a fresh store in place, with a warning
  naming the path and both versions. A database from a newer build is still
  refused and never touched, and the read-only viewer refuses an older one
  without deleting it.
- **The Jev features share one client module** (`observation_offloading/jev_client.py`,
  fix-xeg1): the optional SDK import, `JEV_API_KEY`, the default model,
  redaction of what is sent, one-attempt clients and a per-process cache, for
  both the search router and the finish check.
- **A Jev feature that is asked for but cannot start says so** (fix-jdcm).
  `FW_SEARCH_ROUTER` or `FW_FINISH_CHECK` set to anything other than `jev`, set
  without `typesafe-sdk` installed, or set without `JEV_API_KEY`, logs one
  warning per cause per process and the feature stays off; an unset flag is
  still silent. Clients are cached by a fingerprint of the key, never the key,
  so a changed key builds a new client instead of reusing the old one. (More
  causes since fix-2so9 and fix-7tz5, and a flag may name a registered
  provider since fix-5uva; see below.)
- **The forced-replan bound is a setting** (fix-vd5c): `FW_MAX_FORCED_REPLANS`
  overrides the default of 3, clamped to `[0, 10]`; a non-integer is ignored,
  with a warning either way. `forced_replan` and `forced_replan_wall` events
  carry `reached_limit`, and `agent_installed` records the bound in force. The
  default rests on one downstream-workflow task, not on a measured tail across workflows.
- **Planner spans say which planner produced the plan** (fix-3x76):
  `fw.planner.plan` / `fw.planner.replan` v2 add `plan_source` (`structured`,
  `text`, `text_fallback`, `none`) and the structured plan's `subjects`,
  redacted by the capture policy. A `finish_check` event also carries a score
  table, one entry per checked step x subject (x part), capped at 200.
- **`finish_check` events are recorded for every finish an attached check
  sees** (fix-7pba), with a reason even when nothing was asked: `disabled`
  (`FW_EVAL_FINISH_REMINDERS=0`), `cap reached`, `nothing to check` (every step
  optional or user-gated), `no plan`, `no room to act`, `error`. The step count
  the note states includes the room later forced-replan segments still hold
  (`shown_iterations_left`); the two-iteration gate is still the current
  segment's.
- **Stored `finish_check` events name steps and subjects by index**
  (fix-7scj): `flagged_steps` holds the step index, the subject's index into the
  plan's subjects, its kind and `p_unmet`, never plan-step text or subject
  names.
- **Search events say which path a search took** (fix-wheb): `router_enabled`,
  `listing_parsed`, `listing_shape`, `listing_skip_reason` and `for_report` on
  every search event, so a `router` of `None` is never ambiguous;
  `related_scores` and `subject_recorded` on `short_verbatim`;
  `served_over_bound` and `trailing_lines_dropped` on `rows_served`. The
  search-observation budget moves into `context_budget` as
  `SEARCH_OBSERVATION`, and `budget_provenance()` reports it as
  `search_observation_max_bytes` beside `search_window_tokens` and
  `search_window_source`, the window it is cut from.
- **The `search_memory` description matches the path the agent has**
  (fix-8uj0): it is built with the agent, states the read bound as the byte
  count the search will apply, and, when a router is attached, says an all-rows
  search may be answered by copying rows instead of forbidding such searches.
  The router's `for_report` verdict is recorded and does not change the path.
- **Offload labels and served listings are shorter** (fix-2hxv): both end with
  "Restored in full for the final answer." instead of the full restore promise,
  which cost ~100 bytes per label and made fewer observations worth offloading.
  (Since fix-94m9 the mark is "Normally restored for the final answer."; see
  below.)
- **Narrowing inputs include defaulted ones** (fix-swqi): an input with a
  non-None default (`limit: int = 50`) is offered as a way to narrow a listing,
  not only one typed `Optional`. A required field's sentinel default
  (`NOT_FOUND`, `INVALID_INT_VALUE`, `INVALID_FLOAT_VALUE`) does not count.
- **Fewer archive reads** (fix-314g): `list_summaries` measures stored rows
  with `length()` on the BLOB, without reading their content, and an alias the
  archive has no subject for is remembered (bounded) instead of re-read on every
  related-handle lookup.
- The settings above, `FW_SEARCH_ROUTER_MODEL`, `FW_FINISH_CHECK_MODEL` and
  `JEV_API_KEY` are in the example env templates, commented out, with a
  data-egress warning (fix-9l9e); stale docs, comments and this changelog's
  span-contract number are corrected (fix-42ig).
- **Vendor calls have hard wall-clock bounds** (fix-i94q): the router's 2 s,
  the finish check's 4 s per call and 8 s per check are enforced during the
  call, not checked before it, and the check's 8 s now include building the
  ledger. Each call runs on its own daemon thread, at most 4 process-wide; a
  call with every worker busy fails at once as `VendorBusy`, one cut off at its
  cap is `CallTimedOut`, one cut off by a deadline or budget is `OutOfTime`. An
  abandoned request is never retried and never delays interpreter exit, but
  may still be billed vendor-side. The SDK's own timeout is the cap plus 0.5 s.
- **One vendor budget per turn** (fix-sotm): 10 s of time actually spent on
  vendor calls, router and finish check together, and at most 3 routing calls.
  Past either, `route` returns `router_budget` with no call and no span, the
  search model answers, and the search records `listing_skip_reason`
  `router_budget`. `vendor_ms` (the turn's running total) is on every router
  record and on a checked `finish_check` event.
- **The Jev endpoint is `FW_JEV_BASE_URL`** (fix-2so9): default
  `https://api.typesafe.ai`; https only, or plain http to a loopback address;
  no credentials, query or fragment. A rejected value warns once, without the
  URL, and turns both features off; a non-default host is logged once. The
  SDK's `TYPESAFE_BASE_URL` is ignored with one warning, so it can no longer
  redirect the key and payloads.
- **`typesafe-sdk` is pinned exactly to 0.7.2** (fix-em0l), with an SDK
  contract test on a loopback stand-in as the review gate for a bump.
- **Jev failures are diagnosable** (fix-conv): an `error` `finish_check` event
  and a router error record carry `error_status`, `error_request_id`,
  `error_code` (one machine-readable token from the body, never its text) and
  `error_stage` (`ledger`, `request`, `budget`, `check`, `note` on the check;
  `redaction`, `request`, `budget` on the router). A failure is warned about at
  most once per 5 minutes per (feature, error type, HTTP status), counting the
  ones not logged, instead of once per process; a ledger-build failure is
  logged with its traceback. No span-contract change.
- **The Jev features stay off when the capture policy would withhold what they
  send** (fix-7tz5): under a capture profile that withholds command output
  (e.g. `evidence`), an unknown profile, or
  `FW_OFFLOAD_EVIDENCE_REDACTION=off`, one warning per cause. A declared field
  policy that keeps observations whole is still allowed. A value the policy
  withholds at call time sends nothing: the finish check records the new
  reason `policy_withheld` (unwarned, `requests` 0) and the router returns the
  error `policy_withheld` (`error_stage` `redaction`).
- **One decision says whether the finish check is on for a plan** (fix-rm98):
  `workflow_agent.finish_check_active(agent)`, read by the planner. With
  `FW_EVAL_FINISH_REMINDERS=0` nothing the check adds runs -- no note and no
  structured plan -- while the checker stays attached and records `disabled`.
  The switch is read from the workflow's `fastworkflow.env` first, then the
  process; any other set value still fails the agent build, and an empty value
  now counts as unset.
- **The structured planner runs only for a turn's initial plan** (fix-5vtw);
  replans after a parameter-extraction error or an `ask_user` reply use the
  plain-text planner, and the check keeps checking the initial plan. **Its
  call no longer takes DSPy's hidden JSON-adapter retry** (fix-7eu6), which
  dropped the available-commands prelude: an unparseable reply goes straight
  to the text planner, at most 3 calls instead of 6.
  `CommandsSystemPreludeAdapter` gains `use_json_adapter_fallback` (default
  `True`, unchanged for the agent loop and intent clarification). (Since
  fix-6jzi that retry, where it stays on, keeps the command list; see Fixed.)
- **Large finish checks are bounded** (fix-az9q): a plan naming more than 12
  subjects is checked step by step only (reason `subjects capped`, no subject
  name sent); the ledger is kept under 96 KiB by dropping rows' `head`, then
  `refers_to`, oldest first; an over-long ledger is halved at most once, and a
  half still too large is an `error`. Checked events gain `subjects_capped`,
  `ledger_bytes` and `ledger_rows_trimmed`. No recorded turn is trimmed (max
  52 KB).
- **The plan survives a cross-process `ask_user` resume** (fix-ju1v): with a
  checker attached, `turn_plan` and `turn_plan_status` are session state and
  the resumed agent's step record is seeded from the suspension. A "no plan"
  event carries `no_plan_cause` (`planner_empty`, `plan_unreadable`,
  `lost_on_resume`, `not_planned`); a resume from a suspension the
  context-window fallback had cut is skipped as `ledger incomplete`.
- **The finish-check note says to skip what the user declined, and not to
  repeat or bypass** (fix-hfbr, partial; fix-03lt). Its tail now reads "Run any
  that are still needed, or say in your answer why not. Do not repeat a change
  this turn's record shows was already made, and do not make a change the user
  has not confirmed: ask them instead. Skip any step the user has since
  declined or changed. You have N steps left." Every `finish_check` event
  carries `user_replies`, the turn's `ask_user` step count. The checked plan is
  still the initial one. fix-hfbr stays open on a framework-owned approval
  gate (fix-47a9). (Since 2026-09-28 that gate is deferred and fix-hfbr no
  longer waits on it; see the next entry.)
- **The finish check only asks about provably read-only steps** (fix-hfbr).
  A step is checked only if every command it and its parts name is declared
  `read_only` in the workflow's runtime manifest (the metadata registered at
  startup, else `workflow_runtime.json`; a qualified name counts by its last
  `/` segment, at the most severe kind any key of that name declares). A step
  naming a `write` command or one the manifest does not declare is never
  asked about, its text is not sent, and it is never named in the note, so a
  false flag cannot drive a repeated or unconfirmed change. A step naming no
  command is still checked. Undeclared is treated as not read-only here (the
  safe direction for a note that asks the agent to act); the owner's
  "treat undeclared as read-only" decision was for fix-47a9's approval gate.
  **Behaviour change:** a workflow without a manifest, or with one that
  cannot be read, now has only its command-less steps checked. Every
  `finish_check` event recorded after the plan is read carries
  `unchecked_for_effect`, the steps skipped this way; when that is every
  step the check would hold the agent to, the reason is the new
  `no read-only steps` and nothing is sent. Replayed on the 82 recorded
  downstream attempts with that workflow's manifest (cached answers): write-step flags 7 to 0,
  precision 0.80, recall 0.88 to 0.87. No span contract changes; with
  `FW_FINISH_CHECK` unset nothing changes.
- **The listing parser is fail-closed** (fix-zoup, fix-36gv, fix-k56c; see
  Fixed): it returns a listing only when it is sure the rows are the whole
  listing. Its recognition is widened conservatively (fix-1593): Unicode
  column names, the compact `|-|-|` markdown separator and pipe-less
  `a | b` / `--- | ---` tables. On 4,000 random listings it refuses 702 the old
  parser accepted and accepts none the old parser refused; with the router
  off only `listing_parsed` telemetry changes.
- **Served rows fit the answer bound exactly, or go to the model** (fix-3zxk):
  see Fixed. The closing reads "rows 1-N of the M rows listed in O5".
- **Short-observation hints compare against the observation itself**
  (fix-lzdz): the header names the observation's own subject, and another
  handle is offered only when it mentions the question's words strictly more;
  all hint wordings changed. The event gains `own_score`,
  `related_lookup_failed`, `related_scope_refused` and `related_lookup_error`.
  Relatedness reads Unicode letters and digits (fix-1593).
- **Broad scopes are not enumerated** (fix-y570): under the process-default
  scope and the between-turns fallback, `list_summaries` returns nothing and the
  hint says other observations are not listed in this scope; it also filters
  by `channel_id` now. The archive's `get()`/`list()` cross-channel read under
  those scopes is fix-tyzj, still open. (Fixed since by fix-tyzj; see Fixed.)
- **Backend lines shaped like framework markers are quoted** (fix-znxq,
  verbatim-quoting part): in a short observation and in served rows (preamble,
  column line, rows), a line containing `[search_memory`, `Observation O<n> (`
  or an offload-label prefix is printed after a visible `> `. The finish-check
  part of fix-znxq is folded into fix-hfbr. (Since 2026-09-28 an adversarial
  test covers it: with a Jev stand-in answering "not executed, and applies" to
  every question and injected tool output claiming a write step did not run,
  the note names only the read-only and command-less steps, never the write
  steps, their text or the injected text;
  `test_a_ledger_that_claims_writes_went_unexecuted_never_gets_a_write_step_named`.)
- **The search evidence bound has a ceiling and an override** (fix-deus): the
  derived quarter of the search window is capped at 131,072 bytes
  (`SEARCH_OBSERVATION_CEILING_BYTES`), `FW_SEARCH_OBSERVATION_MAX_BYTES`
  overrides it (and may exceed the cap), and the search window is the smaller
  of `FW_MODEL_CONTEXT_TOKENS` and the search model's metadata instead of the
  setting outright. `budget_provenance()["overrides"]` reports the override.
- **The finish check's identifier resolution is generic, and its calibration
  is stated** (fix-ft18): `refers_to` also resolves from aligned, markdown and
  tabbed listings (first 64 KiB of each response, block by block), parameter
  values and clause tokens; recorded downstream ledgers are unchanged. Every event
  records `calibration` (the calibration tag), and a non-default
  `FW_FINISH_CHECK_MODEL` warns once per process. The structured planner's
  `kind` description no longer uses workflow-specific examples.
- **Decision-model features go through a provider interface** (fix-5uva,
  stages 1-2): `fastworkflow.observation_offloading.decision` (`YesNo`,
  `OneOf`, `DecisionProvider`, `ProviderFailure`, `StateTooLarge`,
  `OutOfTime`, `register_decision_provider`, `unregister_decision_provider`),
  with Jev as `jev_client.JevProvider`. `FW_FINISH_CHECK` and
  `FW_SEARCH_ROUTER` accept a provider name registered from code, never a
  module path; selecting one warns once that the thresholds were calibrated
  with Jev. `finish_check` events and router records gain `provider`. What Jev
  receives is the same request bodies as before, key order included, pinned by
  a golden test.
  A LiteLLM provider (stage 3) is deferred.
- **Integration tests reach real HTTP** (fix-dln2, partial): a threaded
  loopback stand-in for TypeSafe (`tests/jev_stub.py`, fixture `jev_stub`)
  drives the real SDK; the structured planner is tested with DSPy's `DummyLM`
  and the plan's cross-process resume through real `process_turn` turns.
- **The restore promise says "normally"** (fix-94m9). Default path,
  agent-visible, and **not re-measured**: the offload-label and served-rows
  mark (`labels.LABEL_RESTORE_MARK`) is now "Normally restored for the final
  answer." (was "Restored in full for the final answer."; +1 byte per label);
  the `search_memory` tool description and the `WorkflowAgentSignature`
  docstring (agent and extractor instructions) say every observation "is
  normally restored in full" and add "If the answer's evidence limit is
  reached, the oldest observations are not restored and the answer names
  them."; and the rehydration note's prefix (`NOT_REHYDRATED_PREFIX`) is now
  "Not rehydrated for the answer (evidence exists under these observations,
  but the answer's evidence limit was reached; say in the final answer that
  the rows of these observations are not included in it): ", so the extractor
  states the omission. The note appears only when the evidence budget binds.
  Labels in every earlier wording still parse.
- **`search_memory`'s narrowing inputs come from the command dispatched**
  (fix-v9jy): `_execute_workflow_query` files the qualified command each
  execute alias ran (`remember_dispatched_command`, on
  `agent.dispatched_commands`, current turn's scope only; CME commands such as
  `abort` and `go_up` are not filed), and `describe_command_inputs` uses it
  when its bare name matches, so two contexts' same-named commands are told
  apart. Otherwise, and after a cross-process resume, it falls back to the
  previous rule. No prompt, schema or event field changes.
- **`search.py` is split** (fix-vpe3): the relatedness score, related-handle
  suggestions and short-observation answer move to
  `observation_offloading/related.py`; `search.py` re-exports every name. The
  search event is built once from a shared base, so its keys come out in
  another order with the same values (stored with `sort_keys`). No behaviour
  change.
- **The decision-model wording is pinned to its measurement** (fix-8ee5):
  `tests/fixtures/decision_measurements.json` records the offline measurement
  behind the finish check's and router's published figures (calibration
  tag, model, thresholds; finish check precision 0.767
  [0.722, 0.810], recall 0.888 [0.832, 0.936] on 910 pairs over 82 attempts;
  router all-rows precision 1.0 [0.970, 1.0] on 126, recall 0.962
  [0.914, 0.984] on 131, at threshold 0.5; each with n and 95% interval) and
  the sha256 of every evidence file. `tests/test_decision_measurements.py`
  re-renders every finish-check and router question template with fixed
  arguments and fails when a digest changes, even if the golden request bodies
  were regenerated to match. The evidence itself is not in the repo; see
  Migration.

### Fixed

- A malformed model reply that arrives after a tool has already run now fails
  the turn instead of silently re-running the whole trajectory. The re-run could
  repeat the side effects of the commands already executed and leave the
  archived evidence out of step with the answer.
- A known command name followed by a newline or a tab is now recognised by the
  known-name guard and by the owning context's exact match, not only when the
  name is followed by a space.
- A command whose name has capital letters is matched by its own context's
  exact match whatever case it is typed in, and is never refused by the
  known-name guard as belonging to another context. The guard compared a
  lowercased name against the context's command names as spelled, so it named
  the current context as the foreign owner.
- A failure while releasing the previous turn's process-local evidence no
  longer aborts the turn that is starting.
- An observability database that no trace sink ever opens -- a context built
  with `tracing.NoOpTraceSink()` -- is now pruned too: the offloading archive
  prunes each database once per process when it first opens it. Its offload
  tables used to grow without bound.
- The finish-time roster nudge no longer fires in a workflow whose contexts
  declare no instance identity, where every named item looked untouched, and
  it no longer tells the agent that nothing about those items was retrieved;
  it says only that they were never the subject of a command. (The roster
  nudge was then removed in favour of the finish-time execution check.)
- The foreign-context hint no longer ends with "Then run it there" when no
  entry command is declared; it says to move into the owning context first.
- Replanning and answer-time rehydration apply the agent's own execute
  numbering to a handle line or offload label, as compaction already did, so a
  command response shaped like one on a step that was never annotated is kept
  as response and never resolved to another observation's evidence. Each such
  line is recorded as a `foreign_line_ignored` event.
- The replan skeleton's policy label is `greedy_trajectory_budget`; it named
  a fixed 28 KB bound it does not use outside the reference window.
- A reply to `you_misunderstood` that matches none of the current context's
  commands now lists what can be done there. It used to raise
  `KeyError: 'what can i do?'`, because the fallback it substitutes was
  registered only for the ambiguity clarification stage.
- The finish check asks about the whole step when a step concerns a subject
  but none of its sub-steps does; such a step was never asked about, so it
  could not be flagged (fix-ba7k).
- Text plans parse a plan written on one numbered line ("1. a. 2. b. 3. c")
  into its steps, and read "optional" and "needs the user" from the whole step
  rather than its first 40 characters, without taking "with optional filters"
  for an optional step (fix-nzmy).
- A structured planner call that returns no steps falls back to the plain-text
  planner instead of leaving the turn unchecked, and a text plan that cannot be
  parsed leaves the check without a plan instead of failing the turn. With the
  check off no text plan is parsed at all (fix-j8yn).
- The async agent loop runs the finish check off the event loop, so its HTTP
  calls no longer block other coroutines (fix-13lt).
- `FinishChecker.note()` never raises and always closes its `fw.finish_check`
  span, also when the check fails after the span opens (fix-re11).
- A step output whose first sentence opens by saying it is empty ("No accounts
  found for Alan.", "Identity not found") still counts as empty, but one that
  goes on to a counted clause or picks from a counted set is a result: "0
  errors, 12 updated" and "None of the 5 are overdue". Subject
  names are found in an output as whole words, so "Al" is not found in "Alan"
  (fix-tu2g).
- Finish-check tests assert structure and key facts; one golden test pins the
  measured note wording (fix-mbcb).
- An over-long finish-check ledger is recognised from the error body's
  `max_tokens_exceeded` code, not from `str(error)`, so a refusal worded for
  humans still halves the ledger instead of failing the check (fix-oivq).
- The TypeSafe SDK's DEBUG logging no longer writes whole, unredacted request
  and response bodies: a filter on the `typesafe_sdk` logger drops those
  records whatever the log level and keeps its INFO status line (fix-qgeu).
- Finish-check subject names and kinds, `refers_to` keys and
  `names_in_output` now pass the same outbound filter as every other value
  sent; a credential used as a subject name or listing id never reaches the
  wire. The note shown to the agent keeps the raw names (fix-hu4f).
- A step the NLU stage stopped before any command ran (parameter extraction,
  an ambiguous or misunderstood command) is recorded at dispatch and shows in
  the ledger as outcome `error`, instead of reading as executed (fix-lnzw).
- A short-observation search no longer blocks for 30 s and raises when the
  related-handle lookup cannot read the archive: `list_summaries` waits at most
  0.5 s, any failure is caught, and the hint says other observations could not
  be listed (fix-kvq0).
- A refused listing parse is final: `parse_table` no longer retries from every
  later line, so a 104 KB listing refused at its end takes ~2 ms instead of
  2.5-4.6 s, and a short observation is not parsed at all (fix-zoup,
  fix-n4z9).
- An aligned listing no longer ends on an ordinary row -- a wrapped label, a
  row with separators collapsed to one space, or empty trailing cells -- while
  claiming to be complete (fix-36gv).
- The first block of a listing is no longer presented as the whole
  observation: a second group or table after it, a `total`/`sum`/`count` last
  row, or text saying there is more (`remaining=`, `has_more=true`, `N of M`,
  `page=2`, `next cursor`, `truncated`, …) refuses the parse (fix-k56c).
- Served rows never exceed the answer bound: `served_rows` picks the largest
  row count whose closing line fits and returns `None` when none fits, and the
  search goes to the model with `listing_skip_reason` `rows_do_not_fit`. A
  large preamble used to give a 5,410 B answer against a 3,000 B bound
  (fix-3zxk).
- **Cold-resume archive location.** An agent built while a context restores a
  suspended turn has no active workflow yet, so it opened the offload archive
  from an empty workflow path: a database named after the working directory's
  basename (unless `FASTWORKFLOW_WORKFLOW_ID` was set). This hit the default
  path. Evidence archived before the suspension was unreachable by
  `search_memory` and answer rehydration, and everything archived after the
  resume went to the stray database for the context's life, where channel
  erasure never reached it. `build_tool_agent` now reads the session's bound
  app workflow first, then the active one; the router's examples and the
  finish check's effect lookup use the same path. Warm turns open the same
  database as before.
- The `ask_user` replan after a cross-process resume plans from the request
  and trajectory again (fix-ksdu): it ran before `resume()` restored them and
  got `{}` for both. `ContinuationReAct.planner_view()` falls back to a copy of
  the suspended stash's `input_args` and `trajectory` (offload labels, no
  `action_N` keys); a same-process replan prompt is byte-identical. Session
  state is unchanged.
- DSPy's JSON-adapter retry after an unparseable chat-format reply keeps the
  available-commands list (fix-6jzi), in the agent loop, intent clarification
  and the plain-text planner; call counts are unchanged. It relies on DSPy's
  **private** `ChatAdapter._make_json_adapter_fallback()` hook (checked on
  DSPy 3.3.0; the pin still allows `^3.0.1`), overridden to return the new
  `CommandsSystemPreludeJSONAdapter`; a guard in
  `tests/test_chat_adapter_commands.py` fails if DSPy renames it. On an
  installed DSPy without the hook, importing `fastworkflow.utils.chat_adapter`
  logs one warning that the JSON retry will drop the available commands list;
  behaviour is otherwise unchanged.
- The offload archive no longer reads across channels (fix-tyzj): `get`,
  `list`, `get_subject`, `capture_record`, `forget_subject` and the
  stored-digest check filter on `channel_id` as well as the turn key, and
  `put_subject` updates only a row of the same channel. A scope pairing another
  channel with this turn's key reads nothing, cannot replace or forget this
  channel's subjects, and still collides on persist. The collision's
  `PersistenceError` now reads "runtime handle alias is already stored for this
  turn (different text or another channel)"; it said "collides with different
  text", which was wrong for identical text from another channel.
- A labelled last row -- first cell ending with `:`, or one word then `:` and a
  space (`Note:  2 items`) -- is a footer, not a row (fix-4riz): the strict
  parse refuses the listing, as for a `total`/`sum`/`count` row, and the lax
  read drops it. Over 3,832 recorded downstream-workflow texts, no accept/refuse decision
  changed in either mode.
- Test isolation (fix-4fw3): the SDK timeout contract asserts the private
  `_config.timeout` the pinned 0.7.2 SDK actually has, and tests that register a
  litellm model restore litellm's model tables and caches afterwards
  (`restore_litellm_model_cost` fixture).

### Migration

- **Structured planning is disabled** (2026-09-28). Its code is commented
  out, not deleted, and there is no setting or flag to turn it back on. With
  `FW_FINISH_CHECK` on, the finish check now gets text plans only: those have
  no subjects, so the per-subject questions are never asked of a live plan,
  only per-step ones. Planning with the check on is no slower than without it
  (a single plain-text planner call). A reader of `fw.planner.plan` spans sees
  `plan_source` `text` / `none` and `subjects` `[]`; records written before
  this change may still hold `structured` or `text_fallback`.
- `LLM_OBSERVATION_SEARCH` is the recommended setting for the model that answers
  `search_memory`. When it is unset, search runs on `LLM_AGENT`, which also
  fixes the budget the evidence is cut to, since that budget is sized from the
  search model's own context window.
- `LITELLM_API_KEY_OBSERVATION_SEARCH` is the recommended credential for that
  role. When it is unset, search uses the credential configured for `LLM_AGENT`.
- Offloading evidence now lives in `observability.sqlite3`. An evidence file
  left by an earlier build beside it (`observability.sqlite3.offload-handles.sqlite3`,
  its write-ahead-log files and any `.preserve` marker) is deleted the first time
  the store opens; its contents are not migrated.
- Experiment evidence is no longer preserved: Clear conversations, and
  forgetting an experiment run's channel, erase its offloading evidence like any
  other turn's.
- Recording can no longer be turned off. A program that embeds the library gets
  the same owner-only, pruned record as the entry points; to keep it elsewhere,
  set `FASTWORKFLOW_STATE_ROOT`. A `WorkflowExecutionContext` built without a
  sink now records into its workflow's database on its own; pass
  `trace_sink=tracing.NoOpTraceSink()` where a context must record no spans or
  turn records. That does not stop observation offloading, which still writes
  its evidence, subjects and events to the same database.
- The offloading runtime's events are not written to a separate file; read them
  with `ObservabilityStore.offload_events(turn_key=..., channel_id=..., kind=...)`.
- To correct the `search_memory` input bound, set `FW_MODEL_CONTEXT_TOKENS` or
  point `LLM_OBSERVATION_SEARCH` at the intended model. (Since fix-deus, set
  `FW_SEARCH_OBSERVATION_MAX_BYTES` to move the bound itself; a
  `FW_MODEL_CONTEXT_TOKENS` larger than the search model's own window no longer
  raises it.)
- The roster nudge is gone: without `FW_FINISH_CHECK=jev` and `JEV_API_KEY` a
  `finish` is never interrupted. `FW_EVAL_FINISH_REMINDERS=0` still turns the
  note off when the check is on (and, since fix-rm98, the structured planner
  too). `fastworkflow.answer_coverage` no longer
  exists, and a step span marks a note with `finish_check_note` where it used to
  say `roster_nudge` (`fw.agent.step` v3; span contract 7).
- The aggregate span contract is 8 (was 7): `fw.planner.plan` and
  `fw.planner.replan` are v2 and gain `plan_source` and `subjects`; with the
  finish check on, `plan` is the structured plan rendered as a numbered list
  with "(optional)" / "(needs the user)" flags. Spans recorded before read with
  both keys absent. A reader that pins the aggregate number must accept 8.
- `finish_check` events recorded before this change carry step text and
  subject names in `flagged_steps`; new ones carry indices. Events are now also
  recorded for skipped finishes, so count checks by `reason`, not by event.
- Search events gain the path fields above; `listing_shape` is no longer only
  on `rows_served` events.
- Install the Jev features with `fastworkflow[jev]`. `fastworkflow[router]`
  still works as a deprecated alias.
- `JEV_API_KEY` keeps its name; it does not follow `LITELLM_API_KEY_<ROLE>`
  because it is the TypeSafe SDK's own key, not a litellm role's.
- Turning on `FW_SEARCH_ROUTER` or `FW_FINISH_CHECK` sends turn content to
  TypeSafe with only credential patterns scrubbed by default (since fix-7tz5,
  neither turns on at all under a withholding capture profile or with
  redaction off), and the tokens
  those calls use are not in `fw.llm.call` cost totals. The finish check's
  8-second budget is best-effort: it is checked before each call, so one call
  can run up to its 4-second timeout past it. (No longer true since fix-i94q:
  every bound is a hard wall-clock cutoff; see the migration notes below.)
- **Session state gains two additive keys**, `turn_plan` (the plan as JSON, or
  `null`) and `turn_plan_status` (`planned`, `planner_empty`,
  `plan_unreadable`, `lost_on_resume`, `not_planned`); there is no
  `SCHEMA_VERSION` bump. A state written before this change resumes with the
  plan lost (`no_plan_cause` `lost_on_resume`) rather than failing. With the
  finish check off every blob carries `turn_plan: null` and
  `turn_plan_status: "not_planned"`. A react suspension may carry an optional
  `dispatch_outcomes` key.
- **`typesafe-sdk` is pinned to exactly 0.7.2.** `pip install
  'fastworkflow[jev]'` no longer resolves a later 0.7.x; an environment that
  already has another version installed is downgraded or conflicts. A bump
  must rerun `tests/test_jev_client.py::test_the_sdk_surface_fastworkflow_uses`
  and the golden-body tests in `tests/test_decision_provider.py`.
- **`TYPESAFE_BASE_URL` is ignored.** A deployment that pointed the SDK at
  another endpoint with it must set `FW_JEV_BASE_URL` instead (https, or http
  only to loopback); until then the features call the default endpoint and log
  one warning naming the variable.
- **Event shapes gain fields; none is removed or renamed.** `finish_check`
  events: `provider`, `calibration` and `user_replies` on every event;
  `no_plan_cause` on "no plan"; `vendor_ms`, `subjects_capped`, `ledger_bytes`
  and `ledger_rows_trimmed` on a checked finish; `error_status`,
  `error_request_id`, `error_code` and `error_stage` on "error"; new reasons
  `policy_withheld`, `subjects capped` and `ledger incomplete` (a capped check
  reports `subjects capped` where it used to report `every step executed` or
  `unexecuted steps`; read `fired` for the outcome). `search_memory` events:
  the `router` record gains `vendor_ms`, `provider` and the four `error_*`
  fields, with new error values `router_budget`, `policy_withheld`,
  `CallTimedOut`, `OutOfTime` and `VendorBusy`; `listing_skip_reason` gains
  `router_budget` and `rows_do_not_fit`; `short_verbatim` gains `own_score`,
  `related_lookup_failed`, `related_scope_refused` and `related_lookup_error`,
  and now always has `listing_parsed: false`. Span attributes and the span
  contract are unchanged.
- **Later on 2026-09-28**: `finish_check` events and router records gain
  `vendor_calls_in_flight` (vendor worker slots held, only when above 0);
  `listing_skip_reason` gains `policy_withheld` (until then counted as
  `router_error`), and a withheld route no longer uses one of the turn's 3
  routing calls. Every vendor call now passes the SDK a timeout of its cutoff
  plus 0.5 s (the client's own if shorter), and an abandoned call gives its
  worker slot back at most 0.5 s after its cutoff even if a trickled body keeps
  it running (`jev_client.calls_orphaned`); while 8 such requests still run
  (`jev_client.ORPHANED_CALLS_MAX`) every new call fails at once as
  `VendorBusy` and sends nothing, so a trickling endpoint cannot pile up
  threads and sockets, and `finish_check` events and router records carry
  `vendor_calls_orphaned` (only when above 0). The finish check's ledger reads
  labels from a page or one group of a longer listing
  (`parse_table(text, require_complete=False)`; rows are still served only from
  a complete one), its archive reads wait at most 0.5 s for a locked database
  and a failed read now ends the check as `error` at stage `ledger` (until
  then the inline text was used). Its context-clause reads share the process
  caches every other clause read uses, the "no subject" answer included, so a
  second check on a turn reads no alias from the archive again. With `FW_EVAL_FINISH_REMINDERS=0` a check
  that is attached no longer seeds a resumed trajectory, records dispatch
  outcomes or restores the suspended plan. The async entry (`aforward`) now
  resets the vendor budget and dispatch outcomes per turn, as `forward` does.
  `calibration` stays on events only: it is not a `fw.finish_check` span
  attribute, and the span contract is unchanged.
- **`FW_EVAL_FINISH_REMINDERS` is read from the workflow's `fastworkflow.env`
  first**, then the process, and `0` now also turns off the structured planner:
  a control arm run with it gets the plain-text planner and no plan markers. A
  value in the env file other than `0` now fails the agent build, as one in the
  process did; an empty value is unset.
- **The search evidence bound halves on the example model.** The example
  configuration's `mistral/mistral-small-latest` reports a 262,144-token
  window, which gave a 262,144-byte bound; the 131,072-byte ceiling now applies,
  so observations of 128-256 KB are searched as a disclosed prefix. Set
  `FW_SEARCH_OBSERVATION_MAX_BYTES=262144` to keep the old bound. No recorded
  downstream observation is over 5.4 KB.
- **`listing.served_rows` returns `Optional[tuple]`**: `None` when not one row
  fits the bound. A caller outside the framework must handle it.
  `parse_table` keeps its return shape and returns `None` more often.
- **Vendor-call limits are module constants**, not settings
  (`jev_client.VENDOR_WORKERS`, `TURN_VENDOR_SECONDS`,
  `ROUTER_CALLS_PER_TURN`; `finish_check.SUBJECTS_MAX`, `LEDGER_MAX_BYTES`,
  `LISTING_PARSE_MAX_BYTES`). A turn resumed in another process starts a fresh
  vendor budget.
- **Agent-visible wording changed on the default path without re-measurement**
  (fix-94m9): the offload-label mark, the `search_memory` description, the
  `WorkflowAgentSignature` docstring and the rehydration note prefix (texts
  under Changed). A deployment that compared agent runs against a baseline
  taken before this change is comparing different prompts. A reader that
  matched the exact old mark "Restored in full for the final answer." must
  accept "Normally restored for the final answer."; `labels.LABEL_RE` parses
  both.
- **fix-6jzi depends on a private DSPy hook**
  (`ChatAdapter._make_json_adapter_fallback`). A DSPy upgrade must rerun
  `tests/test_chat_adapter_commands.py`; if the hook is gone the retry silently
  loses the command list again.
- **Changing a finish-check or router question now fails
  `tests/test_decision_measurements.py`** (fix-8ee5). Update the digests in
  `tests/fixtures/decision_measurements.json` only together with a new
  measurement recorded there. **The measurement evidence lives only in local
  directories outside this repository** (with the manifest-gate replay
  scripts and the manifest generator) and must be archived somewhere durable;
  the manifest holds only their sha256 and paths.
- `fastworkflow.observation_offloading.related` is a new module (fix-vpe3);
  every moved name is still importable from `observation_offloading.search`.

### Known limits

Offloading and search ship with documented limits rather than silent ones: what
a turn resumed in another process reads, which part of the evidence is stored
unredacted, when pruning runs, the worst-case agent work one turn can cost, and several places where a disclosure
line can push a bounded input a few hundred bytes past the budget it reports.
They are listed in
[Retention, redaction and known limits](docs/observation_search.md#retention-redaction-and-known-limits);
read that section before sizing a deployment or writing a retention policy.
