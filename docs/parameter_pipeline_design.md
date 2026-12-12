# One parameter pipeline for a command's `Input` (fix-qoyz)

Every command is a `Signature` with an `Input` and a `ResponseGenerator`, and its values go through one pipeline,
whoever asks for them: the deterministic ("/") path of the CME, the agent's own tool call, the draft of a turn's part
that is bound to a command (the gate's values question and the turn's review), and a composite that calls a sibling
with `fastworkflow.call_response_generator`. This note says what the pipeline is and which rules hold. The code is the
authority; each module's docstring has the detail.

## 1. The package

`fastworkflow/parameters/` is the only home of the rules. No module of the stages imports a model stack at import time.

| Module | What it is |
|---|---|
| `rules.py` | Pure text helpers the guards share: `clean_str`, `fold`, `written_at` / `written` (at word boundaries), `written_numbers`, `placeholder_like` (a whole template token), `pattern_refusal` (the one meaning of `Field(pattern=...)`), `pattern_sentence`, `allowed_member` (a `Literal` member in its declared spelling), `field_extra`. |
| `validate.py` | `validate`: the one driver that runs an `Input`'s field checks and model validators and returns a `Refusal` value. Its callers (`command_arguments.check_input`, and the CME's `InputForParamExtraction._check_input_rules`, which goes through it) word the outcome. |
| `check.py` | Every guard rule once. `check_stated` is the ONE guard of a marked field (it runs on a `StatedCommand`, the command's `Input` stated with its parameters, and stops at the first refusal); `check_extracted` is the screen of the extracted values that needs no knowledge of the request (collects every refusal). `Gap` is one refused or missing argument as data (name, state, code, why, value, message). |
| `fill.py` | `fill`: the one call of the model extractor (`InputForParamExtraction.extract_parameters`, on `LLM_PARAM_EXTRACTION`), with an optional note after the text. `fill_from_agent_text`: the four forms an agent's own command text is read in code (xml tags, `name=value`, one guarded positional value, the bare command name). |
| `pipeline.py` | `extract`: fill, guard, settle, validate, and at most one more fill. |
| `ask.py` | `word`: the one builder of every question about a missing or refused value; `audience_of` says who reads it. |
| `read.py` | `read`: the one reader of a reply to such a question. |

Around them: `command_arguments.py` (`StatedCommand`, built from an `Input` by `option_command` for the marked fields
and by `stated_input` for every field; `argument_gaps`, `checked_around_gaps`, `checked_arguments`,
`extracted_arguments`, `option_sentences`), `argument_checks.py` (the `ExtractionCheck` form of `check_extracted`,
`checks_enabled`, the retry note `REFUSED_EXTRACTION_NOTE`), `parameter_clarification.py` (the `Extraction` result
contract and the `ParameterLoop` around a question) and `signatures.py` (`InputForParamExtraction`).

Callers of `pipeline.extract`: `ParameterExtraction._llm_extract` (the CME's path) and
`parameter_extraction.extract_arguments` (the same extractor outside the CME). A part's draft reads the values with
`command_arguments.extracted_arguments` (the one `fill`) and checks them with `checked_arguments`.

## 2. The rules

**Guards (`check.py`).**
- A value the extractor did not give (a default, `NOT_FOUND`, the unknown marker, an empty value, the not-given number) is
  not guarded. Guards read only values the extractor gave.
- The extractor's value of a `str` or `int` stands by default (bd fix-qjne.21). Only a field marked
  `copied_from_command_text` (or `record_named_in_command_text`) is checked against the request, by ONE guard
  (`check_stated`, reached through `command_arguments.option_command` in `validate_parameters`, which runs it on every
  value given, also when another value is missing; bd fix-ftdl.6.3): a `str` must be written in it at word boundaries
  (the value's first and last characters do not continue into a letter or digit of the request: "dun" is not written
  in "dune"; bd fix-ftdl.6.6), up to case and Unicode dashes and after quotes, brackets and trailing punctuation are
  removed, and takes its spelling; an id the model cut short inside one identifier match is widened to it, and a record
  name cut short is completed by the subject rule; an `int` must be a number the request writes, whether or not it
  writes any number (never replaced by another). A marked value given and not written is refused, required or
  optional; a marked value not given is not checked.
- Two marked `str` fields may hold one value only when the user writes it as often ("New York, New York"), the one
  duplicate rule (bd fix-qjne.20). Otherwise the fields beyond that count give it up, one at a time, the first whose
  role the request does not write before the value, an optional one first: an OPTIONAL one is left not given (its
  default) with a note, `ask.left_empty_line` ("connected_name left empty: 'X' is written once in your request and is
  the name."), which goes on the check's notes (`argument_notes`), names the field on the `fw.parameters` span
  (`argument_left_empty`), and is one plain line on the review item (`SubTask.check_notes`) and before a parameter
  question; it is not a refusal (no second fill). A REQUIRED one, or a value the user does not write at all, is
  refused; when the `Input`'s validators, run on the same values, refuse too, their refusal is the one reported
  (`check.validators_first`, bd fix-qjne.38; a validator that raises is no refusal, and the duplicate rule's stands).
  The count is of the user's own request for the turn when the turn binds it (`check.user_written`, bound on the
  turn's parts and the agent path to the turn's message; `check.written_times`): a split part or an agent's text that
  repeats a name the user wrote once does not let two fields hold it. A value written only inside another marked
  field's longer value is not counted apart from it. Unmarked fields are never compared with each other: nothing is
  reset silently.
- `Field(pattern=...)` means one thing on every path (bd fix-ftdl.6.4): a given text value must match the WHOLE pattern
  (`rules.pattern_refusal`, `re.fullmatch`; a compiled pattern keeps its flags), checked after the guard has widened a
  marked id, by `validate_parameters` (the "/" path, the agent's call and a part's draft) and by the validators' driver
  (`validate.validate`) for the values code checks. The refusal names the field, the value, the pattern and the field's
  first example. A pattern neither marks nor exempts a field.
- A `Literal` field's value is not grounded: the extractor's answer is read with a text `Literal` as plain text, so a
  value outside it refuses that field only (a `Gap` naming it, with the allowed values; every other field keeps its
  value), and a member in another case or spacing takes its declared spelling (`rules.allowed_member`). An absent
  `Optional[int]` is not checked.
- Checked on every `str` field, marked or not, because they need no knowledge of the request: a value of only
  punctuation, and a value that is ENTIRELY one template token: a variable name in braces or angle brackets, the inner
  text judged by its shape alone (`{name}`, `{{repo_uid}}`, `<name>`, `<ID>`: empty, or letters joined by `_` or `-` in
  one case, no digit or space). `<Dune>`, `<9a1b>` and `<Ann Lee>` are values in brackets and are unwrapped; `{"a": 1}`
  (any JSON object string), `{Ann Lee}` and `{x1}` are values left exactly as written (braces are never unwrapped).
  ONE function decides (`rules.placeholder_like`, read through `signatures.classify_bracketed_value`), and every path
  reaches it: the CME's first fill (its check stage), `validate_parameters` (the "/" reply merge, the agent's typed call
  and every code-read form) and a part's draft. Without brackets, a value the request does not write that only echoes
  the field's own name is refused (`uid` or `item_uid` for `item_uid`, one word before the whole name: `your_item_uid`,
  `desired-tag` for `tag`; `signatures.is_ungrounded_placeholder`). There is no list of stand-in words (bd
  fix-ftdl.6.1): "Adam Smith" or "John Doe" is a value, so is an id such as `SKU_42` or `ORDER_123`, and so is a value
  that merely contains a bracket. A generic stand-in in an unmarked field ("value", "your_name") is the remote "was this
  value given" check's business; in a marked field the strict check refuses it.
- A free-text value that is only a pronoun or only a word of the workflow's vocabulary reads as missing and its question
  says why, except a value that is a declared choice (`Literal` or `Enum`) of a field of the same name anywhere in the
  workflow (`WorkflowVocabulary.declares_choice`); a field's description exempts no word from that screen ("One of: a,
  b" is prose; allowed values are the `Literal` type).
- The remote "was this value given" check (`signatures.fields_not_given`, `FW_JEV_FIELD_GIVEN`, on with `JEV_API_KEY`)
  asks about a filled UNMARKED field only when the request does not write its value at word boundaries
  (`signatures._written_in`, the strict check's `rules.written_at`: a model call cannot overrule a value the text
  writes), unless the field opts in with `classifier_confirms_given: True` (bd fix-jn70). It resets the field to not
  given at 0.9 or more sure (measured in bd fix-jd9o.3: a reset was right 266 of 267 times); a marked field is not
  asked about, the strict check decides it (bd fix-ftdl.6.2). The fields it reset are the span attribute
  `fields_reset_not_given`.
- No example check: a field's `examples` are not shown to the extraction model (`create_signature_from_pydantic_model`
  leaves them out; they feed the generated few-shot examples, the "(e.g., ...)" hint after a pattern mismatch and the
  JSON schema), so a value equal to one is the model's own, and nothing compares a value with them (not the extractor,
  not the readers of an agent's own typed text, `fill.from_xml`, `from_key_values`, `from_positional`).
- What the extraction model is told about a field comes from the field's own declarations, from one builder
  (`command_arguments.option_sentences`; bd fix-ftdl.6.5): the description, then the sentence of a mark ("Copy it exactly
  as the request writes it." only for a marked field), the rule of the `bool` type ("True only when the request asks for
  it.", or "False only when the request asks against it." for a bool that defaults to true), and a declared pattern
  (`Must match the pattern <regex>`, `rules.pattern_sentence`). A `Literal` is shown as its type.
- Advisory, no behaviour: the names of the unmarked `str` and `int` fields whose value the request does not write
  (`check.not_written_fields`) are the span attribute `argument_check_not_in_request` on `fw.parameters`, so an author
  can see which fields may need `copied_from_command_text`.
- Rules that read the workflow (subjects and pronouns, identifier expansion, kind and vocabulary words, classifier
  options, `ignore` words, list items) stay helpers of `command_arguments` called from `check_stated`; a field that
  carries such an option is checked by `check_stated` through `command_arguments.option_command`
  (`validate_parameters`).
- A guard refusal always names its argument (`Gap.name`). `validate_parameters` puts it among the missing or invalid
  fields, so it is asked like any refused value.

**One second pass (`pipeline.extract`).** The request is read once more, with the refusal after it
(`argument_checks.REFUSED_EXTRACTION_NOTE`), only when a guard or a validator refused a value the model produced and
named the field, or every attempt failed to parse into the fields' types; never for a value that is simply missing.
At most one second pass in all: the first refusal of the guard, else of the validators, is the one that is read again,
and the new values go through the guard, its settling and the validators again. When the second pass raises, the first
answer stands (logged, no raise) and its refusal is handled as any refusal. When it is refused again, the second
answer's refusal is the one handled. A verdict is classed "missing" from structured information (a guard's code, the
validator's diagnostics, `Filled.unparsed`), never from message text.

The second pass answers the refusal and nothing else. Every verdict says which fields it leaves open (`Verdict.open`:
the refused, the reset and the missing ones), and only those are taken from the second answer (`pipeline.answered`);
every other field keeps the first fill's value, merged into the first answer as the model gave it (a snapshot before
any stage wrote on it), and the merged values go through every stage again, so what the guards correct is corrected
again. A verdict that names no field (a refusal of the call as a whole) gets no second pass at all (bd fix-ftdl.9):
nobody asked for different values, so the first answer and its refusal stand. A first answer that did not parse takes
the second answer whole. A refusal by the command's own validator is never turned into a missing value (bd fix-bu7d):
when the first verdict names a field a validator refused (`Verdict.by_validator`, from structured information) and the
second answer withdraws its value (the model may only copy a misspelt name or answer NOT_FOUND), the value is put back
(`pipeline.withdrawn`, `restored`) and the stages judge once more, so the final verdict is the validator's refusal in
its own words. A value a GUARD refused that the model withdraws stays withdrawn: the model made it up, and "missing" is
the true statement. A guard's refusal of one argument keeps its corrections of the others:
`InputForParamExtraction._check_option_arguments` writes the values of the guards run with every gap left out
(`command_arguments.checked_around_gaps`), as it writes them when they all pass.

**Validators.** They see the request plus the replies as `command_text` (`ParameterLoop.text`), never the answer text of
the turn's earlier parts (the guards of a later part read it, so a value an earlier part found counts as written;
`checked_arguments(user_text=)`, bd fix-ftdl.10). The validation context also carries `given_by_code`, True only for the
values a composite passes to `fastworkflow.call_response_generator`: those run no guard (the written-in-the-request
check, the duplicate rule and the screens exist to catch a model's invention), every check of the value itself still
runs, and an `Input`'s own written-in-the-request validator reads the flag to skip a value code supplied. What a
validator rewrote is kept when it passes and dropped when it refuses. A later check of the values never reads a marked
value a validator wrote: the draft's inputs hold the value the checks accepted (`ExtractedArguments.unvalidated`), and
the run's validators write theirs again. A default written as text ("0" for 0, "false" for False: a review input holds
every value as text) is not a given value (`check.is_given_value`), and a refused draft keeps no default as an input.

**A refusal that names no input is not asked** (a validator's `Refused(message)` with no field, a plain `ValueError`, a
raised exception, a call-level refusal): the command ends as a failed output carrying the message and no pending loop
(`parameter_extraction.refusal_names_no_input`); on a turn's part with an agent model, the agent takes over.

**Questions (`ask.py`).** A person gets one plain sentence for a missing or refused value, naming every gap in one
question, with the refused text and the reason (`ask.refused_clause`, which drops nothing the guard said) and, for a
validator's refusal, the values it offers (`fastworkflow.Refused(message, field=, suggestions=[...])`, carried on
`parameter_request` as `suggestions`). The text an agent reads is unchanged. The audience is decided by the VALUE of
`run_as_agent` and the "/" round (`audience_of`); one test of the key's presence is left in the CME's `wildcard.py`, and
editing that file forces a CME retrain.

**Replies (`read.py`).** One rule:
a. `cancel` and its synonyms decline.
b. `name: value` or `name=value` lines set the fields the question listed (open ones and ones it showed with a value); a
   one-line reply whose comma parts are all such lines is read as those lines.
c. With one value open, `yes`, `no`, `none` and the like are that value when the field is yes/no or the word is an
   allowed value; otherwise a bare `no`, `none`, `neither`, `n` or `nope` leaves an optional field empty and is unclear
   for a required plain field. A reply that is exactly a value the question offered for its one open field
   (`read.Slot.offered`) is that value in the offer's spelling. `you misunderstood` is read only by its own phrases.
d. With one value open and no name line, the whole reply is the value, commas included, quotes removed.
e. With several open and no name line, the comma parts fill them in the order the question listed only when the count
   equals the number open, none is empty, no part is a `name: value` line, and each part fits its field where code can
   tell (yes/no, allowed values, numbers). Otherwise the reply is unclear and asked again. Accepted limit: prose with a
   matching comma count sent to several plain-text fields still fills them, because no structural test separates it
   from real multi-word values.
f. A reply never fills a field the question did not list.
g. Anything else in the reply is ignored (the question says so).

**Gap records.** `CommandInputError.gap` and `.gaps` carry the refused or missing arguments as data
(`parameter_clarification.Extraction`); `argument_gaps` works out every gap of a refused call by running the guards
again with each gap's parameter left out (no model call), and nothing reads an argument name or a reason back from
message text.

**A turn's part: the gate and the review.** A part bound to a command is drafted with the same fill and checks, and its
check is worked out again from the item's inputs whenever they change (a review edit, a reply to the values question),
with no model call (`review_proposals.rechecked`: `argument_gaps`, then `checked_arguments` when the guards pass and no
value waits on an earlier part). The review line of a step whose required values are missing reads
`SubTask.check_missing` (names); a refused one reads `SubTask.check_refused` (names), with the reasons in
`check_reasons` and the offered values in `check_suggestions`, and says how to change each with
`change N: <field>=...`. A step is checked with the drafted values its draft holds as refused
(`SubTask.refused_values`) for the fields its inputs do not hold. Both checks read `review_proposals.checked_text(item)`:
the goal, then one `name: value` line for each input the user gave (typed at the values question or as a review edit,
not drafted), the line form of `ParameterLoop.tail`; so a value the user typed counts as written, as the gate's value
loop (`resolution._values_question`) and the run (`run_text`) count it, while a drafted value is checked against the
goal alone (bd fix-tlny.1). The duplicate rule still counts a value no more often than the request writes it
(`review_proposals.counted_in_request`). An `inputs` edit that names a field held in `SubTask.refused_values` removes
that entry (`inputs=none` removes them all). A review edit's field written as a path (`sub_tasks[1].inputs.kind`) names
the input of its last piece; one that names no input of the item's command is asked again with the valid names
(`review_proposals._edited_input_name`).

What is open is read by ONE pure function, `review_proposals.open_values(item, *, no_agent, command=None)`, which
returns an `Extraction`: the gate's values question asks it, the review draws it, and the accept is refused while it is
not empty for a step whose command stays bound (`review_proposals.blocks`, reason `values missing`, bd fix-tlny.4).
With no agent model every missing or refused value is open; with an agent model a validator's refusal that names a field
and a missing required value that no `from_command_output` field fills are open, while a missing value such a field
fills and a guard's refusal are the agent's. On a turn that will be reviewed the values question is not asked: the
review shows the open values and the user gives them there (`change N: <name>=<value>`, typed or from the chat card's
fields, or the offered name alone when exactly one refused value has offers, `review_engine.bare_name_edit`) or hands
the step to the agent (`agent N`), which clears its inputs and every check fact (bd fix-tlny.3, .5). A reply that only
gives values, read in code, after which no step blocks, runs the turn in that reply when it needs no explicit yes (bd
fix-bu7d); otherwise the review is shown again. A turn that is not reviewed asks the same open values at the gate.

## 3. What differs between callers

These are differences of which stages a caller runs and who reads the question, not of a rule:
- Stages. The CME runs the screens (`check_extracted`) before `validate_parameters`, which runs the one guard
  (`check_stated`) on the marked fields; a part's draft runs `checked_arguments` (the guards, then the validators). A
  composite's values (`given_by_code`) run the validation and no guard. The retry rule is the same.
- Guard shape. `check_stated` stops at its first refusal and `argument_gaps` collects the rest; `check_extracted`
  collects all.
- Agent text. The four code forms (`fill_from_agent_text`) apply to the agent's own tool call.
- Question content. The CME's forms carry what only the "/" path knows (where a value can be looked up, what was
  extracted so far, how to leave the question); they open with the same sentence as the gate's question.
- The loop around the reply. One asking rule (`parameter_clarification`, section 5 of `pending_state_design.md`): a loop
  counts replies without progress and stops after two in a row, in every session; the CME reads `abort`, `you
  misunderstood` and the remote model's read of the reply (wait, different command) before the reader.

## 4. Constraints that remain

- Training-signature inputs. Editing a command file under `fastworkflow/_workflows/*/_commands/` or
  `train/embedding_head.py`, `train/workflow_model.py`, `train/generate_synthetic.py` or `model_pipeline_training.py`
  forces a retrain. Nothing in this package is one.
- Span attributes of `fw.parameters` (named `fw.nlu.param_extraction` before span contract 63) keep their meaning:
  `extraction_method`, `deterministic_form`, `retry_round`, `retry_round_ordinal`, `reads_reply`, `placeholder_values`,
  `defaulted_sentinel_values`, `out_of_range_values`, `command_name_values`, `word_screen_values`, `missing_fields`,
  `invalid_fields`, `validation_hook`, `fields_reset_not_given`, `argument_check_refusals`, `argument_check_retry`,
  `argument_check_refusals_final` (the refusals of the check stage's screens, and those that remain after the second
  pass, if any; a marked field's refusal is `argument_refusal`), `argument_check_respelled`,
  `argument_check_not_in_request`, `argument_refusal`, `argument_notes`, `argument_left_empty`, `unbound_value`,
  `decision_uncertainty`, `parameters_valid`. A command's extraction that decided nothing (a typed call read in code,
  no model call, nothing missing or refused) writes no `fw.parameters` span; its `fw.command` span carries
  `parameters_read_by` and `parameters_valid` instead.
- The remote reply classifier reads the question text: rewording a parameter question needs a live check that a request
  for a different command still reads as `different_command`.
- Saved sessions from before are not supported: a question that is out is the turn's one waiting record (kind
  `parameters`, saved under `waiting`), the resolution's progress is `plan_resolution`, and the check facts are the
  `SubTask` fields above.

## 5. Gates

Frozen tables of the behaviour, regenerated on purpose when a rule changes and diffed case by case:
`tests/fixtures/parameter_check_equivalence.json` (guards), `parameter_ask_read_equivalence.json` (questions and
replies), `parameter_pipeline_equivalence.json` (every call site with a scripted model, recording each text sent to
it). The live harness `scripts/experiments/parameter_pipeline_gate.py score --split dev --variant baseline` scores
right, missing and made-up values and extractor calls with a real model.
