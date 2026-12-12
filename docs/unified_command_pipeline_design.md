> **Span names since span contract 74.** The `fw.intent` attribute this note calls `engine_chain` is `links_asked`
> (the links named `local` and `remote` on the span, bd fix-xmir); the rest of the note is unchanged. The current span
> contract is `SPAN_CONTRACTS` in `fastworkflow/observability/tracing.py`, described in
> `fastworkflow/skills_for_coding_fastworkflows/debug-workflow-conversations/reference.md`.

# Intent detection: one detector contract, one chain, shared clarification loops

Built under epic `fix-yu3l` (accepted by the product owner 2026-11-16), then changed by `fix-o5wi` (the engine setting,
the similarity cache and the local model's pass-up removed, the embedding head made the default) and `fix-o1lg` (one
intent loop and one parameter loop on both paths). This note describes the code as it is; section 9 records the decisions
and measurements that shaped it. The section numbers are cited from code (`intent_detector.py`: section 2;
`train/workflow_model.py`: section 6; `scripts/experiments/score_matcher_engine.py`: sections 3 and 8), so they are kept.

## 1. Why

Before this epic, everything around the shared parameter extractor was done more than once: which command is meant (a
trained head asked scope by scope by a loop in the CME's `wildcard` command, beside a model matcher with its own candidate
list, scope walk and thresholds), what to do when the command is ambiguous or nothing matches, and how to ask for a
missing value (the CME's parameter stage beside a question that re-ran the whole turn from its request). An untrained
workflow could not run at all even though a remote model could decide, and a five-context workflow stored 1.4 GB of
models per version (one classifier pair of about 276 MB per context).

Now there is one detector contract (section 2), one detection chain whose second link is the remote model (section 3),
one intent loop and one parameter loop that both the deterministic ("/") path and a turn's parts use (sections 4 and 5),
and one local intent model for the whole workflow (section 6).

## 2. The detector contract

One module, `fastworkflow/intent/intent_detector.py`. It owns three things and nothing else.

### 2.1 The scope decision

> Given one scope (a context name) and an utterance, decide among that scope's candidates, or say "not mine".

```
ScopeAnswer
  kind        match | ambiguous | not_mine | bare_value
  labels      the one command (match) or the candidates, best first (ambiguous)
  scores      {label: score in 0..1} for every label the engine scored
  confident   True only for a match the engine stands behind without help
  engine      "classifier" | "matcher"  (the link that gave the answer)
  fallback    True when the matcher answered for a scope with no trained local model
  details     engine facts for the span (thresholds, artifact version, model name, handed-on commands, ...)
```

`not_mine` is the escalation signal (the reserved `wildcard` label of the local model); `bare_value` is the
`parameter_value` label and ends the walk. An engine implements `decide(utterance) -> ScopeAnswer`.

Candidates come from the contract, never from an engine: `candidates(workflow_folder, context)` returns each command the
scope offers (execution commands, the framework's core commands flagged `core`) with its description and example
utterances, read from the routing definition. The trained head's label set and the matcher's option list are both checked
against it.

### 2.2 The walk

`scopes_for(workflow)` returns the lookup path once, in code: the current context, then each enclosing record's context up
to the root object, each with the record a command found there runs on. Two rules sit on top:

* **Confident global first.** For natural language outside the global scope, the global scope is asked first and wins
  only on a confident match of an application command.
* **Nearest scope wins.** Scopes are asked nearest first; `match`, `ambiguous` and `bare_value` stop the walk, `not_mine`
  moves on. Past the root the result is `none`.

`detect(workflow, utterance) -> Detection` runs the walk:

```
Detection
  outcome     match | ambiguous | none
  command     qualified name (match)
  candidates  qualified names, best first (ambiguous)
  scope       the context and record the command runs on
  answers     every ScopeAnswer of the walk, in order (what the span records)
```

The typed-name layers (an exact command name, a known name owned elsewhere, a fuzzy name) are layers of
`intent_loop.resolve` (section 5), which both paths call; the CME's `CommandNamePrediction` is the span around it. The
`wildcard` command contains no loop. `run_listing.head_answers` (gathering) asks trained local models only.

### 2.3 The chain

There is no setting that chooses an engine. `engine_choice` names the links a scope has, read from the artifacts on every
call (a head trained, replaced or removed while the process runs is seen at once):

1. `chain`: a trained local model and `JEV_API_KEY`: the local model decides when it is confident (`head_is_confident`:
   one command or a bare value), with no model call; otherwise the matcher is asked over the scope path and its answer
   stands; when the matcher's call fails, the local model's answer stands.
2. `classifier`: a trained local model and no key: the local model alone; when it is not confident its candidates go to
   the question.
3. `matcher`: no trained local model and the key: the matcher alone. Not under `FW_REQUIRE_HEADS=1`, where a missing
   local model is a failure.
4. None: nothing can decide natural language (exact names still work); a startup problem.

The local model never passes a request up on its own: when its best command lies outside the scope it is not confident,
and `ClassifierEngine(router, reachable=...)` adds up to two of the head's `outside_labels` that the walk can reach
(`reachable_labels`) to the scope's own candidates, named in `details["handed_on"]`. A command chosen at the which-command
question is run where it lives (`intent_loop.choose`), on that scope's record.

The chain is never silent: `startup_report` / `chain_line` print one line at startup (`fastworkflow run_cli`, the MCP and
FastAPI servers, the chat page's workflow listing), and each `fw.intent` span carries `decided_by` and `engine_chain` (and
`remote_failed` when the matcher's call failed).

## 3. The remote model as an engine

`MatcherEngine` (Jev) makes one model call per detection, not one per scope: the prompt lists the candidates of every scope
on the path grouped by scope (one call per scope beyond `MATCHER_MAX_OPTIONS` = 64 options), and the answer is a
probability for each command and for `none`. Code then reads each scope's answer from the scores:

* the scope's best command at or above `INTENT_REMOTE_ACCEPT_THRESHOLD` (default 0.9) is a `match`;
* `none`, or a command of another scope on the path, at or above `INTENT_REMOTE_DECLINE_THRESHOLD` (default 0.9), or no
  command of this scope above `MATCHER_UNSURE_THRESHOLD` (0.2), is `not_mine`;
* anything else is `ambiguous` with the scope's commands above 0.2, at most three, best first.

When the matcher keeps no candidate and is not sure enough to decline, the local model's candidates at or above 0.2, except
one the matcher scored below `REMOTE_REJECTED_BELOW` (0.02), go to the caller as an ambiguity
(`ChainEngine._local_candidates`). The matcher is not offered the framework's core commands (the typed-name layers match
them) nor commands that only enter a context. The call is memoised per detection; a failed call never raises into a turn
(`remote_outage.report` logs it, rate-limited, and the span records it). Both thresholds were 0.5 until 2026-11-18 (section
9).

## 4. One parameter clarification loop

A command's missing or refused value is asked through ONE loop (`fastworkflow/parameters/parameter_clarification.py`:
`Extraction`, the one result contract of every extractor; `ParameterLoop`; `values_question`; `advance` / `reopen`;
`record_round` for the CME's stage), entered from the gate of a turn's part that will not be reviewed
(`resolution._values_question`) and from the CME's parameter stage. The question names every missing and refused value and
shows the values kept (`parameter_request`); a reply is read in code first (`parameters.read`, through `parameters.reply`);
the loop goes on while each reply makes progress and stops after two replies in a row without it. The rules are in
`docs/parameter_pipeline_design.md`, the waiting record and the asking rule in `docs/pending_state_design.md`.

Rules that follow from the turn structure: a value an earlier part produces is never asked; on a turn that will be
reviewed no value question is asked and the review shows the open values instead; a command picked at the which-command
question needs its values only (no task text is shown or edited).

## 5. One intent loop

An ambiguous detection and a `none` detection feed the same question on both paths (`fastworkflow/intent/intent_loop.py`).
`intent_loop.resolve(workflow, text, core=False)` is the whole-walk decision, in layers: (1) an exact command name on the
lookup path; (2) the foreign-name guard (a known name no scope of the path owns: no model is asked, the routing hint and
owners are returned); (3) a fuzzy name (`intent_clarification.FUZZY_MAX_DISTANCE` = 0.3; a tie is not a match); (4) the
local model over the whole walk; (5) the chain with the remote model, the global scope asked last when the walk did not ask
it; (6) a bare value is reported. The result is `intent_loop.Intent`. The pending question is one JSON record
(`open_question`) in the turn's waiting record, and the client shape is `question_kind` `command_choice` with
`artifacts.command_choice`. `intent_loop.read` / `answer` is the one reader; `intent_loop.record` is the one learning hook.

The differences that remain: core commands are answerable on the CME only; with one candidate a turn's part binds it and
its review confirms, while the CME asks "Did you mean the command 'X'?"; two unreadable replies drop the part on the turn's
path and end the question with the `what_can_i_do` listing on the CME.

## 6. One intent model for the workflow

One model over the workflow's whole label set, with its output **masked** to the scope's candidates, in place of a model
per context.

* **Labels**: every command once (qualified name), plus `parameter_value` and one workflow-wide `wildcard` for the
  built-in vague replies. A command inherited by several contexts is one label with one set of rows.
* **Why masked and not context-as-input**: escalation needs no negatives (they do not multiply), a context made of
  inherited commands needs no training, and there is nothing per-context to learn.
* **Layouts** (`INTENT_MODEL_LAYOUT`, read by `fastworkflow train` only, `train/intent_model_layout.py`):
  * `embedding` (the default, and always the layout of the framework's own workflows): a frozen sentence encoder
    (`INTENT_EMBEDDING_MODEL`, default `intfloat/e5-base-v2`; the framework's workflows pin `BAAI/bge-small-en-v1.5`) and
    one logistic-regression head over the rows plus each command's name and description, seeds weighing three
    (`train/embedding_head.py`). Decision in a scope, probabilities NOT renormalised inside the mask: the overall best
    label `parameter_value` is a bare value and `wildcard` is "not here"; else one command when `p_in` (the best inside the
    mask) is at or above the commit threshold (`INTENT_COMMIT_THRESHOLD`, default 0.65) and `p_in >= p_out`; otherwise the
    head is not confident and hands the request on with the scope's top three and, when a command outside the mask is
    ahead, the best such commands. There is no pass-up margin.
  * `workflow` (`train/workflow_model.py`): one fine-tuned large classifier over every label. Decision in a scope: softmax
    over all labels; `not_mine` when `p_out` beats `p_in` by the calibrated margin; otherwise the masked, renormalised
    scores decide `match` or `ambiguous` against thresholds calibrated per scope and stored in `scopes.json`. A tie
    between a local and a foreign command of the same wording goes to the local one: nearest scope wins.
  * `per_context`: a fine-tuned small and large classifier for every context.
* **Artifacts**: the one-model layouts write `___command_info/versions/<id>/workflow/` (`embedding`: `head.npz`,
  `rows.npz` and `scopes.json`; `workflow`: `largemodel.pth/`, `label_encoder.pkl`, `scopes.json`); each context folder
  holds a sentinel `threshold.json` and a pointer, `workflow_scope.json`, whose `layout` field says which model it points
  to. `CommandRouter` reads the pointer; the runtime never reads the setting.
* **Retraining**: any change to any command refits the one model (the embedding head in seconds); a change of layout,
  encoder, pooling, prefix or commit threshold is a full retrain. Publication, the recovery point and the training report
  are unchanged.

Pre-registrations, with predicted numbers and pass conditions: `docs/single_intent_model_preregistration.md` and its
`_v2` to `_v5`.

## 7. Where it lives

| Concern | Module |
|---|---|
| Scope decision, walk, chain, startup line | `fastworkflow/intent/intent_detector.py` |
| Whole-walk decision, which-command question and its reader, learning hook | `fastworkflow/intent/intent_loop.py`, `intent_clarification.py` |
| A turn's parts: which command, values at the gate | `fastworkflow/_workflows/plan_metadata_extraction/resolution.py` |
| The CME's stages | `fastworkflow/_workflows/command_metadata_extraction/` (`intent_detection.py`, `parameter_extraction.py`, `parameter_reply.py`, `_commands/wildcard.py`) |
| Parameter loop and pipeline | `fastworkflow/parameters/` |
| Layouts and the local models | `fastworkflow/train/intent_model_layout.py`, `embedding_head.py`, `workflow_model.py` |

## 8. Measurement

Held-out benchmarks were written first for the bundled `library` example (five contexts, an inheritance edge and nested
records) and `retail_workflow` (one large scope): hand-written phrasings, disjoint from the seeds, routing and escalation
cases, checked by `preflight_benchmark` (format: `docs/intent_benchmark_format.md`). They are scored with
`.claude/skills/fastworkflow-intent-training-convergence/scripts/score_benchmark.py`; the matcher and the chain with `scripts/experiments/score_matcher_engine.py`
(top-1, in-list, escalation recall and latency per model call; paired comparisons by exact McNemar). No full suite run
was part of any step: the files a step touched and the regression set named in its issue.

## 9. Decisions and measurements

* **The chain replaced the engine setting** (`fix-o5wi.2`, owner direction 2026-11-17). `INTENT_DETECTION_ENGINE`
  (`auto|classifier|matcher|hybrid`) was removed; a value left in an env file is ignored with one warning. The `hybrid`
  rule became the only behaviour after the measurement on the first benchmark, pooled: strict top-1 42% (heads), 93%
  (matcher), 93% (hybrid); escalation recall 9%, 100%, 91%; a model call on 0%, 100%, 59% of requests. The heads were
  right when confident and unsure on more than half of requests, and the matcher was far better exactly there. The Jev
  tie-break among the classifier's candidates (`FW_JEV_INTENT_TIEBREAK`) was removed with it.
* **The embedding head became the default local model** (`fix-o5wi.2`, `docs/single_intent_model_preregistration_v4.md`).
  As first built (encoder `BAAI/bge-small-en-v1.5`, threshold and margin calibrated per head from cross-fitted rows, never
  below 0.5) and scored through the product trainer and router on the third benchmark (264 routing, 44 escalation cases;
  `scripts/experiments/embedding_head.py product`, 2026-11-17): strict top-1 64.4%, in-list 86.7%, wrong lone 8.7%, false
  escalation 2.7%, escalation 42 of 44 (library threshold 0.529 and margin 0.443; retail 0.500 and 0); the head 2.4 to
  3.0 s per workflow, 49,857 and 35,463 bytes, a request a median 9.9 to 11.6 ms.
* **The local model never passes a request up on its own, and its threshold is a constant** (`fix-o5wi.9`, owner
  direction 2026-11-17, after `docs/local_intent_model_levers.md`). The calibrated pass-up margin and its target were
  removed, and the commit threshold became `INTENT_COMMIT_THRESHOLD` (default 0.65), because the cross-fit calibration did
  not hit its target on real requests (a 0.5% target gave 5 to 8% wrong); `calibrated_commit_threshold` is the one place a
  value calibrated on recorded requests is read (`fix-o5wi.6`). The default encoder became `intfloat/e5-base-v2`. Measured
  through the product trainer, library and retail, development benchmarks 1 to 3 pooled: 59.6% right outright, 1.8% wrong
  confident, ancestor among the candidates for 117 of 120 escalation requests; fourth benchmark, once: 45.8% and 3.0% (the
  previous head 60.2% and 10.2%), 45 of 46.
* **The framework's own workflows are always `embedding`** (`fix-o5wi.3`, 2026-11-17), with the pinned encoder
  `BAAI/bge-small-en-v1.5` (`fix-o5wi.9`): a per-context retrain did not reproduce the previous review head, and the
  default encoder failed the review reply gate on a copy of the plan metadata extraction workflow.
* **The remote thresholds are 0.9** (2026-11-18, `docs/remote_link_worth.md`): on a large private workflow 0.5 gave 13.4%
  confident wrong answers against 6.5% at 0.9, for 9.0% against 38.3% asked.
* **The similarity cache is gone** (`fix-o5wi.8`, owner direction 2026-11-17). It answered a later request from a stored
  clarified one at cosine 0.85; measured in `docs/learning_from_corrections.md` it added nothing on unseen requests and 21
  to 58 percent of its answers there were wrong. Learning from use is recorded rows plus a gated refit of the local head
  (`fix-o5wi.6`, `fastworkflow/intent/intent_learning.py`, `fastworkflow/train/head_refit.py`).
* **Commands that only enter a context are not offered to the remote model** (`fix-o1lg.2`), on either path, so a request
  that names a workspace by its subject is not sent to the command that enters it.
* **One intent loop and one parameter loop on both paths** (`fix-o1lg` S6 to S10): the CME's per-scope step, its
  suggested-commands store and its own reply matching were replaced by `intent_loop`; the CME's stored parameters by the
  loop; `NLUPipelineStage` and the context key `NLU_Pipeline_Stage` were deleted (the `aborted` artifact carries
  `waiting_for`); the built-in review workflow moved to `fastworkflow/_workflows/plan_metadata_extraction/`.
* **A reply that also carries a new request is not cut in two** (`fix-rpio`). A reply to a pending question is read by
  that question's reader for its answer and anything else in it is ignored; the questions say so.
