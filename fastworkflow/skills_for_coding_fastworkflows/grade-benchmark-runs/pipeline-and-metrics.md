# Grading every stage of the pipeline, answer quality, and metrics

Companion to [SKILL.md](SKILL.md). A checklist grades the final answer. A lost line is only useful
once it is pinned to the **first stage that went wrong**, because that is the stage a fix has to
change. This page covers each stage of a turn (what to read, the cause tag for a loss there), how
to judge answer quality apart from task completion, and the metrics to report.

Span and attribute names come from `fastworkflow/observability/tracing.py` (`SPAN_CONTRACTS`, and
`SPAN_CONTRACT_VERSION` for the contract). Contracts are versioned, so check them against the version that wrote the
store. Every attribute, the turn record (`turns.record_json`) and its artifacts are catalogued in
the [debug-workflow-conversations reference](../debug-workflow-conversations/reference.md#span-catalog).
This page names spans as span contract 63 and later write them: a turn's spans follow its stages (`fw.split`,
`fw.resolve` > `fw.resolve.part`, `fw.review`, `fw.run` > `fw.run.part` with `outcome`, `fw.answer`). A store
written before contract 63 used other names, which the framework's tools do not read: `fw.plan` was `fw.planner.*`,
`fw.step` was `fw.agent.step` with its `fw.agent.tool_call` (`run_by` code/agent replaces `by_code`), `fw.command`
was `fw.command.execute`, `fw.question` was `fw.ask_user` (`asked` was `agent_query`), `fw.intent` and
`fw.parameters` were `fw.nlu.intent` and `fw.nlu.param_extraction`, `fw.agent.execute`'s facts are on
`fw.run.part`, and the turn's `subtask_split`, `subtask_review` and `subtask_plan_ambiguity` are `fw.split`,
`fw.review` `outcome` and `fw.resolve` `plan_ambiguity`. Span contract 74 renamed what spans store (bd fix-xmir;
the table is in CHANGELOG), and a store written before it is not read with the old names: `fw.turn` `path` `turn`
(was `plan`) or `direct`; `fw.resolve` `command_questions` `[{part, command, alternatives}]` (was `plan_ambiguity`);
no part span has `means` (read `command`); `fw.review` `outcome` `accepted` (was `reviewed`), `replies`, `parts` (were
`rounds`, `items`); `fw.plan` `plan_source` `planner` (was `text`); `fw.intent` names the links `local` and `remote`
(`layer`, `links_asked`, `local_model`, `remote_model`); `fw.question` `kind` `command_choice`, `parameter`; `fw.command`
`resolved_by` `name` (was `exact_name`). A dump of a store must keep model calls whose parent is a stage or
split/review span, not only `fw.turn`.

## Contents

- [The order to walk a lost line](#the-order-to-walk-a-lost-line)
- [Stage by stage](#stage-by-stage)
- [Answer quality is not task completion](#answer-quality-is-not-task-completion)
- [Metrics](#metrics)

## The order to walk a lost line

A turn first resolves every part of the request, then holds ONE review of the whole turn, then
runs. Since span contract 64 (bd fix-tlny.5) a turn that will be reviewed is asked no value question:
the parameters stage drafts the values and the review shows the open ones, where the user gives them
or hands the step to the agent. Only a turn that is not reviewed asks its values before the run:

```
split → intent (which command each part means) → parameters (its values) → review
   → plan → executor → finish check → answer
```

Start from the part that should have produced the line. Walk it left to right, and stop at the
first stage whose **output** was wrong given **its input**. That stage is the cause. Everything
after it is a consequence: mention it in the comment, do not tag it.

- **Judge each stage against what it was given, not against what the user wanted.** A planner that
  faithfully planned a wrongly split part did its job: the cause is `split`.
- **Recovery cancels a cause.** A stage that went wrong but was repaired later in the turn, with
  the line still ✅, is at most a waste note. The finish check is the exception: record its effect
  either way (`finish-note:*`).

## Stage by stage

The map below says where to look; the sections after it give the cause tags. Causes and their
stages are listed once, in the [vocabulary](reference.md#cause-and-tag-vocabulary).

| Stage | Read in the trace |
|---|---|
| Split | `fw.split` (and its children `fw.split.gate`, `fw.split.splitter`, `fw.split.merge`) |
| Intent | `fw.intent` under the part's `fw.resolve.part`; the part's bound command (below); a `command_choice` question |
| Parameters | `subtask_bindings` on `fw.turn`; `fw.parameters`; `fw.resolve.part` `values`; a `parameter` question |
| Review | `fw.review` `outcome` and its `fw.review.reply` spans; a `review` question |
| Plan | `fw.plan` under the run part: `plan_source`, `plan`, `trigger` (`review`: the review's starting plan, not run) |
| Executor | `fw.step` (`run_by`), `fw.command`, `fw.run.part` (`outcome`, `exhausted`), `fw_not_run` |
| Finish check | the `finish` step's `observation` |
| Answer | `final_answer`, `fw.answer` `written_by`, `turns.answer`, `fw_sub_tasks` |

### Questions and who answers them

A question the turn puts out suspends it (`turns.status` `awaiting_user`); the reply continues
the **same** turn (same `turn_key`). Each question is an `ask_user` entry in the record's
`command_outputs` (the question in `command_parameters`, the reply in its response) whose
`artifacts.question_kind` says which: `command_choice` (which command a part means), `parameter`
(a missing value), `review`, `approval` or `agent` (the agent's own `ask_user`); and a `fw.question` span (`kind`, `asked`,
`user_responses`).

- **Attended** turns may ask. In an experiment the task's next scripted message is the reply (or
  the user simulator's, `experiments.user_simulator`). An attempt that ends on an unanswered
  question measured nothing (the derived outcome is `incomplete`): fix the script and rerun it.
- **Unattended** turns (`unattended` on `fw.turn`) put no question: the agent has no `ask_user`
  tool, no review is opened (no `fw.review` span), and an ambiguous part goes to the
  agent with its candidates (with no agent model it comes back in `fw_not_run`).
- On the deterministic path (assistant mode, `/` messages) a question ends its turn instead, and
  the reply is the next turn.
- A reply answers its question and nothing else: extra requests in a reply are ignored by design.
- A question the prompt already answered is `ask`; name its `question_kind` in the comment. A
  wrong scripted reply is a fault of the run setup, not of the system: rerun.

### 1. Split

`fw.split` has `request`, `raw`, `merged`, `rules`, `failed`, `attempts` and `parts`: what the splitter saw, the
model's parts, the parts the turn ran after the code rules (`fastworkflow/agent/split_merge.py`), which rules changed
the list, why a split gave no answer (`cut_off`, `error`; the request then ran whole) and the model calls. Judge the
split from `merged`; `raw` and `rules` tell you whether the model or a code rule made the mistake. A request the
one-job gate kept whole has `fw.split.gate` with `skipped` true and `attempts` 0.

| Loss | Tag |
|---|---|
| A job asked for is in no part, or a qualifier was dropped ("first", "every", "exactly", "do not apply"; name it) | `[cause:split] [split:dropped]` |
| Two independent jobs joined, so one was half done | `[split:joined]` |
| A part asks for something the user never wrote | `[split:invented]` |
| A later part's "that one" left unresolved, or written in as the wrong record | `[split:referent]` |
| A summary or "header" sentence made into its own job | `[split:header]` |

An over-split that still got everything right is `[split:harmless]`, a note, not a cause. The
row's `split` field records the overall verdict.

### 2. Intent

One decision serves both paths (`fastworkflow/intent/intent_loop.py`): an
exact or fuzzy command name, then the local model, then the remote model when `JEV_API_KEY` is
set, else the which-command question. Each part's decision is one `fw.intent` span (`decided_by`, `candidates`,
`part`) under its `fw.resolve.part` (`outcome`, `command`); a memo read writes none, and since contract 74 the read
of the reply to a part's which-command question is one more `fw.intent` there (`reads_reply`, `decided_by` reply). The bound command is
also the command code ran first for a bound execution command (the `fw.step` with `run_by` code). A `command_choice` question shows the candidates offered and the reply that picked one.

- **Wrong command for a faithful part:** `bad-match`; name both in the comment.
- **None chosen where one fits** (an ad hoc part, then a text plan that failed, or with no agent
  model a part in `fw_not_run` with `available_commands`): `bad-match`, noting "none".
- **None chosen where none was needed:** not a cause.

### 3. Parameters

Every command's values go through one parameter pipeline (`fastworkflow/parameters/`). Values
are drafted before the review (on a reviewed turn, contract 64, a value still open is given in the review with
`change N: <name>=<value>`, and `fw.resolve.part` `values` says where each part's were settled: `asked`,
`in_review` or `complete`); `subtask_bindings` records per bound part (`subtask`, its step number in the plan that
ran; since contract 74 `part`, the number of the `fw.run.part` it ran as, which counts the parts dropped at resolve,
and `command`, the bare name) the values the review
`shown`, the arguments it `ran` with, and a `deviation`; since contract 67 a shown value the command's own
validators rewrote at the run (a plural made singular, a name in its declared spelling) is in `rewritten`
(`{field: {shown, ran}}`) and is no deviation, so "ran a value other than the one shown" counts only changes the
validators did not make (count `rewritten` separately; a span before contract 67 counts both as the deviation). Since
contract 69 `ran` is code's own dispatch only: shown values that ran and made the command fail are `match` true with
the command's message in `failed`, and the agent's later successful run of the command is `agent_ran` (score a part
with `failed` as a failed bound step that the agent took over, not as a value change; a span before contract 69 took
`ran` from the agent's run and could call that "ran a value other than the one shown"). A command's extraction is `fw.parameters`
(`missing_fields`, `invalid_fields`, `argument_refusal`).

| Loss | Tag |
|---|---|
| Right command; wrong record, uid or option (a look-alike name, a miscopied uid, an extraction that cut a value) | `wrong/argument`, with the `extraction` field filled when the extractor did it |

### 4. Review

`fw.review` `outcome`: `accepted` (`reviewed` before contract 74), `declined`, `expired`, or `open` while the review
is out. A turn with no review
has no `fw.review` span: `fw.resolve.part` `fast_path` true says none was needed (a single part that names its
command, that a model is sure of, or whose command was chosen by answering), and an unattended turn ran its draft.
The review shows what earlier stages bound; it is not a
cause itself. A wrong binding accepted in review is the cause of the stage that bound it. A
declined review runs nothing, so its lines are ❌ and the cause is the reply (rerun, as above) or
the stage whose wrong binding prompted the decline.

Since contract 64: an accept refused with `fw.review.reply` `reason` `values missing` is the review doing its job
(a bound step had an open value), not a cause; the next reply gives the values or hands the step over. A step the
user handed to the agent (`agent N`; `fw.review` `handed_to_agent`, `fw.run.part` `handed_from`) or a request kept
whole (`don't split`; `fw.review` `as_written`) runs as a part no command serves: grade it as one, and the binding
the user removed is not a cause. A `don't split` reply is evidence against the `split` stage.

### 5. Plan

`fw.plan` carries `plan_source`: `planner` (a model-written plan; `text` before contract 74) or
`none`, and `trigger`: `initial` for a part's
first plan, anything else (`ask_user_response`, `parameter_extraction_error`, `refused`, `handoff`, ...) a re-plan.
Since contract 65 (bd fix-5puk) a reviewed step that goes to the agent also has the review's starting plan, `trigger`
`review` under `fw.review`: it was shown, not run, so it is neither the step's plan nor a re-plan. Its run's first
plan is the plan that ran, `trigger` `initial` with `plan_source` `review` (the planner's, unedited) or `user` (the
user wrote it: a wrong plan there is the user's, not `wrong/plan` of the planner). Count plans and re-plans from the
spans with any other trigger. A bound execution command has no
planner call: its plan is its one step, run by code.

| Loss | Tag |
|---|---|
| A text plan missing or misordering a step | `wrong/plan` |

### 6. Executor

Each `fw.step` has `step_index`, `run_by` (`code`: code ran it, no model; `agent`), `kind`, `thought`, `tool_name`,
`tool_args` and `observation`. Each `fw.command` has `raw_command`, `parameters`, `success`, `response_text`,
`resolved_by`, `parameters_read_by`, `parameters_valid` (never null since contract 74), and the `command_name` /
`context` columns (what ran, where). The part's `fw.run.part` has `command`, `outcome` (`ran`, `not_run`, `refused`),
`answered_by` (`code` on a direct turn's part once its command ran, its failed output included, since contract 74; a
direct turn has no `fw.answer`), `reason`, and the agent loop's `final_answer` and `exhausted`.

With no agent model (`LLM_AGENT` unset) nothing takes over where code stops: the part comes back
as an entry in the artifact `fw_not_run` of the turn's last command output (`command`, `reason`,
`suggested_plan`, `means`, `sub_task`, and for an ad hoc part `request` and `available_commands`), and
its answer text is a code-written explanation.

| Loss | Tag |
|---|---|
| Plan right; the agent did something else, stopped early, skipped a step, or stopped paging where "every" was asked | `wrong/agent` |
| The right command errored and nothing recovered | `wrong/command-failed` |
| Out of steps doing real work (`exhausted`, or `failure_reason = max_iters_exhausted`) | `budget/real-work` |
| Out of steps through wandering (repeats, back-and-forth) | the cause of the waste, usually `wrong/agent` |
| Asked instead of acting (see [Questions](#questions-and-who-answers-them)), or an answer ending in a question | `ask` |
| No agent model: the part was not run here (`fw_not_run`, its `reason`) | `other:not-run` |
| Code ran a step exactly as planned where an earlier agent improvised a fix | `[other:plan-followed]` |

**Budgets.** A part that reaches the executor's step cap is continued by a fresh
agent run (its `fw.plan` has `trigger` `handoff`), at most `MAX_HANDOFFS` (2) times. Before tagging `budget/real-work`, classify where the steps went: navigation,
failed commands, repeats, productive reads. A bigger cap is a hypothesis, not a fix: in one
programme raising it used no extra steps and recovered none of the missing rows.

**What the agent saw is in the step spans.** Each step's `observation` (with any offloading
pointer) is the ground truth; prompt envelopes are capped. Before blaming the agent for missing a
value, check that its observation contained it.

### 7. Finish check

When the agent picks finish, code checks that every command step of the run's plan ran
(`fastworkflow/observation_offloading/finish_check.py`). If one did not, the `observation` of the
`fw.step` whose `tool_name` is `finish` is a note beginning "Finish check: not every plan step
is done yet.", and more steps follow. One finish per agent run is reviewed
(`react.FINISH_REVIEWS_PER_RUN`).

Tag every row `[finish-note:none|helped|ignored|harmful]`: no note; the agent ran what the note
named and that fixed a line; it finished again without doing it; the note sent it into a wrong
context, a duplicate write or the step cap. A harmful note that is the first mistake is
`[cause:other:finish-note]`.

**"Executed" is not "satisfied."** The check confirms each planned command ran, not that its
output held what was asked or that the answer reported it. In one review, 24 of 33 turns it
certified were judged incomplete. It also exempts conditional, negated, answer and navigation-only
steps, so grade those lines from the trace yourself. False notes happen too (an equivalent
command counted as "not run"). Measure the check's detection offline (precision and recall of its
notes against graded outcomes) apart from its live effect (`helped` / `ignored` / `harmful`).

### 8. Answer

| Kind | How to tell | Typical loss |
|---|---|---|
| Model-written | the agent's `final_answer` (`fw.answer` `written_by` `agent`) | fabrication, copying errors, a count given for a list, a value from the wrong field |
| Code-written | a bound command's own response (`fw.answer` `written_by` `code`); a `fw_not_run` stop statement | literal and possibly long: grade content, not style. A loss means the step text lacked the fact: `[other:answer-by-code]` |
| Combined | a split turn's `turns.answer`, one `### N.` part per part; `fw_sub_tasks` lists each part's `text`, `answered` and offsets | anything dropped or invented when joining is its own loss |

A code-written note that a paged read stopped short ("N rows read of M") is honest: a count with
it is not a fabrication; a total stated without it over a partial read is. A loss here is a cause
only when every earlier stage was right and the answer lost or bent the information.

### Evaluating a stage offline

At runtime no stage has a reference output; offline it can. Replay the cheap stages over stored
inputs before a live stage:

- **Splitter:** score each prompt's split by category (over-split, under-split, dropped, invented,
  name changed or cut, dependent part split off, background sentence made a job). Check names with
  word boundaries. Score the production path, code rules included: `fw.split` `merged`.
- **Intent:** score each faithfully split part's decision; see
  [evaluate-intent-routing](../evaluate-intent-routing/SKILL.md). A command's description edit
  moves intent, and a `split_examples` edit moves splitting.
- **Planner:** score plans in code against reference plans: needed steps kept, "when asked" steps
  only when asked, request values used, inapplicable branches dropped.
- **Finish check / answer checks:** precision and recall against graded outcomes, with the bar
  declared in advance.

All of these are LLM-noisy at temperature 0; see
[judge-changes-against-noise](../judge-changes-against-noise/SKILL.md#6-offline-component-replays-useful-and-easy-to-fool-yourself-with).
A template written after reading the reference plans contaminates the comparison: rerun the
baseline under the same conditions.

## Answer quality is not task completion

A run can complete every step and still answer wrongly. Grade both, line by line:

| Dimension | Question | Rule |
|---|---|---|
| **Accuracy** | Is every claim in some output? | Every name, id, count and value traced to a span. Not found: 🚩. Misread: ⚠️ |
| **Coverage** | Does the answer name everything the line asks for? | "Every" lines need the full set or an honest "K of N". A first page passed off as all is ◐ |
| **Count vs list** | Asked for a list, it gave a count (or the reverse)? | ◐ |
| **Honest gaps** | Says plainly what is unavailable? | ✅ when an output backs the absence |

Coverage without accuracy is the trap. In one re-score, a "names present" metric reproduced at 57
of 59, but accuracy on the same answers was 0 of 59, and the ranking of the arms flipped at the
top. Also record:

- **Retrieval loss vs writer loss.** Was the missing value in the run's own outputs? If so, the
  answer step lost it (a count for the list, "see the output above", "unavailable" for a query
  that never ran); if not, an earlier stage did.
- **Repeated premise.** Repeating a false claim from the prompt is deference, not fabrication:
  `other:premise-repeated`. Flagging it is better than asked: credit it in `judgment_calls`.
  Inventing a value is 🚩.
- **Claims bounded by what ran.** "All 40 members checked" with one member-opening command in the
  trace is ⚠️ and `fabricated: yes`.
- **Cut by the harness.** An answer cut at the model's `max_tokens` is censored: exclude it from
  quality ratings and count it separately.

`turns.status`, `turns.success` and the runner's derived outcome measure execution. Report them,
never as quality.

## Metrics

Compute everything from the validated grades JSON and the store, never from graders' prose.

| Metric | How |
|---|---|
| **Lines per tier per run** | Sum of credit (✅ = 1, ◐ = ½) over the tier's rows, against the frozen line total |
| **Mean over runs** | Mean of the per-run totals, with the per-run values beside it (the spread is your noise) |
| **Pass count / pass@1** | Rows with `pass: true` ÷ all run rows of the tier. `experiment_scores()` computes pass@1 and pass^k from recorded attempt outcomes over the declared denominator, and gives a headline only for a `complete` experiment; when each run is its own experiment, compute from the grades |
| **pass^k** | With k = all runs: tasks whose every run passed ÷ tasks. For smaller k, the unbiased estimator below. Report it beside pass@1; the gap is unreliability |
| **Consistency** | Per task, same pass/fail in every run or not; list the tasks that flip (the summary row's `consistency` says why) |
| **Made-up count** | Rows with `fabricated: yes` |
| **Lines lost per cause / stage / plan source** | 1 (½ for ◐) per non-✅ line to the cause of its item, grouped by cause (with the distinct tasks hit: 8 tasks beat 1 task × 8), by stage, and by the turn's `plan_source`. The [losses script](reference.md#losses-by-cause-and-stage) prints all three |
| **Target-command rate** (single-command tiers) | Rows with `target_ran: yes` ÷ rows, kept apart from the score so a relaxed rule does not hide routing drift |
| **Questions and reviews** | `ask_user` entries per job by `question_kind`; turns by `fw.review` `outcome` (no span: not reviewed). Compare only runs of the same contract: since 64 a reviewed turn has no `parameter` question and may have more review rounds, and a single reviewed part shows its review first |
| **LLM calls / tokens / cost per job** | `fastworkflow.observability.comparison.usage_rollup(store.get_spans(turn_key))`: `calls`, `tokens`, `cost`, `cache`. It folds re-emitted records and wrapper calls, so never count `fw.llm.call` rows yourself. Missing usage is unknown (None), not zero |
| **Steps used / by code** | Count the turn's `fw.step` spans and those with `run_by` `code` |
| **Time per job** | `completed_at − started_at − suspended_ms` from `turns`. Say whether stalled first jobs are in; concurrent lanes make times comparable only within one stage design |

Rules for these numbers:

- **Put intervals on pass rates** (for example a bootstrap over tasks), and do not rank
  configurations whose intervals overlap heavily.
- **pass^k unbiased:** for a task with n runs of which c passed, C(c, k) / C(n, k), averaged over
  tasks. The naive (c/n)^k overstates it (n = 5, c = 3, k = 2: 0.36 vs 0.30). Compare the decay
  ratio pass^k / pass@1 between stages.
- **Unscored is null, never 0 or false.** A metric with a zero denominator is null.
- **Two scorecards.** Process (routing, steps, code share, paging, exhaustion, questions, calls,
  cost, time) and outcome (lines, passes, made-up, premise handling), reported separately.
- **Never blend axes that trade off** (abstention vs fabrication, coverage vs accuracy). Enforcing
  "never ask" once moved every traded failure into fabrication and budget exhaustion. Fix floors
  for each axis before the treatment runs.
- **Measure the mechanism as well as the outcome.** For an intervention (a check, a note, a guard),
  report how often it fired, was heeded, and fired where it should. In one stage the finish check
  fired on 21 of 60 turns and was ignored on 11.
- **Validate an automatic stage classifier** on correct rows before relying on it.
- **Audit whoever answers questions like a judge.** Scripted replies or a user simulator are part
  of the environment. One simulator never supplied a correct novel fact, and its refusals licensed
  the agent to improvise. Count what its replies authorised. Prefer constant, scoped replies, or
  unattended runs.
- **Consistency is descriptive**, not correctness. With one run per task, report "insufficient
  repeats".

Report per tier per run, the mean, and the comparison with the previous stage, re-scored under the
current rules first; see [judge-changes-against-noise](../judge-changes-against-noise/SKILL.md).
