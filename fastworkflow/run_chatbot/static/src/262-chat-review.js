/* -- review form [fix-weih.13] ------------------------------------------- */
/* A deterministic form for a sub-task or plan review (question_kind
   "review"), with no model call. The person edits goals and input values or
   skips steps; the form answers with ordinary chat text: "yes" (nothing
   changed), "no" (Cancel) or edits in the grammar review_engine.parse_edits
   reads ("change N: goal=...; change N: member=...; drop N"). Registered in
   TM_PROMPT_RENDERERS at load time (after 256-chat-forms.js); it only answers
   a prompt tagged "review", so it needs no particular position.

   What the parser forces on a composed reply (tests/test_review_reply_grammar.py
   runs every case of tests/fixtures/review_form_edits.json through the real
   parser; tmComposeReviewEdits is the pure function both sides share):
   - ";" and newlines end an edit, so in a value they become ", ".
   - a value is trimmed, and a pair of matching outer quotes is stripped, so a
     value wrapped in quotes is sent inside the other quote mark.
   - an input whose name is a SubTask field (goal, outcome, inputs, means,
     check, drafted_means) is sent as "inputs=<name>=<value>".
   - inside an inputs edit ", name=" / ", name:" / " and name=" starts another
     input, so such a value is sent in quotes (a value that is exactly
     "from sub-task N" too, which would otherwise be a reference).
   Things that cannot be said at all are refused on the field, visibly, and
   the primary button stays disabled until they are changed: the words
   none/null (they clear a value; the server refuses a quoted "none" too) and a
   value that needs quotes but holds both kinds. Dropping every step is refused
   by the form itself (the last unskipped step cannot be skipped).
   Since fix-2vyv the server reads three things the form used to refuse (they
   are now ordinary cases of the shared fixture): wording that looked like
   "accept" ("run it as shown") inside an edit's value, because a reply that
   holds a "change N:" / "drop N" clause is never an acceptance; an input named
   goal/outcome/means/check/desired_outcome beside another input edit of the same
   step; and a quoted value that would split beside another input edit.

   Since fix-tlny.8 the card also reads the payload keys of fix-tlny.7 when they
   are there (a payload without them draws exactly as before): each bound step's
   declared fields with their state (given, from_earlier, missing, refused,
   left_empty, not_given), the steps that block the accept ("Run as shown" is
   disabled while one does; the status line uses the server's sentences), a
   "Use <command>" checkbox per bound or handed-over step (unticked: "agent N";
   ticked on a handed-over step: "step N: use <command>"), and "Don't split",
   which sends review.unsplit_reply verbatim. A value given to an open field is
   sent as "change N: inputs=<name>=<value>", a removed refused value as
   "change N: <name>=none"; an unticked step sends none of its values (the
   server refuses a hand-over and values for one step in one reply). Every
   changed field of every step goes in ONE reply (each reply counts against the
   review's cap).

   Since fix-5puk a step that goes to the agent may carry its starting plan
   (item.starting_plan = {text, by, editable, note}): a collapsed "Starting
   plan" box holding the plan in a growing textarea that keeps its new lines.
   An edited plan is sent as "starting plan N: <text>", AFTER every other
   clause and each on a new line, because the server reads that form first and
   it takes the rest of the reply (up to a later "starting plan M:" at a line
   start or after ";"); "Use the planner's plan" sends "starting plan N: reset".
   So a plan holding a line (or a ";" piece) that begins "starting plan M:" (or
   "change M: starting_plan=") is refused on the field, and so is a plan that
   is only the word "reset". An emptied plan is unchanged, as an emptied goal.

   Since fix-bu7d a refused field's row may carry suggestions (the values the
   command's validator offers for it: the closest names of a misspelt one), and
   review.reply_forms an entry {kind: "offered_value", reply, item, field} per
   value the server reads as a bare reply (only when the review has exactly ONE
   refused value with suggestions). The field keeps its box, prefilled with the
   refused value and free to type in, and shows the values as buttons under it
   ("Did you mean:"). One rule for a click: when the value has an offered_value
   form and nothing else on the card was changed, the click sends that form's
   reply (the name alone) at once; the server takes the value and runs the turn
   when it needs no explicit yes, else shows the review once more for the yes.
   In every other case (no such form, because two or more refused values have
   suggestions, or another edit is waiting on the card) the click puts the value
   in the box and "Apply changes" sends it with the other edits, so a click
   never discards an edit. A filled value goes as every filled value does,
   "change N: inputs=<name>=<value>" (a name of several words needs no quotes
   there). */

var TM_REVIEW_RESERVED = { goal: 1, outcome: 1, inputs: 1, means: 1, check: 1, drafted_means: 1 };
var TM_REVIEW_NAME = /^[A-Za-z_]\w*$/;
var TM_REVIEW_SPLIT = /,\s*(?:[A-Za-z_]\w*\s*[=:]|from sub-task\s+\d+)|\s+and\s+[A-Za-z_]\w*\s*[=:]/i;
var TM_REVIEW_FROM = /^from sub-task\s+\d+$/i;
var TM_REVIEW_GUARD = "At least one step must remain; click Cancel to decline the whole plan";
var TM_REVIEW_EMPTY = "Can't be empty — the original value is kept.";

function tmReviewSanitize(value) {
  var text = value === null || value === undefined ? "" : String(value);
  return text.replace(/\s*[;\r\n\u2028\u2029]+\s*/g, ", ").trim();
}

/* The text of an input value as it goes after "name=": quoted when the parser
   would otherwise strip, split or reinterpret it. */
function tmReviewInputText(text) {
  var first = text.charAt(0);
  var wrapped = text.length >= 2 && first === text.charAt(text.length - 1) &&
    (first === "\"" || first === "'");
  if (!(wrapped || TM_REVIEW_SPLIT.test(text) || TM_REVIEW_FROM.test(text))) { return text; }
  var mark = text.indexOf("\"") !== -1 ? "'" : "\"";
  return mark + text + mark;
}

/* Why a value cannot be sent ("" when it can). `text` is already sanitized. */
function tmReviewValueProblem(text, isGoal) {
  var low = text.toLowerCase();
  if (low === "none" || (!isGoal && low === "null")) {
    return "“" + low + "” removes a value here, so it cannot be sent as text. Type something else.";
  }
  return "";
}

/* -- the starting plan's reply form [fix-5puk] --------------------------------- */

/* The field name a starting plan's problems are reported under. */
var TM_REVIEW_PLAN_FIELD = "starting_plan";
/* What would start another form inside a plan's text (review_engine._STARTING_PLAN_FORM, at a
   line start or after ";"). */
var TM_REVIEW_PLAN_FORM = /[;\n][ \t]*(?:starting[ \t]+plan[ \t]+\d+[ \t]*:|change[ \t]+\d+[ \t]*:?[ \t]*starting_plan[ \t]*=)/i;
var TM_REVIEW_PLAN_EMPTY = "Can't be empty — the plan shown is kept.";

/* A plan's text as it is sent: new lines kept (CR LF made LF), the ends trimmed. */
function tmReviewPlanText(value) {
  var text = value === null || value === undefined ? "" : String(value);
  return text.replace(/\r\n?/g, "\n").trim();
}

/* Why a plan's text cannot be sent ("" when it can). */
function tmReviewPlanProblem(value) {
  var text = tmReviewPlanText(value);
  if (TM_REVIEW_PLAN_FORM.test(text)) {
    return "A line here begins with “starting plan” and a step number, which would start another step's " +
      "plan. Reword that line.";
  }
  if (text.toLowerCase().replace(/[.!]+$/, "") === "reset") {
    return "“reset” alone restores the planner's plan. Type the steps, or use the planner's plan.";
  }
  return "";
}

/* edits: [{step, goal?, inputs?: {name: value}, fill?: {name: value},
   remove?: [name], agent?, use?: command, plan?: text, plan_reset?, skip?}]
   (1-based steps, only what the person changed). inputs are edits of values the
   step holds; fill gives a value to a field that is open or empty (fix-tlny.8);
   remove clears a refused value; agent hands the step to the agent (its values
   are not sent); use puts a command back on a step that arrived handed over;
   plan is the step's edited starting plan and plan_reset restores the
   planner's (fix-5puk; neither is sent with skip or use). Returns [{step,
   field, message}]; empty when the composed reply says what the person meant. */
function tmReviewEditProblems(edits) {
  var out = [];
  (edits || []).forEach(function (edit) {
    if (edit.skip) { return; }
    if (typeof edit.plan === "string" && !edit.plan_reset && !edit.use) {
      var pm = tmReviewPlanProblem(edit.plan);
      if (pm) { out.push({ step: edit.step, field: TM_REVIEW_PLAN_FIELD, message: pm }); }
    }
    if (edit.goal !== undefined) {
      var goal = tmReviewSanitize(edit.goal);
      var gm = goal ? tmReviewValueProblem(goal, true) : "";
      if (gm) { out.push({ step: edit.step, field: "goal", message: gm }); }
    }
    /* an unticked step sends no values (fix-tlny.8), so none of them can be refused */
    var held = !edit.agent && tmIsPlainObject(edit.inputs) ? edit.inputs : {};
    var fill = !edit.agent && tmIsPlainObject(edit.fill) ? edit.fill : {};
    var values = [];
    [held, fill].forEach(function (group) {
      Object.keys(group).forEach(function (n) {
        if (tmReviewSanitize(group[n]) !== "") { values.push([n, group[n]]); }
      });
    });
    values.forEach(function (pair) {
      var name = pair[0];
      var value = tmReviewSanitize(pair[1]);
      var message = tmReviewValueProblem(value, false);
      var splits = TM_REVIEW_SPLIT.test(value);
      if (!message && splits && value.indexOf("\"") !== -1 && value.indexOf("'") !== -1) {
        message = "This value contains “, name=” and both kinds of quote, so it cannot " +
          "be sent safely. Reword it.";
      }
      if (message) { out.push({ step: edit.step, field: name, message: message }); }
    });
  });
  return out;
}

/* The exact reply text: "yes" when nothing was changed. Pure; it assumes
   tmReviewEditProblems(edits) is empty. Per step, in order: the goal, the held
   values, the values given to open fields, the removals, then the hand-over
   (agentForm, the payload's to_agent pattern, default "agent N") or the
   command put back; a skipped step is only "drop N". The clauses are joined
   with "; ". Then, LAST and each on a new line, every step's starting plan
   form (fix-5puk): "starting plan N: <text>" with the text's new lines kept, or
   "starting plan N: reset"; an empty plan is not sent. */
function tmComposeReviewEdits(edits, agentForm) {
  var ordered = (edits || []).slice().sort(function (a, b) { return a.step - b.step; });
  var clauses = [];
  var plans = [];
  ordered.forEach(function (edit) {
    var lead = "change " + edit.step + ": ";
    if (edit.skip) { clauses.push("drop " + edit.step); return; }
    if (!(typeof edit.use === "string" && edit.use)) {
      if (edit.plan_reset) { plans.push("starting plan " + edit.step + ": reset"); }
      else if (tmReviewPlanText(edit.plan)) {
        plans.push("starting plan " + edit.step + ": " + tmReviewPlanText(edit.plan));
      }
    }
    var goal = edit.goal === undefined ? "" : tmReviewSanitize(edit.goal);
    if (goal) { clauses.push(lead + "goal=" + goal); }
    if (!edit.agent) {
      var inputs = tmIsPlainObject(edit.inputs) ? edit.inputs : {};
      Object.keys(inputs).forEach(function (name) {
        var value = tmReviewSanitize(inputs[name]);
        if (!value) { return; }
        var prefix = TM_REVIEW_RESERVED[name] === 1 ? "inputs=" + name + "=" : name + "=";
        clauses.push(lead + prefix + tmReviewInputText(value));
      });
      /* a value for an open field: always through inputs= (any name, reserved or not) */
      var fill = tmIsPlainObject(edit.fill) ? edit.fill : {};
      Object.keys(fill).forEach(function (name) {
        var value = tmReviewSanitize(fill[name]);
        if (value) { clauses.push(lead + "inputs=" + name + "=" + tmReviewInputText(value)); }
      });
      (Array.isArray(edit.remove) ? edit.remove : []).forEach(function (name) {
        var prefix = TM_REVIEW_RESERVED[name] === 1 ? "inputs=" + name + "=" : name + "=";
        clauses.push(lead + prefix + "none");
      });
    }
    if (edit.agent) { clauses.push(tmReviewAgentClause(edit.step, agentForm)); }
    else if (typeof edit.use === "string" && edit.use) { clauses.push("step " + edit.step + ": use " + edit.use); }
  });
  var parts = (clauses.length ? [clauses.join("; ")] : []).concat(plans);
  return parts.length ? parts.join("\n") : "yes";
}

/* The hand-over clause, from the payload's to_agent reply form ("agent N":
   N is the step number); "agent N" when the payload names no form. */
function tmReviewAgentClause(step, pattern) {
  var form = typeof pattern === "string" && /\bN\b/.test(pattern) ? pattern : "agent N";
  return form.replace(/\bN\b/, String(step));
}

/* The to_agent reply form's pattern of a review payload, or "". */
function tmReviewAgentForm(review) {
  var forms = tmIsPlainObject(review) && Array.isArray(review.reply_forms) ? review.reply_forms : [];
  for (var i = 0; i < forms.length; i++) {
    if (tmIsPlainObject(forms[i]) && forms[i].kind === "to_agent" && typeof forms[i].pattern === "string") {
      return forms[i].pattern;
    }
  }
  return "";
}

/* The reply the server reads as "this offered value for that field" (the
   offered_value reply form of a review payload, fix-bu7d), or "" when the value
   has none: then it is given as a typed edit. */
function tmReviewOfferedReply(review, step, field, value) {
  var forms = tmIsPlainObject(review) && Array.isArray(review.reply_forms) ? review.reply_forms : [];
  for (var i = 0; i < forms.length; i++) {
    var form = forms[i];
    if (tmIsPlainObject(form) && form.kind === "offered_value" && form.item === step && form.field === field &&
        typeof form.reply === "string" && form.reply && form.reply === value) {
      return form.reply;
    }
  }
  return "";
}

/* -- the payload ---------------------------------------------------------- */

/* "runs <command>": the command as a person reads it (tmDisplayName, the rule and acronym map the server's
   utils/display_names.py shares), then its raw name in parentheses, which a reply may give (bd fix-dxhw), left out
   only when identical to the shown text (tmWithRawName, the server's display_names.with_raw). */
function tmReviewMeansText(means) {
  if (!tmIsPlainObject(means)) { return ""; }
  if (means.kind === "plain" && typeof means.name === "string" && means.name) {
    return "runs " + tmWithRawName(means.name);
  }
  return "";
}

/* What the card says about a part no command serves (bd fix-i438.8), as the text review says it
   (review_proposals.ad_hoc_line): the agent works it out, and the closest commands nobody rejected. */
function tmReviewAdHocText(item) {
  var line = "No command matched; the agent will work this out.";
  var closest = Array.isArray(item.closest) ? item.closest.filter(function (name) {
    return typeof name === "string" && name; }) : [];
  if (closest.length) {
    line += " Closest: " + closest.map(function (name) {
      return tmReviewClosestName(name); }).join(", ") + ".";
  }
  return line;
}

/* A closest command as review_proposals.ad_hoc_line names it: its display name with the raw name, the one
   "step N: use <command>" takes, in parentheses (the name alone when the two are the same). */
function tmReviewClosestName(name) {
  return tmWithRawName(name);
}

/* The items when review has the shape of a sub_tasks or plan proposal; else
   null (no form, the plain prompt stays). */
function tmReviewItems(review) {
  if (!tmIsPlainObject(review)) { return null; }
  if (review.kind !== "sub_tasks" && review.kind !== "plan") { return null; }
  var items = review.items;
  if (!Array.isArray(items) || !items.length) { return null; }
  var ok = items.every(function (item) {
    if (!tmIsPlainObject(item) || typeof item.goal !== "string") { return false; }
    if (review.kind === "plan") {
      return item.steps === undefined || (Array.isArray(item.steps) &&
        item.steps.every(function (s) { return typeof s === "string"; }));
    }
    return item.inputs === undefined || (Array.isArray(item.inputs) &&
      item.inputs.every(function (inp) { return tmIsPlainObject(inp); }));
  });
  return ok ? items : null;
}

function tmReviewInputEditable(inp, seen) {
  return typeof inp.name === "string" && TM_REVIEW_NAME.test(inp.name) &&
    typeof inp.value === "string" && (inp.from_subtask === null || inp.from_subtask === undefined) &&
    !seen[inp.name];
}

/* -- the goal field: one line of text that wraps and grows [fix-weih.31] ----- */

/* The goal and the editable input values are growing one-line textareas (see
   tmGrowingLine in 256-chat-forms.js, which holds the sizing code). The old
   names stay as aliases. */
var TM_REVIEW_GOAL_MAX_LINES = TM_FIT_MAX_LINES;
function tmReviewOneLine(value) { return tmOneLine(value); }
function tmReviewFitHeight(scrollHeight, lineHeight, padding, border, maxLines) {
  return tmFitHeight(scrollHeight, lineHeight, padding, border, maxLines);
}
function tmReviewFitField(field) { return tmFitField(field); }
function tmReviewFitAll(root) { tmFitAll(root); }

/* -- fields, blocking, hand-over and don't split [fix-tlny.8] ------------------- */

var TM_REVIEW_LOOK_UP_BADGE = "look up only";
var TM_REVIEW_AGENT_LINE = "The agent will work this step out from its goal.";
var TM_REVIEW_AGENT_LINE_NO_AGENT = "This step is not run here; a suggested plan for it is returned.";
var TM_REVIEW_BLOCKED_CLOSING = "Fill in the marked values, or untick “Use ...” on a step to let the agent work it out.";
var TM_REVIEW_BLOCKED_CLOSING_NO_AGENT = "Fill in the marked values, or untick “Use ...” on a step to leave it " +
  "unrun and get a suggested plan for it.";
var TM_REVIEW_UNSPLIT_HELP = "Runs your request as written, as one step the agent works out. The steps below, and " +
  "any changes to them, are not used.";
var TM_REVIEW_UNSPLIT_HELP_NO_AGENT = "Keeps your request whole. It is not run here; a suggested plan for it is returned.";
var TM_REVIEW_AGENT_FINDS = "The agent will find this value if you leave it empty.";
var TM_REVIEW_FIELD_STATES = { given: 1, from_earlier: 1, missing: 1, refused: 1, left_empty: 1, not_given: 1 };
/* The starting plan box [fix-5puk]. */
var TM_REVIEW_PLAN_SUMMARY = "Starting plan";
var TM_REVIEW_PLAN_HELP = "The agent starts here and revises it as it goes.";
var TM_REVIEW_PLAN_HELP_NO_AGENT = "Suggested plan; it is not run here.";
var TM_REVIEW_PLAN_EDITED = "edited";
var TM_REVIEW_PLAN_RESET = "Use the planner's plan";
var TM_REVIEW_PLAN_KEEP = "Keep my plan";
var TM_REVIEW_PLAN_PENDING = "Its starting plan is made when you apply changes.";
var TM_REVIEW_PLAN_PENDING_NO_AGENT = "Its suggested plan is made when you apply changes.";

/* The payload's starting plan of a step (fix-5puk): {text, by, editable, note},
   null when it shows none. */
function tmReviewStartingPlan(item) {
  var plan = tmIsPlainObject(item) ? item.starting_plan : null;
  if (!tmIsPlainObject(plan)) { return null; }
  var text = typeof plan.text === "string" ? plan.text : "";
  var note = typeof plan.note === "string" ? plan.note.trim() : "";
  if (!text.trim() && !note) { return null; }
  return { text: text, by: plan.by === "you" ? "you" : (plan.by === "planner" ? "planner" : ""),
    editable: plan.editable === true, note: note };
}

/* The command a step that arrived handed over came from ("plain:NAME"), or "". */
function tmReviewHandedName(item) {
  var from = tmIsPlainObject(item) && typeof item.handed_from === "string" ? item.handed_from : "";
  var colon = from.indexOf(":");
  return colon === -1 ? "" : from.slice(colon + 1);
}

/* The bound command of a step the payload marks bound (fix-tlny.7), or "". */
function tmReviewBoundName(item) {
  if (!tmIsPlainObject(item) || item.bound !== true) { return ""; }
  if (typeof item.command === "string" && item.command) { return item.command; }
  return tmIsPlainObject(item.means) && typeof item.means.name === "string" ? item.means.name : "";
}

/* The payload's field rows of a step, the well-formed ones only; null when the
   payload carries none (an older server: the step draws as before). */
function tmReviewFieldRows(item) {
  if (!tmIsPlainObject(item) || item.bound !== true || !Array.isArray(item.fields)) { return null; }
  return item.fields.filter(function (f) {
    return tmIsPlainObject(f) && typeof f.name === "string" && TM_REVIEW_NAME.test(f.name) &&
      TM_REVIEW_FIELD_STATES[f.state] === 1;
  });
}

function tmReviewNamesPhrase(names) {
  if (names.length === 1) { return names[0]; }
  return names.slice(0, -1).join(", ") + " and " + names[names.length - 1];
}

/* The sentence for a blocked step, as the server words it
   (review_proposals.blocked_step_sentence): missing [{name, why}], refused
   [{name, why}]. Used when the card works it out again after an edit; first
   paint shows the server's own sentence (item.blocking_text). */
function tmReviewBlockedSentence(index, item, missing, refused) {
  var parts = [];
  if (missing.length) {
    var said = missing.filter(function (m) { return m.why; });
    var why;
    if (missing.length === 1) { why = said.length ? " (" + said[0].why + ")" : ""; }
    else { why = said.map(function (m) { return " (the " + tmDisplayName(m.name) + " " + m.why + ")"; }).join(""); }
    parts.push(tmReviewNamesPhrase(missing.map(function (m) { return tmDisplayName(m.name); })) +
      (missing.length === 1 ? " is" : " are") + " missing" + why);
  }
  refused.forEach(function (r) {
    var shown = tmDisplayName(r.name);
    parts.push(item.check_by === "validators" ? shown + " is refused: " + r.why : shown + " " + r.why);
  });
  if (!parts.length) {
    var message = typeof item.refusal === "string" && item.refusal ? item.refusal
      : (typeof item.check === "string" ? item.check : "");
    parts.push("it cannot run as shown: " + message + "; choose another command (“step " + index +
      ": use <command>”) or hand it to the agent (“agent " + index + "”)");
  }
  return "Step " + index + ", " + tmReviewMeansText(item.means) + ": " + parts.join("; ") + ".";
}

/* The yes/no or declared choices of a field, as [{value, label}]; [] for free text. */
function tmReviewFieldOptions(row) {
  var choices = Array.isArray(row.choices) ? row.choices.filter(function (c) {
    return typeof c === "string" && c; }) : [];
  if (choices.length) { return choices.map(function (c) { return { value: c, label: c }; }); }
  if (row.type === "bool") { return [{ value: "true", label: "yes" }, { value: "false", label: "no" }]; }
  return [];
}

function tmReviewValueText(value) {
  if (value === null || value === undefined) { return ""; }
  if (typeof value === "string") { return value; }
  if (typeof value === "boolean" || typeof value === "number") { return String(value); }
  if (Array.isArray(value)) { return value.map(String).join(", "); }
  return "";
}

/* -- the form ------------------------------------------------------------- */

function tmBuildReviewForm(review, items, text) {
  tmFormSeq += 1;
  var uid = "rv" + tmFormSeq;
  var isPlan = review.kind === "plan";
  var noAgent = review.no_agent === true;
  var adHocBadge = typeof review.ad_hoc_badge === "string" ? review.ad_hoc_badge : "";
  var agentForm = tmReviewAgentForm(review);
  var disabled = false;
  var steps = [];
  var root = el("div", "reviewForm");
  root.setAttribute("role", "group");
  var revision = typeof review.revision === "number" ? review.revision : 0;
  if (revision > 0) {
    var banner = el("div", "reviewRevision", "Updated plan (revision " + revision +
      ") — review and click Run as shown to confirm.");
    banner.setAttribute("role", "status");
    root.appendChild(banner);
  }
  var titleText = (typeof review.title === "string" && review.title.trim()
    ? review.title.trim() : (isPlan ? "Plan" : "Sub-tasks")) + " — check the steps before they run";
  var heading = el("div", "reviewTitle", titleText);
  heading.id = uid + "-t";
  root.setAttribute("aria-labelledby", heading.id);
  root.appendChild(heading);

  /* Don't split (fix-tlny.6): the request as the user wrote it, and one button
     that sends the payload's reply verbatim, discarding any edits. */
  var unsplit = null;
  if (!isPlan && review.split === true && typeof review.request === "string" && review.request.trim() &&
      typeof review.unsplit_reply === "string" && review.unsplit_reply) {
    var unsplitBox = el("div", "reviewUnsplitBox");
    unsplitBox.appendChild(el("div", "reviewRequestTitle", "Your request"));
    unsplitBox.appendChild(el("div", "reviewRequest", review.request));
    unsplit = el("button", "paramBtn secondary reviewUnsplit", "Don't split");
    unsplit.type = "button";
    var unsplitHelp = el("div", "reviewHelp", noAgent ? TM_REVIEW_UNSPLIT_HELP_NO_AGENT : TM_REVIEW_UNSPLIT_HELP);
    unsplitHelp.id = uid + "-uh";
    unsplit.setAttribute("aria-describedby", unsplitHelp.id);
    unsplitBox.appendChild(unsplit);
    unsplitBox.appendChild(unsplitHelp);
    root.appendChild(unsplitBox);
  }

  var list = el("div", "reviewSteps");
  root.appendChild(list);

  function addNote(parent, id) {
    var note = el("div", "reviewFieldNote");
    note.id = id;
    note.hidden = true;
    parent.appendChild(note);
    return note;
  }

  function badgeText(value) { return value ? value.charAt(0).toUpperCase() + value.slice(1) : ""; }

  /* The editable line of a value the step holds (today's line: an edit sends
     "change N: name=value"). */
  function heldInput(step, parent, name, value, drafted, id) {
    var field = el("div", "reviewField reviewValueField");
    var label = el("label", "reviewLabel", name);
    if (drafted) { label.appendChild(el("span", "reviewDrafted", " (drafted)")); }
    label.appendChild(document.createTextNode(":"));
    label.setAttribute("for", id);
    field.setAttribute("data-input", name);
    field.appendChild(label);
    var input = tmGrowingLine(el("textarea", "reviewInput reviewValue"));
    input.id = id;
    input.value = tmOneLine(value);
    var note = addNote(field, id + "-n");
    input.setAttribute("aria-describedby", note.id);
    field.appendChild(input);
    step.inputs.push({ name: name, orig: value, input: input, note: note });
    parent.appendChild(field);
  }

  function fixedInput(parent, name, shown, drafted) {
    var field = el("div", "reviewField reviewValueField");
    if (name) { field.setAttribute("data-input", name); }
    field.classList.add("readonly");
    var label = el("label", "reviewLabel", name || "value");
    if (drafted) { label.appendChild(el("span", "reviewDrafted", " (drafted)")); }
    label.appendChild(document.createTextNode(":"));
    field.appendChild(label);
    field.appendChild(el("span", "reviewFixed", shown));
    parent.appendChild(field);
  }

  /* A field the user may give a value to (missing, refused, not given, left
     empty): an empty or prefilled growing line, or a select for declared
     choices and a yes/no. A value sends "change N: inputs=name=value". */
  function openField(step, parent, row, id) {
    var number = step.index;
    var state = row.state;
    var orig = state === "refused" ? tmReviewValueText(row.value) : "";
    var field = el("div", "reviewField reviewValueField reviewOpenField state-" + state);
    field.setAttribute("data-input", row.name);
    var label = el("label", "reviewLabel", row.name);
    if (row.required === true) { label.appendChild(el("span", "reviewReq", " *")); }
    label.appendChild(document.createTextNode(":"));
    label.setAttribute("for", id);
    field.appendChild(label);
    var options = tmReviewFieldOptions(row);
    var control;
    if (options.length) {
      control = el("select", "reviewInput reviewSelect");
      var blank = el("option", null, "Select...");
      blank.value = "";
      control.appendChild(blank);
      options.forEach(function (o) {
        var opt = el("option", null, o.label);
        opt.value = o.value;
        control.appendChild(opt);
      });
      var chosen = options.some(function (o) { return o.value === orig || o.value === orig.toLowerCase(); });
      control.value = chosen ? (options.some(function (o) { return o.value === orig; }) ? orig : orig.toLowerCase()) : "";
    } else {
      control = tmGrowingLine(el("textarea", "reviewInput reviewValue"));
      control.value = tmOneLine(orig);
    }
    control.id = id;
    if (row.required === true) { control.setAttribute("aria-required", "true"); }
    field.appendChild(control);
    var note = addNote(field, id + "-n");
    var describedBy = [note.id];
    var hint = null;
    if (row.required === true && row.blocking !== true && state === "not_given") {
      hint = el("div", "reviewFieldHint", TM_REVIEW_AGENT_FINDS);
      hint.id = id + "-h";
      field.appendChild(hint);
      describedBy.push(hint.id);
    }
    control.setAttribute("aria-describedby", describedBy.join(" "));
    var entry = { name: row.name, row: row, field: field, control: control, note: note, isSelect: !!options.length,
      orig: options.length ? control.value : orig, blocking: row.blocking === true, removed: false, remove: null,
      offer: null };
    /* The values the validator offers for a refused value (fix-bu7d), as
       buttons under the box: a click sends the value's own reply when the
       server reads one and nothing else was changed, else fills the box. */
    var offered = state === "refused" && !options.length ? tmOfferedValues(row.suggestions) : [];
    if (offered.length) {
      entry.offer = tmOfferedButtons(offered, row.name + " on step " + number, function (value) {
        if (disabled) { return; }
        var reply = tmReviewOfferedReply(review, number, row.name, value);
        if (reply && !editedElsewhere(step, entry)) { tmSendChatText(reply); return; }
        control.value = tmOneLine(value);
        tmFitField(control);
        refresh();
      });
      field.appendChild(entry.offer.element);
    }
    if (state === "refused" && row.required !== true) {
      var remove = el("button", "paramBtn ghost reviewRemove", "Remove");
      remove.type = "button";
      remove.setAttribute("aria-label", "Remove " + row.name + " from step " + number);
      remove.addEventListener("click", function () {
        if (disabled) { return; }
        entry.removed = !entry.removed;
        remove.textContent = entry.removed ? "Keep" : "Remove";
        remove.setAttribute("aria-label", (entry.removed ? "Keep " : "Remove ") + row.name +
          (entry.removed ? " on step " : " from step ") + number);
        remove.setAttribute("aria-pressed", entry.removed ? "true" : "false");
        refresh();
      });
      remove.setAttribute("aria-pressed", "false");
      field.appendChild(remove);
      entry.remove = remove;
    }
    step.fills.push(entry);
    parent.appendChild(field);
    return entry;
  }

  /* A step's starting plan (fix-5puk): a collapsed box with the plan in a
     growing textarea that keeps new lines, the helper line, an "edited" chip
     when the user wrote it and "Use the planner's plan" to restore the
     planner's; or, when only a note comes (no plan is offered here), the note
     as a line. */
  function planBox(step, parent, sp, id) {
    if (!sp.text.trim()) {
      step.planNote = el("div", "reviewPlanNote", sp.note);
      parent.appendChild(step.planNote);
      return;
    }
    var box = el("details", "reviewPlan");
    var summary = el("summary", null, TM_REVIEW_PLAN_SUMMARY);
    summary.id = id + "-s";
    if (sp.by === "you") {
      summary.appendChild(document.createTextNode(" "));
      summary.appendChild(el("span", "reviewPlanChip", TM_REVIEW_PLAN_EDITED));
    }
    box.appendChild(summary);
    var input = el("textarea", "reviewInput reviewPlanText fitText");
    input.id = id;
    input.rows = 2;
    input.wrap = "soft";
    input.value = sp.text;
    input.setAttribute("spellcheck", "true");
    input.setAttribute("aria-labelledby", summary.id);
    if (!sp.editable) { input.readOnly = true; }
    box.appendChild(input);
    var help = el("div", "reviewPlanHelp", noAgent ? TM_REVIEW_PLAN_HELP_NO_AGENT : TM_REVIEW_PLAN_HELP);
    help.id = id + "-h";
    box.appendChild(help);
    var note = addNote(box, id + "-n");
    input.setAttribute("aria-describedby", help.id + " " + note.id);
    var entry = { box: box, input: input, note: note, orig: tmReviewPlanText(sp.text), editable: sp.editable,
      reset: false, resetButton: null };
    if (sp.by === "you" && sp.editable) {
      var reset = el("button", "paramBtn ghost reviewPlanReset", TM_REVIEW_PLAN_RESET);
      reset.type = "button";
      reset.setAttribute("aria-pressed", "false");
      reset.addEventListener("click", function () {
        if (disabled) { return; }
        entry.reset = !entry.reset;
        reset.textContent = entry.reset ? TM_REVIEW_PLAN_KEEP : TM_REVIEW_PLAN_RESET;
        reset.setAttribute("aria-pressed", entry.reset ? "true" : "false");
        refresh();
      });
      box.appendChild(reset);
      entry.resetButton = reset;
    }
    /* measured when opened: a closed box measures 0 */
    box.addEventListener("toggle", function () { if (box.open) { tmFitField(input); } });
    step.plan = entry;
    parent.appendChild(box);
  }

  /* The value given to an open field: "" when none (or unchanged for a
     refused one). */
  function filledValue(entry) {
    var value = entry.isSelect ? entry.control.value : entry.control.value.trim();
    if (value === "" || value === String(entry.orig).trim()) { return ""; }
    return value;
  }

  items.forEach(function (item, position) {
    var number = position + 1;
    var step = { index: number, item: item, inputs: [], fills: [], origGoal: item.goal, useBox: null,
      useName: "", handed: false, fieldsBox: null, agentLine: null, badge: null, plan: null, planNote: null,
      planPending: null };
    var row = el("div", "reviewStep");
    row.setAttribute("data-step", String(number));
    step.row = row;
    /* The part's badge, as the review text words it ("changes data", "look up only"; SubTaskProposal.badges). */
    var badge = review.badges && review.badges[position];
    step.origBadge = typeof badge === "string" ? badge : "";
    var boundName = isPlan ? "" : tmReviewBoundName(item);
    var handedName = isPlan || boundName ? "" : tmReviewHandedName(item);
    var hasUse = !!(boundName || handedName);
    if (step.origBadge || (hasUse && adHocBadge)) {
      var head = el("div", "reviewStepHead");
      step.badge = el("span", "reviewBadge", badgeText(step.origBadge));
      head.appendChild(step.badge);
      head.hidden = !step.origBadge;
      step.head = head;
      row.appendChild(head);
    }

    /* The number belongs to the first label: one line, "1. Goal:". */
    var goalField = el("div", "reviewField reviewGoalField");
    var goalLabel = el("label", "reviewLabel reviewGoalLabel");
    goalLabel.appendChild(el("span", "reviewNum", number + "."));
    goalLabel.appendChild(document.createTextNode(" "));
    goalLabel.appendChild(el("span", "reviewLabelText", "Goal:"));
    goalLabel.setAttribute("for", uid + "-g" + number);
    goalField.appendChild(goalLabel);
    var goalInput = tmGrowingLine(el("textarea", "reviewInput reviewGoal"));
    goalInput.setAttribute("spellcheck", "true");
    goalInput.id = uid + "-g" + number;
    goalInput.value = tmReviewOneLine(item.goal);
    goalInput.setAttribute("data-field", "goal");
    goalField.appendChild(goalInput);
    step.goalInput = goalInput;
    step.goalNote = addNote(goalField, uid + "-gn" + number);
    goalInput.setAttribute("aria-describedby", step.goalNote.id);
    row.appendChild(goalField);

    if (isPlan) {
      if (Array.isArray(item.steps) && item.steps.length) {
        var plan = el("ul", "reviewPlanSteps");
        item.steps.forEach(function (s) { plan.appendChild(el("li", null, s)); });
        row.appendChild(plan);
      }
    } else {
      var rows = tmReviewFieldRows(item);
      var holder = row;
      if (hasUse) {
        holder = el("div", "reviewFields");
        step.fieldsBox = holder;
        row.appendChild(holder);
      }
      var seen = {};
      var heldInputs = Array.isArray(item.inputs) ? item.inputs : [];
      if (rows) {
        /* The declared fields with their state (fix-tlny.7); a held input no
           field names is drawn after them, as before. */
        var more = [];
        rows.forEach(function (f, k) {
          var id = uid + "-f" + number + "-" + k;
          seen[f.name] = true;
          if (f.state === "from_earlier") {
            fixedInput(holder, f.name, typeof f.from_step === "number" ? "from step " + f.from_step : "");
          } else if (f.state === "given") {
            var heldOne = heldInputs.filter(function (inp) {
              return tmIsPlainObject(inp) && inp.name === f.name; })[0];
            heldInput(step, holder, f.name, tmReviewValueText(f.value),
              f.source === "drafted" || (heldOne && heldOne.drafted === true), id);
          } else if ((f.state === "not_given" || f.state === "left_empty") &&
              !(f.required === true && f.state === "not_given")) {
            more.push([f, id]);
          } else {
            openField(step, holder, f, id);
          }
        });
        heldInputs.forEach(function (inp, k) {
          if (!tmIsPlainObject(inp)) { return; }
          var name = typeof inp.name === "string" ? inp.name : "";
          if (name && seen[name]) { return; }
          var id = uid + "-v" + number + "-" + k;
          if (tmReviewInputEditable(inp, seen)) {
            seen[name] = true;
            heldInput(step, holder, name, inp.value, inp.drafted === true, id);
          } else {
            fixedInput(holder, name, typeof inp.from_subtask === "number" ? "from step " + inp.from_subtask
              : (typeof inp.value === "string" ? inp.value : ""), inp.drafted === true);
          }
        });
        if (more.length) {
          var moreBox = el("details", "reviewMore");
          moreBox.appendChild(el("summary", null, "More values (" + more.length + ")"));
          more.forEach(function (pair) { openField(step, moreBox, pair[0], pair[1]); });
          holder.appendChild(moreBox);
        }
      } else {
        heldInputs.forEach(function (inp, k) {
          var name = typeof inp.name === "string" ? inp.name : "";
          var id = uid + "-v" + number + "-" + k;
          if (tmReviewInputEditable(inp, seen)) {
            seen[name] = true;
            heldInput(step, holder, name, inp.value, inp.drafted === true, id);
          } else {
            fixedInput(holder, name, typeof inp.from_subtask === "number" ? "from step " + inp.from_subtask
              : (typeof inp.value === "string" ? inp.value : ""), inp.drafted === true);
          }
        });
      }
      if (hasUse) {
        /* The means line becomes "Use <command>" (fix-tlny.8): unticked, the
           step goes to the agent ("agent N"); a step that arrived handed over
           starts unticked, and ticking it puts its command back. */
        var useLabel = el("label", "reviewUse");
        var useBox = el("input");
        useBox.type = "checkbox";
        useBox.id = uid + "-u" + number;
        useBox.checked = !!boundName;
        useLabel.appendChild(useBox);
        useLabel.appendChild(el("span", null, "Use " + (boundName || handedName)));
        row.insertBefore(useLabel, step.fieldsBox);
        step.useBox = useBox;
        step.useName = boundName || handedName;
        step.handed = !boundName;
        step.agentLine = el("div", "reviewAgentLine", noAgent ? TM_REVIEW_AGENT_LINE_NO_AGENT : TM_REVIEW_AGENT_LINE);
        row.appendChild(step.agentLine);
      } else {
        var means = tmIsPlainObject(item.means) && item.means.kind === "from_scratch"
          ? tmReviewAdHocText(item) : tmReviewMeansText(item.means);
        if (means) { row.appendChild(el("div", "reviewMeans", means)); }
      }
      if (typeof item.outcome === "string" && item.outcome.trim()) {
        row.appendChild(el("div", "reviewOutcome", item.outcome));
      }
      /* The duplicate rule's notes (SubTask.check_notes): an optional value the step runs without, and why. */
      if (tmIsPlainObject(item.check_notes)) {
        Object.keys(item.check_notes).forEach(function (name) {
          var line = item.check_notes[name];
          if (typeof line === "string" && line.trim()) { row.appendChild(el("div", "reviewNote", line)); }
        });
      }
      /* The starting plan (fix-5puk): its box on a step that goes to the agent;
         on a bound step unticked here, the line that its plan comes with the
         next revision. */
      var startingPlan = tmReviewStartingPlan(item);
      if (startingPlan) { planBox(step, row, startingPlan, uid + "-p" + number); }
      if (boundName) {
        step.planPending = el("div", "reviewPlanNote reviewPlanPending",
          noAgent ? TM_REVIEW_PLAN_PENDING_NO_AGENT : TM_REVIEW_PLAN_PENDING);
        step.planPending.hidden = true;
        row.appendChild(step.planPending);
      }
    }

    var skipLabel = el("label", "reviewSkip");
    var skipBox = el("input");
    skipBox.type = "checkbox";
    skipBox.id = uid + "-s" + number;
    skipLabel.appendChild(skipBox);
    skipLabel.appendChild(el("span", null, "Skip this step"));
    row.appendChild(skipLabel);
    step.skipBox = skipBox;
    steps.push(step);
    list.appendChild(row);
  });

  var guard = el("div", "reviewGuard", TM_REVIEW_GUARD + ".");
  guard.hidden = true;
  root.appendChild(guard);
  var problemLine = el("div", "reviewFieldNote reviewProblemLine", "Fix the highlighted values first.");
  problemLine.hidden = true;
  root.appendChild(problemLine);
  /* The steps that keep "Run as shown" disabled, in the server's sentences. */
  var blockedLine = el("div", "reviewBlocked");
  blockedLine.setAttribute("role", "status");
  blockedLine.setAttribute("aria-live", "polite");
  blockedLine.hidden = true;
  root.appendChild(blockedLine);
  var bar = el("div", "paramActions reviewActions");
  var primary = el("button", "paramBtn primary", "Run as shown");
  primary.type = "button";
  var cancel = el("button", "paramBtn ghost", "Cancel");
  cancel.type = "button";
  bar.appendChild(primary);
  bar.appendChild(cancel);
  root.appendChild(bar);

  function using(s) { return !s.useBox || s.useBox.checked; }
  /* Whether step s goes to the agent as it arrived (ad hoc, or handed over and
     left unticked): its starting plan box is shown and its edit is sent. */
  function planShown(s) { return !s.useBox || (s.handed && !s.useBox.checked); }

  /* The starting plan edit of step s (fix-5puk): {plan_reset}, {plan: text}, or
     null when unchanged (an emptied plan is unchanged). */
  function planEdit(s) {
    var p = s.plan;
    if (!p || !p.editable || !planShown(s)) { return null; }
    if (p.reset) { return { plan_reset: true }; }
    var value = tmReviewPlanText(p.input.value);
    if (value === "" || value === p.orig) { return null; }
    return { plan: p.input.value };
  }

  /* Only what differs from the payload; an emptied field counts as unchanged. */
  function collect() {
    var edits = [];
    steps.forEach(function (s) {
      if (s.skipBox.checked) { edits.push({ step: s.index, skip: true }); return; }
      var edit = { step: s.index };
      var any = false;
      var goal = s.goalInput.value.trim();
      if (goal !== "" && goal !== s.origGoal.trim()) { edit.goal = goal; any = true; }
      if (s.useBox && !s.handed && !s.useBox.checked) {
        edit.agent = true;                       /* its values are not sent */
        edits.push(edit);
        return;
      }
      if (s.useBox && s.handed && s.useBox.checked) { edit.use = s.useName; any = true; }
      s.inputs.forEach(function (inp) {
        var value = inp.input.value.trim();
        if (value !== "" && value !== inp.orig.trim()) {
          if (!edit.inputs) { edit.inputs = {}; }
          edit.inputs[inp.name] = value;
          any = true;
        }
      });
      s.fills.forEach(function (f) {
        if (f.removed) {
          if (!edit.remove) { edit.remove = []; }
          edit.remove.push(f.name);
          any = true;
          return;
        }
        var value = filledValue(f);
        if (value) {
          if (!edit.fill) { edit.fill = {}; }
          edit.fill[f.name] = value;
          any = true;
        }
      });
      var plan = planEdit(s);
      if (plan) {
        if (plan.plan_reset) { edit.plan_reset = true; } else { edit.plan = plan.plan; }
        any = true;
      }
      if (any) { edits.push(edit); }
    });
    return edits;
  }

  /* Whether the card holds an edit other than a value in this open field: a
     click on an offered value must not discard it (fix-bu7d). */
  function editedElsewhere(step, entry) {
    return collect().some(function (edit) {
      if (edit.step !== step.index) { return true; }
      var keys = Object.keys(edit).filter(function (k) { return k !== "step"; });
      return !(keys.length === 1 && keys[0] === "fill" && Object.keys(edit.fill).length === 1 &&
        tmHas(edit.fill, entry.name));
    });
  }

  function setNote(node, input, message) {
    node.textContent = message;
    node.hidden = message === "";
    if (message) { input.setAttribute("aria-invalid", "true"); }
    else { input.removeAttribute("aria-invalid"); }
  }

  /* Whether an open field still keeps its step from running. */
  function unresolved(f) { return f.blocking && !f.removed && filledValue(f) === ""; }

  /* [sentence] when step s blocks the accept, else null. First paint (no edit
     of the step) is the server's blocking and sentence; after an edit the card
     works it out again from the fields, in the same words. */
  function blockedSentence(s, edited) {
    if (s.skipBox.checked || !using(s) || s.handed) { return null; }
    var item = s.item;
    if (!edited) {
      if (item.blocking !== true) { return null; }
      return typeof item.blocking_text === "string" && item.blocking_text ? item.blocking_text
        : tmReviewBlockedSentence(s.index, item, [], []);
    }
    var open = s.fills.filter(unresolved);
    if (!open.length) { return null; }
    var missing = [];
    var refused = [];
    open.forEach(function (f) {
      var why = typeof f.row.why === "string" ? f.row.why : "";
      if (f.row.state === "refused") { refused.push({ name: f.name, why: why }); }
      else { missing.push({ name: f.name, why: why }); }
    });
    return tmReviewBlockedSentence(s.index, item, missing, refused);
  }

  function refresh() {
    var edits = collect();
    var problems = tmReviewEditProblems(edits);
    var live = steps.filter(function (s) { return !s.skipBox.checked; });
    var edited = {};
    edits.forEach(function (e) { if (!e.skip) { edited[e.step] = true; } });
    var blocked = [];
    steps.forEach(function (s) {
      var skipped = s.skipBox.checked;
      var last = !skipped && live.length === 1;
      s.row.classList.toggle("skipped", skipped);
      s.skipBox.disabled = disabled || last;
      if (last) { s.skipBox.title = TM_REVIEW_GUARD; } else { s.skipBox.removeAttribute("title"); }
      var inUse = using(s);
      if (s.useBox) {
        s.useBox.disabled = disabled || skipped;
        if (s.fieldsBox) { s.fieldsBox.hidden = !inUse; }
        s.agentLine.hidden = inUse;
        s.row.classList.toggle("toAgent", !inUse);
        if (s.badge) {
          /* handed to the agent here: the badge an ad hoc step carries; a
             look-up-only step keeps its own */
          var shown = !inUse && !s.handed && s.origBadge !== TM_REVIEW_LOOK_UP_BADGE ? adHocBadge : s.origBadge;
          s.badge.textContent = badgeText(shown);
          s.head.hidden = !shown;
        }
      }
      var sentence = blockedSentence(s, edited[s.index] === true);
      if (sentence) { blocked.push({ step: s, sentence: sentence }); }
      var fieldOf = function (field, input, orig, note) {
        input.disabled = disabled || skipped;
        var message = "";
        problems.forEach(function (p) {
          if (p.step === s.index && p.field === field && !message) { message = p.message; }
        });
        if (!message && !skipped && input.value.trim() === "" && orig.trim() !== "") {
          message = TM_REVIEW_EMPTY;
        }
        setNote(note, input, message);
      };
      /* the starting plan (fix-5puk): shown while the step goes to the agent; a
         bound step unticked here says its plan comes with the next revision */
      if (s.planPending) { s.planPending.hidden = skipped || inUse; }
      if (s.plan) {
        var p = s.plan;
        p.box.hidden = !planShown(s);
        p.input.disabled = disabled || skipped || p.reset;
        p.box.classList.toggle("reset", p.reset);
        if (p.resetButton) { p.resetButton.disabled = disabled || skipped; }
        var planMessage = "";
        problems.forEach(function (q) {
          if (q.step === s.index && q.field === TM_REVIEW_PLAN_FIELD && !planMessage) { planMessage = q.message; }
        });
        if (!planMessage && !skipped && !p.reset && p.editable && tmReviewPlanText(p.input.value) === "" &&
            p.orig !== "") {
          planMessage = TM_REVIEW_PLAN_EMPTY;
        }
        setNote(p.note, p.input, planMessage);
      }
      fieldOf("goal", s.goalInput, s.origGoal, s.goalNote);
      s.inputs.forEach(function (inp) { fieldOf(inp.name, inp.input, inp.orig, inp.note); });
      s.fills.forEach(function (f) {
        f.control.disabled = disabled || skipped || f.removed;
        if (f.remove) { f.remove.disabled = disabled || skipped; }
        if (f.offer) {
          f.offer.setDisabled(disabled || skipped || f.removed);
          f.offer.mark(f.control.value.trim());
        }
        f.field.classList.toggle("removed", f.removed);
        var message = "";
        problems.forEach(function (p) {
          if (p.step === s.index && p.field === f.name && !message) { message = p.message; }
        });
        if (message) { setNote(f.note, f.control, message); return; }
        if (!skipped && inUse && unresolved(f)) {
          var why = typeof f.row.why === "string" && f.row.why ? f.row.why : "";
          setNote(f.note, f.control, f.row.state === "refused" ? "Not accepted: " + why
            : "Required." + (why ? " " + why : ""));
          return;
        }
        if (!skipped && !f.isSelect && f.row.state === "refused" && !f.removed &&
            f.control.value.trim() === "" && String(f.orig).trim() !== "") {
          setNote(f.note, f.control, TM_REVIEW_EMPTY);
          return;
        }
        setNote(f.note, f.control, "");
      });
    });
    while (blockedLine.firstChild) { blockedLine.removeChild(blockedLine.firstChild); }
    if (blocked.length) {
      blocked.forEach(function (b) { blockedLine.appendChild(el("div", null, b.sentence)); });
      blockedLine.appendChild(el("div", "reviewBlockedHow",
        noAgent ? TM_REVIEW_BLOCKED_CLOSING_NO_AGENT : TM_REVIEW_BLOCKED_CLOSING));
    }
    blockedLine.hidden = blocked.length === 0;
    guard.hidden = live.length !== 1;
    problemLine.hidden = problems.length === 0;
    primary.textContent = edits.length ? "Apply changes" : "Run as shown";
    /* No edits and a step blocked: "Run as shown" would be refused (fix-tlny.4).
       With edits, Apply is allowed: the server shows the next revision. */
    primary.disabled = disabled || problems.length > 0 || (!edits.length && blocked.length > 0);
    cancel.disabled = disabled;
    if (unsplit) { unsplit.disabled = disabled; }
    return { edits: edits, problems: problems, blocked: blocked };
  }

  function restoreIfEmpty(input, orig) {
    input.addEventListener("change", function () {
      if (input.value.trim() === "" && orig.trim() !== "") { input.value = tmOneLine(orig); }
      tmFitField(input);
      refresh();
    });
  }
  steps.forEach(function (s) {
    s.goalInput.addEventListener("input", refresh);
    restoreIfEmpty(s.goalInput, s.origGoal);
    s.skipBox.addEventListener("change", refresh);
    if (s.useBox) { s.useBox.addEventListener("change", refresh); }
    if (s.plan && s.plan.editable) {
      var planInput = s.plan.input;
      var planOrig = s.plan.orig;
      planInput.addEventListener("input", function () { tmFitField(planInput); refresh(); });
      planInput.addEventListener("change", function () {
        if (tmReviewPlanText(planInput.value) === "" && planOrig !== "") { planInput.value = planOrig; }
        tmFitField(planInput);
        refresh();
      });
    }
    s.inputs.forEach(function (inp) {
      inp.input.addEventListener("input", refresh);
      restoreIfEmpty(inp.input, inp.orig);
    });
    s.fills.forEach(function (f) {
      f.control.addEventListener("input", refresh);
      if (f.isSelect) { f.control.addEventListener("change", refresh); }
      else if (f.row.state === "refused") { restoreIfEmpty(f.control, String(f.orig)); }
      else {
        f.control.addEventListener("change", function () { tmFitField(f.control); refresh(); });
      }
    });
  });
  primary.addEventListener("click", function () {
    if (disabled) { return; }
    var state = refresh();
    if (state.problems.length) { return; }
    if (!state.edits.length && state.blocked.length) { return; }
    tmSendChatText(tmComposeReviewEdits(state.edits, agentForm));
  });
  cancel.addEventListener("click", function () {
    if (!disabled) { tmSendChatText("no"); }
  });
  if (unsplit) {
    unsplit.addEventListener("click", function () {
      if (!disabled) { tmSendChatText(review.unsplit_reply); }
    });
  }
  refresh();
  /* The fields are measured when the form is on the page (see refit), and again
     whenever the form's width changes or it goes from hidden to shown. */
  tmFitObserve(root);
  function refit() { tmFitAll(root); }

  /* The first field that keeps a step from running, else the first goal. */
  function focusTarget() {
    var state = refresh();
    for (var i = 0; i < state.blocked.length; i++) {
      var s = state.blocked[i].step;
      var open = s.fills.filter(unresolved)[0];
      if (open) { return open.control; }
    }
    return state.blocked.length ? state.blocked[0].step.goalInput : steps[0].goalInput;
  }

  var details = tmDetailsFor(text, false);
  details.classList.add("reviewDetails");
  return {
    element: root,
    focus: function () { focusTarget().focus(); },
    refit: refit,
    setDisabled: function (flag) {
      disabled = !!flag;
      if (disabled) { root.classList.add("disabled"); } else { root.classList.remove("disabled"); }
      root.setAttribute("aria-disabled", disabled ? "true" : "false");
      refresh();
    },
    nodes: [root, details]
  };
}

function tmRenderReviewForm(bubbleMsg, out) {
  if (!out || out.status !== "awaiting_user") { return null; }
  if (!tmIsLiveTurn(bubbleMsg)) { return null; }
  var last = tmLastPromptArtifacts(out);
  if (!last || last.artifacts.question_kind !== "review") { return null; }
  var review = last.artifacts.review;
  var items = tmReviewItems(review);
  if (!items) { return null; }
  /* The whole payload is the key: an edit the server applied comes back as a
     new revision with new items and gets a fresh form; an equal repaint
     keeps what was typed. */
  var key = "review:" + JSON.stringify(review);
  var prev = tmReusePrompt(bubbleMsg, key);
  if (prev) {
    var again = tmMountPrompt(bubbleMsg, prev);
    if (prev.refit) { prev.refit(); }
    return again;
  }
  var built = tmBuildReviewForm(review, items, last.text);
  var rec = { key: key, element: built.element, setDisabled: built.setDisabled, nodes: built.nodes,
    focus: built.focus, refit: built.refit };
  var mounted = tmMountPrompt(bubbleMsg, rec);
  if (mounted) {
    built.refit();
    built.focus();
    /* tmComposerState focuses the composer when the turn settles, after this paint. */
    setTimeout(function () {
      built.refit();
      var active = document.activeElement;
      if (!active || active === document.body || active === document.getElementById("chatInput")) {
        built.focus();
      }
    }, 0);
  }
  return mounted;
}

TM_PROMPT_RENDERERS.push(tmRenderReviewForm);
