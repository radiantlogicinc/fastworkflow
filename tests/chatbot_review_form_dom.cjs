/* The chat SPA's review form (fix-weih.13), exercised against the assembled
   page. Only the network edge (window.fetch) is replaced: it records every
   request to the workflow server and lets the streaming agent endpoint hang.
   tests/fixtures/review_form_edits.json is the contract shared with
   tests/test_review_reply_grammar.py, which feeds the same replies to the
   real review_engine parser. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {JSDOM, VirtualConsole} = require(process.argv[2] + '/node_modules/jsdom');

const srcDir = process.argv[3];
const names = fs.readdirSync(srcDir).filter((name) => !name.startsWith('.')).sort();
const html = names.map((name) => fs.readFileSync(path.join(srcDir, name))).join('');
const errors = [];
const virtualConsole = new VirtualConsole();
virtualConsole.on('jsdomError', (err) => {
  if (err.type !== 'css-parsing') errors.push(String(err.message || err));
});
virtualConsole.on('error', (...args) => errors.push('console.error: ' + args.join(' ')));

const BASE = 'http://127.0.0.1:9';
const requests = [];
const storedRecords = {};
const dom = new JSDOM(html, {
  runScripts: 'dangerously',
  url: 'http://127.0.0.1:39132/',
  virtualConsole,
  beforeParse(window) {
    window.fetch = (url, opts) => {
      const u = String(url);
      const stored = u.match(/\/api\/turn\/([^/?]+)/);
      if (stored && storedRecords[decodeURIComponent(stored[1])]) {
        requests.push({path: u, body: null});
        const body = storedRecords[decodeURIComponent(stored[1])];
        return Promise.resolve({ok: true, status: 200, json: () => Promise.resolve(body)});
      }
      if (u.indexOf(BASE) !== 0) return new Promise(() => {});
      const body = opts && opts.body ? JSON.parse(opts.body) : null;
      requests.push({path: u.slice(BASE.length), body});
      return new Promise(() => {});
    };
  },
});
const w = dom.window;
const d = w.document;
const tm = w.tm;

function plain(value) { return JSON.parse(JSON.stringify(value)); }
function tick() { return new Promise((r) => setTimeout(r, 0)); }
async function until(fn, what) {
  for (let i = 0; i < 100; i++) { if (fn()) return; await tick(); }
  throw Error('Timed out: ' + what);
}
function text(node) { return node.textContent.replace(/\s+/g, ' ').trim(); }
function idle() { tm.busy = false; w.tmComposerState(); }
function sentAfter(mark) { return requests.slice(mark); }
function type(node, value) { node.value = value; node.dispatchEvent(new w.Event('input', {bubbles: true})); }
function blur(node) { node.dispatchEvent(new w.Event('change', {bubbles: true})); }
function toggle(box, on) { box.checked = on; box.dispatchEvent(new w.Event('change', {bubbles: true})); }

const val = (name, value, drafted) => ({name, value, from_subtask: null, drafted: !!drafted});
const ref = (name, n) => ({name, value: null, from_subtask: n, drafted: false});
const sub = (goal, inputs, means, outcome) => ({goal, outcome: outcome || '', inputs: inputs || [],
  means: means || {kind: 'from_scratch', name: ''}, check: '', drafted_means: '', parts: [], parts_fingerprint: ''});
const ITEMS = () => [
  sub('List loans for Ann Lee', [val('member', 'Ann Lee', true), val('book', 'Dune'), val('check', 'loose'),
    val('goal', 'g0')], {kind: 'plain', name: 'list_loans'}, 'Ann\'s loans are listed'),
  sub('Show those loans', [ref('member', 1), val('title', 'Loans')], {kind: 'plain', name: 'show_loans'}),
  Object.assign(sub('Remove the oldest loan', [], undefined, 'The oldest loan is gone'),
    {closest: ['Library/list_branches', 'Book/list_loans']}),
];
/* As the server sends it (prompt_payloads): the badges the form draws, and changes_data, which the page does not read. */
const review = (items, extra) => Object.assign({kind: 'sub_tasks', title: 'Sub-tasks', revision: 0, items,
  changes_data: items.map((_, i) => i === 2), badges: items.map((_, i) => (i === 2 ? 'changes data' : ''))},
  extra || {});
const VERBATIM = 'Sub-tasks:\n1. List loans for Ann Lee (member: Ann Lee)\nReply yes to run this.';
function awaiting(rev, extra, kind, status) {
  return Object.assign({turn_key: 'k' + Math.random().toString(16).slice(2), status: status || 'awaiting_user',
    success: true, answer: VERBATIM,
    // As the server sends a pending review on the agent path (bd fix-i438.7): the unanswered ask_user entry, the
    // question in command_parameters and the empty answer in response.
    command_outputs: [{command_name: 'ask_user', context: 'Plain', command_parameters: VERBATIM, ask_user_entry: true,
      command_response: {success: false, response: '',
        artifacts: {question_kind: kind || 'review', review: rev}}}]}, extra || {});
}
function paint(out) {
  const msg = w.tmBubble('agent', '...');
  w.tmRenderTurn(msg, out);
  return msg;
}
const step = (msg, n) => msg.querySelector('.reviewStep[data-step="' + n + '"]');
const goalOf = (msg, n) => step(msg, n).querySelector('.reviewGoal');
const inputOf = (msg, n, name) => step(msg, n).querySelector(['input', 'textarea', 'select'].map((tag) =>
  '.reviewField[data-input="' + name + '"] ' + tag).join(', '));
const skipOf = (msg, n) => step(msg, n).querySelector('.reviewSkip input');
const primary = (msg) => msg.querySelector('.reviewActions .primary');
const cancel = (msg) => Array.from(msg.querySelectorAll('.reviewActions button')).find((b) => b.textContent === 'Cancel');
const noteOf = (field) => field.querySelector('.reviewFieldNote');
const useOf = (msg, n) => step(msg, n).querySelector('.reviewUse input');
const removeOf = (msg, n, name) => step(msg, n).querySelector('.reviewField[data-input="' + name + '"] .reviewRemove');
const fieldOf = (msg, n, name) => step(msg, n).querySelector('.reviewField[data-input="' + name + '"]');
function choose(box, value) { box.value = value; box.dispatchEvent(new w.Event('change', {bubbles: true})); }

async function main() {
  for (const fn of ['tmComposeReviewEdits', 'tmReviewEditProblems', 'tmRenderReviewForm', 'tmReviewSanitize']) {
    assert.equal(typeof w[fn], 'function', fn);
  }
  assert.ok(w.TM_PROMPT_RENDERERS.indexOf(w.tmRenderReviewForm) !== -1, 'registered');
  tm.connected = true;
  tm.baseUrl = BASE;
  tm.commandSchemas = {};
  idle();
  const composer = d.getElementById('chatInput');

  /* ---- 1. a 3-step sub_tasks review: rendering, yes, no ---------------------------------- */
  let mark = requests.length;
  const msg1 = paint(awaiting(review(ITEMS())));
  assert.ok(msg1.classList.contains('hasForm'));
  const form1 = msg1.querySelector('.reviewForm');
  assert.ok(form1);
  assert.equal(text(form1.querySelector('.reviewTitle')), 'Sub-tasks — check the steps before they run');
  assert.equal(form1.querySelector('.reviewRevision'), null, 'no banner on revision 0');
  assert.deepEqual(Array.from(msg1.querySelectorAll('.reviewStep')).map((n) => n.getAttribute('data-step')),
    ['1', '2', '3']);
  assert.equal(goalOf(msg1, 1).value, 'List loans for Ann Lee');
  assert.equal(goalOf(msg1, 2).value, 'Show those loans');
  const member1 = inputOf(msg1, 1, 'member');
  assert.equal(member1.value, 'Ann Lee');
  assert.ok(text(member1.closest('.reviewField').querySelector('label')).indexOf('(drafted)') !== -1);
  assert.ok(text(inputOf(msg1, 1, 'book').closest('.reviewField')).indexOf('(drafted)') === -1);
  const fixed = step(msg1, 2).querySelector('.reviewField[data-input="member"]');
  assert.ok(fixed.classList.contains('readonly'));
  assert.ok(text(fixed).indexOf('from step 1') !== -1);
  assert.equal(fixed.querySelector('input, textarea'), null, 'a reference is not editable');
  assert.equal(text(step(msg1, 1).querySelector('.reviewMeans')), 'runs list loans (list_loans)');
  assert.equal(text(step(msg1, 2).querySelector('.reviewMeans')), 'runs show loans (show_loans)');
  // bd fix-i438.8: an ad hoc part says the agent works it out, and names the closest commands nobody rejected
  assert.equal(text(step(msg1, 3).querySelector('.reviewMeans')),
    'No command matched; the agent will work this out. Closest: list branches (Library/list_branches), list loans (Book/list_loans).');
  assert.equal(text(step(msg1, 1).querySelector('.reviewOutcome')), 'Ann\'s loans are listed');
  assert.equal(step(msg1, 2).querySelector('.reviewOutcome'), null, 'an empty outcome is not shown');
  assert.equal(msg1.querySelectorAll('.reviewNote').length, 0, 'no note without check_notes');
  assert.equal(msg1.querySelectorAll('.reviewBadge').length, 1);
  assert.equal(text(step(msg1, 3).querySelector('.reviewBadge')), 'Changes data');
  const details1 = msg1.querySelector('details.reviewDetails');
  assert.ok(details1 && !details1.open, 'Details is closed');
  assert.equal(text(details1.querySelector('summary')), 'Details');
  assert.ok(details1.textContent.indexOf('Reply yes to run this.') !== -1, 'the verbatim prompt is in Details');
  assert.equal(details1.contains(form1), false);
  assert.equal(text(primary(msg1)), 'Run as shown');
  assert.equal(skipOf(msg1, 1).disabled, false);
  assert.equal(text(step(msg1, 1).querySelector('.reviewSkip')), 'Skip this step');
  Array.from(msg1.querySelectorAll('.reviewForm input[type=text], .reviewForm textarea')).forEach((c) => {
    const lab = msg1.querySelector('label[for="' + c.id + '"]');
    assert.ok(lab && lab.textContent.length, 'label for ' + c.id);
  });
  assert.equal(msg1.querySelectorAll('.cmdOut').length, 0);
  primary(msg1).click();
  let sent = sentAfter(mark);
  assert.equal(sent.length, 1);
  assert.equal(sent[0].body.user_query, 'yes');
  assert.ok(Array.from(msg1.querySelectorAll('.reviewForm button, .reviewForm input, .reviewForm textarea, .reviewForm select')).every((n) => n.disabled),
    'sending disables the form');
  assert.ok(Array.from(d.querySelectorAll('.chatMsg.user .bubble')).some((n) => n.textContent === 'yes'),
    'the reply is ordinary transcript text');
  idle();
  mark = requests.length;
  const msg1b = paint(awaiting(review(ITEMS())));
  cancel(msg1b).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'no');
  idle();

  /* ---- 2. edits: input, goal, skip; Apply changes; revert ----------------------------------- */
  mark = requests.length;
  const msg2 = paint(awaiting(review(ITEMS())));
  type(inputOf(msg2, 1, 'member'), 'Ann B. Lee');
  assert.equal(text(primary(msg2)), 'Apply changes');
  type(inputOf(msg2, 1, 'member'), 'Ann Lee');
  assert.equal(text(primary(msg2)), 'Run as shown', 'reverting the value is no change');
  type(goalOf(msg2, 2), 'x');
  type(goalOf(msg2, 2), 'Show those loans');
  assert.equal(text(primary(msg2)), 'Run as shown');
  toggle(skipOf(msg2, 3), true);
  assert.equal(text(primary(msg2)), 'Apply changes');
  toggle(skipOf(msg2, 3), false);
  assert.equal(text(primary(msg2)), 'Run as shown', 'unskipping reverts');
  type(inputOf(msg2, 1, 'member'), 'Ann B. Lee');
  type(goalOf(msg2, 2), 'Show Ann Lee\'s loans');
  toggle(skipOf(msg2, 3), true);
  assert.equal(text(primary(msg2)), 'Apply changes');
  assert.ok(step(msg2, 3).classList.contains('skipped'));
  assert.ok(goalOf(msg2, 3).disabled, 'a skipped step is not editable');
  primary(msg2).click();
  sent = sentAfter(mark);
  assert.equal(sent.length, 1);
  assert.equal(sent[0].body.user_query,
    'change 1: member=Ann B. Lee; change 2: goal=Show Ann Lee\'s loans; drop 3');
  idle();

  /* ---- 3. reserved input name ------------------------------------------------------------------- */
  mark = requests.length;
  const msg3 = paint(awaiting(review(ITEMS())));
  type(inputOf(msg3, 1, 'check'), 'strict');
  primary(msg3).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'change 1: inputs=check=strict');
  idle();

  /* ---- 4. min_items = 1 ------------------------------------------------------------------------- */
  const msg4 = paint(awaiting(review(ITEMS())));
  assert.ok(msg4.querySelector('.reviewGuard').hidden, 'no guard note while three steps remain');
  toggle(skipOf(msg4, 2), true);
  assert.equal(skipOf(msg4, 1).disabled, false);
  assert.equal(skipOf(msg4, 3).disabled, false);
  toggle(skipOf(msg4, 3), true);
  assert.equal(skipOf(msg4, 1).disabled, true, 'the last unskipped step cannot be skipped');
  assert.equal(skipOf(msg4, 1).title, 'At least one step must remain; click Cancel to decline the whole plan');
  assert.equal(skipOf(msg4, 2).disabled, false, 'a skipped step can be unskipped');
  assert.equal(skipOf(msg4, 3).disabled, false);
  assert.ok(!msg4.querySelector('.reviewGuard').hidden, 'the guard is explained on the page');
  assert.ok(msg4.querySelector('.reviewGuard').textContent.indexOf('click Cancel') !== -1);
  toggle(skipOf(msg4, 2), false);
  assert.equal(skipOf(msg4, 1).disabled, false, 'unskipping step 2 re-enables step 1');
  assert.equal(skipOf(msg4, 1).hasAttribute('title'), false);
  assert.equal(skipOf(msg4, 2).disabled, false);
  assert.ok(msg4.querySelector('.reviewGuard').hidden);
  toggle(skipOf(msg4, 2), true);
  assert.equal(skipOf(msg4, 1).disabled, true);
  mark = requests.length;
  primary(msg4).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'drop 2; drop 3', 'N-1 of N is sent');
  idle();
  /* a one-step proposal starts with the box disabled */
  const msg4b = paint(awaiting(review([ITEMS()[0]])));
  assert.equal(skipOf(msg4b, 1).disabled, true);
  assert.equal(skipOf(msg4b, 1).title, 'At least one step must remain; click Cancel to decline the whole plan');
  type(goalOf(msg4b, 1), 'Only step');
  assert.equal(text(primary(msg4b)), 'Apply changes');
  /* the guard also holds while the form is disabled and enabled again */
  const rec4b = msg4b.tmPrompt;
  rec4b.setDisabled(true);
  assert.ok(skipOf(msg4b, 1).disabled);
  rec4b.setDisabled(false);
  assert.ok(skipOf(msg4b, 1).disabled, 'still the last step');
  assert.equal(goalOf(msg4b, 1).disabled, false);

  /* ---- 5. revision banner ------------------------------------------------------------------------ */
  const msg5 = paint(awaiting(review(ITEMS(), {revision: 1})));
  const banner = msg5.querySelector('.reviewRevision');
  assert.ok(banner, 'banner on revision 1');
  assert.equal(text(banner), 'Updated plan (revision 1) — review and click Run as shown to confirm.');
  assert.equal(banner.closest('details'), null, 'the banner is not folded into Details');
  assert.equal(banner.hidden, false);
  assert.equal(banner.getAttribute('role'), 'status');
  assert.equal(text(paint(awaiting(review(ITEMS(), {revision: 3}))).querySelector('.reviewRevision'))
    .indexOf('Updated plan (revision 3)'), 0);

  /* ---- 6. sanitising ---------------------------------------------------------------------------- */
  mark = requests.length;
  const msg6 = paint(awaiting(review(ITEMS())));
  type(inputOf(msg6, 1, 'member'), 'A; B');
  primary(msg6).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'change 1: member=A, B');
  idle();

  /* ---- 7. plan kind --------------------------------------------------------------------------- */
  mark = requests.length;
  const planItems = [{goal: 'Fix the address', steps: ['update_address street=Main', 'confirm_address']},
    {goal: 'Send a receipt', steps: ['send_receipt']}, {goal: 'Close the ticket', steps: ['close_ticket id=7']}];
  const msg7 = paint(awaiting({kind: 'plan', title: 'Plan', revision: 0, items: planItems,
    changes_data: [false, false, false]}));
  assert.equal(text(msg7.querySelector('.reviewTitle')), 'Plan — check the steps before they run');
  assert.deepEqual(Array.from(step(msg7, 1).querySelectorAll('.reviewPlanSteps li')).map((n) => n.textContent),
    ['update_address street=Main', 'confirm_address']);
  assert.equal(msg7.querySelectorAll('.reviewValue').length, 0, 'a plan has no input fields');
  assert.equal(msg7.querySelectorAll('.reviewBadge, .reviewMeans').length, 0);
  assert.equal(msg7.querySelectorAll('.reviewPlanSteps input, .reviewPlanSteps textarea').length, 0, 'plan steps are read-only');
  type(goalOf(msg7, 1), 'Fix the address on file');
  toggle(skipOf(msg7, 3), true);
  primary(msg7).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'change 1: goal=Fix the address on file; drop 3');
  idle();

  /* ---- 8. emptied values: visible, restored on blur, never sent ---------------------------------- */
  mark = requests.length;
  const msg8 = paint(awaiting(review(ITEMS())));
  type(goalOf(msg8, 1), '');
  assert.equal(text(primary(msg8)), 'Run as shown', 'an emptied goal is unchanged');
  assert.equal(text(noteOf(goalOf(msg8, 1).closest('.reviewField'))), 'Can\'t be empty — the original value is kept.');
  assert.equal(noteOf(goalOf(msg8, 1).closest('.reviewField')).hidden, false);
  blur(goalOf(msg8, 1));
  assert.equal(goalOf(msg8, 1).value, 'List loans for Ann Lee', 'the original is put back on blur');
  assert.equal(noteOf(goalOf(msg8, 1).closest('.reviewField')).hidden, true);
  type(inputOf(msg8, 1, 'book'), '   ');
  assert.equal(noteOf(inputOf(msg8, 1, 'book').closest('.reviewField')).hidden, false);
  blur(inputOf(msg8, 1, 'book'));
  assert.equal(inputOf(msg8, 1, 'book').value, 'Dune');
  type(inputOf(msg8, 1, 'book'), '');
  primary(msg8).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'yes', 'nothing but empties is a plain yes');
  idle();

  /* ---- 9. what cannot be said is refused on the field ---------------------------------------------- */
  mark = requests.length;
  const msg9 = paint(awaiting(review(ITEMS())));
  type(inputOf(msg9, 1, 'member'), 'None');
  assert.equal(primary(msg9).disabled, true);
  assert.equal(inputOf(msg9, 1, 'member').getAttribute('aria-invalid'), 'true');
  assert.ok(text(noteOf(inputOf(msg9, 1, 'member').closest('.reviewField'))).indexOf('removes a value') !== -1);
  assert.equal(msg9.querySelector('.reviewProblemLine').hidden, false);
  primary(msg9).click();
  assert.equal(sentAfter(mark).length, 0, 'a refused edit is not sent');
  type(inputOf(msg9, 1, 'member'), 'Zed');
  assert.equal(primary(msg9).disabled, false);
  assert.equal(inputOf(msg9, 1, 'member').hasAttribute('aria-invalid'), false);
  assert.equal(msg9.querySelector('.reviewProblemLine').hidden, true);
  /* fix-2vyv: the server no longer reads an accept cue inside an edit's value as an acceptance, nor drops
     check/goal/... beside another input edit, so the form composes both (they are cases of the shared contract). */
  type(goalOf(msg9, 1), 'run it as shown please');
  assert.equal(primary(msg9).disabled, false, 'wording that sounds like accepting is an ordinary goal now');
  assert.equal(noteOf(goalOf(msg9, 1).closest('.reviewField')).hidden, true);
  type(goalOf(msg9, 1), 'Loans');
  type(inputOf(msg9, 1, 'check'), 'strict');
  assert.equal(primary(msg9).disabled, false, 'check may go with another input edit');
  assert.equal(w.tmComposeReviewEdits([{step: 1, goal: 'Loans', inputs: {member: 'Zed', check: 'strict'}}]),
    'change 1: goal=Loans; change 1: member=Zed; change 1: inputs=check=strict');
  type(inputOf(msg9, 1, 'member'), 'Ann Lee');
  assert.equal(primary(msg9).disabled, false);
  skipOf(msg9, 1).disabled || toggle(skipOf(msg9, 1), true);
  assert.equal(text(primary(msg9)), 'Apply changes');
  assert.equal(primary(msg9).disabled, false, 'a skipped step is not checked');

  /* ---- 10. guards: no form ------------------------------------------------------------------------------ */
  const noForm = (msg, why) => {
    assert.equal(msg.querySelectorAll('.reviewForm, .reviewDetails').length, 0, why);
    assert.ok(!msg.classList.contains('hasForm'), why);
    assert.ok(text(msg.querySelector('.bubble')).indexOf('Reply yes to run this.') !== -1, why + ': plain prompt stays');
  };
  noForm(paint(awaiting(review(ITEMS(), {kind: 'other'}))), 'unknown kind');
  noForm(paint(awaiting(review([]))), 'no items');
  noForm(paint(awaiting(review(ITEMS(), {items: 'x'}))), 'items not a list');
  noForm(paint(awaiting(review([{inputs: []}]))), 'item without a goal');
  noForm(paint(awaiting(review([{goal: 5}]))), 'goal not a string');
  noForm(paint(awaiting(review(['text']))), 'item not an object');
  noForm(paint(awaiting(review([sub('g', ['x'])]))), 'input not an object');
  noForm(paint(awaiting({kind: 'plan', title: 'Plan', revision: 0, items: [{goal: 'g', steps: [1]}]})), 'plan steps');
  noForm(paint(awaiting(null)), 'no review');
  noForm(paint(awaiting('review')), 'review is a string');
  /* other prompt kinds may have forms of their own (other parts); this one stays out */
  ['approval', 'agent', 'unknown'].forEach((kind) => {
    assert.equal(paint(awaiting(review(ITEMS()), null, kind)).querySelectorAll('.reviewForm').length, 0, kind);
  });
  noForm(paint(awaiting(review(ITEMS()), null, 'review', 'completed')), 'not awaiting');
  const notLast = awaiting(review(ITEMS()));
  notLast.command_outputs.push({command_name: 'x', command_response: {success: true, response: 'fine', artifacts: {}}});
  assert.equal(paint(notLast).querySelectorAll('.reviewForm').length, 0, 'the review is not on the last output');
  const early = w.tmBubble('agent', '...');
  w.tmBubble('user', 'later');
  w.tmRenderTurn(early, awaiting(review(ITEMS())));
  assert.equal(early.querySelectorAll('.reviewForm').length, 0, 'a turn with a later message is not live');
  /* a missing changes_data and revision still make a form */
  const lean = paint(awaiting({kind: 'sub_tasks', items: [{goal: 'Only'}]}));
  assert.equal(lean.querySelectorAll('.reviewForm').length, 1);
  assert.equal(text(lean.querySelector('.reviewTitle')), 'Sub-tasks — check the steps before they run');
  assert.equal(lean.querySelector('.reviewRevision'), null);

  /* ---- 11. restored turns: only the most recent waiting turn ------------------------------------------------ */
  const record = (rev) => ({turn: {record: {turn_output: {status: 'awaiting_user', command_outputs: [
    {command_name: 'ask_user', command_response: {success: true, response: VERBATIM,
      artifacts: {question_kind: 'review', review: rev}}}]}}}});
  storedRecords.rvA = record(review(ITEMS()));
  storedRecords.rvB = record(review(ITEMS()));
  const older = w.tmRenderStoredTurn({turn_key: 'rvA', status: 'awaiting_user', success: true, answer: VERBATIM}, true);
  const latest = w.tmRenderStoredTurn({turn_key: 'rvB', status: 'awaiting_user', success: true, answer: VERBATIM}, true);
  await until(() => latest.querySelector('.reviewForm') && older.dataset.pendingRecord === '', 'stored records');
  assert.equal(latest.querySelectorAll('.reviewForm').length, 1, 'the latest restored turn gets the form');
  assert.equal(older.querySelectorAll('.reviewForm').length, 0, 'an older one does not');
  assert.equal(latest.dataset.restored, '1');

  /* ---- 12. repaint ------------------------------------------------------------------------------------------ */
  const out12 = awaiting(review(ITEMS()));
  const msg12 = paint(out12);
  type(inputOf(msg12, 1, 'member'), 'Typed');
  const first = msg12.querySelector('.reviewForm');
  w.tmRenderTurn(msg12, out12);
  assert.equal(msg12.querySelectorAll('.reviewForm').length, 1);
  assert.equal(msg12.querySelector('.reviewForm'), first, 'the same form is put back');
  assert.equal(inputOf(msg12, 1, 'member').value, 'Typed');
  assert.equal(msg12.querySelectorAll('details.reviewDetails').length, 1);
  w.tmRenderTurn(msg12, awaiting(review(ITEMS())));
  assert.equal(msg12.querySelector('.reviewForm'), first, 'an equal payload from another copy of the turn');
  assert.equal(inputOf(msg12, 1, 'member').value, 'Typed');
  /* the server applied an edit: revision 1, new items */
  const revised = ITEMS();
  revised[0].inputs[0].value = 'Typed';
  revised.pop();
  w.tmRenderTurn(msg12, awaiting(review(revised, {revision: 1})));
  assert.equal(msg12.querySelectorAll('.reviewForm').length, 1);
  assert.notEqual(msg12.querySelector('.reviewForm'), first, 'a new payload rebuilds the form');
  assert.equal(msg12.querySelectorAll('.reviewStep').length, 2);
  assert.equal(inputOf(msg12, 1, 'member').value, 'Typed');
  assert.equal(text(primary(msg12)), 'Run as shown', 'the new items are the baseline');
  assert.ok(msg12.querySelector('.reviewRevision'));
  /* a repaint that no longer waits drops the form */
  w.tmRenderTurn(msg12, {turn_key: 'z', status: 'completed', success: true, answer: 'all good', command_outputs: []});
  assert.equal(msg12.querySelectorAll('.reviewForm').length, 0);
  assert.equal(text(msg12.querySelector('.bubble')), 'all good');

  /* ---- 13. a typed message disables the form ---------------------------------------------------------------- */
  const typed = paint(awaiting(review(ITEMS())));
  composer.value = 'hello';
  w.tmSend();
  assert.ok(Array.from(typed.querySelectorAll('.reviewForm button, .reviewForm input, .reviewForm textarea, .reviewForm select')).every((n) => n.disabled));
  idle();
  const live = paint(awaiting(review(ITEMS())));
  w.tmDisableLiveForms();
  assert.ok(Array.from(live.querySelectorAll('.reviewForm button, .reviewForm input, .reviewForm textarea, .reviewForm select')).every((n) => n.disabled));

  /* ---- the duplicate rule's note (SubTask.check_notes) is a plain line under its step ------------------------ */
  const noted = ITEMS();
  noted[1].check_notes = {title: "title left empty: 'Loans' is written once in your request and is the member."};
  const msgNote = paint(awaiting(review(noted)));
  assert.equal(text(step(msgNote, 2).querySelector('.reviewNote')),
    "title left empty: 'Loans' is written once in your request and is the member.");
  assert.equal(step(msgNote, 1).querySelector('.reviewNote'), null);
  assert.equal(step(msgNote, 2).querySelector('.reviewNote input, .reviewNote textarea'), null, 'not an input');

  /* ---- 14. markup stays text ------------------------------------------------------------------------------- */
  const evil = '<img src=x onerror=alert(1)>';
  const markup = paint(awaiting({kind: 'sub_tasks', title: '<b>t</b>', revision: 2, changes_data: [true],
    items: [{goal: evil, outcome: '<i>o</i>', means: {kind: 'plain', name: '<u>m</u>'},
      inputs: [{name: 'x_1', value: evil, from_subtask: null, drafted: true}]}]}));
  assert.equal(markup.querySelectorAll('.bubble img, .bubble b, .bubble i, .bubble u').length, 0);
  assert.equal(goalOf(markup, 1).value, evil);
  assert.equal(inputOf(markup, 1, 'x_1').value, evil);
  assert.ok(text(markup.querySelector('.reviewTitle')).indexOf('<b>t</b>') === 0);
  assert.ok(text(markup.querySelector('.reviewMeans')).indexOf('<u>m</u>') !== -1);
  const markupPlan = paint(awaiting({kind: 'plan', title: 'P', revision: 0, changes_data: [false],
    items: [{goal: 'g', steps: [evil]}]}));
  assert.equal(markupPlan.querySelectorAll('.bubble img').length, 0);
  assert.equal(text(markupPlan.querySelector('.reviewPlanSteps li')), evil);

  /* names that are not identifiers, repeated names and unnamed inputs are shown but not editable */
  const odd = paint(awaiting({kind: 'sub_tasks', title: 'S', revision: 0, changes_data: [false],
    items: [sub('g', [val('', 'bare'), val('a b', 'spaced'), val('dup', 'one'), val('dup', 'two')])]}));
  assert.equal(odd.querySelectorAll('.reviewValue').length, 1, 'only the first of a name is editable');
  assert.equal(odd.querySelector('.reviewValue').value, 'one');
  assert.equal(odd.querySelectorAll('.reviewField.readonly').length, 3);

  /* ---- 15. composition: pure function and the shared contract ------------------------------------------------ */
  assert.equal(w.tmComposeReviewEdits([]), 'yes');
  assert.equal(w.tmComposeReviewEdits(undefined), 'yes');
  assert.equal(w.tmComposeReviewEdits([{step: 1, goal: ' ', inputs: {a: ''}}]), 'yes');
  assert.equal(w.tmComposeReviewEdits([{step: 2, goal: 'B'}, {step: 1, skip: true}]), 'drop 1; change 2: goal=B');
  assert.equal(w.tmReviewSanitize(' a ;; b\r\nc '), 'a, b, c');
  const contract = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures', 'review_form_edits.json'), 'utf8'));
  assert.ok(contract.length >= 25);
  let accepted = 0;
  let refused = 0;
  for (const c of contract) {
    if ('reply' in c) {
      accepted += 1;
      assert.deepEqual(plain(w.tmReviewEditProblems(c.edits)), [], c.name + ': nothing refused');
      assert.equal(w.tmComposeReviewEdits(c.edits), c.reply, c.name);
    } else {
      refused += 1;
      const problems = plain(w.tmReviewEditProblems(c.edits));
      assert.deepEqual(Array.from(new Set(problems.map((p) => p.field))).sort(), c.refused_fields.slice().sort(), c.name);
      problems.forEach((p) => assert.ok(p.message.length > 10, c.name));
      assert.equal(w.tmComposeReviewEdits(c.edits), c.naive_reply, c.name + ': what would have been sent');
    }
  }
  assert.ok(accepted >= 23 && refused >= 3);

  /* ---- 16. the same cases through the form itself ------------------------------------------------------------- */
  let driven = 0;
  for (const c of contract) {
    /* a text input holds no newline (a starting plan's box does, fix-5puk) */
    if (c.edits.some((e) => JSON.stringify(Object.assign({}, e, {plan: undefined})).indexOf('\\n') !== -1)) continue;
    /* a hand-over and that step's plan in one reply: the box comes with the next revision (the pure function's case) */
    if (c.edits.some((e) => e.agent && e.plan !== undefined)) continue;
    const rev = {kind: c.kind, title: 'T', revision: 0, items: c.items, changes_data: c.items.map(() => false)};
    if (c.reply_forms) rev.reply_forms = c.reply_forms;
    const msg = paint(awaiting(rev));
    const before = requests.length;
    /* fix-tlny.8: a value for an open field, a removal, a hand-over (untick "Use") and a put-back (tick it); a
       skip last, since a skipped step's "Use" box is disabled */
    for (const e of c.edits) {
      if (e.goal !== undefined) type(goalOf(msg, e.step), e.goal);
      for (const name of Object.keys(e.inputs || {})) {
        const box = inputOf(msg, e.step, name);
        if (box) type(box, e.inputs[name]);
      }
      for (const name of Object.keys(e.fill || {})) {
        const box = inputOf(msg, e.step, name);
        assert.ok(box, c.name + ': a field for ' + name);
        if (box.tagName === 'SELECT') choose(box, e.fill[name]); else type(box, e.fill[name]);
      }
      for (const name of e.remove || []) removeOf(msg, e.step, name).click();
      if (e.plan !== undefined) type(step(msg, e.step).querySelector('.reviewPlanText'), e.plan);
      if (e.plan_reset) step(msg, e.step).querySelector('.reviewPlanReset').click();
      if (e.agent) toggle(useOf(msg, e.step), false);
      if (e.use) toggle(useOf(msg, e.step), true);
    }
    for (const e of c.edits) if (e.skip) toggle(skipOf(msg, e.step), true);
    if ('reply' in c) {
      assert.equal(primary(msg).disabled, false, c.name);
      assert.equal(text(primary(msg)), c.reply === 'yes' ? 'Run as shown' : 'Apply changes', c.name);
      primary(msg).click();
      const got = sentAfter(before);
      assert.equal(got.length, 1, c.name);
      assert.equal(got[0].body.user_query, c.reply, c.name);
    } else {
      assert.equal(primary(msg).disabled, true, c.name + ': refused on the form');
      primary(msg).click();
      assert.equal(sentAfter(before).length, 0, c.name);
    }
    driven += 1;
    idle();
  }
  assert.ok(driven >= 28, 'driven ' + driven);

  /* ---- 17. the goal field: "1. Goal:" on one line, wrapping, growing [fix-weih.31] ------------------------ */
  const msg17 = paint(awaiting(review(ITEMS())));
  const goal17 = goalOf(msg17, 1);
  const label17 = msg17.querySelector('label[for="' + goal17.id + '"]');
  assert.ok(label17, 'the goal is labelled');
  assert.equal(text(label17), '1. Goal:', 'number and label are one text');
  assert.equal(label17.querySelector('.reviewNum').textContent, '1.');
  assert.equal(label17.querySelector('.reviewLabelText').textContent, 'Goal:');
  assert.equal(label17.querySelector('.reviewNum').parentNode, label17.querySelector('.reviewLabelText').parentNode,
    'number and label share a parent');
  assert.equal(label17.querySelector('.reviewNum').parentNode, label17);
  assert.equal(step(msg17, 1).querySelectorAll('.reviewNum').length, 1, 'one number per item, no header line');
  assert.equal(step(msg17, 1).querySelector('.reviewStepHead .reviewNum'), null, 'the number is not on a line of its own');
  assert.equal(text(step(msg17, 2).querySelector('label[for="' + goalOf(msg17, 2).id + '"]')), '2. Goal:');
  assert.equal(text(step(msg17, 3).querySelector('.reviewGoalLabel')), '3. Goal:');
  assert.equal(step(msg17, 1).querySelector('.reviewStepHead'), null, 'no badge, no header line');
  assert.equal(text(step(msg17, 3).querySelector('.reviewStepHead')), 'Changes data');
  assert.equal(text(inputOf(msg17, 1, 'member').closest('.reviewField').querySelector('label')), 'member (drafted):');
  assert.equal(text(inputOf(msg17, 1, 'book').closest('.reviewField').querySelector('label')), 'book:');
  assert.equal(step(msg17, 1).querySelector('.reviewField[data-input="book"] .reviewNum'), null, 'only the first label has the number');
  assert.equal(goal17.tagName, 'TEXTAREA');
  assert.equal(goal17.rows, 1);
  assert.equal(goal17.wrap, 'soft');
  assert.equal(step(msg17, 1).querySelectorAll('input.reviewGoal').length, 0);
  assert.equal(goal17.getAttribute('aria-describedby'), goal17.id.replace('-g1', '-gn1'));
  assert.equal(msg17.querySelectorAll('label[for="' + goal17.id + '"]').length, 1);

  /* the height decision is a pure function of measured numbers */
  assert.equal(w.tmReviewFitHeight(0, 18, 8, 2, 12), null, 'an unmeasured (hidden) field is left alone');
  assert.deepEqual(plain(w.tmReviewFitHeight(26, 18, 8, 2, 12)), {height: 28, scroll: false});
  assert.deepEqual(plain(w.tmReviewFitHeight(90, 18, 8, 2, 12)), {height: 92, scroll: false});
  assert.deepEqual(plain(w.tmReviewFitHeight(5000, 18, 8, 2, 12)), {height: 18 * 12 + 8 + 2, scroll: true});

  /* the wiring: input, a width change, a repaint, and being shown after being hidden */
  const scroll = (node, value) => Object.defineProperty(node, 'scrollHeight', {configurable: true, get: () => value.v});
  const sh = {v: 26};
  scroll(goal17, sh);
  const longGoal = 'A very long goal that would need sideways scrolling in a single line field. '.repeat(3);
  type(goal17, 'Short goal');
  const shortH = parseFloat(goal17.style.height);
  assert.ok(shortH >= 26, 'a short goal is one line: ' + goal17.style.height);
  sh.v = 130;
  type(goal17, longGoal);
  const longH = parseFloat(goal17.style.height);
  assert.ok(longH > shortH, 'a long goal grows the field');
  assert.equal(goal17.style.overflowY, 'hidden', 'no inner scrollbar for an ordinary length');
  sh.v = 4000;
  type(goal17, longGoal);
  assert.ok(parseFloat(goal17.style.height) < 4000, 'the growth is capped');
  assert.equal(goal17.style.overflowY, 'auto', 'past the cap it scrolls vertically');
  const cappedH = goal17.style.height;
  sh.v = 9000;
  type(goal17, longGoal + ' more');
  assert.equal(goal17.style.height, cappedH);
  /* the window is resized: the text rewraps, the field is measured again */
  sh.v = 60;
  w.dispatchEvent(new w.Event('resize'));
  assert.ok(parseFloat(goal17.style.height) < parseFloat(cappedH), 'a resize re-measures');
  assert.equal(goal17.style.overflowY, 'hidden');
  /* hidden: measures 0, keeps no stale height, and is measured when shown */
  sh.v = 0;
  w.dispatchEvent(new w.Event('resize'));
  assert.equal(goal17.style.height, '', 'a hidden field gets no height');
  sh.v = 78;
  w.dispatchEvent(new w.Event('resize'));
  assert.ok(parseFloat(goal17.style.height) >= 78, 'measured once shown');
  /* a repaint of the same prompt puts the form back and re-measures it */
  sh.v = 52;
  const out17 = awaiting(review(ITEMS()));
  const msg17b = paint(out17);
  const goal17b = goalOf(msg17b, 1);
  const sh2 = {v: 90};
  scroll(goal17b, sh2);
  type(goal17b, 'Typed');
  sh2.v = 44;
  w.tmRenderTurn(msg17b, out17);
  assert.equal(goalOf(msg17b, 1), goal17b, 'the same field is put back');
  assert.ok(parseFloat(goal17b.style.height) < 90 && parseFloat(goal17b.style.height) >= 44, 'a repaint re-measures: ' + goal17b.style.height);
  assert.equal(goal17b.value, 'Typed');
  /* first render: the field is measured when it is mounted (the hook is on the record) */
  assert.equal(typeof msg17b.tmPrompt.refit, 'function');

  /* one line, as the text input was: Enter inserts nothing, a pasted newline is not kept */
  const enter = new w.KeyboardEvent('keydown', {key: 'Enter', bubbles: true, cancelable: true});
  goal17.dispatchEvent(enter);
  assert.equal(enter.defaultPrevented, true, 'Enter does not add a line');
  const other = new w.KeyboardEvent('keydown', {key: 'a', bubbles: true, cancelable: true});
  goal17.dispatchEvent(other);
  assert.equal(other.defaultPrevented, false);
  const msg17c = paint(awaiting(review(ITEMS())));
  mark = requests.length;
  type(goalOf(msg17c, 1), 'Line one\r\nline two');
  assert.equal(goalOf(msg17c, 1).value, 'Line oneline two', 'a newline is removed as a text input removes it');
  primary(msg17c).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'change 1: goal=Line oneline two');
  idle();
  const msg17d = paint(awaiting(review(ITEMS())));
  mark = requests.length;
  const paste = new w.Event('paste', {bubbles: true, cancelable: true});
  Object.defineProperty(paste, 'clipboardData', {value: {getData: () => ' more\r\nwords'}});
  goalOf(msg17d, 1).setSelectionRange(22, 22);
  goalOf(msg17d, 1).dispatchEvent(paste);
  assert.equal(goalOf(msg17d, 1).value, 'List loans for Ann Lee more words');
  primary(msg17d).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'change 1: goal=List loans for Ann Lee more words');
  idle();

  /* submit payload and edited-detection are what they were with the input */
  const padded = review([sub('  Tidy the shelf  ', [val('member', 'Ann')])]);
  const msg17e = paint(awaiting(padded));
  assert.equal(goalOf(msg17e, 1).value, '  Tidy the shelf  ', 'the value is not trimmed on render');
  assert.equal(text(primary(msg17e)), 'Run as shown', 'an untouched goal is not an edit');
  type(goalOf(msg17e, 1), 'Tidy the shelf');
  assert.equal(text(primary(msg17e)), 'Run as shown', 'only whitespace differs: not an edit');
  type(goalOf(msg17e, 1), '   Tidy the shelf and the desk   ');
  mark = requests.length;
  primary(msg17e).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'change 1: goal=Tidy the shelf and the desk', 'trimmed as before');
  idle();
  const msg17f = paint(awaiting(review(ITEMS())));
  type(goalOf(msg17f, 1), '');
  assert.equal(noteOf(goalOf(msg17f, 1).closest('.reviewField')).hidden, false);
  blur(goalOf(msg17f, 1));
  assert.equal(goalOf(msg17f, 1).value, 'List loans for Ann Lee');
  w.tmRenderTurn(msg17f, awaiting(review(ITEMS())));

  /* ---- 18 (fix-weih.33): the input values wrap and grow like the goal; one shared helper ---- */
  assert.equal(w.tmFitHeight(26, 18, 8, 2, 12).height, 28, 'the shared helper');
  assert.equal(w.tmReviewFitHeight(26, 18, 8, 2, 12).height, 28, 'the old name is an alias');
  const msg18 = paint(awaiting(review([sub('Tidy the shelf', [val('member', 'Ann Lee'), val('book', 'Dune')])])));
  const mem18 = inputOf(msg18, 1, 'member');
  assert.equal(mem18.tagName, 'TEXTAREA');
  assert.ok(mem18.classList.contains('fitText') && mem18.classList.contains('reviewValue'));
  assert.equal(mem18.rows, 1);
  assert.equal(mem18.wrap, 'soft');
  assert.equal(mem18.value, 'Ann Lee');
  assert.equal(msg18.querySelectorAll('label[for="' + mem18.id + '"]').length, 1);
  assert.equal(mem18.getAttribute('aria-describedby'), mem18.id + '-n');
  assert.equal(msg18.querySelectorAll('input[type=text]').length, 0, 'no single-line text input left');
  const sh18 = {v: 26};
  Object.defineProperty(mem18, 'scrollHeight', {configurable: true, get: () => sh18.v});
  type(mem18, 'Ann');
  const one18 = parseFloat(mem18.style.height);
  sh18.v = 110;
  type(mem18, 'Ann Lee '.repeat(30));
  assert.ok(parseFloat(mem18.style.height) > one18, 'a long value grows the field');
  assert.equal(mem18.style.overflowY, 'hidden');
  sh18.v = 9000;
  type(mem18, 'Ann Lee '.repeat(31));
  assert.equal(mem18.style.overflowY, 'auto');
  /* Enter did nothing in the input; a newline is removed or, pasted, a space */
  const enter18 = new w.KeyboardEvent('keydown', {key: 'Enter', bubbles: true, cancelable: true});
  mark = requests.length;
  mem18.dispatchEvent(enter18);
  assert.equal(enter18.defaultPrevented, true);
  assert.equal(requests.length, mark);
  type(mem18, 'Bo\r\nb');
  assert.equal(mem18.value, 'Bob');
  type(mem18, 'Bo');
  mem18.setSelectionRange(2, 2);
  const paste18 = new w.Event('paste', {bubbles: true, cancelable: true});
  Object.defineProperty(paste18, 'clipboardData', {value: {getData: () => ' Lee\nJr'}});
  mem18.dispatchEvent(paste18);
  assert.equal(mem18.value, 'Bo Lee Jr');
  /* the reply is unchanged, spaces trimmed as before; an emptied value is still not an edit */
  type(mem18, '   Bo Lee   ');
  mark = requests.length;
  primary(msg18).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'change 1: member=Bo Lee');
  idle();
  const msg18b = paint(awaiting(review([sub('Tidy the shelf', [val('member', 'Ann Lee')])])));
  type(inputOf(msg18b, 1, 'member'), '');
  assert.equal(noteOf(inputOf(msg18b, 1, 'member').closest('.reviewField')).hidden, false, 'an emptied value is still flagged');
  blur(inputOf(msg18b, 1, 'member'));
  assert.equal(inputOf(msg18b, 1, 'member').value, 'Ann Lee', 'and restored on leaving it');

  /* bd fix-ftdl.4.3: a part the user asked only to look up carries the payload's badge, as the review text words it */
  const msgLook = paint(awaiting(review(ITEMS(), {changes_data: [false, false, true], badges: ['look up only', '', 'changes data']})));
  /* The page reads only badges: a payload with changes_data and no badges draws no badge (the old fallback is gone). */
  const msgNoBadges = paint(awaiting(review(ITEMS(), {changes_data: [true, true, true], badges: undefined})));
  assert.equal(msgNoBadges.querySelectorAll('.reviewBadge').length, 0);
  assert.equal(text(step(msgLook, 1).querySelector('.reviewBadge')), 'Look up only');
  assert.equal(step(msgLook, 2).querySelector('.reviewBadge'), null);
  assert.equal(text(step(msgLook, 3).querySelector('.reviewBadge')), 'Changes data');

  /* ==== fix-tlny.8: the payload of fix-tlny.7 drawn: fields, blocking, "Use <command>", Don't split ==== */
  const BLOCKED = () => plain(contract.find((c) => c.name === 'fill_a_missing_value').items);
  const TO_AGENT = [{kind: 'accept', reply: 'accept'}, {kind: 'decline', reply: 'no'},
    {kind: 'to_agent', pattern: 'agent N', per_item: true, separator: ';'},
    {kind: 'unsplit', reply: "don't split", per_item: false}];
  const REQUEST = 'generate a report of all books and members across all branches';
  const fresh = (items, extra) => Object.assign({kind: 'sub_tasks', title: 'Sub-tasks', revision: 0, items,
    changes_data: items.map(() => false), badges: items.map(() => ''), reply_forms: TO_AGENT,
    request: REQUEST, split: true, unsplit_reply: "don't split", no_agent: false, ad_hoc_badge: ''}, extra || {});
  const statusLines = (msg) => Array.from(msg.querySelector('.reviewBlocked').children).map((n) => n.textContent);
  const CLOSING = 'Fill in the marked values, or untick “Use ...” on a step to let the agent work it out.';

  /* ---- 19. fields: each state drawn as the design says -------------------------------------------------- */
  const msg19 = paint(awaiting(fresh(BLOCKED())));
  const member19 = inputOf(msg19, 1, 'member');
  assert.equal(member19.tagName, 'TEXTAREA', 'given: today\'s editable line');
  assert.equal(member19.value, 'Ann Lee');
  assert.equal(text(fieldOf(msg19, 1, 'member').querySelector('label')), 'member (drafted):');
  const branch19 = inputOf(msg19, 1, 'branch');
  assert.equal(branch19.value, '', 'missing: an empty line');
  assert.equal(text(fieldOf(msg19, 1, 'branch').querySelector('label')), 'branch *:');
  assert.equal(branch19.getAttribute('aria-required'), 'true');
  assert.equal(branch19.getAttribute('aria-invalid'), 'true');
  assert.equal(text(noteOf(fieldOf(msg19, 1, 'branch'))), 'Required.');
  assert.equal(msg19.querySelector('label[for="' + branch19.id + '"]').textContent.indexOf('branch'), 0, 'labelled');
  assert.ok(branch19.getAttribute('aria-describedby').split(' ').indexOf(noteOf(fieldOf(msg19, 1, 'branch')).id) !== -1);
  /* optional and not given: inside a closed "More values" */
  const more19 = step(msg19, 1).querySelector('details.reviewMore');
  assert.ok(more19 && !more19.open);
  assert.equal(text(more19.querySelector('summary')), 'More values (1)');
  assert.ok(more19.contains(inputOf(msg19, 1, 'note')));
  assert.equal(inputOf(msg19, 1, 'note').hasAttribute('aria-invalid'), false);
  assert.equal(inputOf(msg19, 1, 'branch').closest('details'), null, 'a missing field is never folded');
  /* refused, not one of the choices: a select with nothing chosen, the reason, and Remove for an optional one */
  const channel19 = inputOf(msg19, 4, 'channel');
  assert.equal(channel19.tagName, 'SELECT');
  assert.deepEqual(Array.from(channel19.options).map((o) => o.textContent), ['Select...', 'email', 'phone']);
  assert.equal(channel19.value, '');
  assert.equal(text(noteOf(fieldOf(msg19, 4, 'channel'))), 'Not accepted: is not one of email, phone');
  assert.equal(removeOf(msg19, 4, 'channel').getAttribute('aria-label'), 'Remove channel from step 4');
  assert.equal(removeOf(msg19, 4, 'member'), null, 'a missing field has no Remove');
  /* a bool with no choices: yes/no */
  const urgent19 = inputOf(msg19, 4, 'urgent');
  assert.equal(urgent19.tagName, 'SELECT');
  assert.deepEqual(Array.from(urgent19.options).map((o) => [o.value, o.textContent]),
    [['', 'Select...'], ['true', 'yes'], ['false', 'no']]);
  assert.ok(urgent19.closest('details.reviewMore'));
  /* a refused value that IS a choice is chosen; a required refused field has no Remove */
  const pick = BLOCKED();
  pick[3].fields[2] = Object.assign(pick[3].fields[2], {value: 'phone', required: true, why: 'is not allowed here'});
  const msg19b = paint(awaiting(fresh(pick)));
  assert.equal(inputOf(msg19b, 4, 'channel').value, 'phone');
  assert.equal(removeOf(msg19b, 4, 'channel'), null);
  assert.equal(text(fieldOf(msg19b, 4, 'channel').querySelector('label')), 'channel *:');
  /* from an earlier step: read-only; a required value that is not open: empty, not blocking, with its note */
  const mixed = [Object.assign(BLOCKED()[1], {blocking: false, blocking_text: '', fields: [
    {name: 'member', type: 'str', required: true, choices: [], description: '', value: null, source: 'step',
      from_step: 1, state: 'from_earlier', why: '', blocking: false},
    {name: 'since', type: 'str', required: true, choices: [], description: '', value: null, source: null,
      from_step: null, state: 'not_given', why: '', blocking: false},
    {name: 'period', type: 'str', required: false, choices: [], description: '', value: null, source: null,
      from_step: null, state: 'left_empty', why: 'period left empty', blocking: false}]})];
  const msg19c = paint(awaiting(fresh(mixed)));
  const earlier = fieldOf(msg19c, 1, 'member');
  assert.ok(earlier.classList.contains('readonly'));
  assert.equal(text(earlier.querySelector('.reviewFixed')), 'from step 1');
  assert.equal(earlier.querySelector('input, textarea, select'), null);
  const since = inputOf(msg19c, 1, 'since');
  assert.equal(since.closest('details'), null, 'outside More values');
  assert.equal(text(fieldOf(msg19c, 1, 'since').querySelector('label')), 'since *:');
  assert.equal(text(fieldOf(msg19c, 1, 'since').querySelector('.reviewFieldHint')),
    'The agent will find this value if you leave it empty.');
  assert.equal(since.hasAttribute('aria-invalid'), false);
  assert.ok(inputOf(msg19c, 1, 'period').closest('details.reviewMore'), 'left empty: under More values');
  assert.equal(msg19c.querySelector('.reviewBlocked').hidden, true, 'nothing blocks');
  assert.equal(primary(msg19c).disabled, false);
  mark = requests.length;
  type(since, '2024');
  primary(msg19c).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'change 1: inputs=since=2024');
  idle();
  /* an older payload (no fields, no bound): no Use box, no status line, no Don't split, as before */
  const old19 = paint(awaiting(review(ITEMS())));
  assert.equal(old19.querySelectorAll('.reviewUse, .reviewUnsplit, .reviewMore, .reviewAgentLine').length, 0);
  assert.equal(old19.querySelector('.reviewBlocked').hidden, true);
  assert.equal(text(step(old19, 1).querySelector('.reviewMeans')), 'runs list loans (list_loans)');

  /* ---- 20. blocked: Run as shown disabled, the server's sentences, focus, one reply for every field --------- */
  const msg20 = paint(awaiting(fresh(BLOCKED())));
  assert.equal(text(primary(msg20)), 'Run as shown');
  assert.equal(primary(msg20).disabled, true, 'no edits and a step blocked');
  const status20 = msg20.querySelector('.reviewBlocked');
  assert.equal(status20.hidden, false);
  assert.equal(status20.getAttribute('role'), 'status');
  assert.equal(status20.getAttribute('aria-live'), 'polite');
  assert.deepEqual(statusLines(msg20), [
    'Step 1, runs list loans (list_loans): branch is missing.',
    'Step 2, runs fine review (fine_review): member is missing.',
    'Step 4, runs note member (note_member): member and text are missing; channel is not one of email, phone.',
    'Step 5, runs pay fine (pay_fine): member is missing.',
    CLOSING]);
  assert.equal(d.activeElement, inputOf(msg20, 1, 'branch'), 'focus goes to the first blocked field');
  mark = requests.length;
  primary(msg20).click();
  assert.equal(sentAfter(mark).length, 0, 'a disabled Run as shown sends nothing');
  /* the card works the sentences out again as values are given, in the server's words */
  type(inputOf(msg20, 4, 'member'), 'Raj Patel');
  assert.equal(statusLines(msg20)[2], 'Step 4, runs note member (note_member): text is missing; channel is not one of email, phone.');
  assert.equal(text(primary(msg20)), 'Apply changes');
  assert.equal(primary(msg20).disabled, false, 'Apply is allowed while another step still blocks');
  type(inputOf(msg20, 1, 'branch'), 'Main');
  assert.equal(inputOf(msg20, 1, 'branch').hasAttribute('aria-invalid'), false);
  assert.equal(noteOf(fieldOf(msg20, 1, 'branch')).hidden, true);
  type(inputOf(msg20, 2, 'member'), 'Raj Patel');
  type(inputOf(msg20, 4, 'text'), 'prefers email reminders');
  type(inputOf(msg20, 5, 'member'), 'Raj Patel');
  assert.deepEqual(statusLines(msg20), ['Step 4, runs note member (note_member): channel is not one of email, phone.', CLOSING]);
  removeOf(msg20, 4, 'channel').click();
  assert.equal(inputOf(msg20, 4, 'channel').disabled, true, 'a removed value is not edited');
  assert.equal(removeOf(msg20, 4, 'channel').textContent, 'Keep');
  assert.equal(status20.hidden, true, 'nothing blocks any more');
  removeOf(msg20, 4, 'channel').click();
  assert.equal(status20.hidden, false, 'Keep puts the refused value back');
  choose(inputOf(msg20, 4, 'channel'), 'email');
  assert.equal(status20.hidden, true);
  mark = requests.length;
  primary(msg20).click();
  assert.equal(sentAfter(mark)[0].body.user_query,
    'change 1: inputs=branch=Main; change 2: inputs=member=Raj Patel; change 4: inputs=member=Raj Patel; ' +
    'change 4: inputs=text=prefers email reminders; change 4: inputs=channel=email; change 5: inputs=member=Raj Patel',
    'every changed field of every step in one reply');
  idle();
  /* a call-level refusal blocks until the step is edited; first paint is the server's own sentence */
  const refusing = BLOCKED().slice(1, 2);
  Object.assign(refusing[0], {fields: [], blocking: true, refusal: 'the dates are reversed',
    blocking_text: 'Step 1, runs fine review (fine_review): it cannot run as shown: the dates are reversed; choose another command ' +
      '("step 1: use <command>") or hand it to the agent ("agent 1").'});
  const msg20b = paint(awaiting(fresh(refusing)));
  assert.equal(statusLines(msg20b)[0], refusing[0].blocking_text);
  assert.equal(primary(msg20b).disabled, true);
  assert.equal(d.activeElement, goalOf(msg20b, 1), 'no field to fill: the goal');
  type(goalOf(msg20b, 1), 'Review fees for March');
  assert.equal(msg20b.querySelector('.reviewBlocked').hidden, true);
  assert.equal(primary(msg20b).disabled, false);
  /* the sentences the card writes, as the server writes them (review_proposals.blocked_step_sentence) */
  const it = {means: {kind: 'plain', name: 'p'}, check_by: 'validators'};
  /* bd fix-dxhw: names as a person reads them, the rule of utils/display_names.py */
  assert.equal(w.tmReviewBlockedSentence(1, {means: {kind: 'plain', name: 'Library/member_report'}},
    [{name: 'member_uid', why: ''}], []), 'Step 1, runs member report (Library/member_report): member UID is missing.');
  assert.equal(w.tmDisplayName('getSKUList'), 'get SKU list');
  assert.equal(w.tmDisplayName('address1'), 'address1');
  assert.equal(w.tmDisplayName('getSKU2List'), 'get SKU2 list');
  /* the one rule of "display (raw)": the raw name is left out exactly when it is identical to the shown text; the
     table tests/test_display_names.py runs through utils/display_names.with_raw */
  const withRaw = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures', 'display_with_raw.json'), 'utf8'));
  withRaw.rows.forEach((row) => assert.equal(w.tmWithRawName(row.name, row.shown), row.expected, row.name));
  assert.equal(w.tmReviewMeansText({kind: 'plain', name: 'list'}), 'runs list');
  assert.equal(w.tmReviewMeansText({kind: 'plain', name: 'Library/list'}), 'runs list (Library/list)');
  assert.equal(w.tmReviewClosestName('hours'), 'hours');
  assert.equal(w.tmReviewBlockedSentence(3, it, [{name: 'a', why: ''}, {name: 'b', why: 'is a pronoun'}], []),
    'Step 3, runs p: a and b are missing (the b is a pronoun).');
  assert.equal(w.tmReviewBlockedSentence(3, it, [{name: 'a', why: 'is a pronoun'}], [{name: 'c', why: 'too big'}]),
    'Step 3, runs p: a is missing (is a pronoun); c is refused: too big.');
  assert.equal(w.tmReviewBlockedSentence(2, {means: {kind: 'plain', name: 'x'}, refusal: 'no'}, [], []),
    'Step 2, runs x: it cannot run as shown: no; choose another command (“step 2: use <command>”) or hand ' +
    'it to the agent (“agent 2”).');

  /* ---- 21. "Use <command>": untick hands the step over; tick again restores; skip wins; handed-over steps ---- */
  const msg21 = paint(awaiting(fresh(BLOCKED(), {ad_hoc_badge: 'may change data',
    badges: ['changes data', '', '', 'look up only', '']})));
  assert.equal(text(step(msg21, 2).querySelector('.reviewUse')), 'Use fine_review');
  assert.equal(useOf(msg21, 2).checked, true);
  assert.equal(step(msg21, 2).querySelector('.reviewMeans'), null, 'the means line became the checkbox');
  assert.equal(step(msg21, 3).querySelector('.reviewUse'), null, 'a step ad hoc from the start has no checkbox');
  assert.ok(text(step(msg21, 3).querySelector('.reviewMeans')).indexOf('No command matched') === 0);
  assert.equal(step(msg21, 2).querySelector('.reviewAgentLine').hidden, true);
  type(inputOf(msg21, 2, 'member'), 'Raj Patel');
  toggle(useOf(msg21, 2), false);
  assert.equal(step(msg21, 2).querySelector('.reviewFields').hidden, true, 'its fields are hidden');
  assert.equal(text(step(msg21, 2).querySelector('.reviewAgentLine')), 'The agent will work this step out from its goal.');
  assert.equal(step(msg21, 2).querySelector('.reviewAgentLine').hidden, false);
  assert.equal(goalOf(msg21, 2).disabled, false, 'the goal stays editable');
  assert.equal(text(step(msg21, 2).querySelector('.reviewBadge')), 'May change data', 'the ad hoc badge');
  assert.ok(statusLines(msg21).every((line) => line.indexOf('Step 2 ') !== 0), 'a handed step no longer blocks');
  toggle(useOf(msg21, 4), false);
  assert.equal(text(step(msg21, 4).querySelector('.reviewBadge')), 'Look up only', 'a look-up-only step keeps it');
  toggle(useOf(msg21, 1), false);
  assert.equal(text(step(msg21, 1).querySelector('.reviewBadge')), 'May change data');
  toggle(useOf(msg21, 1), true);
  assert.equal(text(step(msg21, 1).querySelector('.reviewBadge')), 'Changes data', 'ticked again: restored');
  toggle(useOf(msg21, 4), true);
  toggle(useOf(msg21, 2), true);
  assert.equal(step(msg21, 2).querySelector('.reviewFields').hidden, false);
  assert.equal(inputOf(msg21, 2, 'member').value, 'Raj Patel', 'values are kept while hidden');
  toggle(useOf(msg21, 2), false);
  type(goalOf(msg21, 2), 'Review Raj\'s fees');
  mark = requests.length;
  primary(msg21).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'change 2: goal=Review Raj\'s fees; agent 2',
    'the hand-over after the goal, and none of the step\'s values');
  idle();
  /* the hand-over is composed from the payload's to_agent form */
  assert.equal(w.tmComposeReviewEdits([{step: 3, agent: true}], 'agent N'), 'agent 3');
  assert.equal(w.tmComposeReviewEdits([{step: 3, agent: true}]), 'agent 3');
  /* skip wins: the checkbox is disabled and the reply is drop N */
  const msg21b = paint(awaiting(fresh(BLOCKED())));
  toggle(useOf(msg21b, 2), false);
  toggle(skipOf(msg21b, 2), true);
  assert.equal(useOf(msg21b, 2).disabled, true);
  toggle(useOf(msg21b, 5), false);
  toggle(useOf(msg21b, 4), false);
  toggle(useOf(msg21b, 1), false);
  mark = requests.length;
  primary(msg21b).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'agent 1; drop 2; agent 4; agent 5');
  idle();
  /* a step that arrives handed over (the real payload of a no-agent review): unticked, ticking puts it back */
  const real = {kind: 'sub_tasks', title: 'Sub-tasks', revision: 2, changes_data: [false, false, false],
    badges: ['', '', ''], reply_forms: TO_AGENT, request: 'who wrote Emma and how many copies do we have, tell Ann ' +
    'a joke about cats and list the books by Jane Austen', split: true, unsplit_reply: "don't split", no_agent: true,
    ad_hoc_badge: '', items: [
      {goal: 'who wrote Emma and how many copies do we have', outcome: '', inputs: [],
        means: {kind: 'plain', name: 'Library/book_by_title'}, check: 'missing required argument title',
        check_missing: ['title'], check_by: 'guards', drafted_means: '', parts: [], parts_fingerprint: '',
        not_run_here: false, bound: true, command: 'Library/book_by_title', as_written: false, blocking: true,
        blocking_text: 'Step 1, runs book by title (Library/book_by_title): title is missing.', refusal: '',
        fields: [{name: 'title', type: 'str', required: true, choices: [], description: "the book's title",
          value: null, source: null, from_step: null, state: 'missing', why: '', blocking: true}]},
      {goal: 'tell Ann a joke about cats', outcome: '', inputs: [], means: {kind: 'from_scratch', name: ''}, check: '',
        drafted_means: '', parts: [], parts_fingerprint: '', closest: ['Library/open_member'], not_run_here: true,
        plan_preview: '1. Find a joke.', bound: false, command: null, as_written: false, blocking: false,
        blocking_text: '', refusal: '', fields: []},
      {goal: 'list the books by Jane Austen', outcome: '', inputs: [], means: {kind: 'from_scratch', name: ''},
        check: '', drafted_means: '', parts: [], parts_fingerprint: '', handed_from: 'plain:Library/find_book',
        not_run_here: true, plan_preview: '', bound: false, command: null, as_written: false, blocking: false,
        blocking_text: '', refusal: '', fields: []}]};
  const msg21c = paint(awaiting(real));
  assert.equal(text(step(msg21c, 3).querySelector('.reviewUse')), 'Use Library/find_book');
  assert.equal(useOf(msg21c, 3).checked, false);
  assert.equal(text(step(msg21c, 3).querySelector('.reviewAgentLine')),
    'This step is not run here; a suggested plan for it is returned.', 'worded by its effect in no-agent mode');
  assert.equal(step(msg21c, 3).querySelectorAll('.reviewField[data-input]').length, 0, 'no values to type');
  assert.deepEqual(statusLines(msg21c), ['Step 1, runs book by title (Library/book_by_title): title is missing.',
    'Fill in the marked values, or untick “Use ...” on a step to leave it unrun and get a suggested plan for it.']);
  assert.equal(primary(msg21c).disabled, true);
  toggle(useOf(msg21c, 3), true);
  assert.equal(step(msg21c, 3).querySelector('.reviewAgentLine').hidden, true);
  type(inputOf(msg21c, 1, 'title'), 'Emma');
  mark = requests.length;
  primary(msg21c).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'change 1: inputs=title=Emma; step 3: use Library/find_book');
  idle();
  const msg21d = paint(awaiting(real));
  toggle(useOf(msg21d, 3), true);
  toggle(useOf(msg21d, 3), false);
  assert.equal(text(primary(msg21d)), 'Run as shown', 'unticked again: nothing is sent for it');

  /* ---- 22. Don't split: the request verbatim, one button, edits discarded; absent when not offered ---------- */
  const msg22 = paint(awaiting(fresh(BLOCKED(), {revision: 1})));
  const form22 = msg22.querySelector('.reviewForm');
  const kids = Array.from(form22.children);
  const at = (sel) => kids.indexOf(form22.querySelector(sel).closest('.reviewForm > *'));
  assert.ok(at('.reviewRevision') < at('.reviewTitle') && at('.reviewTitle') < at('.reviewUnsplit') &&
    at('.reviewUnsplit') < at('.reviewSteps'), 'under the title and banner, before the steps');
  assert.equal(text(msg22.querySelector('.reviewRequestTitle')), 'Your request');
  assert.equal(msg22.querySelector('.reviewRequest').textContent, REQUEST);
  const unsplit22 = msg22.querySelector('button.paramBtn.secondary.reviewUnsplit');
  assert.equal(text(unsplit22), 'Don\'t split');
  const help22 = msg22.querySelector('.reviewHelp');
  assert.equal(unsplit22.getAttribute('aria-describedby'), help22.id);
  assert.equal(text(help22), 'Runs your request as written, as one step the agent works out. The steps below, and any ' +
    'changes to them, are not used.');
  type(inputOf(msg22, 2, 'member'), 'Raj Patel');
  toggle(useOf(msg22, 4), false);
  mark = requests.length;
  unsplit22.click();
  sent = sentAfter(mark);
  assert.equal(sent.length, 1);
  assert.equal(sent[0].body.user_query, 'don\'t split', 'the reply verbatim, the edits discarded');
  assert.ok(Array.from(msg22.querySelectorAll('.reviewForm button, .reviewForm input, .reviewForm textarea, .reviewForm select')).every((n) => n.disabled));
  idle();
  assert.equal(text(paint(awaiting(fresh(BLOCKED(), {no_agent: true}))).querySelector('.reviewHelp')),
    'Keeps your request whole. It is not run here; a suggested plan for it is returned.');
  assert.equal(paint(awaiting(fresh(BLOCKED(), {split: false, request: '', unsplit_reply: null})))
    .querySelectorAll('.reviewUnsplit, .reviewRequest').length, 0, 'not split');
  assert.equal(paint(awaiting(fresh(BLOCKED(), {unsplit_reply: null}))).querySelectorAll('.reviewUnsplit').length, 0,
    'already kept whole');
  /* markup in the request stays text */
  const evil22 = paint(awaiting(fresh(BLOCKED(), {request: '<img src=x onerror=alert(1)>'})));
  assert.equal(evil22.querySelectorAll('.reviewRequest img').length, 0);

  /* ---- 23. everything is disabled after a send, and a repaint keeps the state -------------------------------- */
  const msg23 = paint(awaiting(fresh(BLOCKED())));
  type(inputOf(msg23, 1, 'branch'), 'Main');
  mark = requests.length;
  primary(msg23).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'change 1: inputs=branch=Main');
  for (const sel of ['select', '.reviewUse input', '.reviewRemove', '.reviewUnsplit', 'textarea', '.reviewSkip input']) {
    const nodes = Array.from(msg23.querySelectorAll('.reviewForm ' + sel));
    assert.ok(nodes.length && nodes.every((n) => n.disabled), sel + ' disabled after a send');
  }
  idle();
  const live23 = paint(awaiting(fresh(BLOCKED())));
  w.tmDisableLiveForms();
  assert.ok(Array.from(live23.querySelectorAll('.reviewForm button, .reviewForm input, .reviewForm textarea, .reviewForm select')).every((n) => n.disabled));

  /* ==== fix-5puk: the starting plan of a step that goes to the agent ==== */
  const PLAN_FORMS = TO_AGENT.concat([{kind: 'starting_plan', pattern: 'starting plan N: <steps>', per_item: true,
    last: true}]);
  const PLANNED = () => plain(contract.find((c) => c.name === 'starting_plan_alone').items);
  const EDITED = () => plain(contract.find((c) => c.name === 'starting_plan_reset').items);
  const planOf = (msg, n) => step(msg, n).querySelector('.reviewPlanText');
  const planBoxOf = (msg, n) => step(msg, n).querySelector('details.reviewPlan');
  const planNoteOf = (msg, n) => planBoxOf(msg, n).querySelector('.reviewFieldNote');
  const resetOf = (msg, n) => step(msg, n).querySelector('.reviewPlanReset');
  const pendingOf = (msg, n) => step(msg, n).querySelector('.reviewPlanPending');

  /* ---- 24. the box: collapsed, the plan in a textarea, labelled and described; only on the agent's step ---- */
  const msg24 = paint(awaiting(fresh(PLANNED(), {reply_forms: PLAN_FORMS})));
  assert.equal(msg24.querySelectorAll('details.reviewPlan').length, 1, 'only the step that goes to the agent');
  const box24 = planBoxOf(msg24, 3);
  assert.equal(box24.open, false, 'collapsed by default');
  const summary24 = box24.querySelector('summary');
  assert.equal(text(summary24), 'Starting plan');
  assert.equal(box24.querySelector('.reviewPlanChip'), null, 'the planner\'s plan: no chip');
  const plan24 = planOf(msg24, 3);
  assert.equal(plan24.tagName, 'TEXTAREA');
  assert.equal(plan24.value, '1. Find a joke about cats.\n2. Tell it.', 'the plan, new lines kept');
  assert.equal(plan24.readOnly, false);
  assert.ok(plan24.classList.contains('fitText'), 'a growing field');
  assert.equal(plan24.getAttribute('aria-labelledby'), summary24.id, 'labelled by the summary');
  const help24 = box24.querySelector('.reviewPlanHelp');
  assert.equal(text(help24), 'The agent starts here and revises it as it goes.');
  assert.ok(plan24.getAttribute('aria-describedby').split(' ').indexOf(help24.id) !== -1, 'described by the helper');
  assert.equal(resetOf(msg24, 3), null, 'nothing to restore');
  assert.equal(pendingOf(msg24, 2).hidden, true, 'a bound step\'s line waits for an untick');
  assert.equal(text(primary(msg24)), 'Run as shown');
  /* an edit makes the button Apply changes and is sent LAST, on its own line, as typed */
  type(plan24, '1. Find a joke about cats.\n2. Tell it.');
  assert.equal(text(primary(msg24)), 'Run as shown', 'the same plan again is no change');
  type(inputOf(msg24, 2, 'member'), 'Raj Patel');
  type(plan24, '1. find a joke; one with a pun\n2. tell it');
  assert.equal(text(primary(msg24)), 'Apply changes');
  assert.equal(primary(msg24).disabled, false, 'a plan never blocks, and Apply is allowed while a step blocks');
  assert.equal(statusLines(msg24)[0], 'Step 1, runs list loans (list_loans): branch is missing.', 'the status line is unchanged');
  mark = requests.length;
  primary(msg24).click();
  assert.equal(sentAfter(mark)[0].body.user_query,
    contract.find((c) => c.name === 'starting_plan_after_a_value_fill').reply);
  assert.equal(sentAfter(mark)[0].body.user_query,
    'change 2: inputs=member=Raj Patel\nstarting plan 3: 1. find a joke; one with a pun\n2. tell it');
  assert.equal(planOf(msg24, 3).disabled, true, 'the plan is disabled after a send');
  idle();

  /* ---- 25. the user's plan: the "edited" chip, and "Use the planner's plan" composes the reset ------------- */
  const msg25 = paint(awaiting(fresh(EDITED(), {reply_forms: PLAN_FORMS})));
  assert.equal(text(planBoxOf(msg25, 3).querySelector('.reviewPlanChip')), 'edited');
  assert.equal(text(planBoxOf(msg25, 3).querySelector('summary')), 'Starting plan edited');
  assert.equal(planOf(msg25, 3).value, '1. ask Ann what she likes\n2. tell that joke');
  const reset25 = resetOf(msg25, 3);
  assert.equal(text(reset25), 'Use the planner\'s plan');
  assert.equal(reset25.getAttribute('aria-pressed'), 'false');
  reset25.click();
  assert.equal(text(reset25), 'Keep my plan');
  assert.equal(reset25.getAttribute('aria-pressed'), 'true');
  assert.equal(planOf(msg25, 3).disabled, true, 'the plan being dropped is not edited');
  assert.equal(text(primary(msg25)), 'Apply changes');
  reset25.click();
  assert.equal(text(primary(msg25)), 'Run as shown', 'keeping it again is no change');
  assert.equal(planOf(msg25, 3).disabled, false);
  reset25.click();
  mark = requests.length;
  primary(msg25).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'starting plan 3: reset');
  assert.equal(sentAfter(mark)[0].body.user_query, contract.find((c) => c.name === 'starting_plan_reset').reply);
  assert.equal(resetOf(msg25, 3).disabled, true, 'the reset control is disabled after a send');
  assert.equal(planOf(msg25, 3).disabled, true);
  idle();
  /* a plan the user may not change: read-only, no reset, never sent */
  const fixedPlan = EDITED();
  fixedPlan[2].starting_plan.editable = false;
  const msg25b = paint(awaiting(fresh(fixedPlan)));
  assert.equal(planOf(msg25b, 3).readOnly, true);
  assert.equal(resetOf(msg25b, 3), null);
  type(planOf(msg25b, 3), 'something else');
  assert.equal(text(primary(msg25b)), 'Run as shown');

  /* ---- 26. a note and no plan: the note as a line, no box -------------------------------------------------- */
  const noted26 = PLANNED();
  noted26[2].starting_plan = {text: '', by: '', editable: false,
    note: 'Its starting plan is made when it runs, after step 1.'};
  const msg26 = paint(awaiting(fresh(noted26)));
  assert.equal(msg26.querySelectorAll('details.reviewPlan, .reviewPlanText').length, 0, 'no box');
  assert.equal(text(step(msg26, 3).querySelector('.reviewPlanNote')),
    'Its starting plan is made when it runs, after step 1.');
  assert.equal(text(primary(msg26)), 'Run as shown');

  /* ---- 27. untick "Use": the plan comes with the next revision; tick again or skip hides the line ------------ */
  const msg27 = paint(awaiting(fresh(PLANNED(), {reply_forms: PLAN_FORMS})));
  toggle(useOf(msg27, 2), false);
  assert.equal(pendingOf(msg27, 2).hidden, false);
  assert.equal(text(pendingOf(msg27, 2)), 'Its starting plan is made when you apply changes.');
  assert.equal(planBoxOf(msg27, 2), null, 'no plan box yet');
  toggle(useOf(msg27, 2), true);
  assert.equal(pendingOf(msg27, 2).hidden, true, 'ticked again');
  toggle(useOf(msg27, 2), false);
  toggle(skipOf(msg27, 2), true);
  assert.equal(pendingOf(msg27, 2).hidden, true, 'skipped');
  toggle(skipOf(msg27, 2), false);
  assert.equal(pendingOf(msg27, 2).hidden, false);
  mark = requests.length;
  primary(msg27).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'agent 2', 'the hand-over alone: its plan is made by the server');
  idle();
  /* a hand-over beside another step's plan: the plan form still comes last */
  const msg27b = paint(awaiting(fresh(PLANNED(), {reply_forms: PLAN_FORMS})));
  toggle(useOf(msg27b, 2), false);
  type(planOf(msg27b, 3), 'say yes\ndrop 1\nuse the agent for step 1');
  mark = requests.length;
  primary(msg27b).click();
  assert.equal(sentAfter(mark)[0].body.user_query,
    contract.find((c) => c.name === 'starting_plan_beside_a_hand_over').reply);
  idle();
  /* the pure function: a hand-over and that step's plan in one reply */
  assert.equal(w.tmComposeReviewEdits([{step: 2, agent: true, plan: 'ask the member\'s name\nreview their fees'}]),
    'agent 2\nstarting plan 2: ask the member\'s name\nreview their fees');
  assert.equal(w.tmComposeReviewEdits([{step: 3, plan: '  a\r\nb  '}, {step: 1, goal: 'G'}]),
    'change 1: goal=G\nstarting plan 3: a\nb', 'CR LF is a new line; the ends are trimmed');
  assert.equal(w.tmComposeReviewEdits([{step: 3, plan: '  '}]), 'yes', 'an empty plan is not sent');
  assert.equal(w.tmComposeReviewEdits([{step: 3, plan: 'x'}, {step: 2, plan: 'y'}]),
    'starting plan 2: y\nstarting plan 3: x', 'each form on its own line, in step order');
  assert.equal(w.tmComposeReviewEdits([{step: 3, plan: 'x', use: 'tell_joke'}]), 'step 3: use tell_joke',
    'a step put back on its command sends no plan');
  /* a step that arrived handed over shows its plan box; ticking "Use" hides it and sends no plan */
  const handed27 = PLANNED();
  handed27[2].handed_from = 'plain:tell_joke';
  const msg27c = paint(awaiting(fresh(handed27, {reply_forms: PLAN_FORMS})));
  assert.equal(useOf(msg27c, 3).checked, false);
  assert.equal(planBoxOf(msg27c, 3).hidden, false);
  assert.equal(pendingOf(msg27c, 3), null, 'its plan is shown, nothing is pending');
  type(planOf(msg27c, 3), 'tell a pun');
  toggle(useOf(msg27c, 3), true);
  assert.equal(planBoxOf(msg27c, 3).hidden, true, 'bound again: no plan');
  mark = requests.length;
  primary(msg27c).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'step 3: use tell_joke');
  idle();
  const msg27d = paint(awaiting(fresh(handed27, {reply_forms: PLAN_FORMS})));
  type(planOf(msg27d, 3), 'tell a pun');
  toggle(useOf(msg27d, 3), true);
  toggle(useOf(msg27d, 3), false);
  assert.equal(planOf(msg27d, 3).value, 'tell a pun', 'the typed plan is kept while hidden');
  mark = requests.length;
  primary(msg27d).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'starting plan 3: tell a pun');
  idle();

  /* ---- 28. a skipped step sends no plan; Don't split discards a plan edit ---------------------------------- */
  const msg28 = paint(awaiting(fresh(PLANNED(), {reply_forms: PLAN_FORMS})));
  type(planOf(msg28, 3), 'tell a pun');
  toggle(skipOf(msg28, 3), true);
  assert.equal(planOf(msg28, 3).disabled, true, 'a skipped step\'s plan is not edited');
  mark = requests.length;
  primary(msg28).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'drop 3');
  idle();
  const msg28b = paint(awaiting(fresh(PLANNED(), {reply_forms: PLAN_FORMS})));
  type(planOf(msg28b, 3), 'tell a pun\nthen another');
  mark = requests.length;
  msg28b.querySelector('.reviewUnsplit').click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'don\'t split', 'only its reply');
  idle();

  /* ---- 29. what the plan cannot say is refused on the field; an emptied plan is kept ----------------------- */
  const msg29 = paint(awaiting(fresh(PLANNED(), {reply_forms: PLAN_FORMS})));
  const plan29 = planOf(msg29, 3);
  type(plan29, 'find a joke\nstarting plan 2: review the fees');
  assert.equal(primary(msg29).disabled, true);
  assert.equal(plan29.getAttribute('aria-invalid'), 'true');
  assert.ok(text(planNoteOf(msg29, 3)).indexOf('would start another step\'s plan') !== -1, text(planNoteOf(msg29, 3)));
  assert.ok(plan29.getAttribute('aria-describedby').split(' ').indexOf(planNoteOf(msg29, 3).id) !== -1);
  assert.equal(msg29.querySelector('.reviewProblemLine').hidden, false);
  mark = requests.length;
  primary(msg29).click();
  assert.equal(sentAfter(mark).length, 0, 'a refused plan is not sent');
  type(plan29, 'find a joke; Change 2: starting_plan= x');
  assert.equal(primary(msg29).disabled, true, 'the alias after ";" too');
  type(plan29, 'Reset.');
  assert.equal(primary(msg29).disabled, true, '"reset" alone would restore the planner\'s plan');
  type(plan29, 'starting plan 2: is only words here');
  assert.equal(primary(msg29).disabled, false, 'at the plan\'s own start it is plan text, not a line start');
  type(plan29, 'find a joke\n  then reset the count');
  assert.equal(primary(msg29).disabled, false);
  assert.equal(plan29.hasAttribute('aria-invalid'), false);
  type(plan29, '   ');
  assert.equal(text(planNoteOf(msg29, 3)), 'Can\'t be empty — the plan shown is kept.');
  assert.equal(text(primary(msg29)), 'Run as shown', 'an emptied plan is no change');
  blur(plan29);
  assert.equal(plan29.value, '1. Find a joke about cats.\n2. Tell it.', 'the plan is put back on blur');
  assert.equal(planNoteOf(msg29, 3).hidden, true);

  /* ---- 30. no-agent wording; everything disabled after a send; a payload without starting_plan as before ---- */
  const msg30 = paint(awaiting(fresh(PLANNED(), {no_agent: true, reply_forms: PLAN_FORMS})));
  assert.equal(text(planBoxOf(msg30, 3).querySelector('.reviewPlanHelp')), 'Suggested plan; it is not run here.');
  toggle(useOf(msg30, 2), false);
  assert.equal(text(pendingOf(msg30, 2)), 'Its suggested plan is made when you apply changes.');
  const msg30b = paint(awaiting(fresh(EDITED(), {reply_forms: PLAN_FORMS})));
  type(planOf(msg30b, 3), 'my own way');
  w.tmDisableLiveForms();
  assert.ok(Array.from(msg30b.querySelectorAll('.reviewForm button, .reviewForm input, .reviewForm textarea, .reviewForm select')).every((n) => n.disabled));
  assert.equal(resetOf(msg30b, 3).disabled, true);
  idle();
  for (const payload of [review(ITEMS()), fresh(BLOCKED())]) {
    const before = paint(awaiting(payload));
    assert.equal(before.querySelectorAll('.reviewPlan, .reviewPlanText, .reviewPlanReset, .reviewPlanChip').length, 0);
    assert.equal(Array.from(before.querySelectorAll('.reviewPlanNote')).filter((n) => !n.hidden).length, 0,
      'nothing about a plan is visible');
  }
  assert.equal(paint(awaiting(review(ITEMS()))).querySelectorAll('.reviewPlanNote').length, 0,
    'an older payload (no bound steps) has no plan node at all');

  /* ==== fix-bu7d: the values a validator offers for a refused value, as buttons under its box ============== */
  idle();
  const WHY = "no member matches 'rja patel' (did you mean Raj Patel?)";
  const refusedRow = (names, extra) => Object.assign({name: 'member', type: 'str', required: true, choices: [],
    description: 'the member', value: 'rja patel', source: 'drafted', from_step: null, state: 'refused', why: WHY,
    suggestions: names, blocking: true}, extra || {});
  const REPORT = (names, goal) => Object.assign(sub(goal || 'tell me about rja patel', [],
    {kind: 'plain', name: 'Library/member_report'}), {drafted_means: 'Library/member_report', bound: true,
    command: 'Library/member_report', as_written: false, blocking: true, check_by: 'validators', refusal: '',
    blocking_text: 'Step 1, runs member report (Library/member_report): member is refused: ' + WHY + '.',
    fields: [refusedRow(names)]});
  const offerForm = (name, item) => ({kind: 'offered_value', reply: name, item: item || 1, field: 'member',
    per_item: false});
  const one = (names, forms) => fresh([REPORT(names)], {split: false, request: '', unsplit_reply: '',
    reply_forms: TO_AGENT.slice(0, 3).concat(forms || [])});
  const offersOf = (msg, n, name) => fieldOf(msg, n, name).querySelector('.offeredValues');
  const offerButtons = (msg, n, name) => Array.from(fieldOf(msg, n, name).querySelectorAll('.offeredBtn'));

  /* ---- 31. one refused value: the box keeps the refused text, the offer is under it, one click sends the name ---- */
  const msg31 = paint(awaiting(one(['Raj Patel'], [offerForm('Raj Patel')])));
  const member31 = inputOf(msg31, 1, 'member');
  assert.equal(member31.tagName, 'TEXTAREA', 'the box stays');
  assert.equal(member31.value, 'rja patel', 'prefilled with the refused value');
  assert.equal(text(noteOf(fieldOf(msg31, 1, 'member'))), 'Not accepted: ' + WHY);
  const group31 = offersOf(msg31, 1, 'member');
  assert.ok(group31, 'the offered names are drawn');
  assert.equal(group31.getAttribute('role'), 'group');
  assert.equal(group31.getAttribute('aria-label'), 'Suggested values for member on step 1');
  assert.equal(text(group31.querySelector('.offeredLabel')), 'Did you mean:');
  assert.ok(member31.compareDocumentPosition(group31) & w.Node.DOCUMENT_POSITION_FOLLOWING, 'under the box');
  const [raj31] = offerButtons(msg31, 1, 'member');
  assert.equal(raj31.tagName, 'BUTTON');
  assert.equal(raj31.type, 'button');
  assert.equal(text(raj31), 'Raj Patel');
  assert.equal(raj31.getAttribute('aria-label'), 'Use Raj Patel for member on step 1');
  assert.equal(raj31.getAttribute('aria-pressed'), 'false');
  assert.equal(raj31.disabled, false);
  assert.equal(primary(msg31).disabled, true, 'as shown it cannot run');
  mark = requests.length;
  raj31.click();
  assert.equal(sentAfter(mark).length, 1, 'ONE click answers');
  assert.equal(sentAfter(mark)[0].body.user_query, 'Raj Patel', 'the name itself, the reply form the server offers');
  assert.ok(offerButtons(msg31, 1, 'member').every((b) => b.disabled), 'disabled once sent');
  assert.equal(member31.disabled, true);
  mark = requests.length;
  raj31.click();
  assert.equal(sentAfter(mark).length, 0, 'a second click sends nothing');
  idle();

  /* ---- 32. another edit is waiting on the card: the click fills the box, and Apply sends everything -------- */
  const two32 = fresh([REPORT(['Raj Patel']), BLOCKED()[0]], {reply_forms: TO_AGENT.concat([offerForm('Raj Patel')])});
  const msg32 = paint(awaiting(two32));
  type(goalOf(msg32, 2), 'List the loans of Ann Lee');
  mark = requests.length;
  const [raj32] = offerButtons(msg32, 1, 'member');
  raj32.click();
  assert.equal(sentAfter(mark).length, 0, 'the goal edit is not thrown away');
  assert.equal(inputOf(msg32, 1, 'member').value, 'Raj Patel', 'the box is filled');
  assert.equal(raj32.getAttribute('aria-pressed'), 'true');
  assert.equal(noteOf(fieldOf(msg32, 1, 'member')).hidden, true, 'no longer refused');
  assert.equal(text(primary(msg32)), 'Apply changes');
  assert.equal(primary(msg32).disabled, false);
  primary(msg32).click();
  assert.equal(sentAfter(mark)[0].body.user_query,
    'change 1: inputs=member=Raj Patel; change 2: goal=List the loans of Ann Lee');
  idle();
  /* a value typed into the SAME box is no other edit: the click still sends the name */
  const msg32b = paint(awaiting(one(['Raj Patel'], [offerForm('Raj Patel')])));
  type(inputOf(msg32b, 1, 'member'), 'raj patle');
  mark = requests.length;
  offerButtons(msg32b, 1, 'member')[0].click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'Raj Patel');
  idle();
  /* free text is still allowed: another name typed in the box goes as a typed edit */
  const msg32c = paint(awaiting(one(['Raj Patel'], [offerForm('Raj Patel')])));
  type(inputOf(msg32c, 1, 'member'), 'Ann Lee');
  assert.equal(offerButtons(msg32c, 1, 'member')[0].getAttribute('aria-pressed'), 'false');
  mark = requests.length;
  primary(msg32c).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'change 1: inputs=member=Ann Lee');
  idle();

  /* ---- 33. two refused values with suggestions: no bare reply exists, so each click fills its box ----------- */
  const pair = [REPORT(['Raj Patel', 'Raja Patil']), Object.assign(REPORT(['Ann Lee'], 'tell me about an lee'), {
    blocking_text: 'Step 2, runs member report (Library/member_report): member is refused: no member matches \'an lee\'.',
    fields: [refusedRow(['Ann Lee'], {value: 'an lee', why: "no member matches 'an lee' (did you mean Ann Lee?)"})]})];
  const msg33 = paint(awaiting(fresh(pair)));
  assert.deepEqual(offerButtons(msg33, 1, 'member').map(text), ['Raj Patel', 'Raja Patil']);
  assert.deepEqual(offerButtons(msg33, 2, 'member').map(text), ['Ann Lee']);
  mark = requests.length;
  offerButtons(msg33, 1, 'member')[1].click();
  assert.equal(sentAfter(mark).length, 0, 'nothing is sent: the server reads no bare name here');
  assert.equal(inputOf(msg33, 1, 'member').value, 'Raja Patil');
  assert.deepEqual(offerButtons(msg33, 1, 'member').map((b) => b.getAttribute('aria-pressed')), ['false', 'true']);
  assert.equal(statusLines(msg33).length, 2, 'step 2 still blocks: its sentence and the closing line');
  offerButtons(msg33, 1, 'member')[0].click();
  assert.equal(inputOf(msg33, 1, 'member').value, 'Raj Patel', 'another click changes the pick');
  assert.deepEqual(offerButtons(msg33, 1, 'member').map((b) => b.getAttribute('aria-pressed')), ['true', 'false']);
  offerButtons(msg33, 2, 'member')[0].click();
  assert.equal(msg33.querySelector('.reviewBlocked').hidden, true, 'nothing blocks any more');
  assert.equal(text(primary(msg33)), 'Apply changes');
  primary(msg33).click();
  assert.equal(sentAfter(mark).length, 1, 'both values in ONE reply');
  assert.equal(sentAfter(mark)[0].body.user_query,
    'change 1: inputs=member=Raj Patel; change 2: inputs=member=Ann Lee');
  assert.equal(w.tmComposeReviewEdits([{step: 1, fill: {member: 'Raj Patel'}}, {step: 2, fill: {member: 'Ann Lee'}}]),
    'change 1: inputs=member=Raj Patel; change 2: inputs=member=Ann Lee');
  idle();
  /* a name with no reply form on a one-value review (the server reads "yes" as the accept) fills too */
  const msg33b = paint(awaiting(one(['yes', 'Raj Patel'], [offerForm('Raj Patel')])));
  mark = requests.length;
  offerButtons(msg33b, 1, 'member')[0].click();
  assert.equal(sentAfter(mark).length, 0);
  assert.equal(inputOf(msg33b, 1, 'member').value, 'yes');
  primary(msg33b).click();
  assert.equal(sentAfter(mark)[0].body.user_query, 'change 1: inputs=member=yes');
  idle();

  /* ---- 34. keyboard, the states that take the offer away, and payloads without one -------------------------- */
  const msg34 = paint(awaiting(fresh([REPORT(['Raj Patel']), BLOCKED()[0]],
    {reply_forms: TO_AGENT.concat([offerForm('Raj Patel')])})));
  const [raj34] = offerButtons(msg34, 1, 'member');
  raj34.focus();
  assert.equal(d.activeElement, raj34, 'a button: reachable and operable from the keyboard');
  assert.equal(raj34.tabIndex, 0);
  toggle(skipOf(msg34, 1), true);
  assert.equal(raj34.disabled, true, 'a skipped step offers nothing');
  toggle(skipOf(msg34, 1), false);
  assert.equal(raj34.disabled, false);
  toggle(useOf(msg34, 1), false);
  assert.equal(step(msg34, 1).querySelector('.reviewFields').hidden, true, 'handed to the agent: its fields are hidden');
  toggle(useOf(msg34, 1), true);
  /* an optional refused value that is removed offers nothing while removed */
  const optional = REPORT(['Raj Patel']);
  optional.fields = [refusedRow(['Raj Patel'], {required: false})];
  const msg34c = paint(awaiting(fresh([optional], {split: false, reply_forms: [offerForm('Raj Patel')]})));
  removeOf(msg34c, 1, 'member').click();
  assert.equal(offerButtons(msg34c, 1, 'member')[0].disabled, true);
  mark = requests.length;
  offerButtons(msg34c, 1, 'member')[0].click();
  assert.equal(sentAfter(mark).length, 0);
  removeOf(msg34c, 1, 'member').click();
  assert.equal(offerButtons(msg34c, 1, 'member')[0].disabled, false);
  /* no suggestions, an older payload without the key, a field with declared choices, a value that is not text */
  for (const names of [[], undefined, 'Raj Patel', [7, '', '  ']]) {
    const plainMsg = paint(awaiting(one(names)));
    assert.equal(plainMsg.querySelector('.offeredValues'), null, JSON.stringify(names));
    assert.equal(inputOf(plainMsg, 1, 'member').value, 'rja patel');
  }
  assert.equal(paint(awaiting(fresh(BLOCKED()))).querySelector('.offeredValues'), null,
    'a refused value with declared choices keeps its select and no buttons');
  const given = REPORT(['Raj Patel']);
  given.fields = [refusedRow(['Raj Patel'], {state: 'missing', value: null})];
  assert.equal(paint(awaiting(fresh([given], {split: false}))).querySelector('.offeredValues'), null,
    'only a refused field offers values');
  /* the same name twice is one button */
  assert.deepEqual(offerButtons(paint(awaiting(one(['Raj Patel', 'Raj Patel', 'Ann Lee']))), 1, 'member').map(text),
    ['Raj Patel', 'Ann Lee']);

  assert.deepEqual(errors, [], 'jsdom reported errors');
}

main().then(() => process.exit(0), (err) => {
  console.error(err && err.stack || err);
  process.exit(1);
});
