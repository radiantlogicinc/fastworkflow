/* The debug page draws a turn by its stages (span contract 63, bd
 * fix-qjne.34: fw.split, fw.resolve, fw.run > fw.run.part > fw.step >
 * fw.command, fw.answer), through the real page against a real server. A span
 * node's feedback anchor is its own span id; the turn-wide record (what was
 * recorded, the execution ledger) sits on the Run stage. */
const assert = require('node:assert/strict');
const {JSDOM, VirtualConsole} = require(process.argv[2] + '/node_modules/jsdom');
const url = process.argv[3], newTurn = process.argv[4], reviewedTurn = process.argv[5];
const errors = [];
const virtualConsole = new VirtualConsole();
virtualConsole.on('jsdomError', e => { if (e.type !== 'css-parsing') errors.push(e.message); });

(async () => {
  const dom = await JSDOM.fromURL(url, {runScripts: 'dangerously', virtualConsole,
    beforeParse(window) {
      window.fetch = (path, options) => fetch(new URL(path, url), options);
    }});
  const w = dom.window, d = w.document;
  async function until(fn, what) {
    for (let i = 0; i < 200; i++) { if (fn()) return; await new Promise(r => setTimeout(r, 50)); }
    throw Error('Timed out: ' + what + ' | detail=' +
      d.getElementById('detail').textContent.slice(0, 800) + ' | errors: ' + JSON.stringify(errors));
  }
  const rows = () => [...d.querySelectorAll('#detail .wfRow')]
    .map(r => r.getAttribute('aria-label').replace(/^Inspect /, ''));
  const row = label => [...d.querySelectorAll('#detail .wfRow')]
    .find(r => r.getAttribute('aria-label').startsWith('Inspect ' + label));
  const heading = () => (d.querySelector('#detail .levelHead h2') || {}).textContent || '';
  async function open(label) {
    const target = row(label);
    assert.ok(target, 'a row "' + label + '" among ' + JSON.stringify(rows()));
    target.click();
    await until(() => heading().startsWith(label), 'the level ' + label);
  }

  /* ---- a new turn: its stages, parts, steps and commands --------------- */
  w.selectTurn(newTurn);
  await until(() => rows().length && row('Split'), 'the new turn to open');
  assert.deepEqual(rows().map(label => label.split(' · ')[0]), ['Split', 'Resolve', 'Run', 'Answer'],
    'the new turn is drawn by its stages: ' + JSON.stringify(rows()));
  assert.ok(rows().some(label => label.startsWith('Answer')), 'the answer stage');
  await open('Answer');
  assert.ok(rows().some(label => label === 'LLM call · conversation summary'),
    'the summary call is labelled by its purpose: ' + JSON.stringify(rows()));
  w.selectTurn(newTurn);
  await until(() => row('Run'), 'the new turn again');
  await open('Run');
  assert.deepEqual(Array.from(w.feedbackAnchor(w.state.path[w.state.path.length - 1])), ['n-run'],
    'a stage node anchors on its own span');
  assert.ok(d.querySelector('#detail details.ledgerDisclosure'), 'the execution ledger sits on the Run stage');
  assert.ok(rows()[0].startsWith('Part 1 · find_person · ran'), 'the run part: ' + JSON.stringify(rows()));
  await open('Part 1');
  const partRows = rows().map(label => label.split(' · ')[0]);
  assert.deepEqual(partRows, ['Planning', 'Step 1', 'Question'], 'the part holds its plan, step and question: '
    + JSON.stringify(rows()));
  assert.ok(rows()[1].indexOf('find_person') !== -1, 'the step shows its command: ' + rows()[1]);
  await open('Step 1');
  assert.ok(rows().some(label => label.startsWith('Command · find_person')),
    'the step holds its command: ' + JSON.stringify(rows()));
  assert.ok(rows().some(label => label === 'LLM call · agent step'), 'and its agent call: ' + JSON.stringify(rows()));
  assert.deepEqual(Array.from(w.feedbackAnchor(w.state.path[w.state.path.length - 1])), ['n-step'],
    'a step node anchors on its own span');

  /* ---- a reviewed ad hoc step (span contract 65, bd fix-5puk) --------- */
  /* The review's starting plan is shown, not run: "Planning (review)", never "Replanning"; the
     run's plan of the step is its "Planning", and a plan made again after a question "Replanning". */
  w.selectTurn(reviewedTurn);
  await until(() => row('Review'), 'the reviewed turn to open');
  await open('Review');
  assert.deepEqual(rows(), ['Planning (review)'], 'the review holds its starting plan: ' + JSON.stringify(rows()));
  await open('Planning (review)');
  assert.ok(rows().some(label => label === 'LLM call · planning (review)'),
    'the review plan\'s model call is labelled by it: ' + JSON.stringify(rows()));
  w.selectTurn(reviewedTurn);
  await until(() => row('Run'), 'the reviewed turn again');
  await open('Run');
  await open('Part 1');
  assert.deepEqual(rows().map(label => label.split(' · ')[0]), ['Planning', 'Step 1', 'Replanning'],
    'the run part holds the run\'s plan, its step and the re-plan: ' + JSON.stringify(rows()));

  /* ---- a model call is named by what it recorded first (bd fix-xmir) -- */
  /* Its `role` (the model setting it was made with) before the span it sits under: the remote decision model under
     fw.intent matches a command, and under fw.parameters it checks a value; neither is the span's own work. */
  const parents = {
    pi: {span_id: 'pi', name: 'fw.intent', attributes: {}},
    pp: {span_id: 'pp', name: 'fw.parameters', attributes: {}},
    pg: {span_id: 'pg', name: 'fw.split.gate', attributes: {}},
    pl: {span_id: 'pl', name: 'fw.plan', attributes: {trigger: 'initial'}}
  };
  const call = (parent, attributes) => w.llmCallLabel(
    {span_id: 'c', name: 'fw.llm.call', parent_span_id: parent, attributes: attributes}, parents);
  assert.equal(call('pi', {role: 'JEV'}), 'remote command match');
  assert.equal(call('pp', {role: 'JEV'}), 'remote decision model');
  assert.equal(call('pp', {role: 'LLM_PARAM_EXTRACTION'}), 'parameter extraction');
  assert.equal(call('pg', {role: 'JEV'}), 'one-job gate', 'the gate keeps its name');
  assert.equal(call('pl', {role: 'LLM_PLANNER'}), 'planning', 'a role that says nothing leaves it to the parent');
  assert.equal(call('pi', {}), 'which command', 'no role: the parent names the call (the decision of which command)');
  assert.equal(call('pp', {}), 'parameter extraction');

  /* ---- a composite command's sibling calls on its fw.command pane ------ */
  const command = attributes => ({span_id: 'k', name: 'fw.command', command_name: 'Library/fine_review',
    status: 'ok', attributes: attributes});
  const composite = d.createElement('div');
  w.renderSpanLevel(composite, command({raw_command: 'fine_review member=m7', sibling_call_count: 3,
    sibling_calls: [
      {command: 'Library/find_member', writes: false, calls: 1, failed: 0, refused: 0, ms: 0.5},
      {command: 'Library/waive_fine', writes: true, calls: 2, failed: 1, refused: 0, ms: 1200}]}), '');
  const blocks = [...composite.querySelectorAll('.msgBlock')].map(block => block.textContent);
  assert.ok(blocks.some(text => text.startsWith('command text')), 'the command text label: ' + JSON.stringify(blocks));
  const siblings = blocks.find(text => text.startsWith('sibling calls')) || '';
  assert.ok(siblings.includes('Library/find_member · 1 call · 0 failed · 0 refused · 0.50 ms'), siblings);
  assert.ok(siblings.includes('Library/waive_fine · 2 calls · 1 failed · 0 refused · 1.20 s'), siblings);
  const plain = d.createElement('div');
  w.renderSpanLevel(plain, command({raw_command: 'find_member m7', sibling_call_count: 0, sibling_calls: []}), '');
  assert.ok(![...plain.querySelectorAll('.msgBlock')].some(block => block.textContent.startsWith('sibling calls')),
    'a command that called none shows no sibling calls');

  assert.deepEqual(errors, []);
  process.exit(0);
})().catch(e => {
  process.stderr.write(String((e && e.stack) || e) + '\n');
  process.exit(1);
});
