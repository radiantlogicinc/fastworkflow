/* The chat page's Stop button and its "finishing" state (fix-sd2t.4), against the assembled page.

   Only the network edge (window.fetch) is replaced: the test scripts what the workflow server
   answers on /invoke_agent_stream (a response head and a body it feeds chunk by chunk),
   /stop_turn, /turns/<key> and /invoke_assistant, and records every request. Everything else is
   the page's own code: tmSend, tmStreamTurn and its frame reader, the stop control, tmPollTurn,
   tmRenderTurn, tmComposerState and the source switch.

   Time: the page's two stop delays are shrunk to values nothing else uses (so the harness can
   see which timers are the stop control's), and Date.now is offset to move the count-up. */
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

const BASE = 'http://127.0.0.1:39133';
const TICK_MS = 37, RETRY_MS = 41;       /* delays no other page timer uses */
const encoder = new TextEncoder();

/* ---- the scripted workflow server ---------------------------------------- */
const requests = [];                     /* {path, method, body} of every call to BASE */
const streams = [];                      /* scripted /invoke_agent_stream answers, in order */
const stopAnswers = [];                  /* scripted /stop_turn answers, in order */
let stopDefault = null;                  /* the answer when the queue is empty */
const turnAnswers = [];                  /* scripted GET /turns/<key> answers */
let assistantAnswer = null;

function jsonResponse(status, data, headers) {
  return {
    status, ok: status >= 200 && status < 300,
    headers: {get: (name) => (headers || {})[name] || null},
    json: () => Promise.resolve(data),
    text: () => Promise.resolve(JSON.stringify(data)),
  };
}

/* A streamed turn whose head and body the test controls. */
function scriptStream(headers) {
  const queue = [];
  let waiting = null;
  let head = null;
  function feed(item) {
    if (waiting) {
      const taker = waiting; waiting = null;
      if (item.error) taker.reject(item.error); else taker.resolve(item);
    } else { queue.push(item); }
  }
  const response = {
    status: 200, ok: true,
    headers: {get: (name) => (headers || {})[name] || null},
    json: () => Promise.resolve({}),
    text: () => Promise.resolve(''),
    body: {getReader: () => ({
      read: () => new Promise((resolve, reject) => {
        if (queue.length) {
          const item = queue.shift();
          if (item.error) reject(item.error); else resolve(item);
        } else { waiting = {resolve, reject}; }
      }),
      cancel: () => Promise.resolve(),
    })},
  };
  const stream = {
    promise: new Promise((resolve, reject) => { head = {resolve, reject}; }),
    open() { head.resolve(response); },
    answer(other) { head.resolve(other); },
    frame(obj) { feed({done: false, value: encoder.encode(JSON.stringify(obj) + '\n')}); },
    close() { feed({done: true}); },
    die(message) { feed({error: new Error(message)}); },
  };
  streams.push(stream);
  return stream;
}

function serve(url, options) {
  const route = url.slice(BASE.length);
  const method = (options && options.method) || 'GET';
  let body = null;
  if (options && options.body !== undefined) { body = JSON.parse(options.body); }
  requests.push({path: route, method, body});
  if (route === '/invoke_agent_stream') { return streams.shift().promise; }
  if (route === '/stop_turn') {
    const answer = stopAnswers.length ? stopAnswers.shift() : stopDefault;
    if (!answer) return new Promise(() => {});
    if (answer.networkError) return Promise.reject(new TypeError(answer.networkError));
    return Promise.resolve(jsonResponse(answer.status || 200, answer.data));
  }
  if (route.indexOf('/turns/') === 0) {
    const answer = turnAnswers.shift();
    if (!answer) return new Promise(() => {});
    return Promise.resolve(jsonResponse(answer.status || 200, answer.data));
  }
  if (route === '/invoke_assistant') { return assistantAnswer.promise; }
  return new Promise(() => {});          /* anything else: recorded, never answered */
}

/* ---- timers: which of the stop control's are alive ----------------------- */
const liveIntervals = new Map();         /* id -> delay */
const liveTimeouts = new Map();

const dom = new JSDOM(html, {
  runScripts: 'dangerously',
  url: 'http://127.0.0.1:39132/',
  virtualConsole,
  beforeParse(window) {
    window.TextDecoder = TextDecoder;
    window.fetch = (url, options) => {
      url = String(url);
      if (url.indexOf(BASE) === 0) { return serve(url, options); }
      return new Promise(() => {});      /* the chatbot's own API is not under test */
    };
    const setI = window.setInterval.bind(window), clearI = window.clearInterval.bind(window);
    const setT = window.setTimeout.bind(window), clearT = window.clearTimeout.bind(window);
    window.setInterval = (fn, delay, ...rest) => {
      const id = setI(fn, delay, ...rest); liveIntervals.set(id, delay); return id;
    };
    window.clearInterval = (id) => { liveIntervals.delete(id); clearI(id); };
    window.setTimeout = (fn, delay, ...rest) => {
      const id = setT((...args) => { liveTimeouts.delete(id); fn(...args); }, delay, ...rest);
      liveTimeouts.set(id, delay); return id;
    };
    window.clearTimeout = (id) => { liveTimeouts.delete(id); clearT(id); };
  },
});
const w = dom.window;
const d = w.document;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function until(fn, what) {
  for (let i = 0; i < 200; i++) { if (fn()) return; await sleep(10); }
  throw Error('Timed out: ' + what + ' | errors: ' + JSON.stringify(errors));
}
const countUpTimers = () => Array.from(liveIntervals.values()).filter((ms) => ms === TICK_MS).length;
const retryTimers = () => Array.from(liveTimeouts.values()).filter((ms) => ms === RETRY_MS).length;

(async () => {
  await sleep(100);
  assert.equal(w.TM_STOP_TICK_MS, 1000, 'the count-up ticks once a second');
  assert.equal(w.TM_STOP_RETRY_MS, 1000);
  assert.equal(w.TM_STOP_MAX_RETRIES, 5);
  w.TM_STOP_TICK_MS = TICK_MS;
  w.TM_STOP_RETRY_MS = RETRY_MS;

  assert.equal(w.tmFormatClock(0), '0:00');
  assert.equal(w.tmFormatClock(9999), '0:09');
  assert.equal(w.tmFormatClock(65000), '1:05');
  assert.equal(w.tmFormatClock(600000), '10:00');

  const stop = d.getElementById('chatStop');
  const send = d.getElementById('chatSend');
  const input = d.getElementById('chatInput');
  const notice = d.getElementById('stopNotice');
  const noticeText = () => notice.textContent.replace(/\s+/g, ' ').trim();
  const lastAgent = () => { const all = d.querySelectorAll('#chatLog .chatMsg'); return all[all.length - 1]; };
  const notes = (msg) => Array.from(msg.querySelectorAll('.actNote')).map((n) => n.textContent);
  const stopCalls = (from) => requests.slice(from || 0).filter((r) => r.path === '/stop_turn');
  const realNow = w.Date.now;
  let offset = 0;
  w.Date.now = () => realNow() + offset;

  /* the control itself: a real, labelled button beside Send, hidden with no turn */
  assert.equal(stop.tagName, 'BUTTON');
  assert.equal(stop.getAttribute('type'), 'button');
  assert.ok(stop.getAttribute('aria-label'));
  assert.equal(stop.parentNode, send.parentNode, 'Stop sits with the composer controls');
  assert.equal(stop.nextElementSibling, send, 'Stop comes before Send in the tab order');
  assert.equal(stop.hidden, true);
  assert.equal(notice.hidden, true);
  assert.equal(d.getElementById('stopNoticeLead').getAttribute('role'), 'status');
  assert.equal(d.getElementById('stopNoticeElapsed').closest('[aria-live]'), null,
    'the count-up is not announced every second');

  /* a connected page, as /initialize leaves it */
  w.tm.baseUrl = BASE;
  w.tm.token = 'token';
  w.tm.channelId = 'chatbot';
  w.tm.connected = true;
  d.getElementById('richAnswers').checked = false;   /* no card composing in this test */
  w.tmComposerState();
  assert.equal(send.disabled, false);
  assert.equal(stop.hidden, true, 'no Stop button on an idle page');

  function sendMessage(text, headers) {
    const stream = scriptStream(headers === undefined ? {'X-FW-Turn-Key': 'exec-' + text} : headers);
    input.value = text;
    w.tmSend();
    return stream;
  }
  const trace = (key, logical) => ({type: 'trace', seq: 0, turn_key: key, logical_turn_key: logical,
    data: {direction: 'agent_to_workflow', raw_command: 'list todos'}});
  const output = (key, logical, data) => ({type: 'output', seq: 9, turn_key: key,
    logical_turn_key: logical, data: Object.assign({turn_key: logical, status: 'completed',
      success: true, answer: 'Done.', command_outputs: []}, data || {})});
  function assertIdle(what) {
    assert.equal(stop.hidden, true, what + ': Stop is hidden');
    assert.equal(stop.disabled, false, what + ': Stop is not left disabled');
    assert.equal(notice.hidden, true, what + ': the finishing line is hidden');
    assert.equal(noticeText(), '(usually seconds; a slow model call can take a couple of minutes)',
      what + ': the finishing line holds no lead and no clock');
    assert.equal(countUpTimers(), 0, what + ': no count-up timer is left');
    assert.equal(retryTimers(), 0, what + ': no re-ask is left pending');
    assert.equal(w.tmStop, null, what + ': no stop control is left');
    assert.equal(w.tm.busy, false, what);
    assert.equal(send.disabled, false, what + ': Send is enabled');
    assert.equal(input.disabled, false, what + ': the composer is enabled');
  }

  /* ---- 1. the button appears while a turn streams, and goes with it ------ */
  let mark = requests.length;
  let stream = sendMessage('one');
  assert.equal(stop.hidden, false, 'Stop shows from the send, before the server answered');
  assert.equal(stop.disabled, false);
  assert.equal(send.disabled, true, 'Send is disabled while the turn runs (as before this change)');
  assert.equal(notice.hidden, true, 'no finishing line until Stop is pressed');
  stream.open();
  stream.frame(trace('exec-one', 'logical-one'));
  await until(() => lastAgent().querySelectorAll('.actRow').length === 1, 'the trace frame');
  assert.equal(stop.hidden, false);
  stream.frame(output('exec-one', 'logical-one'));
  await until(() => !w.tm.busy, 'turn one never finished');
  assertIdle('after the terminal frame');
  assert.match(lastAgent().querySelector('.bubble').textContent, /Done\./);
  assert.deepEqual(requests.slice(mark).map((r) => r.path), ['/invoke_agent_stream']);
  stream.close();

  /* ---- 2. a press: the key, the stopping state, the count-up, no polling - */
  mark = requests.length;
  stream = sendMessage('two');
  stream.open();
  stream.frame(trace('exec-two', 'logical-two'));
  await until(() => lastAgent().querySelectorAll('.actRow').length === 1, 'the trace frame');
  const turnTwo = lastAgent();
  stopAnswers.push({data: {channel_id: 'chatbot', turn_running: true, key_matched: true,
    stop_requested: true, reason: null, turn_key: 'exec-two', logical_turn_key: 'logical-two',
    kind: 'invoke_agent_stream'}});
  stop.click();
  assert.deepEqual(stopCalls(mark).map((r) => [r.method, r.body]),
    [['POST', {turn_key: 'exec-two'}]], 'the press posts the execution key the page holds');
  assert.equal(stop.hidden, false);
  assert.equal(stop.disabled, true, 'Stop is disabled while stopping');
  assert.equal(send.disabled, true);
  assert.equal(input.disabled, true);
  assert.equal(notice.hidden, false);
  assert.equal(noticeText(), 'Previous turn is finishing… 0:00 ' +
    '(usually seconds; a slow model call can take a couple of minutes)');
  assert.equal(countUpTimers(), 1, 'ONE timer drives the count-up');
  /* a second press does nothing */
  stop.click();
  w.tmStop.press();
  assert.equal(stopCalls(mark).length, 1);
  assert.equal(countUpTimers(), 1);
  /* it counts UP, from the press, on the clock */
  offset = 14000;
  await until(() => /… 0:14 \(/.test(noticeText()), 'the count-up never reached 0:14: ' + noticeText());
  offset = 75000;
  await until(() => /… 1:15 \(/.test(noticeText()), 'the count-up never reached 1:15: ' + noticeText());
  offset = 200000;
  await until(() => /… 3:20 \(/.test(noticeText()), 'the count-up never passed two minutes: ' + noticeText());
  /* the recorded stop is said once, without promising an early end */
  assert.equal(notes(turnTwo).filter((t) => /^Stop requested\./.test(t)).length, 1);
  assert.equal(retryTimers(), 0, 'a recorded stop is not asked again');
  /* no polling: the stream it holds and the one /stop_turn call, nothing else */
  await sleep(150);
  assert.deepEqual(requests.slice(mark).map((r) => r.path), ['/invoke_agent_stream', '/stop_turn'],
    'while stopping the page asks the workflow server nothing else');
  assert.equal(stop.disabled, true, 'still stopping until the terminal frame');
  /* the terminal frame ends it and the stopped answer is drawn as any answer */
  stream.frame(output('exec-two', 'logical-two', {answer:
    'Stopped at your request.\n\nCommands run before the stop:\n\n- list_todos: ok'}));
  await until(() => !w.tm.busy, 'the stopped turn never finished');
  assertIdle('after a stopped turn');
  assert.match(turnTwo.querySelector('.bubble').textContent, /Stopped at your request\./);
  assert.match(turnTwo.querySelector('.bubble').textContent, /Commands run before the stop:/);
  assert.match(turnTwo.querySelector('.bubble').textContent, /list_todos/);
  assert.match(turnTwo.querySelector('.actState').textContent, /completed/);
  offset = 900000;
  await sleep(120);
  assert.equal(noticeText(), '(usually seconds; a slow model call can take a couple of minutes)',
    'nothing ticks after the turn');
  assert.deepEqual(requests.slice(mark).filter((r) => r.path !== '/invoke_agent_stream')
    .map((r) => r.path), ['/stop_turn'], 'and nothing was polled after it either');
  stream.close();
  offset = 0;

  /* ---- 3. pressed before the server named the turn: no body key, retried - */
  mark = requests.length;
  stream = sendMessage('three');
  const starting = {data: {channel_id: 'chatbot', turn_running: true, key_matched: null,
    stop_requested: false, reason: 'turn_starting', turn_key: 'exec-three', logical_turn_key: null,
    kind: 'invoke_agent_stream'}};
  stopAnswers.push(starting);
  stop.click();                                    /* the response head has not arrived */
  assert.deepEqual(stopCalls(mark).map((r) => r.body), [{}], 'no key held: none is sent');
  stream.open();                                   /* now the header names the execution */
  stopAnswers.push({data: Object.assign({}, starting.data, {reason: 'turn_not_in_flight',
    key_matched: true, logical_turn_key: 'logical-three'})});
  stopAnswers.push({data: Object.assign({}, starting.data, {stop_requested: true, reason: null,
    key_matched: true, logical_turn_key: 'logical-three'})});
  await until(() => stopCalls(mark).length === 3, 'the stop was not asked again: ' + stopCalls(mark).length);
  assert.deepEqual(stopCalls(mark).slice(1).map((r) => r.body),
    [{turn_key: 'exec-three'}, {turn_key: 'exec-three'}], 'a re-ask carries the key learnt since');
  await sleep(150);
  assert.equal(stopCalls(mark).length, 3, 'a recorded stop ends the re-asking');
  assert.equal(retryTimers(), 0);
  assert.equal(stop.disabled, true);
  assert.equal(notice.hidden, false);
  stream.frame(output('exec-three', 'logical-three', {answer: 'Stopped at your request.'}));
  await until(() => !w.tm.busy, 'turn three never finished');
  assertIdle('after a retried stop');
  stream.close();

  /* ---- 4. "not yet" for ever: a bounded number of asks, then a notice ---- */
  mark = requests.length;
  stream = sendMessage('four');
  stream.open();
  stream.frame(trace('exec-four', 'logical-four'));
  await until(() => lastAgent().querySelectorAll('.actRow').length === 1, 'the trace frame');
  const turnFour = lastAgent();
  stopDefault = starting;
  stop.click();
  await until(() => stop.disabled === false, 'the page never gave up asking');
  assert.equal(stopCalls(mark).length, 1 + w.TM_STOP_MAX_RETRIES, 'one ask and five re-asks, no more');
  await sleep(200);
  assert.equal(stopCalls(mark).length, 6, 'no ask after giving up');
  assert.equal(stop.hidden, false, 'the turn still streams, so Stop is offered again');
  assert.equal(notice.hidden, true);
  assert.equal(countUpTimers(), 0);
  assert.equal(retryTimers(), 0);
  assert.equal(send.disabled, true, 'Send stays disabled: the turn is still running');
  assert.equal(notes(turnFour).filter((t) => /could not record the stop/.test(t)).length, 1);

  /* ---- 5. answers that stop nothing leave the stopping state, with why --- */
  stopDefault = null;
  const refused = (reason, more) => ({data: Object.assign({channel_id: 'chatbot',
    turn_running: reason !== 'no_turn_running', key_matched: null, stop_requested: false,
    reason, turn_key: null, logical_turn_key: null, kind: null}, more || {})});
  const cases = [
    [refused('no_turn_running', {key_matched: false}), /no turn is running on the server/],
    [refused('key_mismatch', {key_matched: false}), /running a different turn/],
    [refused('not_a_conversational_turn', {kind: 'perform_action'}), /startup or direct command/],
    [{status: 404, data: {detail: 'User session not found: chatbot'}}, /no live session/],
    [{status: 401, data: {detail: 'Invalid token'}}, /refused the request \(HTTP 401\)/],
    [{networkError: 'Failed to fetch'}, /could not reach the workflow server \(Failed to fetch\)/],
  ];
  for (const [answer, said] of cases) {
    const before = notes(turnFour).length;
    const calls = stopCalls(mark).length;
    stopAnswers.push(answer);
    stop.click();
    assert.equal(stop.disabled, true);
    assert.equal(notice.hidden, false);
    await until(() => stop.disabled === false, 'never left the stopping state for ' + said);
    assert.equal(stopCalls(mark).length, calls + 1, 'asked once for ' + said);
    assert.equal(stop.hidden, false, 'the turn still streams: Stop is pressable again');
    assert.equal(notice.hidden, true);
    assert.equal(countUpTimers(), 0, 'the count-up stopped for ' + said);
    assert.equal(retryTimers(), 0);
    assert.equal(send.disabled, true);
    const added = notes(turnFour).slice(before);
    assert.equal(added.length, 1, 'one line says why: ' + JSON.stringify(added));
    assert.match(added[0], said);
    assert.match(added[0], /^Stop: /);
  }
  assert.equal(turnFour.className, 'chatMsg agent', 'a refused stop is a note, not a failed turn');
  assert.deepEqual(requests.slice(mark).map((r) => r.path).filter((p) => p !== '/stop_turn'),
    ['/invoke_agent_stream'], 'none of this polled anything');
  /* the turn waits for the user: the stream ends with the question, nothing is left of the stop */
  stopAnswers.push({data: {stop_requested: true, reason: null}});
  stop.click();
  await until(() => notes(turnFour).some((t) => /^Stop requested\./.test(t)), 'the recorded stop');
  stream.frame(output('exec-four', 'logical-four', {status: 'awaiting_user',
    answer: 'Which list do you mean?'}));
  await until(() => !w.tm.busy, 'the question never ended the turn');
  assertIdle('after a turn that asks the user');
  assert.match(turnFour.querySelector('.actState').textContent, /waiting for your reply/);
  assert.match(turnFour.textContent, /Which list do you mean\?/);
  stream.close();

  /* ---- 6. an error frame, a refused submit, a "/" turn -------------------- */
  stream = sendMessage('five');
  stream.open();
  stopAnswers.push({data: {stop_requested: true, reason: null}});
  stop.click();
  await until(() => notes(lastAgent()).some((t) => /^Stop requested\./.test(t)), 'the recorded stop');
  stream.frame({type: 'error', seq: 1, turn_key: 'exec-five', data: {detail: 'the model is down'}});
  stream.close();
  await until(() => !w.tm.busy, 'the failed turn never ended');
  assertIdle('after an error frame');
  assert.match(lastAgent().textContent, /The turn failed on the server: the model is down/);

  stream = sendMessage('six');
  stop.click();                                    /* pressed, never answered (stopDefault null) */
  assert.equal(countUpTimers(), 1);
  stream.answer(jsonResponse(409, {detail: 'busy', turn_key: 'exec-other'}));
  await until(() => !w.tm.busy, 'the refused submit never ended');
  assertIdle('after a 409');
  assert.match(lastAgent().textContent, /Another turn is already in progress/);

  /* a busy page sends nothing: the composer is the one gate, as before */
  stream = sendMessage('seven');
  stop.click();                                    /* stopping, and left so for the next part */
  mark = requests.length;
  input.value = 'a second message';
  w.tmSend();
  assert.equal(requests.length, mark, 'a busy page sends nothing');
  input.value = '';

  /* ---- 7. the source changes under a stopping turn ------------------------ */
  assert.equal(stop.disabled, true);
  assert.equal(countUpTimers(), 1);
  const epochBefore = w.tm.epoch;
  w.resetSourceScopedState();
  assert.equal(w.tm.epoch, epochBefore + 1);
  assert.equal(stop.hidden, true, 'the switch hides Stop');
  assert.equal(notice.hidden, true);
  assert.equal(countUpTimers(), 0, 'no timer survives the source it was started under');
  assert.equal(retryTimers(), 0);
  assert.equal(w.tmStop, null);
  /* and a bare epoch change is caught by the timer's own check */
  w.tm.baseUrl = BASE; w.tm.token = 'token'; w.tm.channelId = 'chatbot'; w.tm.connected = true;
  w.tmComposerState();
  stream = sendMessage('eight');
  stream.open();
  stopDefault = starting;                          /* keeps a re-ask pending */
  mark = requests.length;
  stop.click();
  await until(() => stopCalls(mark).length >= 2, 'the re-ask');
  assert.equal(countUpTimers(), 1);
  w.tm.epoch += 1;
  await until(() => countUpTimers() === 0, 'the count-up outlived the epoch');
  assert.equal(retryTimers(), 0, 'the pending re-ask went with it');
  const asked = stopCalls(mark).length;
  await sleep(200);
  assert.equal(stopCalls(mark).length, asked, 'nothing is asked after the epoch changed');
  assert.equal(stop.hidden, true);
  assert.equal(notice.hidden, true);
  stopDefault = null;
  w.tm.busy = false;                               /* what the real switch does (above) */
  w.tmComposerState();

  /* ---- 8. the stream dies while stopping: the existing recovery ends it --- */
  mark = requests.length;
  stream = sendMessage('nine');
  stream.open();
  stream.frame(trace('exec-nine', 'logical-nine'));
  await until(() => lastAgent().querySelectorAll('.actRow').length === 1, 'the trace frame');
  const turnNine = lastAgent();
  stopAnswers.push({data: {stop_requested: true, reason: null}});
  stop.click();
  await until(() => notes(turnNine).some((t) => /^Stop requested\./.test(t)), 'the recorded stop');
  assert.equal(requests.slice(mark).filter((r) => r.path.indexOf('/turns/') === 0).length, 0,
    'no read of the turn while its stream is alive');
  stream.die('network down');
  await until(() => /recovering/.test(turnNine.querySelector('.actState').textContent), 'recovery');
  assert.equal(stop.disabled, true, 'still finishing while the record is read');
  assert.equal(notice.hidden, false);
  assert.equal(countUpTimers(), 1);
  turnAnswers.push({data: {exec_state: 'running', logical_turn_key: 'logical-nine'}});
  turnAnswers.push({data: {exec_state: 'done', logical_turn_key: 'logical-nine', turn_key: 'logical-nine',
    status: 'completed', success: true, answer: 'Stopped at your request.', command_outputs: []}});
  for (let i = 0; i < 400 && w.tm.busy; i++) { await sleep(10); }
  assert.equal(w.tm.busy, false, 'the recovery poll never finished');
  assertIdle('after a recovered turn');
  assert.match(turnNine.querySelector('.bubble').textContent, /Stopped at your request\./);
  const reads = requests.slice(mark).map((r) => r.method + ' ' + r.path);
  assert.deepEqual(reads, ['POST /invoke_agent_stream', 'POST /stop_turn',
    'GET /turns/logical-nine', 'GET /turns/logical-nine'],
    'only the existing dead-stream fallback reads the turn');

  /* the recovery poll timing out ends it too */
  stream = sendMessage('ten');
  stream.open();
  stream.frame(trace('exec-ten', 'logical-ten'));
  await until(() => lastAgent().querySelectorAll('.actRow').length === 1, 'the trace frame');
  const turnTen = lastAgent();
  stopAnswers.push({data: {stop_requested: true, reason: null}});
  stop.click();
  await until(() => notes(turnTen).some((t) => /^Stop requested\./.test(t)), 'the recorded stop');
  stream.close();                                  /* the body ends with no terminal frame */
  await until(() => /recovering/.test(turnTen.querySelector('.actState').textContent), 'recovery');
  assert.equal(countUpTimers(), 1);
  offset = 400000;                                 /* past the poll's five minutes */
  for (let i = 0; i < 400 && w.tm.busy; i++) { await sleep(10); }
  assert.equal(w.tm.busy, false, 'the recovery poll never timed out');
  assertIdle('after a recovery that timed out');
  assert.match(turnTen.textContent, /Timed out waiting for the turn to finish/);
  offset = 0;

  /* ---- 9. a "/" turn does not stream, so it offers no Stop --------------- */
  let settle = null;
  assistantAnswer = {promise: new Promise((resolve) => { settle = resolve; })};
  input.value = '/list todos';
  w.tmSend();
  assert.equal(w.tm.busy, true);
  assert.equal(stop.hidden, true, 'no Stop for a deterministic turn');
  assert.equal(w.tmStop, null);
  settle(jsonResponse(200, {turn_key: 'logical-slash', status: 'completed', success: true,
    answer: 'Two todos.', command_outputs: []}));
  await until(() => !w.tm.busy, 'the "/" turn never finished');
  assertIdle('after a "/" turn');

  w.Date.now = realNow;
  assert.deepEqual(errors, []);
  w.close();
  process.exit(0);
})().catch((e) => { process.stderr.write(e.stack + '\n'); process.exit(1); });
