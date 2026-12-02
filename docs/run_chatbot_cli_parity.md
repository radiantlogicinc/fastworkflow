# `fastworkflow run_chatbot` — CLI parity table [R24]

The chatbot's chat (test) mode drives the same FastAPI server surface the CLI
drives (`/initialize`, `/invoke_agent`, `/invoke_assistant`,
`/new_conversation`). This table lists what remains **CLI-only** and why.

The chatbot manages the connection itself: it spawns the workflow's server,
mints its session via `/initialize`, and uses one fixed `channel_id`
(`chatbot`) so history accumulates in one place across launches — the
developer never types a URL, token, or channel. The Advanced panel exists
only for connecting to an externally managed server.

Startup commands, startup actions, and per-session context JSON are
deliberately **not** exposed by the chat UI: the session is driven by what the
user types, so pre-seeding it from a form makes no sense in an interactive UX.
They remain server-launch decisions (`run_fastapi_mcp` flags) and programmatic
`/initialize` request fields. The one exception is the workflow's own
`startup_action.json`: with no startup flag given and none in the `/initialize`
request, every entry point (the chat page's server included) runs it when a
session starts.

| Capability | CLI | Chatbot chat mode | Notes |
|---|---|---|---|
| Agent-mode chat | `fastworkflow run_cli <wf>` | Yes — messages go to `/invoke_agent` | Auto-connected on launch |
| Deterministic execution | `/`-prefixed message at the prompt, or `--assistant` | Yes — a message starting with `/` goes to `/invoke_assistant` | Same `/` convention as the CLI |
| New conversation | `//new` at the CLI prompt | Yes — the **New conversation** header button calls `POST /new_conversation` | |
| Workflow selection | `run`/`train`/`build` commands take a positional workflow path; `run_chatbot` does not | Yes — pick from the browser (bundled examples + directory browser); switchable at runtime | Workflow selection is deliberately browser-owned for `run_chatbot` |
| Per-session startup command | `--startup_command` | **Not offered** — no chat-UI input | Set it on the server (`run_fastapi_mcp --startup_command`), or POST `/initialize` yourself. If the server has one, the chatbot renders that first turn rather than hiding it |
| Per-session startup action | `--startup_action <file.json>` | **Not offered** — no chat-UI input, but the workflow's `startup_action.json` runs by itself | Same: server flag, or the `/initialize` `startup_action` field via curl/Swagger (mutually exclusive with `startup_command`, 400 if both) |
| Per-session workflow context | `--context '<json>'` | **Not offered** — no chat-UI input | The `/initialize` `context` field still exists for programmatic callers; it applies only on the call that creates the session |
| Structured results | Prints the response text and an artifacts table; the typed `Signature.Output` is not drawn | Yes — a card per turn built from `command_response.output` and `GET /command_schemas`, with no model call (stat strip, tables, badges, collapsed supporting lookups); shown in a side panel behind a **Show results (N)** link under the whole answer | `ui` hints (`hidden`, `hero`, `format`, `table`) apply only here |
| Composed answer card | Not offered | Yes, with an `LLM_RESPONSE_GEN` model and the **Rich answers** switch: composed automatically (a lead and sections, tables capped at 8 rows, a footer line per result group no block shows), once, on a non-`/` turn with more than one primary result or an answer over 400 characters (`POST /compose_answer_card`); the plain answer shows until the card arrives | Sends the turn's command outputs to that model; every value on the card is read from the turn's data. Absent when the variable is unset |
| `/` parameter form | The error text; the user retypes `/command name=value` | Yes — a form of the command's `Input` fields built from the `parameter_request` artifact; **Run** sends `/command name=value ...`, no model call | A password / `writeOnly` parameter is not collected: the form shows a note instead of a field and leaves it out of the command (a required one disables **Run**). Shown only on the latest message |
| Ambiguous `/` command | The error text; the user retypes | Yes — the which-command question (`question_kind` `plan_choice`, the same card the plan path uses): one button per candidate (sends the command's name), **None of these** (`none`: every command is then listed), **Cancel** (`cancel`) | No model call |
| Approval of a command | Types `yes`, `always` or `no` | Yes — an Approve / Always allow / Decline card built from the `approval` artifact (`yes`, `always`, `no`); **Always allow** is hidden when the server has no identity to grant to. A grant made in the chat page is the chat's own (`channel:<user>:chat`) and does not apply in the CLI, and the reverse; `/approvals` and `/revoke_approval <command>` list and revoke only the current side's grants; neither side's grant is used by an unattended run | Covers an agent's call and a `/` command the user typed. No model call |
| Sub-task and plan review | Types `yes`, `no` or `change N: ...` / `drop N`; a part that fits several commands is asked which one is meant before the review, so no step lists other plans; `step N: use NAME` switches a step to any planning or execution command of the workflow, and asks again for a name that resolves to nothing. A value a step lacks is shown in the review, not asked before it (bd fix-tlny.5), and given with `change N: <name>=<value>`; a step that cannot run as shown (a value missing or refused) is named on its line, and `yes` is refused while one is | Yes — an editable form of the steps; each bound step's declared values are drawn with their state (a missing one marked required and empty, a refused one with its reason and, when optional, **Remove**, optional ones under **More values**), and **Run as shown** is disabled while a step cannot run, with the server's sentences above the buttons (bd fix-tlny.8). Sends `yes`, `no` or the edits in ONE reply (`change N: goal=...`, `change N: inputs=<name>=<value>` for a value given, `change N: <name>=none` for a removal, `drop N`). It refuses, with a note, the edits the server's reply grammar cannot take as written (`none`/`null`, a value with both quote kinds that would split; see the README) | No model call; the card and the text read one rule (`review_proposals.blocks`) |
| Hand a reviewed step to the agent | Types `agent N`; `step N: use NAME` puts a command back on a step handed over earlier | Yes — the **Use <command>** checkbox on each bound step: unticked, its values are hidden and not sent, the reply carries `agent N`; a step that arrived handed over shows it unticked, and ticking it sends `step N: use <command>` | Same forms, read in code. With no agent model the step is not run and comes back with a suggested plan, and both sides say so |
| Starting plan of an agent step | Types `starting plan N: <steps>` (the rest of the reply, new lines and `;` included; after any other edits, since it takes the rest) or `starting plan N: reset` to restore the planner's; the review shows each step's plan under it (bd fix-5puk) | Yes — a collapsed **Starting plan** box under a step that goes to the agent, holding the plan in a growing textarea (an "edited" chip and **Use the planner's plan** when the user wrote it); a changed plan makes the button **Apply changes** and is sent as `starting plan N: <text>` after every other edit, each on its own line. A step that reads an earlier step shows only the line that its plan is made when it runs; unticking **Use <command>** shows that the plan is made when the changes are applied | Same forms, read in code before every other reader. With no agent model the box says it is a suggested plan that is not run here |
| Don't split | Types `don't split` | Yes — **Don't split** under the request as written, on a review that came from a split; sends `don't split` and discards any edits on the card | Same reply, read in code. With no agent model the request is not run and a suggested plan is returned, and both sides say so |
| Agent planning-command input refused | Types the missing value | Yes — a form of only the asked `Input` fields; sends `<field name>: <value>` lines | No model call |
| Cancel a pending question, review or approval | `//cancel` at the prompt, sending the chat page's own replies: a blocked `ask_user` question ends as the engine's "Command cancelled" result; an open review or approval is answered `no`; an open command (missing value, ambiguous command) is answered `abort`. "Nothing to cancel." when nothing is pending. A plain `cancel` typed at a prompt reaches the workflow under its own rules | Yes — Cancel on the parameter form and the ambiguity card sends `abort`; Cancel / Decline on a review or approval sends `no` | `ChatSession.cancel_pending_prompt`. The page has no cancel for a plain `ask_user` question (the user types, and a Jev-read abort is honoured); the CLI's is deterministic. Neither side calls `/cancel_pending` |
| Stop a running turn | The first Ctrl-C at the wait asks the turn to stop and keeps waiting ("Stop requested. ...") | Yes: the **Stop** button beside Send posts `POST /stop_turn`; the page shows "Previous turn is finishing…" with a count-up and waits for the turn's terminal frame on the stream it holds (no polling). Not shown for a `/` message | One engine rule (`WorkflowExecutionContext.request_stop`): a free-form agent run ends at its next step and the turn completes with a code-written answer (`Stopped at your request.` and the commands it ran). The model call or command in flight is not cut short, a planning command runs to its end, and a `/` turn or a session with no agent model ignores it |
| Stop waiting on a running turn | A second Ctrl-C at the wait (or a first one with nothing to stop) returns to the prompt; a Ctrl-C at an idle prompt exits as before, except that one Ctrl-C landing after a stopped turn has already ended is ignored with a note | The browser abandons the request; the server keeps the turn and the page reads it back (wait-or-defer, never wait-or-abort). The page has no second press: the channel stays busy until the turn ends | The engine cannot abort what is in flight. CLI: the turn finishes in the background, its side effects happen, its output is discarded (queues cleared, later puts dropped), an `ask_user` it reaches is cancelled, and the next message runs after it; a prompt the abandoned turn leaves pending (approval, review, open command) is cancelled before the next message is read |
| Per-turn limit | `--timeout_seconds N` (default off): as the second Ctrl-C after N seconds (no stop is asked for first), naming the limit | The request's `timeout_seconds` (default 60): a delivery deadline; the turn keeps running and is read back with `get_turn` | Same name and meaning (stop waiting, not abort); the CLI has nothing to read a discarded turn back with |
| Agent `ask_user` question | Types the answer | Yes, with `LLM_RESPONSE_GEN` and **Rich answers**: a form composed from the question, with options taken only from the turn's data (`POST /compose_question_form`); **Edit in composer** copies the answers into the composer | The plain question and the composer stay usable; no model means no form |
| Insights distillation | `fastworkflow run_cli --generate_insights` | **CLI-only — explicitly out of scope** per the design decision log [R24] | Teacher/student comparison needs the interactive CLI loop |
| Environment/passwords selection | Other workflow commands retain their existing env-file arguments; `run_chatbot` does not | Auto-detected from the workflow directory, then the bundled `examples/` parent for bundled workflows. If either file is missing, choose files in the browser or create workflow-local copies from the bundled templates | Selected file contents are copied to owner-only workflow-local files; browser paths are never sent to the server |
| Bind address / port | `run_fastapi_mcp --host/--port` | **CLI-only** — a chatbot-spawned server is always `127.0.0.1` [R19]; any wider bind is a command-line decision on `run_fastapi_mcp` itself | Never a chatbot UI option |
| Approval surface | `run_fastapi_mcp --chat_approval_surface` | The auto-spawned loopback server is always started with `--chat_approval_surface channel` (a plain `yes` approves, as the CLI does; no token). Pinned explicitly because the server's own default is now the strict `host` surface (a standalone server refuses an approval-gated command without signed JWTs); a pinning test covers the spawn command. The page does send an `approval_token` back when a server delivers one with the approval prompt (`host`), and never shows or stores it | Not a chatbot UI option |
| JWT posture | `run_fastapi_mcp --expect_encrypted_jwt` | The auto-spawned loopback server runs unsigned dev JWTs by default (owner decision amending [R19] — the chatbot mints its own tokens via `/initialize`); `run_chatbot --expect-encrypted-jwt` restores signed mode (paste a token in the Advanced panel) | |
| Training | `fastworkflow train` | Yes — the picker's **Train** button (`POST /api/train`) spawns a detached `fastworkflow train` for a local workflow (refused for bundled examples; one run at a time; survives chatbot exit; log + pid under the workflow's state dir) | Train metrics land in the observability store (Phase 6) |
| Build / refine | `fastworkflow build/refine` | **CLI-only** | Out of scope |
| Store maintenance | `run_chatbot` has no maintenance flags | **Tools → Archived conversations** copies selected conversations into read-only files and removes their turns from the live database. Delete on that page removes an archived conversation. A conversation that belongs to an experiment is archived with the experiment | Training runs, diagnostics, and monotonic conversation counters are left in place |

## Launching

Everything automatic (server spawned, chat auto-connected):

```bash
fastworkflow run_chatbot                 # pick the workflow in the browser
```

Pin the spawned server's port, or require signed tokens:

```bash
fastworkflow run_chatbot --server-port 8000
fastworkflow run_chatbot --expect-encrypted-jwt
```

The spawned server always binds `127.0.0.1`, gets CORS pinned to loopback
origins (`--cors_loopback_only` — any-port because WSL/IDE port forwarders
re-expose the UI on other local ports; never a routable origin), and is
terminated when the chatbot exits, including on SIGTERM [R19 as amended].
