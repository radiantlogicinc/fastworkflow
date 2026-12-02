<!-- Logo and Title -->
<img src="logo.png" height="64" alt="fastWorkflow Logo and Title">

[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE) [![PyPI](https://img.shields.io/pypi/v/fastworkflow)](https://pypi.org/project/fastworkflow/) [![CI](https://img.shields.io/badge/ci-passing-brightgreen)](https://github.com/radiantlogicinc/fastworkflow/actions) [![Discord](https://img.shields.io/badge/Discord-Join-5865F2)](https://discord.gg/k2g58dDjYR) [![Paper](https://img.shields.io/badge/Paper-alphaXiv-red)](https://www.alphaxiv.org/abs/2605.fastworkflow)

**Build AI agents your application can actually trust in production — with small models cheaply, or frontier models more reliably.**

Most agent frameworks help you *build* an agent in an afternoon. fastWorkflow is for the moment after the demo, when you need the agent to stop calling the wrong tool, stop hallucinating parameters, and stop confidently doing the wrong thing on real, messy user input.

> **fastWorkflow improves agent reliability two ways:**
> 1. It lets **small, free models** (e.g. Mistral Small) perform far above their weight on structured workflows — matching frontier models on agentic benchmarks.
> 2. It makes **frontier models more reliable** by shrinking the active toolset, validating every parameter, and forcing clarification instead of silent wrong actions.

---

## The failure fastWorkflow exists to fix

You wire up a dozen tools to a capable frontier model. In dev, against clean prompts, it works great. Then real users show up:

```text
User: "cancel that blue jacket order from last week and give me credit, not a refund"

[ Generic tool-calling stack + frontier model ]
search_orders(query="blue jacket")                              ✓
cancel_order(order_id="44821")                                  ✓
process_refund(order_id="44821", method="original_payment")     ✗  ← user asked for store credit
```

Nothing crashed. The logs look fine. But the customer asked for **store credit** and got a refund to their card. This is the dangerous failure class: **plausible-looking, semantically wrong execution.** No amount of prompt engineering reliably prevents it at scale, because the problem is structural — ambiguous language, missing parameters, and a crowded toolset — not a weak model.

Here's the same request through fastWorkflow:

```text
User: "cancel that blue jacket order from last week and give me credit, not a refund"

[ fastWorkflow ]
Intent detected:      cancel_order
Parameter validation: order_id unresolved        → ask, don't guess

Agent: "I found two recent orders — #44821 (Blue Jacket, $89) and
        #44798 (Blue Scarf, $34). Which should I cancel?"
User:  "the jacket"

Parameter validation: refund_method = store_credit   ✓ (from "credit, not a refund")
cancel_order(order_id="44821", refund_method="store_credit")   ✓
notify_customer(order_id="44821")                              ✓
```

Same model. Same application code. Different execution discipline. **The framework makes the system harder to use incorrectly.**

---

## What fastWorkflow does differently

Instead of dumping your whole tool catalog into a prompt and hoping the model navigates it, fastWorkflow puts a structured execution layer between natural language and your application's side effects:

1. **Intent detection is trained locally** — a tiny BERT/DistilBERT classifier (runs on CPU, ~milliseconds) maps utterances to commands instead of relying entirely on the LLM to infer what the user "probably meant."
2. **Every parameter is validated** against your Pydantic `Field` definitions *before* your code runs — malformed or missing values are caught, not executed.
3. **Clarification is a first-class behavior** — when a required parameter is missing or ambiguous, the agent asks instead of guessing.
4. **Tools are organized into context hierarchies** — the model only ever sees the handful of tools relevant to the current state, never all 40 at once.
5. **Your application code stays the source of truth** — fastWorkflow *wraps* it; it never replaces or rewrites it.

---

## Why this helps frontier models too

A common reaction is: *"Nice for cheap small models, but I already use GPT-4o / Claude / Bedrock."* That's exactly where fastWorkflow still earns its place. Frontier models are better at language — but they still fail on the parts of agent systems that are **architectural, not linguistic**:

| Failure mode | What goes wrong | fastWorkflow's structural fix |
|---|---|---|
| **Tool overload** | Picks a valid-but-wrong tool from a crowded prompt | Context hierarchies keep the active toolset small |
| **Parameter overconfidence** | Extracts one slot wrong and executes anyway | Pydantic validation gate before execution |
| **State blindness** | Acts as if every tool is always available | Tools enabled/disabled by runtime context |
| **Ambiguity collapse** | Resolves uncertainty internally instead of asking | Clarification is built in, not prompted for |

With small models, fastWorkflow is mostly about **cost**. With large models, it's about **reliability and reducing expensive mistakes**. Either way, you get one consistent command layer for UI chat, backend automation, tests, and internal agents.

---

## Benchmark: small models, frontier-level reliability

fastWorkflow was benchmarked on [Tau Bench](https://github.com/sierra-research/tau-bench) — an industry-standard benchmark for conversational agents that complete realistic, multi-step, tool-using customer-service workflows (order management, flight rebooking, policy enforcement). This measures exactly what breaks in production: **reliable tool execution under ambiguity**, not generic chat quality.

<p align="center">
  <table>
    <tr>
      <td align="center" width="50%">
        <img src="tau_bench_retail_performance.png" alt="fastWorkflow Tau Bench Retail results" style="max-width: 100%; height: auto;"/>
        <br/><em>Retail: orders, returns, account operations</em>
      </td>
      <td align="center" width="50%">
        <img src="tau_bench_airline_performance.png" alt="fastWorkflow Tau Bench Airline results" style="max-width: 100%; height: auto;"/>
        <br/><em>Airline: rebooking, baggage, loyalty workflows</em>
      </td>
    </tr>
  </table>
</p>

**fastWorkflow with Mistral Small (free tier) matches frontier models on these structured workflows** — because the validation pipeline outweighs raw model capability where it counts.

> **Citation:** Sanchit Satija, Aditya Bhatt, Priyanshu Jani, and Dhar Rawal. 2026. *fastWorkflow: Closing the Performance Gap Between Small and Frontier Language Models for Conversational Agents.* In *Proceedings of the ACM Conference on AI Systems (CAIS '26)*. ACM, San Jose, CA, USA, 161–180. https://doi.org/10.1145/3786335.3813158

##### Mistral Small handling a complex Tau Bench Retail command

<p align="center">
  <img src="fastWorkflow-with-Agent.gif" alt="fastWorkflow with Agent Demo" style="max-width: 100%; height: auto;"/>
</p>

---

## Table of Contents

- [Quick Start: run an example in 5 minutes](#quick-start-run-an-example-in-5-minutes)
- [AI-enable your own app (without restructuring it)](#ai-enable-your-own-app-without-restructuring-it)
- [How complex workflows scale: context hierarchies](#how-complex-workflows-scale-context-hierarchies)
- [Planning commands: multi-command jobs in code](#planning-commands-multi-command-jobs-in-code)
- [Chat with it and debug it: `run_chatbot`](#chat-with-it-and-debug-it-run_chatbot)
- [Production deployment](#production-deployment)
- [Developer FAQ](#developer-faq)
- [Key concepts (going deeper)](#key-concepts-going-deeper)
- [Architecture overview](#architecture-overview)
- [Installation](#installation)
- [CLI reference](#cli-reference)
- [Environment variables reference](#environment-variables-reference)
- [Troubleshooting / FAQ](#troubleshooting--faq)
- [For contributors](#for-contributors)
- [Our work & references](#our-work--references)
- [License](#license)

---

## Quick Start: run an example in 5 minutes

This is the fastest way to see fastWorkflow in action.

<p align="center">
  <img src="fastWorkflow-with-Assistant-for-hello_world-app.gif" alt="fastWorkflow Assistant for the Hello World app" style="max-width: 100%; height: auto;"/>
</p>

```sh
# 1. Install (Linux/macOS; on Windows use WSL. Python 3.13+)
pip install fastworkflow

# 2. Fetch the hello_world example + env file templates
fastworkflow examples fetch hello_world

# 3. Add your API key (a free Mistral key works for every role)
nano ./examples/fastworkflow.passwords.env

# 4. Build the intent models for this command set (one-time, ~5 min on CPU)
fastworkflow train ./examples/hello_world ./examples/fastworkflow.env ./examples/fastworkflow.passwords.env

# 5. Run it
fastworkflow run_cli ./examples/hello_world ./examples/fastworkflow.env ./examples/fastworkflow.passwords.env
```

You'll get a `User >` prompt. Try **"what can you do?"** or **"add 49 + 51"**. Run `fastworkflow examples list` to see the rest.

> [!note]
> **"Train" doesn't mean GPUs or fine-tuning a foundation model.** `fastworkflow train` is closer to *compiling a conversational interface*: it generates synthetic utterances and fits small BERT-class intent classifiers for your commands. You run it once per command set, re-run it only when commands change, ship the resulting artifacts with your app, and need **no GPU at runtime**.
>
> Training manages its own safety and incremental work. It checks command seeds for
> duplicate capabilities before making LLM calls, warns when commands have thin seed
> coverage, reuses cached utterances, and retrains only affected contexts when that is
> provably safe. Global changes or an incomplete baseline automatically trigger a full
> retrain. Models are published atomically; fastWorkflow retains only the current model
> set and one previous recovery point. Use `--regenerate-utterances` only when you
> intentionally want to discard the generated-data caches.

> [!tip]
> Get a free API key from [Mistral AI](https://mistral.ai) (works with `mistral-small-latest`) or [OpenRouter](https://openrouter.ai/openai/gpt-oss-20b:free). You can assign different models to different roles in the same workflow; a role you leave unset falls back to `LLM_AGENT` (see "Environment variables reference").

---

## AI-enable your own app (without restructuring it)

You do **not** rewrite your application around fastWorkflow. You wrap your existing code with thin command files. Say you already have this service:

```python
# your_app/orders.py  ← your existing code, untouched
class OrderService:
    def cancel_order(self, order_id: str, refund_method: str) -> dict: ...
    def get_order_status(self, order_id: str) -> dict: ...
    def update_shipping_address(self, order_id: str, address: str) -> dict: ...
```

### Recommended: let a coding agent wrap it for you

The fastest path for a non-trivial app is the **[integrate-chat-agent](./fastworkflow/skills_for_coding_fastworkflows/integrate-chat-agent) skill** with Cursor or Claude Code:

```text
Open fastworkflow/skills_for_coding_fastworkflows/integrate-chat-agent/SKILL.md
Prompt: "Integrate a fastWorkflow chat agent for OrderService in orders.py"
```

The agent introspects your code and generates `_commands/cancel_order.py`, `_commands/get_order_status.py`, each context's `inherits` declaration, and env scaffolding — then trains and smoke-tests it with you. **Your `orders.py` is never modified.**

### Or write a command wrapper by hand (~5 minutes per command)

```python
# _commands/cancel_order.py  ← new file; wraps your existing code
import fastworkflow
from pydantic import BaseModel, Field

from your_app.orders import OrderService


class Signature:
    class Input(BaseModel):
        order_id: str = Field(                  # no default: required, so a missing ID is asked for
            description="The order ID to cancel",
            examples=["44821", "ORD-2024-001"],
        )
        refund_method: str = Field(
            description="How to refund the customer",
            examples=["store_credit", "original_payment"],
            default="original_payment",
        )

    class Output(BaseModel):
        status: str

    plain_utterances = [
        "Cancel order #44821 and give store credit",
        "cancel that blue jacket order, I want credit not a refund",
    ]


class ResponseGenerator:
    def __call__(
        self,
        workflow: fastworkflow.Workflow,
        command: str,
        input: Signature.Input,
    ) -> Signature.Output:
        result = OrderService().cancel_order(
            order_id=input.order_id,
            refund_method=input.refund_method,
        )
        return Signature.Output(status=str(result))  # returning the Output is enough
```

Then `fastworkflow train` and `fastworkflow run_cli` against your workflow directory. That's the entire integration pattern: a thin command layer over code you already have.

> [!TIP]
> `plain_utterances` is the highest-leverage thing you write. Training expands your seeds
> into the synthetic corpus the intent classifier learns from, so seed count and phrasing
> variety matter more to routing accuracy than any other dial. The two above are enough to
> get started; before you ship, grow each command to roughly eight varied phrasings —
> imperative, question, colloquial, terse — rather than paraphrases of one sentence. (The
> "roughly eight" figure is where returns flattened on one large internal workflow, not a
> universal constant.)

> [!tip]
> Prefer to learn by building the smallest possible workflow by hand first? `fastworkflow examples fetch messaging_app_1` is a minimal, fully-worked single-command workflow you can read end-to-end.

---

## How complex workflows scale: context hierarchies

At 5 tools, a frontier model is reliable. At 40 — a realistic enterprise workflow — accuracy drops: the model sees every tool in the prompt and starts choosing valid-but-wrong ones.

fastWorkflow keeps the active toolset small by modeling your application's object model as **contexts**. The agent only sees tools relevant to the *current* context:

```text
User                                ← always visible
├── search_orders()
├── get_customer_info()
│
└── Order        (active once an order is selected)
    ├── cancel_order()
    ├── update_address()
    │
    └── Refund   (active during a refund flow)
        ├── issue_store_credit()
        ├── issue_original_payment()
        └── escalate_to_human()
```

A context is a folder of `_commands/` named after a class of your application. Its facts are declared in its own `class Context`, in `_commands/<Context>/_<Context>.py`. From the library example (`fastworkflow examples fetch library`), `_commands/Book/_Book.py` begins:

```python
class Context:
    inherits = ["Record"]
    parents = ["Library"]

    state_version = 1

    @classmethod
    def get_parent(cls, record: Book) -> Library:
        return record.library
```

- **`inherits`** names the contexts whose commands this context also has (a book and a member both get `Record`'s `add_note`); `inherits = ["*"]` adds the global commands to the context's own set.
- **`get_parent`** returns the record that encloses this one, and **`parents`** names every context that record can be, the context itself when records nest (a todo list inside a todo list). A context with no `parents` is top level, enclosed only by the global commands; the root record needs neither.

Both are lists of context names written as string literals, read without importing the file, and checked when the workflow loads: every name must be a context (a misspelling gets a did-you-mean), named once, with no context inheriting itself; `parents` goes with `get_parent` and one without the other stops the workflow; and a command's `@descends_to("Book")` must enter a context whose `parents` name the command's own context. At run time, a `get_parent` that returns a record of a context its `parents` do not name fails the climb, naming both. `fastworkflow command preview` draws the declarations of every context, with the commands that enter each one, as a generated object-model page (`_object_models/<workflow>.md`); nobody writes it by hand.

**Migrating an existing workflow.** `_commands/context_inheritance_model.json` is a removed spelling: a workflow that still has one does not load, and the message names the file. Run `fastworkflow migrate-contexts <workflow>`: it writes each context's `inherits` from the file (creating a `_<Context>.py` where none exists), deletes the file, and lists every context that has a `get_parent`. Write those contexts' `parents` by hand: read what each `get_parent` can return and name those contexts. A `context_hierarchy_model.json` in the workflow folder is ignored, with a warning that it can be deleted.

A request is matched along one lookup path: the current context and its bases, then each enclosing record and its bases, then the global commands. The nearest scope that recognises the request wins, and the command runs on that scope's object. For a natural-language request, a confident global command runs first. Exact command names take the nearest scope.

This is what lets small models stay accurate as your app grows — and what keeps frontier models from drowning in tool definitions.

---

## Planning commands: multi-command jobs in code

When a family of requests is answered by the same few commands in a known order (find a record, open it, read it, answer), write that job once as a **planning command**: a Python file in `_commands/` (or `_commands/<Context>/`), beside the execution commands. Its `Signature` describes the job and declares typed inputs, and its `PlanGenerator` class holds the phases. Each phase is a method, run in the order `__phases__` gives, and the phases pass facts to each other in code. A planning command is a label of the classifiers whose scope holds it, so a request reaches it the way it reaches an execution command. With `JEV_API_KEY`, Jev picks the planning command for the request, one typed call fills its inputs, and the fields marked `classifier_confirms` are checked. Without it, the text planner plans the request with the planning commands in its list, and the classifier checks do not run. Code runs the mechanical steps itself. A command may carry `@user_approval_for_execution(UserApproval.REQUIRED_ALWAYS)` or `@user_approval_for_execution(UserApproval.REQUIRED_UNTIL_DELEGATED)`; the framework then asks the user before it runs, and the user replies `yes`, `no` or `always`. A planning command runs in agent mode; in assistant mode an exactly named one runs only when it is mechanical.

```sh
fastworkflow command preview <workflow_dir>           # one markdown preview per planning command
fastworkflow command preview <workflow_dir> --check   # CI: fails on stale previews or a broken planning command
```

Coding agents: use the wheel-shipped [author-planning-commands](fastworkflow/skills_for_coding_fastworkflows/author-planning-commands/SKILL.md) skill (file shape, input rules, phases, and the step wording the framework reads). Full reference: [`docs/planning_command_file_layout.md`](docs/planning_command_file_layout.md) and [`docs/planning_command_phases.md`](docs/planning_command_phases.md). Workflows that still keep planning commands in `_skills/` (a load error now) should follow [`docs/migrating_skills_to_commands.md`](docs/migrating_skills_to_commands.md).

---

### Running without an agent model

If your client is itself an agent (an MCP or HTTP client), you may not want a second one inside the server. Leave `LLM_AGENT` unset (or empty) and the framework runs in **no-agent mode**. Only the ReAct agent is absent: the intent classifier, parameter extraction, the planner and splitter (`LLM_PLANNER`) and Jev (`JEV_API_KEY`) still run, and **Jev is mandatory** here, since it matches each sub-task to a planning command. `LLM_PLANNER` is then the base model every other role falls back to, so it is required too. With neither `LLM_AGENT` nor `JEV_API_KEY` set, or with neither `LLM_AGENT` nor `LLM_PLANNER`, startup stops: `fastworkflow run_cli` prints the problem and exits non-zero (it does not fall back to deterministic mode in that case), and the server refuses to start. `fastworkflow train` is unaffected.

- A single command runs, and its own response is the answer.
- A predefined planning command runs its code steps. At a step code cannot run it either **pauses and asks the client** (a decision step, below) or, for free work (a prose step, a value that has to be found, a step that failed, no path to its command, a page cap) and where its answer would need a model (no `__result__` text), it **ends as a completed turn that carries a stop**. The turn's answer text is a short plain explanation written in code (what ran, where it stopped and why, that the remaining steps are in the data); how to word the final answer is left to your client.
- A **decision step** pauses the turn like `ask_user` and resumes on the reply: the turn is `awaiting_user`, the entry has `question_kind: "phase_step"` and its data in `artifacts.phase_step`, and the answer is a plain question that says what ran, what is asked, how to answer and how to decline. Two steps are decisions: a conditional step `when("<condition>", run(...))` whose inner step code can run (reply `yes` to have the server run that step itself, through the same path and guards as any code step, or `no` to skip it) and a command step that leaves out one plain required value (a `str`, `int`, `float`, `bool`, enum or literal that is not found from a listing; reply with the value, which is checked as a code-written step is). The command then carries on with its remaining steps and its later phases; a later decision step asks again, a free-work step ends it with the stop (listing what ran after the resume), and `__result__` runs as usual at the end. A reply that cannot be read (`yes`/`y`/`true`/`no`/`n`/`false` and nothing else for a condition) is asked once more, and a second one ends the command with its stop. Reply `cancel` (or `abort`, `stop`, `decline`, `never mind`) to decline: the command ends with the stop at that step, `reason` "declined", not an error. The data is `{"command", "phase", "step": {"number", "text", "kind"}, "decision": {"kind": "conditional", "condition", "run_if_yes", "replies": ["yes", "no"]} or {"kind": "missing_value", "field", "type", "description", "reply"}, "decline": "cancel", "asked": 1 or 2, "done", "facts", "remaining", "later_phases"}` (`remaining` is the rest of THIS phase's steps, so it is `[]` when the work left is in later phases; `later_phases` names those phases, in order, as `fw_not_run` does, and the question text says "and its later phases" when there are any). The question needs no verified identity (it is not an approval; an inner command that needs approval is approved by the normal rules after the yes). It is asked only on an attended turn of the agent path: on an unattended turn, a `/` command or when the questions block on a queue, the step ends the command with the stop as before. While the question is pending, what a message does depends on the endpoint. On the agent endpoint (`POST /invoke_agent`, the MCP `invoke_agent` tool) every message is the reply, one with a leading `/` included: that endpoint strips leading `/` characters before the turn sees the message (it is never the deterministic endpoint), exactly as it does for an `ask_user` question. A `/` message there is not a separate command; it is read as the reply, and an unreadable one uses up the single re-ask. On the assistant endpoint (`POST /invoke_assistant`, the MCP `invoke_assistant` tool) the message is a deterministic command handled on its own, it is not the reply, and the question stays open for a later plain reply. To run a separate command while a decision is pending, send it to the assistant endpoint (or reply `cancel` first). `POST /cancel_pending` drops the pause with no stop.
- An ad hoc request, one that no planning command fits, is **not planned here**. On a turn that can ask (attended, the questions do not block on a queue, and nothing ran in that part yet) the turn **asks which planning command is meant**: it is `awaiting_user`, the entry has `question_kind: "plan_choice"` and its data in `artifacts.plan_choice` (`{"request", "sub_task", "choices": [{"name", "description", "closest"}], "none_reply": "none", "decline": "cancel"}`), and the question lists the planning commands available here, numbered, with their descriptions (at most 12, with a count of the rest). The reply is read in code, with no model call: a name (with or without its context, in any case, or written with spaces), the number of a listed option, or a close misspelling picks that plan; `none` (also `no`, `neither`, `something else`) says none fits; `cancel` declines. A picked plan is bound to that part and the part resumes where the turn stood: a required value that is missing is asked for as for any matched plan, then the plan runs and the later parts follow; the parts before it are not run again. A reply that cannot be read is asked once more. After `none`, `cancel` or a second unreadable reply, and on a turn that cannot ask (an unattended turn, a queue-driven session), the part is **not run**: it comes back as the same kind of stop, with the planner's text plan as a suggestion. A split turn asks about each such part when it reaches it. Its answer text says plainly that no matching plan was found, then lists the planning commands available here with their one-line descriptions, the matcher's closest ones first (at most 12 shown, with a count of the rest), so a client or user can name one.
- A multi-part request runs the runnable parts; the part that is not run says so, and the turn is completed.
- `fastworkflow run_cli` with no agent model starts in deterministic mode and says so at the start (an exactly named planning command that needs an agent runs to its first open step instead of being refused). The server names the mode once in its startup log.

The stop is data, in the artifact `fw_not_run` of the turn's last command output: a list with one entry per stopped part, each `{"kind": "not_run_here", "command", "phase", "open_step": {"number", "text", "kind", "reason"}, "done", "facts", "remaining", "suggested_plan", "means", "sub_task"}` (an ad hoc part's entry also has its own `request` text and `available_plans`, a list of `{"name", "description", "closest"}`, in the order its answer text lists them; on a turn that ran no command it rides on an output of its own, marked `framework`; `command`, `phase` and `open_step` are `null` for an ad hoc part; `facts` are the typed facts the finished phases filled; `suggested_plan` is a numbered continuation written with no model call: the open step, the rest of its phase, then each later phase's steps as the phase's template has them (marked `(phase <name>)`, or `(phase <name>, for each <item>)` for a phase that fans out over an earlier phase's results; a fact not found yet reads `<phase.field>`), and last the line that asks the client to write the answer; `later_phases` names those later phases). The `open_step` kinds are `conditional`, `prose`, `missing_value`, `failed`, `no_path`, `page_cap`, `extra`, `nested` (a planning command it called stopped; that stop is in `nested`) and `answer` (the answer needs a model). Numbering: `open_step.number` is the step's own number in its phase's plan, and `done` and `remaining` keep those own numbers (`done` lines are prefixed with the phase name when the command has several phases); `suggested_plan` is renumbered from 1, and `open_step.plan_number` is the open step's place in it (`null` when the suggestion does not carry the step, as with a nested stop). `facts` holds the finished phases only, not the partial results of the phase that stopped. A request a command was bound to by a confident match runs and its answer names the command ("(Ran <command>.)"); a match the heads or Jev are not confident about is not run, it is an ad hoc part, and a write command never runs from such a match. On the default host surface the plan review is opened only for a verified end user (the identity the approval path itself requires); otherwise the runnable parts run and the ad hoc parts come back as `fw_not_run` entries in the completed turn. In the `fastworkflow run_cli` fallback, a request that cannot be routed is answered with one added sentence saying no agent model is configured. With `LLM_AGENT` set, nothing here applies.

---

## Chat with it and debug it: `run_chatbot`

When a turn does the wrong thing, the question is almost always *which stage* got it wrong: did intent detection pick the wrong command, did parameter extraction mis-fill an argument, or did the command itself fail? `run_chatbot` answers that without a debugger.

Every run records what it did to a per-workflow SQLite database, `observability.sqlite3`, under `FASTWORKFLOW_STATE_ROOT/workflows/<workflow-id>/`. `run_chatbot` is a local browser UI over the workflow: a chat client for driving new turns, and a trace viewer for everything that already happened.

```sh
fastworkflow run_chatbot
```

One command opens the workflow picker, then starts the selected workflow's FastAPI server for you (loopback-only, stopped when the chatbot exits), picks a free port, and connects the chat — no server URL, token, channel, workflow path, or env-file CLI arguments to fill in. Env files are auto-detected in the workflow directory and, for bundled workflows, the shared `examples/` directory. If either is missing, choose existing files in the browser or create owner-only workflow-local copies from the bundled templates.

```
fastWorkflow Chatbot
  pick a workflow in the browser (bundled examples
  and local folders are listed; you can browse anywhere).

  Open in your browser:

    http://127.0.0.1:8901/?token=Bg4-uLpLdETJAsYbGzXbfRQdAEhitS6p8podPXmK25g
```

Use that printed URL. It carries a one-off token, and requests without it are refused — so one you leave running is not readable by anything else on the machine. Pass `--server-port` to skip spawning and use a FastAPI server already running on that port. The page opens with a workflow picker: bundled examples plus a directory browser, with a **Switch workflow** button to change later.

### Debug mode: what a turn actually did

Debug mode nests turns directly beneath their conversations (with a separate conversation-less group when needed), and opens any turn into a span tree — the nested record of the stages that ran, each with its duration, status, and attributes:

```
fw.turn                        the whole logical turn (stable across questions to the user)
├── fw.split                   how the request was split into parts (gate, splitter, merge)
├── fw.resolve                 value questions asked before the run, steps left open for the review
│   └── fw.resolve.part        one part: which command, which values (asked, in the review, complete)
│       ├── fw.intent          which matching layer decided, classifier confidence vs
│       │                      threshold, candidates on ambiguity
│       ├── fw.parameters      extraction method, missing/invalid fields, validation outcomes
│       │   └── fw.llm.call    the LLM extraction call, when one ran
│       └── fw.question        a question asked about this part, and how long the user took
├── fw.review                  the review of the whole turn, its replies and revisions; steps
│                              handed to the agent, and whether the request was kept whole
│   └── fw.plan                a step's starting plan shown in the review (trigger review)
├── fw.run
│   └── fw.run.part            one part as it ran: outcome ran | not_run | refused, and why;
│                              the command a step handed to the agent was drafted for
│       ├── fw.plan            the text plan of a part no command fits (trigger initial; plan_source
│                              review or user when it is the starting plan the review showed,
│                              recorded with no model call), and each re-plan
│       ├── fw.phase           a phase of a planning command
│       └── fw.step            one step, run by code or by the agent (thought, tool, observation)
│           ├── fw.llm.call    the agent's reasoning call, when the agent ran it
│           └── fw.command     resolution + your business logic running
└── fw.answer                  who wrote the answer, and the conversation summary call

(Deterministic "/"-mode turns have one part under fw.resolve and fw.run, and no split or
review. A store written before span contract 63 uses other names and is not read.)
```

The diagnosis lives in the attributes of `fw.command`. It records `raw_command` (the natural-language command the agent sent), `command_name` (what intent detection *resolved* it to), the extracted `parameters`, the `response_text`, and `success`. Comparing the first two is the whole trick:

- **`raw_command` was reasonable but `command_name` is the wrong command** → an intent-detection miss. Add seed utterances for that command and retrain.
- **`command_name` is right but `parameters` are wrong** → a parameter-extraction miss. Strengthen the `Field(description=…)` (and `examples=[…]`, which feed the generated sample requests) in that command's Signature.
- **Both right, span status is `error`** → the bug is in your own code, and `response_text` usually says how.

Two turn-level fields are worth knowing because they are deliberately independent. `status` is the turn's lifecycle (`completed`, `failed`, …) and `success` means every command in it succeeded. A turn that is `completed` but not `success` is the case worth hunting: a command failed and the agent wrote a confident answer over it.

Coding agents can run this diagnosis directly against the database: the wheel-shipped [`debug-workflow-conversations`](fastworkflow/skills_for_coding_fastworkflows/debug-workflow-conversations/SKILL.md) skill carries the failure-triage decision tree, the full schema and span-attribute contract, and the routing table from each diagnosis to the fastWorkflow feature (and companion skill) that fixes it.

The **Health** view reports the background writer's state and the database size, which is how you tell "no spans recorded" apart from "spans dropped under load."

### Chat: drive the workflow from the browser

The Chat tab is connected the moment the workflow's server is ready (the first start loads models, so give it a moment — the page tells you what it is waiting on). Every turn is recorded like any other, so you can send a message and immediately open its span tree via its **view trace** link or the Debug tab.

Messages go to `/invoke_agent`; prefix one with `/` to force deterministic execution via `/invoke_assistant`, the same convention as the CLI prompt. **New conversation** in the header archives the current thread and starts a fresh one, like the CLI's `//new`. Sessions are single-developer by design: the chatbot manages one fixed private channel (`chatbot`), so there is nothing multi-user to configure and your history is in one place across launches.

#### The answer text and the same facts as data

The turn's `answer` is the default plain-text rendering. Every part of it that the core writes in code is also available as data, and a client may present from the data and ignore the text. Where a key is listed, it is in `command_outputs[*].command_response.artifacts` of the entry named; the answer text is the same with or without it.

| Text the core writes | Data | Where, and shape |
|---|---|---|
| Parts of a multi-part answer (`### N. title` headings, "Part i of n:" labels of a step-cap hand-off) | `fw_sub_tasks` | the turn's last command output; one entry per sub-task: `number`, `text`, `title`, `answered` (the part has text under its heading), `not_run` (`true` only in no-agent mode, for a part with an `fw_not_run` entry: its text is the stop's explanation, not a command's answer; absent otherwise), `start`, `end` (offsets of the part's answer in `answer`), and `runs` only for a part that was continued: `[{index, of, start, end}]`, the offsets of each run's answer after its label |
| A review or plan proposal and the replies it accepts | `review` with `question_kind: "review"` | the waiting entry; `kind`, `title`, `revision`, `items`, `changes_data`, `badges`, `reply_forms`: `[{kind: accept/decline/edit/add/drop/to_agent/unsplit, reply or pattern or free_text, per_item, separator?}]`, the replies the shown hint promises and the state offers (`agent N` hands step N to the agent, `don't split` sends the request as written as one step; the reply reader's own cues are wider); an ambiguous part is asked the `plan_choice` question before the review, so a review lists no other plans; the typed reply `step N: use NAME` switches a step to any planning or execution command of the workflow (it has no entry in `reply_forms`). Additive keys (bd fix-tlny.7), the turn's: `request` (the message the split made the steps of, `""` when not split), `split`, `unsplit_reply` (`"don't split"`, or `null` when not split or already kept whole), `no_agent` (word the hand-over and don't split by their effect: not run here, a suggested plan is returned), `ad_hoc_badge` (the badge a handed-over step would carry); each item's: `bound`, `command` (`null` when ad hoc), `handed_from` (`planning:NAME` / `plain:NAME`, only when set), `as_written`, `blocking` (the step keeps the accept refused), `blocking_text` (the server's sentence for it, `Step N (uses X): member is missing.`), `refusal` (a refusal that names no value, else `""`), `fields` (one row per declared parameter of the bound command, in order, a classifier-decided one left out: `{name, type, required, choices, description, value, source: user/drafted/step/null, from_step, state: given/from_earlier/missing/refused/left_empty/not_given, why, suggestions, blocking}`; a required `not_given` field does not block: the agent finds it; `suggestions` (bd fix-bu7d) are the values the command's validator offers for a `refused` value, `fastworkflow.Refused(message, field=, suggestions=[...])`, `[]` otherwise, and when the review has exactly one refused value with suggestions `reply_forms` has one `{kind: "offered_value", reply: <name>, item: N, field, per_item: false}` per name the server reads as the whole reply), and (bd fix-5puk) `starting_plan` on a step that goes to the agent: `{text, by: planner/you, editable, note}`, absent when there is nothing to show, and `{text: "", by: "", editable: false, note: "Its starting plan is made when it runs, after step M."}` for one that reads an earlier step (agent mode); `reply_forms` then has a `starting_plan` entry (`starting plan N: <steps>`, last). A reply that only gives the open values (typed `change N: <name>=<value>` clauses, or the offered name alone) and leaves no step blocked runs the turn in that reply when it needs no explicit yes; a turn that changes data shows the review once more for the yes (bd fix-bu7d). A text-only client needs only the replies `change N: <name>=<value>`, `agent N`, `step N: use <command>`, `don't split`, `yes` (refused, naming the blocked steps, while one blocks), `no` and `cancel_pending`; a turn that will be reviewed asks no value question first, so its open values are given here |
| An approval question | `approval` with `question_kind: "approval"` | the waiting entry; `command`, `parameters`, `origin`, `can_always` |
| A which-command question (one shape on every path) | `plan_choice` with `question_kind: "plan_choice"` | `request` (the text asked about), `sub_task` (its number in a split turn, else `null`), `choices` (`{name, description, closest}` each), `none_reply` (`"none"`), `decline` (`"cancel"`), `ambiguous` (the choices are the commands one request fits) and `misunderstood` (nothing fitted and the choices are every command). Plan path: a part no planning command matched or more than one command fits, the waiting entry of an `awaiting_user` turn. Deterministic ("/") path: an ambiguous or unmatched request, the last output of a failed COMPLETED turn (human session only). Reply with a name or the number the question lists it under, `none`, or `cancel`; a name may be followed by its parameter text on the deterministic path |
| A refused planning call or a failed "/" command's missing values | `parameter_request` | `command`, `missing`, `invalid`, `values`, and (bd fix-bu7d) `suggestions`: `{field: [value, ...]}`, the values the command's validator offers for a refused field, absent when there are none; with one open value a reply that is exactly an offered value is that value (one question names every argument the call lacks; `values` are the ones already obtained; with no agent model it is asked again while each reply makes progress, and a second reply with none ends the part as not run naming exactly what is missing) |
| A capability answer written in code (agent mode, a workflow with planning commands) | `capabilities` | the answer's own `CommandResponse` (the `CommandOutput` that `process_message` returns and the CLI shows); it is not in `command_outputs`, which has no entry for that turn. `{planning_commands: [{name, title, example}], commands: [{name, title}], other_contexts: [{context, title, commands, more}]}` |
| The `what_can_i_do` listing | `capabilities` and `command_response.output` | `{workflow: {name, contexts, context_inheritance}, context, commands: [{name, qualified_name, context, planning, approval_marker, description, parameters, outputs, sample_utterances}]}` |
| `abort` ("command aborted") | `aborted` and `output` | what it ended: `{waiting_for, command?, command_name?}`; `output` is `{command, command_name}` |
| `you_misunderstood` | `command_choices` and `output.valid_command_names` | the command names it lists, in its order |
| A command's own result | `command_response.output` | the typed `Signature.Output` |

The FastAPI and MCP surfaces return the same turn JSON (`answer` and `command_outputs`), so an MCP client reads these keys from it too.

#### What the turn is doing while you wait

While a message runs, the Activity panel shows how long the turn has run (a timer that ticks each second) and, for a request that is split into sub-tasks, which stage is running: "Splitting the request", "Matching sub-task 2 of 3", "Drafting sub-task 1 of 2", "Preparing the sub-task review". The stage comes from `progress` frames on `/invoke_agent_stream` (a stage key, a generic label and counts, no request text); the timer stops when the turn completes, fails or waits for you, and a stored turn shows neither.

#### Stopping a running turn

While an agent turn runs, a **Stop** button sits beside Send. Use it when the Activity panel shows the agent looping, running long or doing the wrong task. Pressing it asks the server to stop the turn (`POST /stop_turn`); the page then shows "Previous turn is finishing… 0:07 (usually seconds; a slow model call can take a couple of minutes)" with the time counting up, and Send stays disabled until the turn ends.

Stop is a request, not a kill. The step in flight finishes first: a model call or a command that is already running is never cut short. The agent then stops at its next step: an action it had just picked is not run, and the remaining parts of a multi-part request are not started. The turn ends normally (it is a completed turn, not a failed one) with an answer written by code, not by a model. For example:

```text
Stopped at your request.

Commands run before the stop:
- `find_book query=Dune`: ok
- `report_damage part=cover details=torn`: failed
```

The list names each command the turn ran, with its parameters and whether it succeeded; the results themselves are in the turn's command outputs and its trace. A part that was never started reads `Not run: the turn was stopped at your request.` Your next message is a new request, and the agent still knows which commands the stopped turn ran.

When Stop does little or nothing:

- **A planning command is running.** It runs to its end; the stop takes effect only after it, if the agent has more to do. A turn that is just that one planning command ends with its normal answer.
- **A `/` message** runs to its end (the button is not shown for one), and so does every turn of a workflow with no agent model (`LLM_AGENT` unset).
- **A request that is one command** (one the request names, or one the local model is confident of): a command that has started runs to its end, and the turn then ends with the stopped answer above in place of a written one. A stop that arrives before the command starts keeps it from starting.
- **The turn has not reached the agent yet.** A stop pressed while the request is still being split and matched can be followed by the turn's own question (which command, a missing value, the review). Nothing has run: answer it or cancel it as usual.
- **The agent has already taken its last step.** The turn's real answer stands.

If the server could not record the stop (the turn was only starting, or already ending), the page asks again for a few seconds, then says so in the Activity panel and the button can be pressed again. There is no second press that detaches the page: the server runs one turn at a time per conversation, so it stays busy until the stopped turn ends.

#### Results as cards

A command that declares `Signature.Output` returns it as `command_outputs[*].command_response.output`, and the chat puts it in a panel beside the answer when the turn ends, with no model call and no author hint. A **Show results (N)** link under the answer opens that panel (closed by default; **Escape** closes it; on a narrow window it opens below the answer). Up to four short scalar fields become a stat strip; lists of records become tables, and parallel lists of scalars become one table only when their fields share a declared `table` group (an integer `total` beside equal-length lists no longer makes one in the panel; `fastworkflow command preview <folder> --check` prints a notice for each output that needs the hint; the answer card below still infers a table from that until a later step); a string becomes a badge only when its field declares `format: badge` (toned green, amber or red only for generic words such as ok, done, pending, failed or rejected, neutral otherwise; the chat knows no domain words). **A field's name never decides how it is drawn**: type and shape give the plain default, and everything else is a hint the workflow author declares; a field called `status` or `state` without `format: badge` is plain text. A label is the field's `Field(title=...)`, else its name made readable. A JSON string held in an output field, and a one-key wrapper around a record, are decoded first (`retail_workflow` returns its orders that way). A result that a later command of the same turn reads through `from_command_output` is folded under **Supporting lookups**. The answer itself is never folded. Optional `Field(json_schema_extra={"ui": {...}})` hints (with `Field(title=...)` for the label) change the view; `fastworkflow command preview <workflow> --check` prints a `notice:` for an `Output` with two or more visible list-of-scalar fields in no `table` group, and never fails on it: `hidden`, `hero` (pin to the stat strip), `format` (`currency`, which groups and shows two decimals in the browser's locale with no symbol unless `currency` gives a code, `percent`, `code`, `badge`), `tones` (with `format` `badge`: a map from a value to `good`, `warning`, `bad` or `neutral`, read before the generic words; checked at load), `currency` (with `format` `currency`: an ISO code such as `"EUR"`, so the browser shows that currency's symbol; without it, no symbol) and `table` (a group name: the list fields of one output sharing it are the columns of one table; checked at load, and drawn only when the lists have one length, otherwise as bullets; the chat never infers columns from equal lengths alone) on an `Output` field, `widget` (`textarea`, `radio`) on an `Input` field. A wrong hint on an `Input` fails the load; on an `Output` it is reported as a field-source error by `fastworkflow command preview --check`, and the command is skipped when the command directory loads.

#### Rich answers: a model-composed card and question form

The **Rich answers** checkbox next to the composer is on by default. It lets the chat call a small model, `LLM_RESPONSE_GEN`, for two things:

- **An answer card**, offered on a turn that is not a `/` command and has more than one primary result or an answer longer than 400 characters. The chat composes it by itself, once per turn: the bubble shows the whole plain answer and a "Composing answer..." line while the call is out, then the card, which replaces the text answer in the bubble; a quiet **Show full text** / **Show summary** button under it switches back to the agent's own text and keeps its state for the turn. Whenever no card is drawn (skipped, failed, not needed) the text answer stays. A card is cached by turn, and a restored turn composes only once its record is loaded (the most recent turns, or after **show results and artifacts**). The chat sends the user's message, the answer, and each result's command, parameters and output to `POST /compose_answer_card`. The model only chooses a one-or-two sentence lead and, per sub-task or topic, a section (a short heading, a one-sentence verdict and up to 4 blocks: at least 5 sections, or one per part of a multi-part request up to a safety ceiling of 24, and 10 blocks, or 2 per section up to 48); every value on the card is read from the turn's own data. An answer of up to 150,000 characters is accepted; above 20,000 characters the model is shown an excerpt of about 12,000 (the numbered headings with the opening of each part), while every check, including quotes and numbers, reads the full answer. Up to 60 results are sent, with each field's schema description and ui hint (hidden fields are left out), row counts such as "60 of 167", and the parts of the answer (its numbered sub-task headings); when the turn was split, each result also carries the request part it was produced for (the recorded `sub_task`), which the composer uses only for its log line (the union of the headings and the numbers, to count the parts no section covers); the model is not shown the numbers, and what it reads, the section caps and its section order come from the parts of the turn alone: the parts the core recorded for a split turn (the `fw_sub_tasks` artifact of its last command output, which the chat forwards as `parts` and does not draw), or, when a turn carries none (an older record, another client), the answer's numbered headings, with the same result. A table on the card shows 8 rows and then a "+M more" control that opens the results panel, and the card ends with one line, written by the page and not the model, for every primary result group that no block shows, so no result is left out of reach. A lead, heading or verdict that holds a number or ID not in that data is dropped (a heading then falls back to the answer's own `### N.` title, or to the command's name), a block that points at no real field is dropped, and a quote must appear in the answer. Small models' habits are repaired from the data, never from their words: a record or table pointed at one value becomes a stat bound to it, a path with a list index (`orders.0`) becomes one table over that list, a table pointed at one flat record (a result of single values only) is shown as that record, and a table that names fewer than two columns shows all of them. A table of several lists is built only from a **page** as the server defines it (an integer `total` and every list field of one length); two unrelated lists of one length are not one. A card that would be only a lead restating the answer is not shown, so the full answer stays visible. A turn that is a `/` command never composes.
- **A question form**, for an agent's open-ended `ask_user` question (`POST /compose_question_form`). The model proposes fields; code keeps only what the question asks for. Options must be values or dict keys from the turn's results, or appear in the question; a field that only restates a value already in the results is dropped; a yes/no question gets one boolean; a list in the results becomes the options of a pick; and only one field is required, when the form has one. A form is shown only when it gives you something the composer does not (a pick among two or more options, a yes/no, a date). A form of only free-text and number fields is not shown, and neither is a pick the question did not ask for: you see the plain question and answer in the composer. Genuine open questions are rare, so a missing form is the cheap mistake and a wrong one the costly one.

The model sees the command outputs of every turn you compose a card for. That includes a long non-`/` answer in an assistant-mode session, where no model saw those outputs before. Uncheck **Rich answers** to keep them local. If `LLM_RESPONSE_GEN` is unset, or the call fails or takes more than 35 seconds, the plain answer, the deterministic results and the plain question stay as they are. The **LLM cache** checkbox is sent as `use_dspy_cache` and applies to that one call only. The shipped `fastworkflow.env` template sets `LLM_RESPONSE_GEN=mistral/mistral-small-latest`; unset it to turn both off. See the [environment table](#environment-variables-reference).

**Reading the composer's log line.** Each composition logs one INFO line, for example `compose answer_card: results=23 digest_chars=5002 collapsed=11 sections=0/3 blocks=0/7 lead=kept drops=ref_unresolved:5,verdict_ungrounded:2 retry=used drops2=none sections2=2/3 blocks2=5/7 outcome=card duration_ms=1693`. `sections=0/3` means the model proposed 3 and none survived; `drops=` says why, by reason code (`ref_unresolved`, `verdict_ungrounded`, `lead_ungrounded`, `empty_section`, `bad_kind`, `block_cap`, `section_cap`, `lead_only_with_results`, `model_failed`, and so on; the full list is on `ComposeDiagnostics`). When validation dropped something a second look can fix, the composer calls the model once more with the specific problems and keeps the better answer: `retry=` is `none` (nothing to fix, or nothing a retry can change such as caps), `used` (the second answer was strictly better), `kept_first`, `failed` (the second call failed; the first answer stands) or `skipped_slow` (the first pass took more than 17.5 s); after a retry `drops2=`, `sections2=` and `blocks2=` are the second answer's tally, and `duration_ms` covers both calls. Three counters are not drops: `repaired=N` (refs the model wrote as an index or a digest path that code mapped to the list or page it meant, and tables written over one flat record that code showed as a record), `merged=N` (sections about a result an earlier section shows, folded into it) and `truncated=1` (the provider cut the answer at its token limit; one second call with a larger limit follows when time allows). The line holds counts and codes, never user text or data. To see the raw model output and the offending ref or text of each drop, run the server with `LOG_LEVEL=DEBUG` (in `fastworkflow.env` or the process environment); they are logged at DEBUG only, to the server's stderr.

**The same facts as a trace span.** Every compose call (the answer card and the question form) also writes one `fw.compose` span to the observability store, so a composed answer can be inspected beside its turn in the trace viewer. Its attributes are the log line's, as data and not as a string: `compose_kind`, `outcome` (`ok`, `not_needed`, `no_model`, `failed`, `timeout`), `results`, `model`, `duration_ms`, `digest_chars`, `answer_chars` / `excerpt_chars` (the answer's length and the length of the excerpt the model read; 0 when it read the whole answer), `sections_kept` / `sections_proposed`, `blocks_kept` / `blocks_proposed`, `lead`, `drops` (reason code to count), `retry`, `sections_unnested`, `refs_repaired`, `sections_merged`, `truncated`, `token_limit` and `second_pass` (the correction pass's tally; the answer-card counts are null for a question form). It carries no user text, no answer text, no result values and no raw model output. The page sends the `turn_key` it already holds in the request; the span is filed under that turn (`turn_attached` true) when the observability store holds the turn for the caller's own channel, and under its own `compose-<id>` trace otherwise, so a request without a key is still recorded. Writing the span happens after the response is built and never fails it. The model call inside the composer does not leave an `fw.llm.call` span.

#### Forms for every question the chat asks you

When a turn waits for you, the chat shows a form instead of only a text prompt. The server's own text stays visible (under **Details** where there is a form), the form shows only on the latest message, and every reply is ordinary chat text recorded in the transcript as sent.

| The turn waits because | The chat shows | What it sends | Model |
|---|---|---|---|
| a `/` command lacks or has a rejected parameter | a form of the command's `Input` fields, the asked ones marked | `/add_two_numbers first_num=2 second_num=3` (**Run**); **Edit as text** copies it to the composer; **Cancel** sends `abort` | none |
| a `/` command name is ambiguous | one button per candidate command, **See all commands**, **Cancel** | the command's name; `what can i do?`; `abort` | none |
| an agent's planning command call was refused for an input | a form of only the asked `Input` fields | `<field name>: <value>`, one line per field; the extraction model reads these lines, no code parses them | none |
| a command needs your approval | **Approve**, **Always allow** (hidden when the server has no identity to grant to, and for a command that must be confirmed every time; a standing approval made here applies in this chat page only, not in the CLI, and never to an unattended run; list or revoke it with `/approvals` and `/revoke_approval <command>`), **Decline** | exactly `yes`, `always`, `no`; plus `approval_token` when the server delivered one (never shown or stored) | none |
| a sub-task or plan review | an editable list of the steps: each bound step's values with their state (a missing one marked `*` and empty, a refused one prefilled with the refused value, why it was not accepted, the values its validator offers as buttons under the box ("Did you mean:", bd fix-bu7d) and, when optional, **Remove**; the optional ones under **More values**), a **Use <command>** checkbox per bound step (untick it to let the agent work the step out; a step handed over earlier shows it unticked, and ticking it puts the command back), a collapsed **Starting plan** box under each step that goes to the agent, holding the plan the agent starts from in an editable textarea (marked "edited" when it is yours, with **Use the planner's plan** to restore the planner's; a step that reads an earlier step shows only that its plan is made when it runs; bd fix-5puk), and, on a review that came from a split, your request as written with **Don't split**. **Run as shown** is disabled while a step cannot run, and a status line above the buttons says why in the server's words; give the values (click an offered value, which answers at once when it is the review's one refused value and nothing else on the card was changed, and otherwise fills its box; or type them and **Apply changes**, which runs the turn when no step is left blocked and it needs no explicit yes, and otherwise shows the updated review for **Run as shown**) or untick **Use** | `yes`, `no`, or edits in the review grammar, every change in ONE reply (`change 1: goal=...; drop 2`, `change 2: member=Raj Patel`, `change 2: inputs=member=Raj Patel` for a value given to an open field, `Raj Patel` alone for a clicked offered value the server reads as a bare reply (`reply_forms` kind `offered_value`), `change 4: channel=none` for a removed value, `agent 3` for an unticked step, which sends none of its values, `step 3: use <command>`, then, last and each on its own line, `starting plan 3: <steps>` for an edited plan with its new lines kept, or `starting plan 3: reset`); a plan line that begins `starting plan N:` would start another step's plan and is refused on the field; **Don't split** sends exactly `don't split` and discards the card's edits; the `review` payload says per step which values are missing or refused (`fields`, `blocking`, `blocking_text`) and the turn's `request` | none |
| the agent asks an open question | a form composed from the question, only when it offers a pick, a yes/no or a date; otherwise the plain question | `<Label>: <value>`, one line per field; **Edit in composer** copies them instead | `LLM_RESPONSE_GEN` |

In assistant mode (a `/` message) a `name=value` message is bound in code before any model runs: `/add_two_numbers first_num=2 second_num=3` runs with no parameter-extraction call. XML tags and positional values are still read only in agent mode; in assistant mode they go to the model as before.

Limits. The `/` form does not collect a password parameter (`format: password` or `writeOnly`, as a pydantic `SecretStr` gives): **Run** sends the reply as ordinary chat text, which is echoed and recorded, so a masked input would imply protection it cannot give. The form shows a note in place of the field and leaves the parameter out of **Run** and **Edit as text**; when the parameter is required, **Run** is disabled and a status line says which one to supply another way (or type the command yourself if you accept that it is recorded). The review form refuses, with a note and a disabled button, the edits the server's reply grammar cannot take as written (a value of `none` or `null`, which clear an input; a value that needs quotes but holds both kinds, with a `, name=` in it; skipping every step). The server's own rules, for a reply typed by hand: `none` or `null` after `name=` clears that input, and a quoted `"none"` is refused with a message, so the literal word cannot be set; a comma, `;` or ` and ` followed by `name=` or `name:` starts another input unless the value is quoted, and a quoted value that holds its own quote mark and such a separator is refused (quote it with the other mark, or reword); one `inputs=` edit that packs an input named like a step field (`inputs=member=Z, check=x`) is refused naming the part, because it would be dropped (write `change 1: inputs=check=x` for an input of that name, `change 1: check=x` for the step's check); a reply that holds a `change N:`, `drop N` or `add after N` clause is never an acceptance, so wording such as "run it as shown" inside an edit is part of the edit, and "yes" or "run it as shown" must be sent on its own. In no-agent mode the chat page shows the question "which plan should run this part?" (`question_kind` `plan_choice`) as one button per plan, the closest first and marked, with **None of these** and **Cancel**; a click sends the plan's name (or `none`, `cancel`) as the reply to the waiting question, so the part resumes in the same turn. It also shows the plans listed for a part that was not run as buttons under its answer (the closest first and marked, the first 12 with a "show all" toggle, one group per part of a split turn); a click starts a new turn that sends only that part's request with `use_plan` set to the plan, and the buttons are disabled once a later message exists. `use_plan` (optional on `/invoke_agent`, `/invoke_agent_stream` and the MCP `invoke_agent` tool) runs one request bound to a planning command available here (one the matcher could have chosen), named as `available_plans[].name` lists it: the message is one part (not split), the match is skipped, and its parameters are drafted from the message and asked as one parameter form for that plan instead of a review (its name and description, every parameter with the drafted value prefilled, missing required ones marked; the goal is not shown or editable; a value still missing is asked for again while replies make progress, and `cancel` stops), and an unknown or out-of-context name is refused with HTTP 400 (MCP isError); an ad hoc `fw_not_run` entry carries its own `request` text for exactly this. A restored conversation shows an approval, review or question form only on its latest message, and does not show the `/` parameter form or the ambiguity buttons. When a part fits several commands, the which-command question (`plan_choice`) is asked before the review, so a review line shows one command and the payload item carries no `alternatives`; the reply `step N: use NAME` (or `use NAME`) still switches a step to any planning or execution command of the workflow, as the edit `change N: means=planning:NAME`, which re-drafts that step's inputs, and asks again for a name that resolves to nothing.

**Counting clarification rounds.** To count the questions put to the user in each logical turn, with **Rich answers** on or off, run this against the workflow's `observability.sqlite3` (open it read-only):

```sql
SELECT t.trace_id AS turn_key, COUNT(a.span_id) AS ask_user_spans
FROM spans t
LEFT JOIN spans a ON a.trace_id = t.trace_id AND a.name = 'fw.question'
WHERE t.name = 'fw.turn'
GROUP BY t.trace_id
ORDER BY t.start_ns;
```

It counts `fw.question` spans (every wait for a person: a question, the review, an approval) per `fw.turn`, which share a `trace_id` (the turn key) across suspensions; a turn that never asked shows 0, and a question still waiting is counted.

There is deliberately no box for a startup command or a per-session context: the session is driven by what you type, so pre-seeding it from a chat form makes no sense. A workflow's own `startup_action.json` is run when a session starts, so a workflow with a root object has it here without any flag. A startup command or a context stays a launch-time decision (`run_fastapi_mcp --startup_command`), or the `/initialize` request fields if you are calling the API yourself.

A spawned server always binds `127.0.0.1`, has CORS pinned to loopback origins, and is stopped when the chatbot exits (SIGTERM included). It runs with unsigned dev JWTs — fine for a loopback-only dev server whose tokens the chatbot mints itself; pass `--expect-encrypted-jwt` to require signed tokens instead (then paste one in the chat's Advanced panel). Already have a server running? Launch with `--server-port <port>` and connect via the Advanced panel.

Insights distillation (`fastworkflow run_cli --generate_insights`) stays CLI-only by design, as do bind address and env-file choices for externally managed servers. The full capability comparison is in [`docs/run_chatbot_cli_parity.md`](docs/run_chatbot_cli_parity.md).

### Retention and erasure

Trace data grows, so the record bounds itself with two settings and no setup: `FW_OBS_RETENTION_DAYS` (default 30) ages out spans and artifacts, and `FW_OBS_DB_MAX_BYTES` (default 1 GiB, `-wal` file included) caps the file. The prune runs when the recorder starts and then **hourly**, so a long-lived server stays bounded without restarts. Turn records and conversations are exempt from the age horizon, so history survives; only when the file is still over the cap with every span gone are the **oldest finished turn records** evicted, whole (their artifacts, offload evidence and review notes with them). Turns of an experiment that has not been archived are never evicted: archive the experiment or call `release_experiment_evidence` to let them go, and the recorder logs a warning while they alone hold the file over the cap.

Archive recorded conversations from **Tools → Archived conversations**. That copies each conversation's turns into a read-only file and removes them from the live database. Delete an archived conversation from the same page when you no longer need the file. A conversation that belongs to an experiment is archived with that experiment.

There is no switch to turn recording off. fastWorkflow always keeps this local record, including when you embed the core as a library rather than using `run_cli`, `run_fastapi_mcp` or `run_chatbot`: one SQLite database per workflow at `<FASTWORKFLOW_STATE_ROOT>/workflows/<workflow-id>/observability.sqlite3` (the state root defaults to `~/.local/state/fastworkflow`), created readable by its owner only (the file `0600`, its directory `0700`). It is pruned automatically when the recorder starts and hourly after that: `FW_OBS_RETENTION_DAYS` sets the age horizon and `FW_OBS_DB_MAX_BYTES` the size cap (see [Environment variables reference](#environment-variables-reference)). Point `FASTWORKFLOW_STATE_ROOT` elsewhere to keep it on a different disk.

Phase 0 capture/tracing overhead (bead `fix-49m.2`, not a CI gate) was measured with a stubbed LM on hello-world `add_two_numbers` turns, observability on, no network: command-gap p50 **+0.7%** and turn-wall p50 **+1.6%** vs fork `9904df5` (change 4 `5b1e85e` in between). Reports and method: https://gist.github.com/dharrawal/2e123360ace2e948a138c52ce9f00601

---

## Production deployment

### Pattern 1 — host it as a FastAPI service (recommended)

Expose your workflow over HTTP with JWT auth, SSE/NDJSON streaming, and MCP support:

```sh
pip install "fastworkflow[server]"

python -m fastworkflow.run_fastapi_mcp \
  --workflow_path ./order_agent \
  --env_file_path ./fastworkflow.env \
  --passwords_file_path ./fastworkflow.passwords.env \
  --port 8000
```

The LLM response cache is a server-wide setting chosen at start: `FW_LM_CACHE=0` builds every model without it. The `use_dspy_cache` request field on `/invoke_agent`, `/invoke_agent_stream` and `/invoke_assistant` (and the MCP tools of the same names) takes effect only on a server started with `--allow_request_cache_toggle` (the chatbot launcher passes it, so the chat page's "LLM cache" checkbox works for a local chat; the memory bound stays in force and readiness stays ready, with `checks.dspy_response_cache` naming a cache a request turned off). On any other server the field is ignored and a value that disagrees with the server's setting is named in the `X-FW-DSPy-Cache` response header, so one client cannot change another channel's behaviour or make `/probes/readyz` report a drifted memory policy.

Key endpoints: `/initialize` (create session + JWT), `/invoke_agent`, `/invoke_agent_stream` (SSE/NDJSON), `/invoke_assistant` (deterministic, non-agentic), `/perform_action` (direct programmatic calls), `/stop_turn` (ask the channel's running turn to stop; see below), `/new_conversation`, `/conversations`, `/probes/healthz`, `/probes/readyz`.

**Long turns over MCP.** `invoke_assistant` and `invoke_agent` are the turn tools. `timeout_seconds` (default 60) is how long a call waits, not a limit on the turn. `invoke_assistant` past it returns `{turn_key, exec_state: "running"}` (HTTP 202) and the turn keeps running; `invoke_agent` stays open until the turn ends and adds a non-terminal `timeout` frame (`still_running: true`), every frame carrying `turn_key`. The mount calls the app in process with no read time-out of its own, so a turn of minutes is not cut by the mount; the limit that remains is your MCP client's own. If it fires, the turn keeps running and is read back with the `get_turn` tool (by `turn_key`) or, when no key reached you, `get_latest_turn` (the running turn, else the last stored one). Both are scoped to the caller's own conversation (another conversation's key is a 404). Do not send the same query again to find out: while it runs it joins the turn, and once it has finished it runs the request a second time. A finished turn is read from the observability store, so it can be fetched for as long as the record is kept.

**Stopping a turn.** `POST /stop_turn` (MCP tool `stop_turn`), sent on a second request while a turn runs, asks that turn to stop. It answers at once and is never refused with 409. The body is optional: `{"turn_key": ...}` names the turn (its execution key or its logical key), so a late request cannot stop a later turn; without one it is the turn running now. The answer is `{channel_id, turn_running, key_matched, stop_requested, reason, turn_key, logical_turn_key, kind}`. `stop_requested: true` means the request was recorded, not that the turn will end early; when it is false, `reason` says why: `no_turn_running`, `key_mismatch`, `turn_starting` or `turn_not_in_flight` (ask again in a moment), or `not_a_conversational_turn` (a `perform_action` or the startup command). A stopped turn is `completed`, its answer starts `Stopped at your request.`, and it arrives where the turn's result always does (the original call, `GET /turns/{turn_key}`, the `get_turn` tool); the channel stays busy (409) until then. What a stop does and does not reach is described under [Stopping a running turn](#stopping-a-running-turn); the full contract is in `fastworkflow/run_fastapi_mcp/README.md`.

**MCP tool results.** Every MCP tool result keeps its text block and adds `structuredContent`; the four turn tools (`invoke_assistant`, `invoke_agent`, `get_turn`, `get_latest_turn`) return one turn object `{turn_key, exec_state, status, failure_reason, success, answer, command_outputs, ...}` and declare it as their `outputSchema` (for `invoke_agent` it is the terminal frame of the stream, which stays the text block). `isError` is true for an HTTP error (401, 404, 409, 422, 503 with `retry_after_seconds`, ...), an unknown argument (named, with the accepted ones listed) and a turn that ended in failure (`status: failed`, an execution `error`, a lost record). A turn that is `running` (returned early) or `awaiting_user` (a question, review or approval is waiting: answer by calling the same tool again with your reply as `user_query`, or `cancel_pending`) is not an error, and neither is a completed turn with `success: false`. No MCP prompts are registered (fastapi-mcp 0.4.0 has none). Details in `fastworkflow/run_fastapi_mcp/README.md`.

**Sessions, the cap and ending a session.** The server keeps one live session per channel in process memory. `max_live_sessions` (default 50, logged at startup) is a target, not a ceiling: when it is exceeded the oldest idle session whose state can be checkpointed is saved and released, and is restored on the channel's next call. A session is *pinned* (never evicted) when its state cannot be checkpointed, most commonly because a workflow context class has no `get_state` hook (see the serialization hooks design doc), or because a suspended question is not durably stored. The soft target alone bounds nothing for pinned sessions, so there is also a hard ceiling (next paragraph). `POST /end_session` (the MCP tool `end_session`) ends the caller's own channel (the channel is the token's; there is no channel parameter). Body `{"discard_pending": false}` (optional); response `{channel_id, ended, pinned, pending_discarded}`. A session that can be checkpointed is saved first, exactly as an eviction does, and the next call on the channel restores it; a pinned session loses its in-memory workflow state and the next call starts from launch configuration. Kept either way: every finished turn (`get_turn`, and `get_latest_turn`, which reads the store, still work after the session ended, for the normal turn retention), the conversation history and all observability records. Refused with 409 while a turn is running or another request holds the channel, and while a question is pending (an agent question, a review, an approval, a parameter request) unless `discard_pending` is true, in which case the question is dropped; a client never loses a suspended turn by accident. Ending a channel with no live session is not an error (`ended: false`). `GET /probes/readyz` always reports `sessions: {live, max_live, over_target}`; `?sessions=true` adds `pinned` (it runs each session's `get_state` hook, so it is off by default). At startup the server logs one WARNING naming the context classes that have no `get_state` hook (read statically from the context model). 

**The hard ceiling.** `MAX_LIVE_SESSIONS_HARD` (default 4 times `MAX_LIVE_SESSIONS`, so 200; setting it below `MAX_LIVE_SESSIONS` is a startup error) is the most live sessions this process will hold, counting sessions being created. A request that needs a new session (`/initialize`, or any call on a channel with no live session) when the count is at the ceiling first makes room: it saves and releases an idle session that can be checkpointed, then expires an idle pinned session (below), and if neither is possible it is refused with `503`, a `Retry-After: 30` header and a message naming the ceiling; the MCP tool result carries the same text. The refusal happens before any model or database work. Requests for channels that already have a live session are never refused. **Expiry.** A pinned session idle longer than `PINNED_SESSION_IDLE_TTL_SECONDS` (default 1800; 0 never expires) is expired, but only while the live count is above `MAX_LIVE_SESSIONS`, both when a new session needs room and in the 5-minute maintenance pass; a deployment that stays at or below the soft target loses nothing however long a session sits idle. A session with a question waiting for its user is protected from that TTL and expires after `PROTECTED_SESSION_IDLE_TTL_SECONDS` (default 86400; 0 never expires), again only above the soft target; its pending question is discarded the way `end_session` with `discard_pending` does. A session with a running turn or a request holding it is never expired, and neither is a channel bound to a registered experiment attempt (the attempt claim lives on the session; such a channel counts toward the ceiling and is reported as `experiment_exempt`). **Never silent.** When a pinned session is expired, or `end_session` drops one whose state was not saved, the server records a small notice; the channel's next session carries `session_notice: {code: "context_dropped", reason, message}` once, in the first turn result of every turn endpoint (the `output` frame of `invoke_agent_stream`) and in the `/initialize` response (reasons `expired`, `expired_pending_question`, `ended`). The conversation history is kept; the workflow context starts from launch configuration. Notices are reclaimed after 30 days, and a notice that cannot be written or read never fails a request. `GET /probes/readyz` `sessions` also reports `hard_ceiling`, `at_ceiling`, `refused_total`, `expired_total` and both TTLs (`?sessions=true` adds `pending_protected`, `experiment_exempt` and `trace_events_dropped`); being at the ceiling does not make the pod unready. Startup logs one line naming all four limits and where each came from. To keep the old behaviour (no expiry, effectively no ceiling) set `PINNED_SESSION_IDLE_TTL_SECONDS=0` and a very large `MAX_LIVE_SESSIONS_HARD`; that is not supported as a memory bound. Worst case memory is the ceiling times a session's workflow state plus its conversation window (about 9 MB at the 20-turn window), so size the ceiling to the pod. Each session's trace queue holds at most 10,000 events (oldest dropped and counted), and the in-memory conversation window, whose trim waits for the newest turn record to be durable, is trimmed anyway past twice the window.


### Pattern 2 — embed the core in an existing app

The execution core is synchronous and transport-free. Create one `WorkflowExecutionContext` per session and call `process_turn` per turn:

```python
import fastworkflow
from dotenv import dotenv_values
from fastworkflow.engine.workflow_execution_context import WorkflowExecutionContext

# Load env + secrets once at startup
env_vars = {
    **dotenv_values("fastworkflow.env"),
    **dotenv_values("fastworkflow.passwords.env"),
}
fastworkflow.init(env_vars=env_vars)

# One context + bound workflow per session
ctx = WorkflowExecutionContext(run_as_agent=True, session_key="user-123")
app_workflow = fastworkflow.Workflow.create("./order_agent", workflow_id_str="user-123")
ctx.bind_app_workflow(app_workflow)

@app.post("/chat")
def chat(message: str):
    turn = ctx.process_turn(message)             # synchronous; run in a worker thread under async
    return {"response": turn.answer}
```

### Pattern 3 — Kubernetes

The service ships liveness/readiness probes out of the box. `/probes/readyz` returns `503` until the intent models are loaded, so traffic isn't routed before the agent is actually ready:

```yaml
livenessProbe:
  httpGet: { path: /probes/healthz, port: 8000 }
  initialDelaySeconds: 10
  periodSeconds: 10
readinessProbe:
  httpGet: { path: /probes/readyz, port: 8000 }
  initialDelaySeconds: 5
  periodSeconds: 5
```

### Handling secrets and PII

fastWorkflow persists session state so conversations survive restarts. Two things reach disk in the clear today:

- **command parameters**, in the conversation record written after every turn;
- **the agent's trajectory and its inputs**, in the pending-session file written whenever a turn suspends on `ask_user`.

Three norms, in priority order:

1. **A credential that arrives with a request belongs to that request.** Re-supply it per request rather than storing it in workflow context. fastWorkflow does this with the caller's JWT: it is refreshed on every authenticated request and is never written to session state.
2. **Keep secrets and PII out of command contexts, workflow context, and agent trajectories.** Pass an opaque handle — a user id, a lookup key — and resolve it to the sensitive value inside the command, where it stays in memory and never reaches a parameter, a trace, or a trajectory.
3. **If state is both long-lived and genuinely secret, encrypt it — with a key that does not travel with the ciphertext.** A key sitting beside the data it protects moves an audit checkbox, not the exposure. Use your deployment's KMS or secret manager.

### Disk usage

The always-on observability record bounds itself with the defaults — about 1 GiB per workflow, data older than 30 days aged out, enforced at startup and hourly (see [Retention and erasure](#retention-and-erasure)). Size the volume under `FASTWORKFLOW_STATE_ROOT` for `FW_OBS_DB_MAX_BYTES` per workflow plus headroom, lower it if that is too much, and keep `FW_OBS_SUPPRESS_PRUNE` unset in production: it turns pruning off entirely.

---

## Developer FAQ

**Do I need a GPU?**
No. Intent detection (BERT/DistilBERT) runs on CPU in milliseconds. LLM calls go to whatever API you configure.

**Does training re-run on every deploy?**
No. `fastworkflow train` runs once per command set and writes artifacts to `___command_info/`. Bake those into your Docker image or CI artifact store; re-train only when you add or change commands.

**What actually ships to production?**
Your application code + your `_commands/` wrappers + the trained `___command_info/` artifacts (small BERT checkpoints). No GPU at runtime.

**Can I use Claude / GPT-4o / Bedrock instead of Mistral?**
Yes. fastWorkflow uses LiteLLM, so any provider works — set e.g. `LLM_AGENT=openai/gpt-4o` in `fastworkflow.env`. You can use different models for different roles (intent vs. extraction vs. response vs. planning).

**Can I route through a corporate LiteLLM proxy?**
Yes — prefix models with `litellm_proxy/` and set `LITELLM_PROXY_API_BASE`. See [Using LiteLLM Proxy](#using-litellm-proxy).

**What if a user asks something out of scope?**
Intent detection returns low confidence and fastWorkflow surfaces a clarification — it does not hallucinate a tool call. That's the core reliability guarantee.

**Can commands call REST APIs or databases, not just Python functions?**
Yes. `ResponseGenerator.__call__` is plain Python — call `requests`, `httpx`, an ORM, gRPC stubs, anything. fastWorkflow owns the NLP layer; your business logic is unrestricted.

---

## Key concepts (going deeper)

**Learning from corrections.** Earlier versions adapted after one clarification by remembering a corrected request and answering a similar later request from that memory. That similarity cache was measured to add nothing on unseen requests and to give many wrong answers, so it was removed. Its replacement is learning from use: recorded, confirmed requests and a gated refit of the local intent model (`fastworkflow learn`; see "The local intent model" and `INTENT_LEARNING_*` below). Until you run it, or turn on `INTENT_LEARNING_REFIT=background`, a clarification fixes that turn only. An old `___convo_info/cache.sqlite3` is never read again and may be deleted (the suggested commands of an ambiguity question are kept there and rewritten as needed).

**Signatures** — Pydantic `BaseModel` + `Field` (à la [DSPy](https://dspy.ai)) is the contract between natural language and your code. Strong descriptions directly improve extraction accuracy (a field's `examples` are not shown to the extraction model: they feed the sample requests it learns from and the hint in a question; a `pattern` is shown to it as the format), and the same schema feeds DSPy integration.

**Context navigation at runtime** — Classes hold state; method availability can change with state. fastWorkflow enables/disables commands and navigates object hierarchies at run-time, which is what makes complex, finite-state workflows possible.

**Deep code understanding** — fastWorkflow understands classes, methods, inheritance, and aggregation, so you can AI-enable large-scale Python applications by mapping them onto contexts and commands.

**DSPy for response generation** — use `dspy.Predict` inside `ResponseGenerator` when deterministic logic isn't enough; `dspySignature` bridges your Pydantic models to DSPy signatures while preserving types, descriptions, and examples:

```python
from fastworkflow.utils.dspy_utils import dspySignature
import dspy

dspy_sig = dspySignature(Signature.Input, Signature.Output)
prediction = dspy.Predict(dspy_sig)(input)
```

**Startup action file** — a `startup_action.json` in the workflow folder is run as the first turn of every session by `fastworkflow run_cli`, `fastworkflow run_fastapi_mcp` and the chat page, with no flag. `--startup_action` or `--startup_command` given explicitly replaces it, and on the server a session's own `startup_command` or `startup_action` in the `/initialize` request beats both.

**Startup commands & headless mode** — initialize context or run non-interactively (batch/CI) by combining a startup command/action with `--keep_alive False`:

```sh
fastworkflow run_cli my_workflow/ .env passwords.env \
  --startup_command "process daily report" --keep_alive False
```

**Long agent turns: observation offloading and `search_memory`** — A tool agent's trajectory grows with every command result, so a long turn ends up spending its context window on output it has already read. fastWorkflow archives every command result to a SQLite file beside the workflow, replaces older ones in the prompt with a short label, and gives the agent a `search_memory` tool that answers questions inside one archived result; at answer time the evidence behind the labels is put back for the extract call. This is framework behaviour, not a mode you switch on.

Setting `LLM_OBSERVATION_SEARCH` and `LITELLM_API_KEY_OBSERVATION_SEARCH` to a dedicated search model is recommended but optional — when they are unset, search runs on `LLM_AGENT` and the credential configured for it.

- [CHANGELOG.md](CHANGELOG.md) — what shipped, and what to change when upgrading.
- [docs/observation_search.md](docs/observation_search.md) — the archive, the `O` namespace, `search_memory`, and the retention, redaction and known limits.
- [docs/context_budget.md](docs/context_budget.md) — the one input every byte budget is derived from.

Deep-dive articles:
- [From functions to classes: building stateful AI agents](fastworkflow-article-2.md)
- [Leveraging class inheritance in fastWorkflow](fastworkflow-article-3.md)
- [Building complex context hierarchies](fastworkflow-article-4.md)

---

## Architecture overview

fastWorkflow separates **build-time**, **train-time**, and **run-time**. At build-time you create a command interface from your code (recommended via the [integrate-chat-agent](./fastworkflow/skills_for_coding_fastworkflows/integrate-chat-agent) skill). `train` builds the NLP models; `run` executes the workflow. Your existing code is never modified — fastWorkflow sits as a layer on top.

```mermaid
graph LR
    subgraph A[Build-Time]
        A1(Your Python App) --> A2{Coding Agent + integrate-chat-agent skill};
        A2 --> A3(Generated _commands);
        A3 --> A4(inherits on each class Context);
        A4 --> A5(Review & refine);
    end

    subgraph B[Train-Time — runs once per command set]
        B1(_commands) --> B2{fastworkflow train};
        B2 --> B3(Trained models in ___command_info);
    end

    subgraph C[Run-Time — per request]
        C1(User/Agent input) --> C2{Intent detection + validation\nBERT, CPU};
        C2 --> C3{Parameter extraction + Pydantic validation};
        C3 -->|missing/ambiguous| C4(Clarification prompt);
        C3 -->|valid| C5(CommandExecutor);
        C5 --> C6(Your app logic — DSPy or deterministic);
        C6 --> C7(Response);
    end

    A --> B --> C
```

### Directory structure

```
order_agent/                         # <-- The workflow_folderpath
├── application/                     # <-- Your app code (untouched)
│   └── orders.py
├── _commands/                       # <-- Command wrappers (generated + edited)
│   ├── cancel_order.py              #     a global command
│   ├── Order/                       #     a context: the commands on one order
│   │   ├── _Order.py                #     its class Context: inherits, parents, get_parent, ...
│   │   └── update_address.py
│   ├── _shared/                     #     helper modules the commands import
│   └── _workflow.py                 #     optional workflow settings (the request splitter's)
├── ___command_info/                 # <-- Trained models (generated by `train`)
└── ___convo_info/                   # <-- NLU caches / conversation logs (run-time)

fastworkflow.env                     # model strings, logging, intent model ids
fastworkflow.passwords.env           # API keys

~/.local/state/fastworkflow/         # <-- FASTWORKFLOW_STATE_ROOT (run-time)
└── workflows/<workflow-id>/          #     one namespace per workflow
    ├── conversations/                #     {channel_id}.sqlite3
    ├── session_state/                #     suspended (awaiting_user) turns
    ├── checkpoints/                  #     per-channel checkpoints
    └── function_cache/               #     @enablecache, fingerprinted
```

> [!tip]
> Add `___command_info` and `___convo_info` to your `.gitignore`. Persistent
> run-time state lives outside the workflow folder, under `FASTWORKFLOW_STATE_ROOT`
> (default `~/.local/state/fastworkflow`), so it is not part of your repo.

---

## Installation

```sh
pip install fastworkflow              # core (CPU inference, plain litellm client)
pip install "fastworkflow[server]"    # adds the FastAPI/MCP HTTP service
pip install "fastworkflow[training]"  # adds HuggingFace datasets for the train step
# Or with uv: uv pip install fastworkflow
```

**Notes**
- Linux/macOS only — on Windows use WSL. Python 3.13–3.14 (stdlib `sqlite3` replaced the abandoned `speedict`/RocksDB dependency that blocked 3.13 installs).
- The core install (about 0.4 GB) runs trained workflows and has no PyTorch: the default intent head runs its encoder in ONNX Runtime, from the encoder's published ONNX export, with vectors equal to the PyTorch model's.
- `fastworkflow train` and `fastworkflow learn` need the optional `training` extra (PyTorch, Transformers, scikit-learn and HuggingFace `datasets`): `pip install "fastworkflow[training]"`, or `uv sync --extra training` from this repo. So does running a workflow trained in the fine-tuned `per_context` or `workflow` layout. Without the extra those commands stop at start and say what to install.
- On-disk conversation stores are now `{channel_id}.sqlite3` under `FASTWORKFLOW_STATE_ROOT/workflows/<workflow-id>/conversations`. NLU caches use `*.sqlite3` under `___convo_info/`. Pre-existing RocksDB `.rdb` / `cache.db` directories are unused and may be deleted. Downstream shims that aliased `speedict.Rdict` to `rocksdict.Rdict` can be removed.

The core depends on **plain** `litellm` (client only — no proxy server stack), so it co-installs cleanly with downstream apps that pin a plain `litellm`. Server-only deps live behind the `server` extra.

**Breaking changes in 3.0.0 (no migration path — same as the SQLite switch):**
- **Persistent state relocated.** The `SPEEDDICT_FOLDERNAME` env var is removed. All run-time state now lives under `FASTWORKFLOW_STATE_ROOT` (default `~/.local/state/fastworkflow`), namespaced per workflow at `workflows/<workflow-id>/` (id = the workflow folder name, or `FASTWORKFLOW_WORKFLOW_ID`). Pre-3.0 state under the old CWD-relative folder is abandoned; suspended sessions and conversations do not carry over.
- **`WorkflowExecutionContext.process_message()` removed.** Use `process_turn()` (returns the public `TurnOutput`); it shares the same dispatch.
- **Session-state `schema_version` bumped to 3.** Older pending blobs are refused (not migrated) and the session starts clean.
- **Dead config removed.** `LLM_RESPONSE_GEN` / `LITELLM_API_KEY_RESPONSE_GEN` had no consumers and are gone from templates. `run` no longer hard-fails when `LITELLM_API_KEY_SYNDATA_GEN` is absent (warns instead — Bedrock/proxy setups don't need it).

### Dependency compatibility

| Package | Supported range | Notes |
|---|---|---|
| `onnxruntime` | `>=1.22` | Runs the default intent head's encoder (core install) |
| `transformers`, `torch` | `transformers>=5.17.0,<6.0.0`, `torch>=2.7.1,<3` | `training` extra only (training, and the fine-tuned layouts) |
| `dspy` | `>=3.0.1,<4.0.0` | DSPy 3.x API |
| `openai` | `>=2.8.0` | Compatible with openai 2.x |
| `litellm` | `>=1.83.7,<2.0.0` | Client only; FastAPI server deps are in the `server` extra |
| `sentence-transformers` | not a dependency | imposes no constraint downstream |

The base models of the fine-tuned layouts (`workflow`, `per_context`) are configurable via `INTENT_DETECTION_TINY_MODEL` / `INTENT_DETECTION_LARGE_MODEL`; the default layout's encoder via `INTENT_EMBEDDING_MODEL`.

**The local intent model.** By default `fastworkflow train` embeds each command's utterances with a frozen sentence encoder (`intfloat/e5-base-v2`: one download of about 418 MB, shared by every workflow on the machine, never trained, nothing of it stored per workflow) and fits one linear head over every command of the workflow. Besides the generated utterances, each command's description (the first sentence of its `Signature` docstring) and its name are rows of the head, and the seed utterances you wrote count three times. Nothing is fine-tuned, so this step takes seconds (about 10 s for the bundled examples, most of it embedding the rows), the result is under 100 KB per workflow, and it is the same every run. A context is answered by reading the head's output through that context's own commands: one command when the head's probability for it is at or above `INTENT_COMMIT_THRESHOLD` (default 0.65), and otherwise the head is not confident and hands the request on. **The local model never passes a request up on its own.** When the command it thinks is meant lives outside the context (a parent context or the global scope), it hands the request on with that command among the candidates: the remote decision model decides when `JEV_API_KEY` is set, and otherwise the ambiguity question offers the command, and choosing it runs it where it lives, as a climb to the parent would. The training report lists, per workflow, the head's cross-fit accuracy on its own training rows and the most confused pairs of commands (rows of one that the head gives to the other; the top ten and how many exceed 10%), with what to do about a pair: add seed utterances that tell the two apart, or merge the commands. `INTENT_MODEL_LAYOUT` chooses another layout: `workflow` fine-tunes one large classifier for the whole workflow, and `per_context` fine-tunes a small and a large classifier for every context (the default before 2026-11-17). The framework's own built-in workflows (the plan-review plan and the command metadata extraction) are always in the `embedding` layout, whatever this setting says, on the encoder `BAAI/bge-small-en-v1.5` (the default encoder did not pass their reply tests). The settings are read by `train` only. `run_cli` and the servers read whichever layout the published version has, so switching is a retrain (a full one, in any direction); a head trained before 2026-11-17 is read with the rule it was trained with until you retrain. `INTENT_WRONG_COMMIT_TARGET` and `INTENT_FALSE_ESCALATION_TARGET` no longer exist; a value left in an env file is ignored with one warning. Measured through the product trainer and router on the bundled `library` and `retail_workflow` examples (`scripts/experiments/embedding_head.py product`, 2026-11-17, threshold 0.65, the local model alone): on the development benchmarks (735 routing and 120 escalation requests, pooled) the one label it answers is right on 59.6% of requests and wrong on 1.8%, and for 117 of 120 escalation requests the ancestor's command is among the candidates it hands on, none answered with one label; on the fourth benchmark, scored once and not tuned on (264 routing and 46 escalation requests), 45.8% right outright and 3.0% wrong, against 60.2% and 10.2% for the head shipped before it, and the ancestor's command among the candidates for 45 of 46. The price is that it answers outright less often (the rest goes to the next link) and a request takes a median 25 to 32 ms on CPU with 10 threads (52 to 64 ms with one) against 10 ms before. It has not been measured on a large workflow. On disk, a version holds one `workflow/` folder (the head and `scopes.json` with the encoder's id, pooling and prefix, each context's commands, the commit threshold and the cross-fit facts) and, per context, two small files that point to it. The encoder's weights are not part of the trained artifact: a machine that trains or runs the workflow loads the encoder's ONNX export and tokenizer from its Hugging Face cache, and downloads them on first use (an encoder that publishes no ONNX export is read with PyTorch, from the `training` extra). Run in ONNX Runtime, one request's encoding takes about 10 ms for `intfloat/e5-base-v2` and 4 ms for `BAAI/bge-small-en-v1.5` on the reference CPU, about half the PyTorch time.

**Learning from use.** A workflow records each request it resolves (`INTENT_LEARNING_RECORD`, on by default): the request, the command, how it was settled and whether a person or agent confirmed it (a pick at a question, a review that showed the command and was accepted, a plan switched in review). Only confirmed rows teach, never a command-name match, a bare value or a vague reply. `fastworkflow learn <workflow_dir> <env_file>` refits the head with them, without a model call and without embedding the base rows again, and publishes the result as a new version only when it passes a cross-fit gate (the base rows keep their accuracy, and the learned rows are no worse right outright and no more often wrong with confidence than without them); a running server picks up the new version within seconds, without a restart. With enough confirmed requests it may also lower the commit threshold (never raise it; `INTENT_COMMIT_THRESHOLD` set in the env always wins). `INTENT_LEARNING_REFIT=background` does the refit for you every `INTENT_LEARNING_REFIT_EVERY` rows; `fastworkflow learned list|remove|stats` reviews and deletes rows. A head trained before this feature has no stored rows and is refittable after its next `fastworkflow train`.

**One detection chain.** Which command a request means is decided in one way, with no setting: the trained local model decides when it is confident, with no model call; when it is not (several candidates, or "not here"), or where a context has no trained model, the remote decision model is asked if `JEV_API_KEY` is set (one model call for such a request) and decides when it is confident (its best command at or above `INTENT_REMOTE_ACCEPT_THRESHOLD`, default 0.9; "none" or a command of another scope at or above `INTENT_REMOTE_DECLINE_THRESHOLD`, default 0.9, declines the scope; below the accept bar the candidates are asked, and a confident local answer that names a planning command is always checked this way, whatever the path); otherwise the user is asked to choose (or the agent is given the candidates). A context with no trained model therefore does not stop the workflow when `JEV_API_KEY` is set, and startup prints one line that says what the chain is and names such contexts. Without `JEV_API_KEY` an untrained workflow is refused as before. `INTENT_DETECTION_ENGINE` (`auto`, `classifier`, `matcher`, `hybrid`) was removed: the chain is what `hybrid` was, and a value left in an env file is ignored with one warning. Measured before the default layout changed, with the per-context classifiers as the local model, on the first held-out benchmarks of two bundled examples (207 routing and 32 escalation cases): a single correct command for 42% of the routing cases with the classifiers alone, 93% with the remote model alone and 93% with the chain, which made a model call for 59% of the cases; requests that belong to an enclosing context were passed up in 9%, 100% and 91% of the escalation cases. Measured with the embedding head as the local model and the remote model's answers stored (1,102 requests, `docs/remote_link_worth.md`): on the bundled examples the chain at 0.5/0.5 was right on 94.2%, wrong on 3.2% and asked on 2.6%, against 85.2%, 1.9% and 12.9% at the shipped 0.9/0.9; on a large private workflow 77.6%, 13.4% and 9.0% against 55.1%, 6.5% and 38.3%, which is why the bars are 0.9. If the remote model's call fails (credits, a rejected key, a timeout) the local answer or the question stands in as before, one warning is logged and then at most one every 5 minutes, and the request's span carries `remote_failed`.

---

## CLI reference

```sh
# Examples
fastworkflow examples list
fastworkflow examples fetch hello_world

# Move a workflow's removed context_inheritance_model.json into inherits declarations
fastworkflow migrate-contexts <workflow_dir>

# Train intent-detection models (once per command set)
fastworkflow train <workflow_dir> <env_file> <passwords_file>

# Learn from use: refit the local head with the requests people confirmed (no model call), and calibrate its threshold
fastworkflow learn <workflow_dir> <env_file>
fastworkflow learned list|remove|stats <workflow_dir>   # review and delete what was recorded

# Run — agentic mode is the default
fastworkflow run_cli <workflow_dir> <env_file> <passwords_file>
fastworkflow run_cli <workflow_dir> <env_file> <passwords_file> --assistant   # deterministic, non-agentic

# Headless (batch/CI)
fastworkflow run_cli <workflow_dir> <env_file> <passwords_file> \
  --startup_command "your command" --keep_alive False

# Browser chatbot + observability viewer (`run` is also spelled `run_cli`);
# workflow, env files, and trace maintenance are chosen in the browser
fastworkflow run_chatbot
fastworkflow run_chatbot --server-port 8000        # pin the spawned server's port
fastworkflow run_chatbot --expect-encrypted-jwt    # require signed tokens

# Host as a FastAPI/MCP service
python -m fastworkflow.run_fastapi_mcp --workflow_path ./wf --port 8000
```

> [!tip]
> Prefix a natural-language command with `/` during an interactive run to force deterministic (non-agentic) execution. Add `--help` to any command for its full options.

At the `fastworkflow run_cli` prompt, `//new` starts a new conversation, `//exit` quits, and `//cancel` cancels what is pending the way the chat page's Cancel does: a question the agent asked (`ask_user`) ends as a "Command cancelled" result, an open review or approval is answered `no`, and an open command waiting for a missing value or a choice is answered `abort`. A plain `cancel` typed at a prompt is not intercepted: it reaches the workflow under its own rules. **The first Ctrl-C while a turn runs asks the turn to stop**, and the terminal keeps waiting for it: "Stop requested. The step in flight finishes first; a free-form agent run then ends at its next step, and anything else runs to its end. Press Ctrl-C again to stop waiting (the turn then finishes in the background and its output is discarded)." This is the chat page's Stop, with the same answer (`Stopped at your request.` and the commands the turn ran) and the same limits: a model call or command in flight is never cut short, a planning command runs to its end, and a `/` command or a session with no agent model ignores the stop (see [Stopping a running turn](#stopping-a-running-turn)). **A second Ctrl-C stops waiting** and returns to the prompt (Ctrl-C at an idle prompt exits as before); `--timeout_seconds N` does the same, with no stop request first, for a turn that takes longer than N seconds (default: no limit). A turn you stopped waiting on cannot be aborted: it finishes in the background, its commands' side effects still happen, its output is discarded, and your next message runs after it. If it ends with a question, review or approval you never saw, that is cancelled (with the replies `//cancel` sends) before your next message is read, and the prompt says so, so a following `yes` cannot approve something unseen. If the stopped turn ends before your second Ctrl-C lands, that one Ctrl-C is ignored ("The turn has already ended, so that Ctrl-C was ignored. Press Ctrl-C again to exit.") instead of ending the session.

---

## Environment variables reference

Two files per workflow (templates ship with `fastworkflow examples fetch`): `fastworkflow.env` for settings and `fastworkflow.passwords.env` for keys. `fastworkflow train`, `run_cli`, `run_fastapi_mcp`, `build` and `refine` load both (`build` and `refine` take `--env-file-path` and `--passwords-file-path`, and default to the workflow folder's own files when present).

**Precedence, one rule for every variable:** a variable set in the process environment (a shell `export`, a container or CI variable) wins over the env files, and the env files win over the code default. An empty value exported in the shell counts as set: it hides the file's value. One exception: `LOG_LEVEL` is first read when fastWorkflow is imported, before any env file is loaded, so at that moment only the process environment counts; the files apply once they are loaded. litellm, when imported, would load the first `.env` it finds searching upward from its own installed file (so a virtualenv inside a project finds that project's `.env`) into the process environment, where under this rule it would beat the workflow's env files; fastWorkflow turns that off by setting `LITELLM_MODE=PRODUCTION` (that is the variable's only effect in litellm) unless you set `LITELLM_MODE` yourself. Put settings and keys in the workflow's env files or export them; a `.env` above the virtualenv is not read. If your own code imports litellm before fastWorkflow, the load has already happened, and fastWorkflow logs a warning: import fastWorkflow first.

**Models: one is required.** Every model role falls back, so one model is enough:

- The **base model** is `LLM_AGENT`, else `LLM_PLANNER` (no-agent mode). `LLM_PLANNER` falls back to `LLM_AGENT`.
- `LLM_SYNDATA_GEN`, `LLM_PARAM_EXTRACTION`, `LLM_CONVERSATION_STORE`, `LLM_OBSERVATION_SEARCH`, `LLM_POLICY_INTENT` and `LLM_COMMAND_METADATA_GEN` fall back to the base model. `LLM_AGENT` never falls back. `LLM_RESPONSE_GEN` and the distillation roles (`LLM_DISTILLATION`, `LLM_TEACHER_*`, `LLM_STUDENT_*`) are used only when set.
- **The key follows the model**: a role's own `LITELLM_API_KEY_*`, else the key of the role its model came from, else the base role's key when both models name the same provider (the part before the first `/`). A key is never sent to another provider. A `litellm_proxy/` model uses `LITELLM_PROXY_API_KEY`; a `bedrock/` model needs no key (it authenticates from the AWS credential chain).
- A role that falls back says so once at startup in the log, and the run's model provenance records the model each role resolved to and the role it came from.

The smallest working sets: **agent mode** `LLM_AGENT`; **no-agent mode** `LLM_PLANNER` and `JEV_API_KEY`; **training** any one of `LLM_SYNDATA_GEN`, `LLM_AGENT`, `LLM_PLANNER`. Add the model's key where its provider needs one, and `LITELLM_PROXY_API_BASE` for `litellm_proxy/` models. With no base model, `run_cli` and the servers stop at startup and say so; `train` stops at start when it has no model to generate utterances with. The generator model is not part of the generated-data caches or of the training signature: changing it reuses every cached utterance and parameter example.

### `fastworkflow.env`: models

| Variable | Purpose | When needed | Default |
|:---|:---|:---|:---|
| `LLM_AGENT` | The ReAct agent's model, and the base model every other role falls back to. **Unset or empty runs without an agent model** (see "Running without an agent model"; `LLM_PLANNER` and `JEV_API_KEY` are then required) | Agent mode: required | *none* |
| `LLM_PLANNER` | The task planner and splitter | No-agent mode: required | `LLM_AGENT` |
| `LLM_PARAM_EXTRACTION` | Parameter extraction | Optional | base model |
| `LLM_SYNDATA_GEN` | Synthetic utterance and parameter-example generation (`train`) | Optional | base model |
| `LLM_CONVERSATION_STORE` | Conversation topic and summary | Optional | base model |
| `LLM_OBSERVATION_SEARCH` | Search of an offloaded observation (`search_memory`) | Optional | base model |
| `LLM_POLICY_INTENT` | The readings some policy rules use | Optional | base model |
| `LLM_COMMAND_METADATA_GEN` | `fastworkflow refine` (command metadata) | Optional | base model |
| `LLM_RESPONSE_GEN` | The chat's composed answer cards and `ask_user` question forms (`POST /compose_answer_card`, `POST /compose_question_form`; the **Rich answers** switch in `run_chatbot`). No fallback: unset, the composed card and form are absent and everything else works. It also appears in the run's model provenance | `run_chatbot` / FastAPI service (optional) | *none* |
| `LLM_DISTILLATION`, `LLM_TEACHER_AGENT`, `LLM_TEACHER_PLANNER`, `LLM_STUDENT_AGENT`, `LLM_STUDENT_PLANNER` | Distillation runs (`fastworkflow distill`) | `distill` | *none* (no fallback) |
| `LITELLM_PROXY_API_BASE` | LiteLLM Proxy URL | with `litellm_proxy/` models | *not set* |
| `LLM_TIMEOUT_SECONDS` | Per-attempt model timeout of every role without its own | Optional | `120` |
| `LLM_TIMEOUT_SECONDS_<ROLE>`, `LLM_NUM_RETRIES_<ROLE>` | One role's timeout and retries (`<ROLE>` is the name after `LLM_`) | Optional | parameter extraction `20` s and `2`; others `LLM_TIMEOUT_SECONDS` and DSPy's `3` |
| `LLM_CONVERSATION_STORE_TIMEOUT_SECONDS` | Per-attempt client-side deadline for the topic/summary call (2 attempts max) | Optional | `12` |
| `LLM_SPLIT_MAX_TOKENS` | Output token budget of the request splitter | Optional | `4700` |
| `FW_LM_CACHE` | `0` or `false` turns DSPy's response cache off for every model | Optional | `1` |

### `fastworkflow.env`: training and intent detection

| Variable | Purpose | When needed | Default |
|:---|:---|:---|:---|
| `SYNTHETIC_UTTERANCE_GEN_NUMOF_PERSONAS` | Personas that write each command's generated utterances | `train` (optional) | `4` |
| `SYNTHETIC_UTTERANCE_GEN_UTTERANCES_PER_PERSONA` | Utterances each persona writes | `train` (optional) | `5` |
| `SYNTHETIC_UTTERANCE_GEN_PERSONAS_PER_BATCH` | Personas per model call | `train` (optional) | `1` |
| `SYNTHETIC_UTTERANCE_GEN_PERSONA_FILE` | A persona file outside the workflow folder | `train` (optional) | *none* |
| `TRAINING_SEED` | The trainer's seed | `train` (optional) | `42` |
| `INTENT_MODEL_LAYOUT` | `embedding` (a frozen sentence encoder and one linear head for the whole workflow), `workflow` (one fine-tuned large classifier for the whole workflow) or `per_context` (a fine-tuned small and large classifier per context); see "The local intent model" above for the measured trade. Read at train time only; the runtime reads the layout of the published version | `train` (optional) | `embedding` |
| `INTENT_EMBEDDING_MODEL` | Hugging Face id of the `embedding` layout's sentence encoder (one shared download of about 418 MB for the default, never trained, nothing stored per workflow) | `train` (optional) | `intfloat/e5-base-v2` |
| `INTENT_EMBEDDING_POOLING` | `cls` or `mean`: how the encoder's output becomes one vector (the e5 family also gets the prefix `query: ` before every text) | `train` (optional) | `cls` for `BAAI/bge-*`, `mean` otherwise |
| `INTENT_COMMIT_THRESHOLD` | `embedding` layout: the probability at or above which the local model answers with one command; below it the request goes to the remote decision model, else the user is asked. A fixed number, not calibrated | `train` (optional) | `0.65` |
| `INTENT_DETECTION_TINY_MODEL` | HF id for the small intent model (`per_context` layout) | `train` (optional) | `google/bert_uncased_L-4_H-128_A-2` |
| `INTENT_DETECTION_LARGE_MODEL` | HF id for the large intent model (`workflow` and `per_context` layouts) | `train` (optional) | `distilbert-base-uncased` |
| `INTENT_REMOTE_ACCEPT_THRESHOLD` | The probability at or above which the remote decision model's best command is the answer; below it the candidates are asked | `run_cli`, servers (optional) | `0.9` |
| `INTENT_REMOTE_DECLINE_THRESHOLD` | The probability at or above which the remote model's "none", or a command of another scope on the path, declines a scope | `run_cli`, servers (optional) | `0.9` |
| `INTENT_LEARNING_RECORD` | Record every resolved request (what it was, the command, how it was settled, whether a person or agent confirmed it, what the local model knew) in `<workflow>/___convo_info/intent_learning.sqlite3`. `off` writes nothing | `run_cli`, servers (optional) | `on` |
| `INTENT_LEARNING_MIN_CONFIRMATIONS` | Confirmations of one command for one request text before `fastworkflow learn` teaches the head with it | `learn` (optional) | `1` |
| `INTENT_LEARNING_REFIT` | `background`, or `off`: after `INTENT_LEARNING_REFIT_EVERY` new confirmed rows, one daemon thread per workflow refits the head (the same refit and gate as `fastworkflow learn`) | `run_cli`, servers (optional) | `background` |
| `INTENT_LEARNING_REFIT_EVERY` | New confirmed rows that start a background refit | `run_cli`, servers (optional) | `25` |
| `FW_REQUIRE_HEADS` | `1`: a scope with no trained local model is a failure even with `JEV_API_KEY` | Optional | *off* |

### `fastworkflow.env`: turns and planning commands

| Variable | Purpose | When needed | Default |
|:---|:---|:---|:---|
| `FW_TURN_MAX_STEPS` | The most model steps the nested planning-command calls of one turn take together | Optional | `400` |
| `FW_CODE_MAX_PAGES` | The most pages code reads of one full-list step of a planning command | Optional | `20` |
| `FW_SUBTASK_WORKERS` | Per-part model calls of a split request that wait on the model together | Optional | `4` |
| `FW_SPLIT_GATE_THRESHOLD` | With `JEV_API_KEY`, the "one job" probability at or above which a request is not split; `off` turns the gate off | Optional | `0.85` |
| `FW_DRAFT_ARGUMENTS` | `off` stops drafting a planning command's arguments for the review | Optional | `on` |
| `FW_EXTRACTION_ARGUMENT_CHECKS` | `off` turns off the strict checks of extracted values | Optional | `on` |
| `FW_JEV_FIELD_GIVEN` | `off` turns off the remote "was this value given" check | Optional | `on` |
| `FW_JEV_MISSING_VALUE_REPLY` | `off` turns off the remote read of a reply to a parameter question | Optional | `on` |
| `FW_JEV_REPLY_WAIT` | `off`: the remote read of a reply no longer offers "wait" | Optional | `on` |
| `FW_APPROVAL_BINDING` | The approval-binding check: `off`, `shadow` or `enforce` (another value warns once and enforces) | Optional | `enforce` |
| `FW_MODEL_CONTEXT_TOKENS` | The agent model's context window, from which every byte budget below is a fixed fraction | Optional | the `LLM_AGENT` model's metadata, else `131072` |
| `FW_TRAJECTORY_MAX_BYTES` | The whole executor ReAct prompt; observations are offloaded oldest-first when it is over | Optional | from the window |
| `FW_ANSWER_REHYDRATION_MAX_BYTES` | Answer-time extraction budget | Optional | from the window |
| `FW_OFFLOAD_MIN_SAVING_BYTES` | Minimum bytes an offload must free | Optional | from the window |
| `FW_OFFLOAD_EVIDENCE_REDACTION` | Scrub credentials from offloaded observations (`on`/`off`) | Optional | `on` |

### `fastworkflow.env`: state, servers and observability

| Variable | Purpose | When needed | Default |
|:---|:---|:---|:---|
| `FASTWORKFLOW_STATE_ROOT` | Absolute root for all persistent state (conversations, suspended sessions, checkpoints, function caches, and the always-on observability record — for `run`/`run_fastapi_mcp`/`run_chatbot` and library embedders alike, an owner-only (`0600` file, `0700` directory) SQLite database at `workflows/<workflow-id>/observability.sqlite3`, pruned automatically by `FW_OBS_RETENTION_DAYS` and `FW_OBS_DB_MAX_BYTES`) | Optional | `~/.local/state/fastworkflow` |
| `FASTWORKFLOW_WORKFLOW_ID` | Overrides the per-workflow state namespace (defaults to the workflow folder name) | Optional | *workflow folder name* |
| `LOG_LEVEL` | Log level: `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`, in any case; another value logs a warning and keeps the current level | Optional | `INFO` |
| `SESSION_STATE_STORE` | Where suspended sessions are kept: `disk` or `redis` | Optional | `disk` |
| `SESSION_STATE_REDIS_URL`, `REDIS_URL` | The Redis URL when `SESSION_STATE_STORE=redis` (the first that is set) | with `redis` | *none* |
| `MAX_LIVE_SESSIONS` | Live sessions kept in the `run_fastapi_mcp` process cache (the soft target) | Optional | `50` |
| `MAX_LIVE_SESSIONS_HARD` | Hard ceiling on live sessions; a new session past it is refused with 503 once idle ones were released | Optional | `4 x MAX_LIVE_SESSIONS` |
| `PINNED_SESSION_IDLE_TTL_SECONDS`, `PROTECTED_SESSION_IDLE_TTL_SECONDS` | Idle seconds before a session that cannot be checkpointed (and one with a question waiting) may expire while live sessions exceed `MAX_LIVE_SESSIONS`; `0` never expires | Optional | `1800`, `86400` |
| `FASTWORKFLOW_DEPLOYMENT_ID` | Names the deployment a session checkpoint belongs to | Optional | `default` |
| `FASTWORKFLOW_CHECKPOINT_PROTOCOL_FLOOR` | The oldest checkpoint protocol version a server restores | Optional | the current version |
| `FASTWORKFLOW_CHATBOT_ACCESS_LOG` | `1` logs one line per `run_chatbot` request | Optional | *off* |
| `FASTWORKFLOW_CONSISTENCY_EMBEDDING_MODEL` | Local embedding model of the observability consistency report | Optional | the built-in model |
| `FW_OBS_RETENTION_DAYS` | Age beyond which the automatic prune (run at recorder startup and hourly) drops spans/artifacts (turn records are exempt) | Optional | `30` |
| `FW_OBS_DB_MAX_BYTES` | Size cap, `-wal` file included; the automatic prune (startup and hourly) evicts oldest spans first, then the oldest finished non-experiment turn records, while over it. A non-integer value is ignored with a warning | Optional | `1073741824` (1 GiB) |
| `FW_OBS_INLINE_ARTIFACT_BYTES` | Larger artifact values are offloaded | Optional | `262144` |
| `FW_OBS_QUEUE_MAX` | Span and artifact writer queue bound | Optional | `10000` |
| `FW_OBS_SYNC_WRITE_TIMEOUT_S` | Busy timeout of in-request database writes | Optional | `5` |
| `FW_OBS_SYNC_BREAKER_COOLDOWN_S` | Cool-down, in seconds, of the breaker that sends turn-record writes to the queue after in-request writes failed | Optional | `60` |
| `FW_OBS_CAPTURE_TRACEBACKS` | Persist exception tracebacks as artifacts. Off by default because tracebacks can carry sensitive values | Optional | `0` |
| `FW_OBS_SUPPRESS_PRUNE` | Withhold the automatic prune. **This is the cross-process contract for a measured run**: the in-process `suppress_pruning()` helper only covers the process that calls it, so when a harness drives a separate server the variable must be in the *server's* environment **before it starts** — the recorder prunes on construction (and hourly after), so setting it afterwards is too late. Confirm the value took hold with `GET /probes/readyz?observability=true`, which reports `pruning_suppressed`; the server also logs the regime at startup | Optional | `0` |

### `fastworkflow.passwords.env`

| Variable | For | When needed |
|:---|:---|:---|
| `LITELLM_API_KEY_AGENT` | `LLM_AGENT`, and every role that falls back to it on the same provider | Agent mode, unless the provider needs no key (Bedrock) |
| `LITELLM_API_KEY_PLANNER` | `LLM_PLANNER`, and the roles that fall back to it | No-agent mode, unless the provider needs no key; otherwise optional (`LITELLM_API_KEY_AGENT` when the provider matches) |
| `LITELLM_API_KEY_SYNDATA_GEN` | `LLM_SYNDATA_GEN` | Optional (follows the model it falls back to) |
| `LITELLM_API_KEY_PARAM_EXTRACTION` | `LLM_PARAM_EXTRACTION` | Optional (follows the model) |
| `LITELLM_API_KEY_CONVERSATION_STORE` | `LLM_CONVERSATION_STORE` | Optional (follows the model) |
| `LITELLM_API_KEY_OBSERVATION_SEARCH` | `LLM_OBSERVATION_SEARCH` | Optional (follows the model) |
| `LITELLM_API_KEY_POLICY_INTENT` | `LLM_POLICY_INTENT` | Optional (follows the model) |
| `LITELLM_API_KEY_COMMANDMETADATA_GEN` | `LLM_COMMAND_METADATA_GEN` (no underscore between COMMAND and METADATA) | Optional (follows the model) |
| `LITELLM_API_KEY_RESPONSE_GEN` | `LLM_RESPONSE_GEN` | with `LLM_RESPONSE_GEN`, unless the provider needs no key |
| `LITELLM_API_KEY_DISTILLATION`, `LITELLM_API_KEY_TEACHER_AGENT`, `LITELLM_API_KEY_TEACHER_PLANNER`, `LITELLM_API_KEY_STUDENT_AGENT`, `LITELLM_API_KEY_STUDENT_PLANNER` | the distillation roles | `distill` |
| `LITELLM_PROXY_API_KEY` | every `litellm_proxy/` model | with a proxy that needs one |
| `JEV_API_KEY` | The remote decision model (Jev): intent detection when the local model is not confident, planning-command matching, the split gate | No-agent mode: required; otherwise optional |

### Using LiteLLM Proxy

Route LLM calls through a [LiteLLM Proxy](https://docs.litellm.ai/docs/simple_proxy) to centralize keys or unify providers — prefix model strings with `litellm_proxy/`:

```sh
# fastworkflow.env
LLM_AGENT=litellm_proxy/bedrock_mistral_large_2407
LITELLM_PROXY_API_BASE=http://127.0.0.1:4000
# fastworkflow.passwords.env
LITELLM_PROXY_API_KEY=your-proxy-api-key
```

When a model uses the `litellm_proxy/` prefix, the per-role keys are ignored and the shared proxy key is used, also for a role that falls back to a proxied model. You can mix proxied and direct models.

---

## Troubleshooting / FAQ

> **`PARAMETER EXTRACTION ERROR`** — the LLM couldn't extract a required parameter. Rephrase more specifically, or strengthen the `Field(description=…)` (and `examples=[…]`) in your Signature.

> **`CRASH RUNNING FASTWORKFLOW`** — the persistent-state folder is corrupted. Delete `FASTWORKFLOW_STATE_ROOT/workflows/<workflow-id>/` (default `~/.local/state/fastworkflow/...`) and re-run.

> **Slow first training run** — the first run downloads BERT/DistilBERT from HuggingFace and makes LLM calls for synthetic-utterance generation. Set `HF_HOME=/path/to/cache` to control model storage; later runs skip the download. A small workflow trains in ~5–8 minutes on CPU.

> **"Retrain with `fastworkflow train`" when a workflow loads** — it was trained by an earlier release. The first retrain after an upgrade generates training utterances for each planning command, which calls the LLM.

> **Commands not recognized** — a command module with an import/syntax error won't load and won't appear as an intent. Check your `_commands/*.py` files.

> **The agent did something unexpected** — open the chatbot (`fastworkflow run_chatbot`, then pick the workflow) and read the turn's span tree. It shows which command intent detection chose, what parameters were extracted, and whether your command failed — usually enough to identify the stage at fault before reaching for a debugger.

> [!tip]
> To debug command files, set up a VSCode `launch.json` with `justMyCode: false`, add breakpoints, and run in debug mode.

---

## For contributors

```sh
git clone https://github.com/radiantlogicinc/fastworkflow.git
cd fastworkflow
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

[Join our Discord](https://discord.gg/k2g58dDjYR) — ask questions, discuss functionality, and showcase your fastWorkflows.

---

## Our work & references

- [Optimizing intent classification with a sentence-transformer pipeline — Part 1](https://medium.com/@adihbhatt04/optimizing-intent-classification-with-a-sentence-transformer-pipeline-architecture-part-2-pca-f353e68696ab)
- [Optimizing intent classification with a sentence-transformer pipeline — Part 2](https://medium.com/@adihbhatt04/optimizing-intent-classification-with-a-sentence-transformer-pipeline-architecture-part-1-586192b25d42)
- [Structured understanding: parameter extraction across leading LLMs](https://medium.com/@sanchitsatija55/structured-understanding-a-comparative-study-of-parameter-extraction-across-leading-llms-8e65b0333ddf)
- [A generalized parameter extraction framework](https://medium.com/@sanchitsatija55/a-generalized-parameter-extraction-framework-dab9adfd1eef)
- [DSPy — Compiling Declarative Language Model Calls into Self-Improving Pipelines](https://arxiv.org/abs/2310.03714)
- [LLMs Can't Plan, But Can Help Planning in LLM-Modulo Frameworks](https://openreview.net/forum?id=Th8JPEmH4z)

---

## License

`fastWorkflow` is released under the Apache License 2.0 — see [LICENSE](LICENSE).
