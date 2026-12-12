"""A matched part keeps its review, and a part no command serves comes back as a not-run entry that carries its own
request and the commands available here (no-agent mode).

The commands are the library's execution commands.

Driven as tests/test_no_agent_review.py is: the real agent context on the annotated library copy, no agent model. The
scripted seams are the planner's split, the shared extractor's model and the remote decision model. No test here can
reach a model: every model call and every network connection is refused (``_offline``)."""
from __future__ import annotations

import pytest

from fastworkflow.review import approval_binding
from fastworkflow.core import no_agent_mode
from fastworkflow.review.approval_binding import Surface
from fastworkflow.core.turn import TurnStatus
from fastworkflow.engine.workflow_execution_context import NOT_RUN_ARTIFACT, WorkflowExecutionContext
from fastworkflow.intent import intent_loop
from tests.network_guard import refuse_network
from tests.scripted_extractor import ScriptedExtractor
from tests.test_approval_binding import annotated_library, todo  # noqa: F401 - the real agent on the library copy
from tests.helpers_round1_gate import JOKE, _split_into, gated  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401
from tests.conftest import script_matcher

pytestmark = [pytest.mark.usefixtures("initialized_fastworkflow")]

PLAN = "Library/book_by_title"
HOST = Surface(kind="host", verified=True, uid="user-1")
UNVERIFIED = Surface(kind="host", verified=False, uid=None)
JOKE_EMMA = "tell Ann a joke about Emma"
JOKE_PERSUASION = "tell Ann a joke about Persuasion"
HAIKU = "write me a haiku about the weather in Paris"


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """The earlier version of this file reached the configured provider once (a stray ``monkeypatch.undo()`` took the
    no-agent fixture away). Now nothing can: litellm's calls raise and every non-local socket connection is refused."""
    import litellm

    def refuse(*args, **kwargs):
        raise AssertionError("a model call or a network connection was attempted from a test of this file")

    monkeypatch.setattr(litellm, "completion", refuse)
    monkeypatch.setattr(litellm, "acompletion", refuse)
    # A connection is refused as a machine with no network refuses it (ConnectionRefusedError), so the sentence
    # encoder's Hugging Face freshness check falls back to the local cache; any other connection still fails the test
    # (tests/network_guard.py, bd fix-9lcf).
    guard = refuse_network(monkeypatch, "a model call or a network connection was attempted from a test of this file")
    yield
    guard.check()


@pytest.fixture(autouse=True)
def _drafting_on(monkeypatch):
    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "on")


@pytest.fixture(autouse=True)
def _no_agent(gated, no_agent_model, no_planner_key, monkeypatch):
    def never(self):
        raise AssertionError("the agent LM was built in no-agent mode")

    monkeypatch.setattr(WorkflowExecutionContext, "_agent_dspy_context", never)
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.build_query_with_next_steps",
                        lambda user_query, session, **kwargs: setattr(session, "_initial_plan_text", "") or user_query)


class _TitleInRequest(ScriptedExtractor):
    """The shared extractor's model: the title is the book the text it reads names (its last message, the request
    and any reply), else not found."""

    def forward(self, prompt=None, messages=None, **kwargs):
        text = str((messages or [{}])[-1].get("content", "")) if messages else str(prompt)
        title = next((t for t in ("Persuasion", "Emma") if t in text), "NOT_FOUND")
        self.answers = iter([{"reasoning": "scripted", "title": title}])
        return super().forward(prompt=prompt, messages=messages, **kwargs)


def extractor_reads_the_title(monkeypatch) -> ScriptedExtractor:
    from fastworkflow.parameters import signatures

    lm = _TitleInRequest([])
    original = signatures.dspy_utils.get_lm
    monkeypatch.setattr(signatures.dspy_utils, "get_lm",
                        lambda name, *a, **k: lm if name == "LLM_PARAM_EXTRACTION" else original(name, *a, **k))
    return lm


class Matcher:
    """The remote decision model: ``pick`` confidently for the texts that mention a book, no answer otherwise; every ask
    is recorded."""

    def __init__(self, pick: str | None = None):
        self.pick, self.asked = pick, []

    def __call__(self, text):
        if self.pick is None or "joke about" not in text:
            return None
        return {self.pick: 0.95, "none": 0.0}

    def install(self, monkeypatch) -> "Matcher":
        self.asked = script_matcher(monkeypatch, self)
        return self


def _reply(gated, message):
    # The host is given its token once, when a review or an approval opens; every reply carries that one.
    if getattr(gated, "token", None) is None:
        delivery = approval_binding.take_delivery(gated.wf)
        gated.token = delivery["token"] if delivery else None
    token = gated.token
    return gated.ctx.process_turn(message, approval_surface=HOST, approval_token=token)


def _review(out):
    artifacts = out.command_outputs[-1].command_response.artifacts
    assert artifacts.get("question_kind") == "review", artifacts
    return artifacts["review"]


def _ran(out) -> bool:
    return any(o.command_name.startswith("Library/") for o in out.command_outputs)


def _stops(out):
    return out.command_outputs[-1].command_response.artifacts.get(NOT_RUN_ARTIFACT)


# ---------------------------------------------------------------- a matched part keeps its review

def test_matched_parts_of_a_split_turn_get_the_review(gated, monkeypatch):
    """Two parts the remote model matches to one execution command: the draft binds each, the review opens and shows
    each part's drafted title."""
    match = Matcher(PLAN).install(monkeypatch)
    extractor_reads_the_title(monkeypatch)
    _split_into(monkeypatch, [JOKE_EMMA, JOKE_PERSUASION])
    out = gated.ctx.process_turn(f"{JOKE_EMMA} and {JOKE_PERSUASION}", approval_surface=HOST)

    assert out.status is TurnStatus.AWAITING_USER, out.answer
    first, second = _review(out)["items"]
    assert first["means"] == {"kind": "plain", "name": PLAN} and second["means"] == {"kind": "plain", "name": PLAN}
    assert [(i["name"], i["value"], i["drafted"]) for i in first["inputs"]] == [("title", "Emma", True)]
    assert [(i["name"], i["value"], i["drafted"]) for i in second["inputs"]] == [("title", "Persuasion", True)]
    assert match.asked


def test_a_matched_part_with_a_required_value_unbound_shows_it_open_in_the_review(gated, monkeypatch):
    """The turn is reviewed, so no value question comes first: the review shows the first part's title open and
    refuses an accept while it is; the title is given in the review, and that reply runs the turn (it changes no
    data, bd fix-bu7d)."""
    Matcher(PLAN).install(monkeypatch)
    extractor_reads_the_title(monkeypatch)
    cats = "tell Ann a joke about cats"
    _split_into(monkeypatch, [cats, JOKE_PERSUASION])
    asked = gated.ctx.process_turn(f"{cats} and {JOKE_PERSUASION}", approval_surface=HOST)

    assert asked.status is TurnStatus.AWAITING_USER, asked.answer
    first, second = _review(asked)["items"]
    assert first["blocking"] is True and {f["name"]: f["state"] for f in first["fields"]}["title"] == "missing"
    assert second["blocking"] is False
    refused = _reply(gated, "yes")
    assert refused.status is TurnStatus.AWAITING_USER and not _ran(refused)
    done = _reply(gated, "change 1: title=Emma")
    item = gated.ctx._turn_subtask_plan.items[0]
    assert [(i.name, i.value, i.drafted) for i in item.inputs] == [("title", "Emma", False)]
    assert done.status is TurnStatus.COMPLETED and _ran(done) and not _stops(done)


# ---------------------------------------------------------------- the entry carries the request and the commands

def test_a_split_turn_entry_carries_its_own_request_and_a_single_part_its_message(gated, monkeypatch):
    """Unattended turns (an attended one asks which command is meant first): each part no command serves comes back
    as an entry with its own request and the execution commands available here (the key
    ``available_commands``), the framework's core commands left out, the closest ones first."""
    Matcher().install(monkeypatch)
    _split_into(monkeypatch, [JOKE, HAIKU])
    out = gated.ctx.process_turn(f"{JOKE} and {HAIKU}", approval_surface=UNVERIFIED, unattended=True)

    first, second = _stops(out)
    assert (first["request"], second["request"]) == (JOKE, HAIKU)
    names = [plan["name"] for plan in first["available_commands"]]
    assert PLAN in names and "Library/find_member" in names
    assert not set(name.rpartition("/")[2] for name in names) & intent_loop._core_names()
    flags = [plan["closest"] for plan in first["available_commands"]]
    assert flags == sorted(flags, reverse=True)   # the closest ones, if any, come first

    _split_into(monkeypatch, [JOKE])
    out = gated.ctx.process_turn(JOKE, approval_surface=UNVERIFIED, unattended=True)
    (single,) = _stops(out)
    assert single["request"] == JOKE


def test_an_entry_that_is_not_ad_hoc_has_no_request():
    entry = no_agent_mode.stop_entry(command="Library/x", suggested_plan="", means="plain")
    assert "request" not in entry and "available_commands" not in entry
