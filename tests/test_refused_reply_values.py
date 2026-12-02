"""A value a reply gives is judged as the first question's values were, before anything runs (bd fix-bu7d).

One rule for every parameter question (the gate's, a pinned plan's, the "/" path's, the review's typed edit), for a
planning and an execution command, a required and an optional value: the guards, then the command's own validators,
judge the value a reply gives. A refused value is asked about again with the refused text, the reason and the offered
values, exactly as a first ask; nothing runs with it. The asking rule bounds it: a value refused again is a reply with
no progress, asked once more, and the second in a row stops with the refusal in its own words (never "missing required
argument" for a value that was given and refused).

Real components on the annotated library copy, no agent model, as tests/test_review_offered_value_turns.py (its ``rja``
and ``finds_raj`` contexts). ``Library/member_report`` and ``Library/find_member`` refuse a misspelt member name and
offer the closest; a name close to none stands and finds nothing (the library's rule, ``_shared/names.py``)."""
from __future__ import annotations

import pytest

from fastworkflow.core.turn import TurnStatus
from tests.scripted_extractor import ScriptedExtractor
from tests.test_approval_binding import annotated_library, no_live_model, todo  # noqa: F401
from tests.test_parameter_loop import HOST, _lookups, _offline, _reply, no_agent  # noqa: F401
from tests.test_review_offered_value_turns import (  # noqa: F401
    FIND, IS_RAJ, RAJ_RAN, REFUSAL, REPORT, RJA, _artifacts, _kind_refused, _request, finds_raj, rja)
from tests.test_round1_gate import gated  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

RJAA = "no member matches 'rjaa patel' (did you mean Raj Patel?)"
REFUSED_RJAA = {"member": {"value": "rjaa patel", "why": RJAA}}
RETRY = "That did not give a value I could use. "
NAMED = f"{REPORT} rja patel"
MEMBER_SEARCH = "Library/find_member"


def _gate(env):
    """The gate's question of a part that names its command (not reviewed): the drafted name is refused."""
    env.parts = [NAMED]
    out = env.ctx.process_turn(NAMED, approval_surface=HOST)
    assert out.status is TurnStatus.AWAITING_USER and _request(out)["invalid"] == ["member"], out.answer
    return out


def _pinned(env):
    out = env.ctx.process_turn(RJA, use_plan=REPORT, approval_surface=HOST)
    assert out.status is TurnStatus.AWAITING_USER and _request(out)["invalid"] == ["member"], out.answer
    return out


def _not_run(out) -> dict:
    assert out.status is TurnStatus.COMPLETED, out.answer
    (stop,) = _artifacts(out)["fw_not_run"]
    return stop


# ---- the gate's question, a planning command, a required value a validator refuses ---------------------------------


@pytest.mark.parametrize("reply", ["rjaa patel", "member: rjaa patel"])
def test_at_the_gate_a_second_misspelling_is_refused_and_asked_about_again(rja, reply):
    _gate(rja)

    again = _reply(rja, reply)

    assert again.status is TurnStatus.AWAITING_USER, again.answer
    assert again.answer == (f"{RETRY}I can't run Library/member report yet: {RJAA}. Which member should I use? "
                            "Only your answer is read; anything else in the reply is ignored.")
    assert _request(again) == {"command": REPORT, "missing": [], "invalid": ["member"], "values": {},
                               "suggestions": {"member": ["Raj Patel"]}, "refused": REFUSED_RJAA}
    assert _lookups(rja) == []                              # nothing ran with the refused value

    done = _reply(rja, "raj patel")                         # the offered name, in the offer's spelling

    assert done.status is TurnStatus.COMPLETED and _lookups(rja) == [RAJ_RAN]
    assert "Raj Patel has 2 books on loan." in done.answer


def test_at_the_gate_a_value_refused_twice_in_a_row_stops_with_the_refusal_in_its_own_words(rja):
    _gate(rja)
    _reply(rja, "rjaa patel")

    stop = _not_run(_reply(rja, "rjaa patel"))

    assert _lookups(rja) == [] and rja.ctx._waiting is None
    assert stop["command"] == REPORT
    assert stop["reason"] == f"it cannot run as planned ({RJAA}), and no usable reply was given"
    assert "missing required argument" not in stop["reason"]


def test_at_the_gate_a_good_value_after_a_refused_one_runs_and_the_count_starts_again(rja):
    """A different value refused each time is still no progress (the same value is open); a good one runs."""
    _gate(rja)
    again = _reply(rja, "raj patle")
    assert again.status is TurnStatus.AWAITING_USER
    assert _request(again)["refused"]["member"]["value"] == "raj patle"

    done = _reply(rja, "Raj Patel")

    assert done.status is TurnStatus.COMPLETED and _lookups(rja) == [RAJ_RAN]


def test_at_the_gate_a_reply_the_validator_refuses_without_offering_values_is_asked_about_again(rja):
    """A validator's refusal that names the field and offers nothing (``everyone`` names no one member): asked again
    with its own message; the question's data has the refused text and no ``suggestions``."""
    _gate(rja)

    again = _reply(rja, "everyone")

    assert again.status is TurnStatus.AWAITING_USER, again.answer
    request = _request(again)
    assert request["invalid"] == ["member"] and "suggestions" not in request
    assert request["refused"]["member"]["value"] == "everyone"
    assert "which names no one member" in again.answer and "which names no one member" in request["refused"]["member"]["why"]
    assert _lookups(rja) == []


def test_at_the_gate_prose_taken_as_the_one_open_value_is_judged_by_the_validator(rja):
    """With one value open the whole reply is the value. The library's validator refuses a name CLOSE to a member's
    (and offers it); a text close to none stands as a search that finds nothing (its rule, not the framework's). So
    prose runs the report on that text and finds no member; it is never run past a refusal."""
    _gate(rja)

    done = _reply(rja, "hmm let me think")

    assert done.status is TurnStatus.COMPLETED, done.answer
    assert _lookups(rja) == [("find_member", "hmm let me think")]


def test_at_the_gate_cancel_ends_the_part(rja):
    _gate(rja)
    _reply(rja, "rjaa patel")

    stop = _not_run(_reply(rja, "cancel"))

    assert _lookups(rja) == [] and "declined" in stop["reason"]


def test_at_the_gate_none_for_a_required_refused_value_leaves_it_open(rja):
    """``none`` is no value of a required field: the question comes back (a reply with no progress) and nothing runs."""
    _gate(rja)

    again = _reply(rja, "member: none")

    assert again.status is TurnStatus.AWAITING_USER and _lookups(rja) == [], again.answer


# ---- a pinned plan's question ---------------------------------------------------------------------------------------


def test_a_pinned_plans_replacement_the_validator_refuses_is_shown_refused_again(rja):
    _pinned(rja)

    again = _reply(rja, "member: rjaa patel")

    assert again.status is TurnStatus.AWAITING_USER, again.answer
    assert again.answer.startswith(RETRY) and f"- member (required): not usable: {RJAA}\n" in again.answer
    request = _request(again)
    row = next(row for row in request["parameters"] if row["name"] == "member")
    assert (row["state"], row["value"], row["why"]) == ("invalid", "rjaa patel", RJAA)
    assert request["suggestions"] == {"member": ["Raj Patel"]} and "member" not in request["values"]
    assert _lookups(rja) == []

    done = _reply(rja, "member: Raj Patel")

    assert done.status is TurnStatus.COMPLETED and _lookups(rja) == [RAJ_RAN]


def test_a_pinned_plans_value_refused_twice_in_a_row_stops_with_the_refusal_in_its_own_words(rja):
    _pinned(rja)
    _reply(rja, "member: rjaa patel")

    stop = _not_run(_reply(rja, "member: rjaa patel"))

    assert _lookups(rja) == []
    assert stop["reason"] == f"it cannot run as planned ({RJAA}), and no usable reply was given"


def test_a_pinned_plans_yes_while_a_value_is_refused_never_runs_and_the_stop_names_the_refusal(rja):
    _pinned(rja)
    again = _reply(rja, "yes")
    assert again.status is TurnStatus.AWAITING_USER

    stop = _not_run(_reply(rja, "yes"))

    assert _lookups(rja) == []
    assert stop["reason"] == f"it cannot run as planned ({REFUSAL}), and no usable reply was given"


def test_a_pinned_plans_yes_after_a_refused_replacement_does_not_run_with_it(rja):
    """The refused replacement is not kept among the values: a yes after it is not an accept of it."""
    _pinned(rja)
    _reply(rja, "member: rjaa patel")

    stop = _not_run(_reply(rja, "yes"))

    assert _lookups(rja) == [] and RJAA in stop["reason"]


def test_a_pinned_plans_optional_value_a_guard_refuses_stops_naming_the_refusal_not_a_missing_value(finds_raj):
    _kind_refused(finds_raj)
    _reply(finds_raj, "yes")

    stop = _not_run(_reply(finds_raj, "yes"))

    assert _lookups(finds_raj) == [] and stop["command"] == FIND
    assert stop["reason"] == ("it cannot run as planned (kind is not one of book, member), and no usable reply was given")


def test_a_pinned_plans_optional_refused_value_replaced_by_a_good_one_runs(finds_raj):
    _kind_refused(finds_raj)

    done = _reply(finds_raj, "kind: member")

    assert done.status is TurnStatus.COMPLETED, done.answer
    assert finds_raj.ctx._turn_subtask_bindings[-1]["ran"] == {"name": "Raj", "kind": "member"}


# ---- the "/" path ---------------------------------------------------------------------------------------------------


def test_on_the_slash_path_a_value_refused_twice_in_a_row_ends_the_command_naming_the_refusal(rja):
    rja.ctx.process_turn("/member_report rja patel", approval_surface=HOST)
    again = rja.ctx.process_turn("rjaa patel", approval_surface=HOST)
    assert _request(again)["refused"] == REFUSED_RJAA

    ended = rja.ctx.process_turn("rjaa patel", approval_surface=HOST)

    assert _lookups(rja) == [] and rja.ctx._waiting is None
    assert "was not run: no usable answer was given in 2 replies in a row" in ended.answer
    assert RJAA in ended.answer, ended.answer


# ---- an execution command at the gate (no agent model) -------------------------------------------------------------


class _QueryRja(ScriptedExtractor):
    def forward(self, prompt=None, messages=None, **kwargs):
        self.answers = iter([{"reasoning": "scripted", "query": "rja patel"}])
        return super().forward(prompt=prompt, messages=messages, **kwargs)


@pytest.fixture
def search(no_agent, monkeypatch):  # noqa: F811
    from fastworkflow.parameters import signatures

    lm = _QueryRja([])
    original = signatures.dspy_utils.get_lm
    monkeypatch.setattr(signatures.dspy_utils, "get_lm",
                        lambda name, *a, **k: lm if name == "LLM_PARAM_EXTRACTION" else original(name, *a, **k))
    no_agent.parts = [f"{MEMBER_SEARCH} rja patel"]
    return no_agent


def test_an_execution_commands_reply_value_is_judged_by_its_validator_before_it_runs(search):
    out = search.ctx.process_turn(f"{MEMBER_SEARCH} rja patel", approval_surface=HOST)
    assert out.status is TurnStatus.AWAITING_USER, out.answer
    first = _request(out)
    assert first["invalid"] == ["query"] and first["suggestions"] == {"query": ["Raj Patel"]}
    assert first["refused"]["query"]["value"] == "rja patel"

    again = _reply(search, "rjaa patel")

    assert again.status is TurnStatus.AWAITING_USER, again.answer
    request = _request(again)
    assert request["invalid"] == ["query"] and request["suggestions"] == {"query": ["Raj Patel"]}
    assert request["refused"] == {"query": {"value": "rjaa patel", "why": RJAA}}
    assert again.answer.startswith(RETRY) and RJAA in again.answer and _lookups(search) == []

    done = _reply(search, "Raj Patel")

    assert done.status is TurnStatus.COMPLETED and _lookups(search) == [RAJ_RAN]


def test_an_execution_commands_value_refused_twice_in_a_row_is_not_run(search):
    search.ctx.process_turn(f"{MEMBER_SEARCH} rja patel", approval_surface=HOST)
    _reply(search, "rjaa patel")

    stop = _not_run(_reply(search, "rjaa patel"))

    assert _lookups(search) == [] and RJAA in stop["reason"] and "missing required argument" not in stop["reason"]


# ---- the review's typed edit ---------------------------------------------------------------------------------------


def test_in_the_review_a_typed_value_the_validator_refuses_is_shown_refused_and_nothing_runs(rja):
    opened = rja.ctx.process_turn(RJA, approval_surface=HOST)
    assert "review" in _artifacts(opened)

    again = _reply(rja, "change 1: member='rjaa patel'")

    assert again.status is TurnStatus.AWAITING_USER and _lookups(rja) == [], again.answer
    assert f"Cannot run as shown: {RJAA}." in again.answer
    member = next(row for row in _artifacts(again)["review"]["items"][0]["fields"] if row["name"] == "member")
    assert (member["state"], member["value"], member["suggestions"]) == ("refused", "rjaa patel", ["Raj Patel"])

    done = _reply(rja, "Raj Patel")

    assert done.status is TurnStatus.COMPLETED and _lookups(rja) == [RAJ_RAN]


# ---- with an agent model: the stop hands the part on, it is not asked a third time ---------------------------------


def test_a_running_parts_question_says_what_the_validator_refused_and_the_stop_hands_the_part_on(todo, monkeypatch):  # noqa: F811
    """With an agent model, a part whose typed call the command's validator refuses while it RUNS asks about the
    refused value (the running part's question): the refused text, the reason and the offered names are its data. The
    part runs again on each reply, so a replacement is judged by the same validator before anything else runs; refused
    again it is asked once more, and the second in a row is the stop, whose hand-over with an agent model is the text
    planner and the agent: no third question."""
    import dspy
    from fastworkflow.agent import workflow_agent
    from fastworkflow.parameters import signatures
    from tests.conftest import script_matcher
    from tests.test_approval_binding import _finish
    from tests.test_parameter_loop import REAL_BUILD, _TextPlanner
    from tests.test_review_offered_value_turns import _WritesRja

    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "on")
    lm = _WritesRja([])
    original = signatures.dspy_utils.get_lm
    monkeypatch.setattr(signatures.dspy_utils, "get_lm",
                        lambda name, *a, **k: lm if name == "LLM_PARAM_EXTRACTION" else original(name, *a, **k))
    monkeypatch.setattr(workflow_agent, "_jev_lm", lambda *args, **kwargs: None)
    script_matcher(monkeypatch, lambda text: {REPORT: 0.9, "none": 0.0})
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.split_into_subtasks", lambda user_query, **k: [user_query])
    from fastworkflow.intent import intent_loop
    from fastworkflow.planning import planning_commands as pc

    command = workflow_agent.load_planning_command_map(todo.wf.folderpath)[REPORT]
    with intent_loop.on_owner_record(todo.wf, REPORT), pytest.raises(pc.PlanningCommandInputError) as refused:
        pc.check_input(command, {"member": "rjaa patel"}, NAMED, todo.wf)
    typed = []

    def typed_call(planning_command, request_text, *args, **kwargs):
        typed.append(request_text)                 # the run's own typed call, refused as the validator refuses it
        raise refused.value

    monkeypatch.setattr(workflow_agent, "typed_planning_call", typed_call)
    planner = _TextPlanner([], adapter=dspy.JSONAdapter())
    monkeypatch.setattr(workflow_agent, "build_query_with_next_steps",
                        lambda *args, **kwargs: REAL_BUILD(*args, **{**kwargs, "planner_lm": planner}))
    ctx = todo.ctx

    first = ctx.process_turn(NAMED)

    assert first.status is TurnStatus.AWAITING_USER and RJAA in first.answer, first.answer
    assert ctx._waiting.payload["after"] == "resume_part"
    assert _request(first) == {"command": REPORT, "missing": [], "invalid": ["member"], "values": {},
                               "suggestions": {"member": ["Raj Patel"]}, "refused": REFUSED_RJAA}
    todo.script.steps = _finish()

    again = ctx.process_turn("rjaa patel")

    assert again.status is TurnStatus.AWAITING_USER and RJAA in again.answer, again.answer
    assert _request(again)["refused"] == REFUSED_RJAA and len(typed) == 2

    done = ctx.process_turn("rjaa patel")

    assert done.status is TurnStatus.COMPLETED, done.answer
    assert ctx._waiting is None and ctx._resolution_pending is False and len(typed) >= 3


# ---- with an agent model, at the gate -------------------------------------------------------------------------------


@pytest.fixture
def agent_gate(gated, no_planner_key, monkeypatch):  # noqa: F811
    """The library context WITH an agent model (``gated``), drafting on, the split, matcher and extractor scripted."""
    from fastworkflow.parameters import signatures
    from tests.conftest import script_matcher
    from tests.test_review_offered_value_turns import _WritesRja

    monkeypatch.setenv("FW_DRAFT_ARGUMENTS", "on")
    lm = _WritesRja([])
    original = signatures.dspy_utils.get_lm
    monkeypatch.setattr(signatures.dspy_utils, "get_lm",
                        lambda name, *a, **k: lm if name == "LLM_PARAM_EXTRACTION" else original(name, *a, **k))
    monkeypatch.setattr("fastworkflow.agent.workflow_agent.split_into_subtasks", lambda user_query, **k: [NAMED])
    script_matcher(monkeypatch, lambda text: {REPORT: 0.9, "none": 0.0})
    gated.script.steps = []
    return gated


def test_with_an_agent_model_the_gates_question_judges_the_reply_and_the_stop_hands_the_part_on(agent_gate):
    """With an agent model the gate asks about a drafted value the validator refuses, and judges the reply the same
    way. The second refused reply in a row is the stop, and with an agent model the stop hands the part on (the text
    planner or the agent): no third question, and the plan is never run with the refused value."""
    from tests.test_approval_binding import _finish

    out = agent_gate.ctx.process_turn(NAMED, approval_surface=HOST)
    assert out.status is TurnStatus.AWAITING_USER and REFUSAL in out.answer, out.answer

    again = _reply(agent_gate, "rjaa patel")

    assert again.status is TurnStatus.AWAITING_USER and again.answer.startswith(RETRY) and RJAA in again.answer
    assert _request(again)["refused"] == REFUSED_RJAA and _lookups(agent_gate) == []
    agent_gate.script.steps = _finish()

    done = _reply(agent_gate, "rjaa patel")

    assert done.status is TurnStatus.COMPLETED, done.answer
    assert agent_gate.ctx._waiting is None and "Which member should I use" not in done.answer
    assert _lookups(agent_gate) == []                      # the plan did not run with the refused value
