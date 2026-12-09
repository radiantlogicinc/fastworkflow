"""``resolution.part_intent``: the one decision of which command or plan a part gets (bd fix-o1lg, steps S2 and S3).

Real components: the annotated library copy with its trained local intent models (the review gate's ``gated``
fixture). The remote decision model's answer is the one scripted seam (``script_matcher``, tests/conftest.py), so no
test here calls a model.
"""
from __future__ import annotations

import pytest

from fastworkflow.core import turn_cache
from fastworkflow._workflows.plan_metadata_extraction import resolution
from tests.conftest import script_matcher
from tests.test_approval_binding import annotated_library, no_live_model, todo  # noqa: F401
from tests.scripted_head import scripted_head  # noqa: F401 - the local head's answer, scripted (bd fix-z4l5)
from tests.helpers_round1_gate import FIND, FIND_ANSWER, JOKE, gated  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

# The library's commands are execution commands.
pytestmark = pytest.mark.usefixtures("initialized_fastworkflow")

BY_TITLE = "Library/book_by_title"
AUTHOR = "Library/author_books"
LOANS = "Library/book_loans"


@pytest.fixture(autouse=True)
def a_turn():
    """Each test is one turn: the decision is memoised in the turn's memo."""
    turn_cache.begin_turn()


def test_an_exact_command_name_is_decided_with_no_model(gated, monkeypatch):
    asked = script_matcher(monkeypatch, lambda text: {"none": 1.0})
    intent = resolution.part_intent(gated.wf, "count_books")
    assert (intent.outcome, intent.command, intent.kind, intent.decided_by) == (
        resolution.MATCH, "Library/count_books", resolution.KIND_EXECUTION, resolution.BY_EXACT_NAME)
    assert resolution.is_fast_path(intent, gated.wf) and asked == []


def test_a_confident_local_plain_command_wins_and_the_remote_model_is_not_asked(gated, monkeypatch, scripted_head):
    """The failure the decision fixes: a middling remote plan match no longer overrides a confident local answer."""
    scripted_head(FIND_ANSWER)
    asked = script_matcher(monkeypatch, {FIND: {BY_TITLE: 0.93, "none": 0.1}})
    intent = resolution.part_intent(gated.wf, FIND)
    assert (intent.outcome, intent.command, intent.kind, intent.decided_by) == (
        resolution.MATCH, "Library/find_member", resolution.KIND_EXECUTION, resolution.BY_CLASSIFIER)
    assert resolution.is_fast_path(intent, gated.wf) and asked == []


def test_an_unsure_local_model_and_a_confident_remote_execution_command_run_with_no_review(gated, monkeypatch):
    """bd fix-dj5r: one part, the local model unsure, the remote model confident of an execution command that changes
    nothing: it runs unreviewed, as a confident local answer does."""
    script_matcher(monkeypatch, {JOKE: {"Library/find_book": 0.95, "none": 0.05}})
    intent = resolution.part_intent(gated.wf, JOKE)
    assert (intent.outcome, intent.command, intent.kind, intent.decided_by) == (
        resolution.MATCH, "Library/find_book", resolution.KIND_EXECUTION, resolution.BY_MATCHER)
    assert resolution.is_fast_path(intent, gated.wf)


def test_an_ambiguity_ranks_its_candidates(gated, monkeypatch):
    script_matcher(monkeypatch, {JOKE: {AUTHOR: 0.45, BY_TITLE: 0.3, LOANS: 0.25, "none": 0.0}})
    intent = resolution.part_intent(gated.wf, JOKE)
    assert intent.outcome == resolution.AMBIGUOUS and intent.decided_by == resolution.BY_QUESTION
    assert list(intent.ambiguous) == [AUTHOR, BY_TITLE, LOANS]
    assert [each.name for each in intent.candidates[:3]] == [AUTHOR, BY_TITLE, LOANS]
    assert resolution.draft_choice(intent) == (None, None)            # asked before the review, never guessed


def test_a_remote_none_is_an_ad_hoc_part(gated, monkeypatch):
    script_matcher(monkeypatch, {JOKE: {"none": 0.95}})
    intent = resolution.part_intent(gated.wf, JOKE)
    assert intent.outcome == resolution.NONE and intent.command is None
    assert resolution.draft_choice(intent) == (None, None)


def test_a_failed_remote_call_leaves_the_local_models_unsure_answer_as_an_ambiguity_or_none(gated, monkeypatch):
    script_matcher(monkeypatch, {})                                  # every call fails
    intent = resolution.part_intent(gated.wf, JOKE)
    assert intent.outcome in (resolution.AMBIGUOUS, resolution.NONE)
    assert intent.decided_by != resolution.BY_MATCHER


def test_the_decision_is_made_once_per_part_and_turn(gated, monkeypatch):
    asked = script_matcher(monkeypatch, {JOKE: {BY_TITLE: 0.93, "none": 0.1}})
    first = resolution.part_intent(gated.wf, JOKE)
    assert resolution.part_intent(gated.wf, JOKE) == first
    assert resolution.part_intent(gated.wf, JOKE, exclude={LOANS}).command == BY_TITLE
    assert asked == [JOKE]
    turn_cache.begin_turn()                                          # a new turn decides again
    resolution.part_intent(gated.wf, JOKE)
    assert asked == [JOKE, JOKE]


def test_an_excluded_match_becomes_an_ambiguity_among_the_rest_or_none(gated, monkeypatch):
    script_matcher(monkeypatch, {JOKE: {BY_TITLE: 0.93, AUTHOR: 0.05, "none": 0.02}})
    rest = resolution.part_intent(gated.wf, JOKE, exclude={BY_TITLE})
    assert rest.outcome == resolution.AMBIGUOUS and BY_TITLE not in rest.ambiguous and rest.ambiguous
    assert all(each.name != BY_TITLE for each in rest.candidates)
    everything = {each.name for each in resolution.part_intent(gated.wf, JOKE).candidates}
    assert resolution.part_intent(gated.wf, JOKE, exclude=everything).outcome == resolution.NONE


def test_a_blank_part_matches_nothing(gated, monkeypatch):
    asked = script_matcher(monkeypatch, lambda text: pytest.fail("a blank part must not be detected"))
    assert resolution.part_intent(gated.wf, "   ").outcome == resolution.NONE and asked == []


# ---- a confident local answer that names an execution command decides alone (fix-o1lg.2) ---------------------------

WRITER = "who's the writer of Emma and how many do we own"           # the local model is confident: book_by_title
#: The local model's answer for WRITER, scripted (tests/scripted_head.py, bd fix-z4l5): book_by_title, confident (a
#: trained head gave 0.796 against the 0.65 bar).
WRITER_ANSWER = {WRITER: {BY_TITLE: 0.80, "Library/count_books": 0.10}}


def test_a_confident_local_execution_command_still_decides_alone(gated, monkeypatch, scripted_head):
    scripted_head(FIND_ANSWER)
    asked = script_matcher(monkeypatch, lambda text: pytest.fail("the remote model must not be asked"))
    intent = resolution.part_intent(gated.wf, FIND)
    assert intent.kind == resolution.KIND_EXECUTION and resolution.is_fast_path(intent, gated.wf) and asked == []


# ---- commands that only enter a context are not offered to the remote model (fix-o1lg.2) ---------------------------

BRANCHES = "Library/list_branches"


def test_the_remote_model_is_never_offered_a_command_that_only_enters_a_context(gated, monkeypatch):
    """A request that names a workspace by its subject goes to the command or plan that serves it, not to the opener:
    the remote link's options leave the entry-only commands out, and an answer naming one cannot win."""
    from fastworkflow.intent import intent_detector, intent_loop

    monkeypatch.setattr(intent_loop, "_entry_only", lambda workflow: frozenset({BRANCHES}))
    offered: list = []
    monkeypatch.setattr(intent_detector, "matcher_available", lambda: True)

    def answer(folder, scope_path, utterance, exclude=frozenset()):
        offered.append({c.name for _, group in intent_detector._matcher_groups(folder, scope_path, exclude)
                        for c in group})
        return {"scores": {BRANCHES: 0.9, BY_TITLE: 0.93, "none": 0.0}, "model": "scripted", "latency_ms": 0.0,
                "calls": 1}

    monkeypatch.setattr(intent_detector, "_matcher_distribution", answer)
    intent = resolution.part_intent(gated.wf, JOKE)
    assert offered and all(BRANCHES not in names for names in offered)
    assert all(BY_TITLE in names for names in offered)
    assert (intent.outcome, intent.command) == (resolution.MATCH, BY_TITLE)
    # An exact name still wins.
    assert resolution.part_intent(gated.wf, "list_branches").command == BRANCHES


def test_an_entry_only_command_is_one_that_always_descends_and_takes_no_required_input(tmp_path):
    """The marker: ``@descends_to`` on a command with no required input. ``open_book`` and
    ``open_member`` descend but need a record id, so they are not entry-only."""
    import os
    import shutil

    import fastworkflow
    from fastworkflow.core import context_navigation

    source = os.path.join(os.path.dirname(fastworkflow.__file__), "examples", "library")
    folder = tmp_path / "library"
    shutil.copytree(source, folder, symlinks=True, ignore=shutil.ignore_patterns(
        "___command_info", "___workflow_contexts", "___convo_info", "__pycache__"))
    assert context_navigation.context_entry_commands(str(folder)) == frozenset()
    path = folder / "_commands" / "Library" / "list_branches.py"
    text = path.read_text()
    assert "class ResponseGenerator:\n" in text
    path.write_text(text.replace("class ResponseGenerator:\n",
                                 '@fastworkflow.descends_to("Book")\nclass ResponseGenerator:\n', 1))
    fastworkflow.RoutingRegistry.clear_registry()
    assert context_navigation.context_entry_commands(str(folder)) == frozenset({BRANCHES})


# ---- neither link sure: the caller chooses among the local candidates (bd fix-i438.4) -------------------------

UNSURE = "what is happening at the branches"     # head: unsure, list_branches and overdue_summary above 0.2
NOTHING_FITS = "show me the lending picture"      # head: nothing above 0.2
#: The head's answers for the two, scripted (tests/scripted_head.py, bd fix-z4l5), as the comments above say: a trained
#: head gave UNSURE overdue_summary 0.554 and list_branches 0.253 (each a few points from the 0.65 bar or the 0.2 floor),
#: and NOTHING_FITS a Book command at 0.274 and no Library command above 0.2.
UNSURE_ANSWER = {UNSURE: {"Library/overdue_summary": 0.55, "Library/list_branches": 0.25}}
NOTHING_FITS_ANSWER = {NOTHING_FITS: {"Library/loans_by_branch": 0.15, "Library/list_branches": 0.12,
                                      "Library/overdue_summary": 0.10}}


def test_an_unsure_remote_model_leaves_the_choice_to_the_caller_among_the_local_candidates(gated, monkeypatch,
                                                                                           scripted_head):
    scripted_head(UNSURE_ANSWER)
    script_matcher(monkeypatch, {UNSURE: {"none": 0.4, "Library/overdue_summary": 0.13}})
    intent = resolution.part_intent(gated.wf, UNSURE)
    assert intent.outcome == resolution.AMBIGUOUS and intent.decided_by == resolution.BY_QUESTION
    assert set(intent.ambiguous) == {"Library/list_branches", "Library/overdue_summary"}


def test_the_trace_none_077_with_every_local_candidate_rejected_goes_ad_hoc(gated, monkeypatch):
    """bd fix-wsmy, the trace 'confirm there are only 3 members': the remote model scored the local candidates 0.0, so
    none is offered (the part goes to the agent with its closest commands, as before fix-i438.4)."""
    script_matcher(monkeypatch, {UNSURE: {"none": 0.77, "Library/overdue_summary": 0.0, "Library/list_branches": 0.0,
                                          "Library/find_member": 0.15}})
    assert resolution.part_intent(gated.wf, UNSURE).outcome == resolution.NONE


def test_a_local_candidate_the_remote_model_scored_as_not_it_is_not_offered(gated, monkeypatch, scripted_head):
    """bd fix-wsmy: overdue_summary was offered though the remote model gave it 0.0."""
    scripted_head(UNSURE_ANSWER)
    script_matcher(monkeypatch, {UNSURE: {"none": 0.4, "Library/overdue_summary": 0.0, "Library/list_branches": 0.1}})
    intent = resolution.part_intent(gated.wf, UNSURE)
    assert "Library/overdue_summary" not in intent.ambiguous
    assert intent.outcome == resolution.AMBIGUOUS and intent.ambiguous == ("Library/list_branches",)


def test_a_sure_remote_none_still_declines(gated, monkeypatch):
    script_matcher(monkeypatch, {UNSURE: {"none": 0.95}})
    intent = resolution.part_intent(gated.wf, UNSURE)
    assert intent.outcome == resolution.NONE


def test_no_local_candidate_above_the_floor_leaves_the_part_ad_hoc(gated, monkeypatch, scripted_head):
    scripted_head(NOTHING_FITS_ANSWER)
    script_matcher(monkeypatch, {NOTHING_FITS: {"none": 0.4, "Library/overdue_summary": 0.13}})
    intent = resolution.part_intent(gated.wf, NOTHING_FITS)
    assert intent.outcome == resolution.NONE
