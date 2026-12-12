"""The split's over-cap reduction labels no part, so it asks no model; each part is decided once, by the
resolution (``resolution.part_intent``, memoised for the turn). The remote decision model is scripted
(``script_matcher``); the library example is the workflow."""
from __future__ import annotations

import pytest

from fastworkflow.core import turn_cache
from fastworkflow.agent import workflow_agent
from fastworkflow._workflows.plan_metadata_extraction import resolution
from tests.conftest import no_local_model, script_matcher
from tests.test_approval_binding import annotated_library, todo  # noqa: F401
from tests.helpers_round1_gate import gated  # noqa: F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: F401

pytestmark = [pytest.mark.usefixtures("initialized_fastworkflow")]

PLAN = "Library/book_by_title"


@pytest.mark.usefixtures("no_planner_key")
def test_a_split_over_the_cap_asks_no_model_and_the_resolution_asks_once_per_part(gated, monkeypatch):  # noqa: F811
    no_local_model(monkeypatch)
    names = ["Alice Smith", "Bob Jones", "Carol White", "Dave Brown", "Erin Black", "Frank Green", "Grace Hall",
             "Henry Ford", "Irene Adler", "Jack Frost", "Kate Moss", "Liam Neal"][:workflow_agent.MAX_SUBTASKS + 2]
    parts = [f"Check the loans of {name}." for name in names]
    asked = script_matcher(monkeypatch, {text: {PLAN: 0.97, "none": 0.03} for text in parts})
    turn_cache.begin_turn()
    reduction = workflow_agent._reduced_to_cap(" ".join(parts), parts, gated.wf.folderpath, "")
    assert reduction is not None and len(reduction.items) <= workflow_agent.MAX_SUBTASKS
    assert asked == [], "the reduction labels nothing, so it asks no model"
    for text in parts:
        assert resolution.part_intent(gated.wf, text).command == PLAN
        assert resolution.part_intent(gated.wf, text).command == PLAN      # the turn's memo: not asked again
    assert sorted(asked) == sorted(parts), "one remote call per part, no more"


def test_without_the_app_workflow_nothing_is_labelled(gated, monkeypatch):  # noqa: F811
    no_local_model(monkeypatch)
    asked = script_matcher(monkeypatch, {})
    parts = [f"part {n} of the request about book {n}" for n in range(workflow_agent.MAX_SUBTASKS + 2)]
    reduction = workflow_agent._reduced_to_cap(" ".join(parts), parts, gated.wf.folderpath, "")
    assert reduction is not None and asked == []
