"""An output field is read from a DSPy prediction by its key, never as an attribute (bd fix-sem2).

``dspy.Prediction`` and ``dspy.Example`` are dict-like: they have ``items``, ``keys``, ``values``, ``get``, ``copy``,
``labels``, ``inputs`` ... methods. ``getattr(prediction, "items")`` returns the bound method even when the model
answered an ``items`` field, so the parameter extractor once handed the review's ``drop`` command the text
``<bound method Example.items ...>`` as the steps to drop: the command's validator refused it and the extractor was
asked a second time with that text in its prompt. ``dspy_utils.output_field`` reads the field by key.
"""
from __future__ import annotations

import dspy
import pytest

from fastworkflow.utils.dspy_utils import output_field

from tests.scripted_extractor import script_extractor


#: Every public member of the installed dspy's Prediction and Example: a field of any of these names collides.
COLLIDING = sorted(name for name in set(dir(dspy.Prediction)) | set(dir(dspy.Example)) if not name.startswith("_"))


def test_the_list_of_colliding_names_holds_the_names_seen_in_the_benchmark():
    assert {"items", "keys", "values", "get", "copy", "labels", "inputs", "toDict"} <= set(COLLIDING)


@pytest.mark.parametrize("name", COLLIDING)
@pytest.mark.parametrize("kind", [dspy.Prediction, dspy.Example])
def test_a_field_named_like_a_member_reads_its_value(kind, name):
    holder = kind(**{name: ["3", "4"], "reasoning": "r"})
    assert output_field(holder, name) == ["3", "4"]


@pytest.mark.parametrize("name", COLLIDING)
@pytest.mark.parametrize("kind", [dspy.Prediction, dspy.Example])
def test_a_field_the_model_did_not_answer_is_the_default_never_the_member(kind, name):
    holder = kind(reasoning="r")
    assert output_field(holder, name, "NOT_GIVEN") == "NOT_GIVEN"


def test_a_plain_field_and_a_mapping_read_as_before():
    assert output_field(dspy.Prediction(member="Raj"), "member") == "Raj"
    assert output_field({"items": [1]}, "items") == [1]
    assert output_field({}, "items", None) is None


# ----------------------------------------------------------------------
# Through a real review: a drop reply read by the drop command's parameter extractor
# ----------------------------------------------------------------------

from tests.test_approval_binding import annotated_library, no_live_model, todo  # noqa: E402,F401
from tests.test_plan_reply_policy import (  # noqa: E402,F401
    _PlannerLM, _wire_plan, no_draft_extraction, planner, script_param_extraction)
from tests.helpers_round1_gate import gated  # noqa: E402,F401
from tests.test_turn_result_capture import initialized_fastworkflow  # noqa: E402,F401
from tests.test_review_plain_corrections import _four_step_plan, _open, _shown_goals  # noqa: E402

from fastworkflow.review.review_engine import REVISED  # noqa: E402

#: A reply the plan head answers ``ProposalReview/drop`` (its recorded answer, tests/fixtures).
DROP_REPLY = "Steps 3 and 4 repeat steps 1 and 2. Please remove steps 3 and 4; everything else is fine."


@pytest.mark.usefixtures(
    "review_nouns_workflow", "initialized_fastworkflow", "no_live_model", "no_draft_extraction", "recorded_review_router")
def test_a_drop_reply_read_by_the_extractor_drops_the_steps_it_named(gated, monkeypatch, planner):
    plan = _four_step_plan()
    record = _open(gated, plan)
    planner(gated, *([{"edits": []}] * 4))          # the free-text reader adds nothing: the drop is the extractor's
    extractor = script_extractor(monkeypatch, *([{"items": ["3", "4"]}] * 4))

    gated.ctx.process_turn(DROP_REPLY)

    assert record.state == REVISED
    assert _shown_goals(record) == [plan.items[0].goal, plan.items[1].goal]
    assert extractor.prompts, "the drop command's extractor was not asked"
    # One extraction: its answer was accepted, so no second fill quoting a refused value was asked for.
    assert len(extractor.prompts) == 1
    assert not any("bound method" in prompt for prompt in extractor.prompts)
