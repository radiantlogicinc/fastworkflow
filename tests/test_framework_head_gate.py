"""bd fix-w8oo.3 and fix-w8oo.4: the plan review head's publish gate and its fresh test set.

The gate's data is source in the plan workflow's folder (``gate.json``, ``heldout_reply_testset.jsonl``,
``reference_answers.json``). A retrain runs through ``fastworkflow train``'s own path on a scratch copy with no
``___command_info``, every model call refused (the head trains from the committed rows), and the gate decides whether
the version is published. No mocks.
"""
from __future__ import annotations

import json
import os
import shutil

import pytest
from dotenv import dotenv_values

import fastworkflow
from fastworkflow.core.command_routing import RoutingRegistry
from fastworkflow.train import committed_rows, framework_gate
from fastworkflow.train import workflow_model as wm
from fastworkflow.train.model_pipeline_training import BUILT_IN_VAGUE_REPLIES

from tests.recorded_router import load_recording
from tests.test_framework_embedding_layout import CME, ENV_TEMPLATE, PLAN_WORKFLOW
from tests.test_plan_workflow import _load_held_out_corpus, _plain_utterance_seeds

LABELS = {"confirm", "decline", "drop", "add", "look_up", "edit", "vague"}


def _testset() -> list[dict]:
    return framework_gate.read_testset(PLAN_WORKFLOW, framework_gate.gate_settings(PLAN_WORKFLOW))


def test_the_plan_workflow_has_a_gate_and_the_cme_has_none():
    settings = framework_gate.gate_settings(PLAN_WORKFLOW)
    assert settings["context"] == "ProposalReview" and settings["testset"] == "heldout_reply_testset.jsonl"
    assert 0 < settings["min_right"] <= len(_testset())
    assert framework_gate.gate_settings(CME) is None


def test_the_test_set_is_fresh_balanced_and_shares_no_reply_with_what_chose_or_trained_the_head():
    rows = _testset()
    by_label: dict[str, list[str]] = {}
    for row in rows:
        assert set(row) == {"text", "label"}
        by_label.setdefault(row["label"], []).append(row["text"].strip().lower())
    assert set(by_label) == LABELS and all(len(texts) >= 10 for texts in by_label.values())
    texts = [text for group in by_label.values() for text in group]
    assert len(texts) == len(set(texts))
    seen = set().union(*_plain_utterance_seeds().values())                       # seeds
    seen |= {row["text"].strip().lower() for row in _load_held_out_corpus()}     # the selection set
    seen |= {text.strip().lower() for group in committed_rows.read_rows(PLAN_WORKFLOW).values() for text in group}
    seen |= {text.lower() for text in BUILT_IN_VAGUE_REPLIES}
    assert not seen & set(texts), sorted(seen & set(texts))


def test_the_reference_answers_are_the_recorded_answers_of_the_reader_tests():
    """Two records of one head: the gate's reference and the reader tests' recordings must agree reply by reply,
    so re-recording one without the other is caught."""
    reference = framework_gate.read_reference(PLAN_WORKFLOW)
    recorded = load_recording()["answers"]
    assert set(reference) == set(recorded)
    for reply, answer in recorded.items():
        assert reference[reply] == {"top_label": answer["details"]["top_label"],
                                    "confident": bool(answer["details"]["confident"])}, reply


@pytest.fixture
def plan_copy(tmp_path, monkeypatch):
    copy = str(tmp_path / "_workflows" / "plan_metadata_extraction")
    shutil.copytree(PLAN_WORKFLOW, copy, ignore=shutil.ignore_patterns("___command_info", "___convo_info",
                                                                      "__pycache__"))
    env = {key: value for key, value in dotenv_values(ENV_TEMPLATE).items() if value is not None}
    fastworkflow.init(env_vars=env)
    RoutingRegistry.clear_registry()
    real = fastworkflow.get_internal_workflow_path
    monkeypatch.setattr(fastworkflow, "get_internal_workflow_path",
                        lambda n: copy if n == "plan_metadata_extraction" else real(n))
    yield copy
    RoutingRegistry.clear_registry()


def _train(copy: str, **kwargs) -> None:
    from fastworkflow.train.__main__ import train_workflow

    with wm.no_model_calls():
        train_workflow(copy, **kwargs)


def _current(copy: str):
    path = os.path.join(copy, "___command_info", "current")
    return os.path.realpath(path) if os.path.lexists(path) else None


def _edit_json(path: str, change) -> None:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    change(data)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle)


def test_a_retrain_from_the_committed_rows_passes_the_gate_and_publishes(plan_copy, capsys):
    _train(plan_copy)
    assert _current(plan_copy) is not None
    assert "Framework head gate passed: 60/70 test replies right" in capsys.readouterr().out


def test_a_changed_reference_answer_stops_publication_unless_accepted(plan_copy):
    reply = "hmm"

    def flip(data):
        data["answers"][reply]["confident"] = not data["answers"][reply]["confident"]

    _edit_json(os.path.join(plan_copy, framework_gate.REFERENCE_FILENAME), flip)
    with pytest.raises(framework_gate.FrameworkHeadGateError, match="1 recorded replies are answered differently") as error:
        _train(plan_copy)
    assert "'hmm'" in str(error.value) and "is not published" in str(error.value)
    assert _current(plan_copy) is None                      # nothing was published
    _train(plan_copy, accept_changed_framework_answers=True)          # the maintainer's explicit flag; the bar still holds
    assert _current(plan_copy) is not None


def test_a_head_under_the_test_set_bar_is_never_published_even_when_accepted(plan_copy):
    _edit_json(os.path.join(plan_copy, framework_gate.GATE_FILENAME), lambda data: data.update(min_right=70,
                                                                                               max_confident_wrong=0))
    with pytest.raises(framework_gate.FrameworkHeadGateError) as error:
        _train(plan_copy, accept_changed_framework_answers=True)
    assert "test replies answered right, the bar is 70" in str(error.value)
    assert "confident wrong answers, at most 0" in str(error.value)
    assert _current(plan_copy) is None


def test_a_gate_file_of_another_shape_is_an_error(tmp_path):
    (tmp_path / framework_gate.GATE_FILENAME).write_text('{"context": "X"}')
    with pytest.raises(framework_gate.FrameworkHeadGateError, match="must hold exactly"):
        framework_gate.gate_settings(str(tmp_path))
