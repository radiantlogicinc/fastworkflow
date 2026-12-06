"""bd fix-w8oo.1: the framework's own workflows train from committed rows, never from a generator or a local cache.

A scratch COPY of each framework workflow is trained with no utterance cache and every model call refused, through
the real trainer and read through the product router. The plan head trained so must answer every recorded review
reply (``tests/fixtures/review_reply_router_answers.json``) as it was recorded: the committed rows are the rows of the
reviewed head, so a clean checkout reproduces it, which the recordings pin. No mocks.
"""
from __future__ import annotations

import json
import os
import shutil

import pytest

import fastworkflow
from fastworkflow.core.command_routing import RoutingRegistry
from fastworkflow.intent.router import CommandRouter
from fastworkflow.train import committed_rows, selective_training
from fastworkflow.train import intent_model_layout as layout
from fastworkflow.train.model_pipeline_training import _get_utterances

from tests.recorded_router import load_recording
from tests.test_framework_embedding_layout import CME, CME_COMMANDS, PLAN_WORKFLOW, REVIEW_COMMANDS, _train_copy


@pytest.fixture
def isolate_registry():
    yield
    RoutingRegistry.clear_registry()


@pytest.mark.parametrize("folder, commands", [(PLAN_WORKFLOW, REVIEW_COMMANDS), (CME, CME_COMMANDS)])
def test_each_framework_workflow_commits_rows_for_exactly_the_commands_it_trains(folder, commands):
    assert committed_rows.uses_committed_rows(folder)
    rows = committed_rows.read_rows(folder)
    assert set(rows) == commands
    assert committed_rows.check(folder, commands) == []
    assert all(rows[command] for command in commands)


def test_an_application_workflow_does_not_use_committed_rows():
    library = os.path.join(os.path.dirname(fastworkflow.__file__), "examples", "library")
    assert not committed_rows.uses_committed_rows(library)


@pytest.mark.usefixtures("isolate_registry")
def test_a_retrain_from_committed_rows_with_no_cache_and_no_model_reproduces_the_recorded_review_head(
        tmp_path, monkeypatch):
    copy = _train_copy(PLAN_WORKFLOW, "plan_metadata_extraction", tmp_path, monkeypatch)
    assert not os.path.isdir(os.path.join(copy, "___command_info", "utterance_cache"))
    router = CommandRouter(os.path.join(copy, "___command_info", "ProposalReview"))
    recording = load_recording()
    drifted = []
    for reply, recorded in recording["answers"].items():
        _labels, details = router.predict_with_details(reply)
        was = (recorded["details"]["top_label"], bool(recorded["details"]["confident"]))
        now = (str(details["top_label"]), bool(details["confident"]))
        if was != now:
            drifted.append(f"{reply!r}: recorded {was}, retrained {now}")
    assert not drifted, "\n".join(drifted)


def _scratch_rows(tmp_path, lines) -> str:
    folder = tmp_path / "wf"
    folder.mkdir()
    if lines is not None:
        (folder / committed_rows.ROWS_FILENAME).write_text("".join(lines), encoding="utf-8")
    return str(folder)


def test_a_missing_rows_file_is_an_error_naming_the_file_and_how_to_restore_it(tmp_path):
    folder = _scratch_rows(tmp_path, None)
    with pytest.raises(committed_rows.CommittedRowsError, match="training_rows.jsonl is missing"):
        committed_rows.read_rows(folder)
    assert committed_rows.digest(folder) is None


@pytest.mark.parametrize("line, message", [
    ("not json\n", ":1: not JSON"),
    ('{"command": "A/x"}\n', "and nothing else"),
    ('{"command": "A/x", "text": "  "}\n', "is empty"),
    ('{"command": "", "text": "hi"}\n', "qualified command name"),
])
def test_a_bad_row_is_an_error_naming_the_line(tmp_path, line, message):
    folder = _scratch_rows(tmp_path, [line])
    with pytest.raises(committed_rows.CommittedRowsError, match=message):
        committed_rows.read_rows(folder)


def test_a_command_with_no_rows_is_an_error_naming_it_and_extra_rows_are_reported(tmp_path):
    folder = _scratch_rows(tmp_path, ['{"command": "A/x", "text": "do x"}\n', '{"command": "A/x", "text": "do x"}\n'])
    assert committed_rows.rows_for(folder, ["A/x"]) == {"A/x": ["do x", "do x"]}   # order and repeats kept
    with pytest.raises(committed_rows.CommittedRowsError, match="has no rows for A/y"):
        committed_rows.rows_for(folder, ["A/x", "A/y"])
    assert committed_rows.check(folder, ["A/y"]) == ["A/y: no committed rows",
                                                     "A/x: has committed rows but is not a command this workflow trains"]


def test_write_then_read_round_trips(tmp_path):
    folder = _scratch_rows(tmp_path, None)
    rows = {"B/y": ["why", "why not"], "A/x": ["éclair", "x"]}
    assert committed_rows.write_rows(committed_rows.rows_path(folder), rows) == 4
    assert committed_rows.read_rows(folder) == {"A/x": ["éclair", "x"], "B/y": ["why", "why not"]}


def test_the_trainer_reads_a_framework_command_s_rows_and_calls_no_generator():
    crd = RoutingRegistry.get_definition(PLAN_WORKFLOW)
    rows = _get_utterances(None, PLAN_WORKFLOW, crd.command_directory, "ProposalReview/drop")
    assert rows == committed_rows.read_rows(PLAN_WORKFLOW)["ProposalReview/drop"]


@pytest.mark.usefixtures("isolate_registry")
def test_the_rows_digest_is_a_signature_input_and_the_generator_is_not(tmp_path, monkeypatch):
    copy = str(tmp_path / "_workflows" / "plan_metadata_extraction")
    shutil.copytree(PLAN_WORKFLOW, copy, ignore=shutil.ignore_patterns("___command_info", "___convo_info", "__pycache__"))
    real = fastworkflow.get_internal_workflow_path
    monkeypatch.setattr(fastworkflow, "get_internal_workflow_path",
                        lambda n: copy if n == "plan_metadata_extraction" else real(n))
    RoutingRegistry.clear_registry()

    def signature():
        found, _unresolved = selective_training.compute_training_signature(
            copy, selective_training.contexts_for_training(copy), intent_model_layout_name=layout.EMBEDDING)
        return found

    before = signature()
    assert json.loads(before.embedding_head)["committed_rows_sha256"] == committed_rows.digest(copy)
    assert before.generator_source_digest == committed_rows.NO_GENERATOR
    assert before.persona_source == committed_rows.NO_GENERATOR
    with open(committed_rows.rows_path(copy), "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"command": "ProposalReview/drop", "text": "we can do without that step"}) + "\n")
    after = signature()
    assert after.embedding_head != before.embedding_head
    assert after.global_inputs()["embedding_head"] != before.global_inputs()["embedding_head"]


def test_draft_refuses_an_out_path_inside_the_workflow(capsys):
    code = committed_rows.main(["draft", PLAN_WORKFLOW, "ProposalReview/drop",
                                "--out", os.path.join(PLAN_WORKFLOW, "draft.jsonl")])
    assert code == 2 and "must be outside" in capsys.readouterr().err
    assert not os.path.exists(os.path.join(PLAN_WORKFLOW, "draft.jsonl"))


def test_the_plan_workflow_commits_the_parameter_examples_of_its_commands_with_parameters():
    for command in ("add", "drop", "look_up"):
        data = committed_rows.param_examples(PLAN_WORKFLOW, command)
        assert data["command_name"] == command and data["valid_examples"]


@pytest.mark.parametrize("content, message", [
    (None, "is missing"),
    ("{", "not JSON"),
    ('{"command_name": "other", "valid_examples": [], "rejected_examples": []}', "must be"),
])
def test_a_missing_or_bad_parameter_examples_file_is_an_error(tmp_path, content, message):
    folder = tmp_path / "wf"
    (folder / committed_rows.PARAM_EXAMPLES_DIRNAME).mkdir(parents=True)
    if content is not None:
        (folder / committed_rows.PARAM_EXAMPLES_DIRNAME / "drop_param_labeled.json").write_text(content)
    with pytest.raises(committed_rows.CommittedRowsError, match=message):
        committed_rows.param_examples(str(folder), "drop")


@pytest.mark.usefixtures("isolate_registry")
def test_a_clean_checkout_trains_the_plan_workflow_with_no_model_call_and_no_cache(tmp_path, monkeypatch):
    """`fastworkflow train`'s own path (signature, parameter examples, the head, the report, publication) on a copy
    with no ___command_info at all, every model call refused: it publishes, and a second run is up to date."""
    from dotenv import dotenv_values

    from fastworkflow.train import workflow_model as wm
    from fastworkflow.train.__main__ import train_workflow
    from tests.test_framework_embedding_layout import ENV_TEMPLATE

    copy = str(tmp_path / "_workflows" / "plan_metadata_extraction")
    shutil.copytree(PLAN_WORKFLOW, copy, ignore=shutil.ignore_patterns("___command_info", "___convo_info",
                                                                      "__pycache__"))
    env = {key: value for key, value in dotenv_values(ENV_TEMPLATE).items() if value is not None}
    fastworkflow.init(env_vars=env)
    RoutingRegistry.clear_registry()
    real = fastworkflow.get_internal_workflow_path
    monkeypatch.setattr(fastworkflow, "get_internal_workflow_path",
                        lambda n: copy if n == "plan_metadata_extraction" else real(n))
    with wm.no_model_calls():
        train_workflow(copy)
        info = os.path.join(copy, "___command_info")
        first = os.path.realpath(os.path.join(info, "current"))
        train_workflow(copy)
    assert os.path.realpath(os.path.join(info, "current")) == first     # nothing new to train
    for command in ("add", "drop", "look_up"):
        with open(os.path.join(info, f"{command}_param_labeled.json"), encoding="utf-8") as handle:
            assert json.load(handle) == committed_rows.param_examples(PLAN_WORKFLOW, command)
    router = CommandRouter(os.path.join(info, "ProposalReview"))
    for reply, recorded in load_recording()["answers"].items():
        _labels, details = router.predict_with_details(reply)
        assert (str(details["top_label"]), bool(details["confident"])) == (
            recorded["details"]["top_label"], bool(recorded["details"]["confident"])), reply


@pytest.mark.usefixtures("isolate_registry")
def test_a_framework_head_records_its_pinned_encoder_revision_and_is_read_at_it(tmp_path, monkeypatch):
    """bd fix-w8oo.2: the head's scopes.json names the revision it was trained with, the runtime loads the encoder at
    it, and the revision is in the training signature (through the embedding settings)."""
    from fastworkflow.train import embedding_head as eh

    copy = _train_copy(PLAN_WORKFLOW, "plan_metadata_extraction", tmp_path, monkeypatch)
    with open(os.path.join(copy, "___command_info", "workflow", "scopes.json"), encoding="utf-8") as handle:
        encoder = json.load(handle)["encoder"]
    assert encoder["revision"] == layout.FRAMEWORK_ENCODER_REVISION
    pipeline = eh.EmbeddingHeadPipeline(os.path.join(copy, "___command_info", "workflow"))
    assert pipeline.encoder.revision == layout.FRAMEWORK_ENCODER_REVISION
    assert eh.read_summary(os.path.join(copy, "___command_info", "workflow"))["revision"] == \
        layout.FRAMEWORK_ENCODER_REVISION
    signature, _unresolved = selective_training.compute_training_signature(
        copy, selective_training.contexts_for_training(copy), intent_model_layout_name=layout.EMBEDDING)
    assert json.loads(signature.embedding_head)["revision"] == layout.FRAMEWORK_ENCODER_REVISION


def test_a_head_without_a_recorded_revision_reads_the_default_branch_as_before():
    from fastworkflow.train import embedding_head as eh

    unpinned = eh.SentenceEncoder.of({"model": layout.FRAMEWORK_ENCODER, "pooling": "cls"})
    assert unpinned.revision is None and unpinned.prefix == ""
