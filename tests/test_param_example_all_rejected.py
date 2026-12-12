"""A command whose generated parameter examples are ALL rejected is cached as such (bd fix-74k3).

Before this, nothing was cached for such a command, so every `fastworkflow train` asked the
model again for it and it still ran zero-shot. Now the trainer stores the result (no accepted
example, the rejected ones and why) under the command's usual cache key, prints one author
notice per train naming the command and the reason, and `fastworkflow check` prints the same
notice from the command's `<command>_param_labeled.json`.

Integration tests, no mocks: a copy of the real `tests/hello_world_workflow`, the real trainer
helper `_generate_dspy_examples_helper`, the real `generate_dspy_examples` and the real cache.
The generator is a local completion function (the seam `generate_dspy_examples` and the helper
take), so nothing needs a key or the network. One generator class throughout, because the
class is part of the cache key: `forbidden=True` turns a call into a failure.
"""

import json
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.core import workflow_checks
from fastworkflow.core.command_directory import CommandDirectory
from fastworkflow.core.command_routing import RoutingDefinition, RoutingRegistry
from fastworkflow.train import __main__ as trainer
from fastworkflow.train.generate_param_examples import generate_dspy_examples
from fastworkflow.train.param_example_cache import (
    MODE_REGENERATE,
    MODE_REUSE,
    ParamExampleCache,
    ParamExampleCacheEntry,
    all_rejected_notice,
    get_param_example_cache,
    rejected_for_values,
    rejection_summary,
    set_param_example_cache,
)

HELLO_WORLD_PATH = os.path.join("tests", "hello_world_workflow")
COMMAND = "add_two_numbers"

# Every example leaves out both required values of hello_world's add_two_numbers.
ALL_REJECTED = "\n".join(
    f'dspy.Example(command="please add {i} and {i + 1}").with_inputs("command")' for i in range(3))
ACCEPTED = "\n".join(
    f'dspy.Example(command="add {i} and {i + 1}", first_num={i}, second_num={i + 1}).with_inputs("command")'
    for i in range(3))


class ScriptedGenerator:
    """The one local completion function of these tests: returns *content*, counts calls."""

    def __init__(self, content: str = ALL_REJECTED, forbidden: bool = False) -> None:
        self.content = content
        self.forbidden = forbidden
        self.calls = 0

    def __call__(self, **kwargs):
        if self.forbidden:
            raise AssertionError("the generator was called although the cached result should have been reused")
        self.calls += 1
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))])


@pytest.fixture(autouse=True)
def training_env():
    previous = dict(fastworkflow._env_vars)
    fastworkflow.init({**previous, "LLM_SYNDATA_GEN": "mistral/mistral-small-latest",
                       "LITELLM_API_KEY_SYNDATA_GEN": "not-used-by-the-scripted-generator",
                       "TRAINING_SEED": "42"})
    yield
    fastworkflow.init(previous)


@pytest.fixture(autouse=True)
def clean_cache_sink():
    previous = get_param_example_cache()
    set_param_example_cache(None)
    yield
    set_param_example_cache(previous)


@pytest.fixture
def hello_world(tmp_path: Path):
    """A copy of the test hello_world workflow with its command directory written, as `train_workflow`
    writes it before generating parameter examples."""
    path = str(tmp_path / "hello_world")
    shutil.copytree(HELLO_WORLD_PATH, path, ignore=shutil.ignore_patterns(
        "___command_info", "___workflow_contexts", "___convo_info", "__pycache__"))
    RoutingDefinition.build(path)
    CommandDirectory.load(path).save()
    RoutingRegistry.get_definition(path, load_cached=False)
    workflow = fastworkflow.Workflow.create(path, workflow_id_str=f"train_{path}")
    yield SimpleNamespace(path=path, workflow=workflow)
    RoutingRegistry.clear_registry()


def _train_examples(hello_world, generator, mode=MODE_REUSE) -> ParamExampleCache:
    """The parameter-example step of one train, as `train_workflow` runs it."""
    cache = ParamExampleCache(hello_world.path, mode=mode)
    set_param_example_cache(cache)
    try:
        trainer._generate_dspy_examples_helper(hello_world.workflow, completion_fn=generator)
    finally:
        set_param_example_cache(None)
    return cache


def _cache_files(cache: ParamExampleCache) -> dict[str, bytes]:
    return {name: Path(cache.root, name).read_bytes()
            for name in sorted(os.listdir(cache.root)) if name.endswith(".json")}


def _notices(text: str) -> list[str]:
    """The notice lines of *text*, without the terminal colour codes the trainer prints them in."""
    plain = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return [line for line in plain.splitlines() if f"notice: {COMMAND}:" in line]


def test_all_rejected_is_cached_with_its_reason_and_not_asked_again(hello_world, capsys):
    first = ScriptedGenerator()
    cache = _train_examples(hello_world, first)
    assert first.calls == 1

    files = _cache_files(cache)
    assert len(files) == 1
    entry = ParamExampleCacheEntry(**json.loads(next(iter(files.values())))["entries"]["42"])
    assert entry.valid_examples == []
    assert len(entry.rejected_examples) == 3
    assert entry.all_rejected_reason == "3 with a required value left out (first_num, second_num)"
    assert entry.is_usable() and entry.is_all_rejected()

    labeled = json.loads(Path(hello_world.path, "___command_info", f"{COMMAND}_param_labeled.json").read_text())
    assert labeled["valid_examples"] == []
    assert labeled["rejected_examples"] == entry.rejected_examples

    notices = _notices(capsys.readouterr().out)
    assert len(notices) == 1, notices
    assert "all 3 generated parameter examples were rejected" in notices[0]
    assert "3 with a required value left out (first_num, second_num)" in notices[0]

    # The next train makes no model call for it, leaves the cache file as it was, and says it once again.
    second = ScriptedGenerator(forbidden=True)
    again = _train_examples(hello_world, second)
    assert second.calls == 0
    assert again.stats["hit"] == 1 and again.stats["all_rejected"] == 1 and again.stats["stored"] == 0
    assert "1 with every example rejected" in again.format_summary()
    assert _cache_files(again) == files
    assert len(_notices(capsys.readouterr().out)) == 1


def test_the_regenerate_flag_asks_again(hello_world, capsys):
    _train_examples(hello_world, ScriptedGenerator())
    capsys.readouterr()

    regenerating = ScriptedGenerator(content=ACCEPTED)
    cache = _train_examples(hello_world, regenerating, mode=MODE_REGENERATE)
    assert regenerating.calls == 1
    assert cache.stats["stored"] == 1
    assert _notices(capsys.readouterr().out) == []

    # The regenerated, accepted examples replace the all-rejected result.
    reused = _train_examples(hello_world, ScriptedGenerator(forbidden=True))
    assert reused.stats["hit"] == 1 and reused.stats["all_rejected"] == 0
    labeled = json.loads(Path(hello_world.path, "___command_info", f"{COMMAND}_param_labeled.json").read_text())
    assert len(labeled["valid_examples"]) == 4   # the three accepted and the trainer's missing-value example


def test_fastworkflow_check_prints_the_same_notice(hello_world, capsys):
    assert workflow_checks.check_param_example_notices(hello_world.path) == []
    _train_examples(hello_world, ScriptedGenerator())
    printed = _notices(capsys.readouterr().out)
    assert workflow_checks.check_param_example_notices(hello_world.path) == printed


def test_a_draw_that_parsed_to_nothing_is_still_not_cached(hello_world, capsys):
    """Only a parsed and rejected draw is cached: a response with no example in it is the transient case."""
    first = ScriptedGenerator(content="I cannot help with that.")
    cache = _train_examples(hello_world, first)
    assert cache.stats["stored"] == 0
    assert _notices(capsys.readouterr().out) == []
    retry = ScriptedGenerator()
    _train_examples(hello_world, retry)
    assert retry.calls == 1


class AddInput(BaseModel):
    first_num: float = Field(description="First number")
    second_num: float = Field(description="Second number")


class AddInputWithNote(BaseModel):
    """`AddInput` after the author adds a field."""

    first_num: float = Field(description="First number")
    second_num: float = Field(description="Second number")
    note: str = Field(description="A note to attach")


def _generate_and_remember(model, generator):
    examples, rejected = generate_dspy_examples(
        field_annotations=model.model_fields, command_name=COMMAND,
        num_examples=trainer.PARAM_EXAMPLE_COUNT, validation_threshold=trainer.PARAM_VALIDATION_THRESHOLD,
        seed=42, completion_fn=generator)
    if not examples and rejected:
        trainer._remember_all_rejected(COMMAND, model, generator, rejected)
    return examples, rejected


def test_a_changed_input_asks_again(tmp_path):
    set_param_example_cache(ParamExampleCache(str(tmp_path), mode=MODE_REUSE))
    first = ScriptedGenerator()
    assert _generate_and_remember(AddInput, first)[0] == []
    reused = ScriptedGenerator(forbidden=True)
    assert _generate_and_remember(AddInput, reused)[0] == []

    changed = ScriptedGenerator()
    _generate_and_remember(AddInputWithNote, changed)
    assert (first.calls, reused.calls, changed.calls) == (1, 0, 1)


def test_the_reason_names_each_kind_of_rejection_most_frequent_first():
    rejected = [
        {"command": "add 1 and 2", "params": {"first_num": 7}, "invalid_params": [{"param": "first_num"}]},
        {"reason": "Missing required parameters", "missing_required": ["second_num"]},
        {"reason": "Missing required parameters", "missing_required": ["second_num"]},
        {"reason": "Unknown fields: 'total'", "unknown_fields": ["total"]},
        {"reason": "Malformed parameter values", "invalid_params": [{"param": "first_num", "error": "x"}]},
    ]
    assert rejection_summary(rejected) == (
        "2 with a required value left out (second_num); "
        "1 with a field the Input does not have (total); "
        "1 with a value of the wrong type or outside the allowed values (first_num); "
        "1 with a value the request does not write (first_num)")
    assert all_rejected_notice("x", rejected).startswith("notice: x: all 5 generated parameter examples were rejected (")


def test_an_empty_rejected_set_is_never_stored(tmp_path):
    from fastworkflow.train.utterance_cache import Fingerprint

    cache = ParamExampleCache(str(tmp_path))
    fingerprint = Fingerprint(command_name=COMMAND, variant_key="0" * 16, inputs={})
    assert cache.store_all_rejected(fingerprint, 42, []) is False
    assert not os.path.isdir(cache.root)


# The answer a model gave in a run of the retail example: a trailing comma after each example
# makes every one unreadable, which says nothing about the command's Input.
UNREADABLE = "\n".join(
    f'dspy.Example(command="add {i} and {i + 1}", first_num={i}, second_num={i + 1}).with_inputs("command"),'
    for i in range(3))


def test_an_all_rejected_set_with_an_unreadable_example_is_not_cached(hello_world, capsys):
    first = ScriptedGenerator(content=UNREADABLE)
    cache = _train_examples(hello_world, first)
    assert cache.stats["stored"] == 0
    notices = _notices(capsys.readouterr().out)
    assert len(notices) == 1
    assert "3 with example must end with .with_inputs(...)" in notices[0]
    assert "not cached and the next train asks the model again" in notices[0]
    retry = ScriptedGenerator(content=UNREADABLE)
    _train_examples(hello_world, retry)
    assert retry.calls == 1


def test_only_value_rejections_are_cacheable():
    left_out = {"reason": "Missing required parameters", "missing_required": ["first_num"]}
    unreadable = {"reason": "example must end with .with_inputs(...)", "command": None, "params": {}}
    assert rejected_for_values([left_out, left_out])
    assert not rejected_for_values([left_out, unreadable])
    assert not rejected_for_values([])


def test_the_missing_value_example_of_a_default_factory_field_is_json():
    """A `default_factory` field's default is PydanticUndefined, which stopped the retail example's
    train when its `<command>_param_labeled.json` was written."""
    from fastworkflow.train.generate_param_examples import missing_value_example

    class ReturnInput(BaseModel):
        order_id: str = Field(description="the order")
        item_ids: list[str] = Field(default_factory=list, description="the items")

    example = missing_value_example("return_items", ReturnInput.model_fields)
    assert example["fields"]["item_ids"] == []
    json.dumps(example)
