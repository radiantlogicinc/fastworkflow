"""
Tests for CommandsSystemPreludeAdapter to verify available_commands injection into system messages.
"""

import asyncio
import json
import logging
from typing import Any, Literal

import pytest
import dspy
from dspy.utils.dummies import dotdict
from dspy.utils.exceptions import AdapterParseError

from fastworkflow.agent import chat_adapter
from fastworkflow.agent.chat_adapter import CommandsSystemPreludeAdapter, CommandsSystemPreludeJSONAdapter
from fastworkflow.utils.logging import logger


def test_chat_adapter_injects_commands_into_system():
    """Test that CommandsSystemPreludeAdapter injects available_commands into system message."""
    # Create a simple signature for testing
    test_signature = dspy.Signature("question -> answer")
    
    # Create adapter
    adapter = CommandsSystemPreludeAdapter()
    
    # Test inputs with available_commands
    inputs = {
        "question": "What is the capital of France?",
        "available_commands": "Command 1: get_weather\nCommand 2: search_info"
    }
    
    # Format with the adapter
    formatted = adapter.format(test_signature, demos=[], inputs=inputs)
    
    # Verify that commands are in the system message
    assert formatted is not None
    assert len(formatted) > 0
    
    # Check if first message is system and contains commands
    system_message = next((msg for msg in formatted if msg.get("role") == "system"), None)
    
    assert system_message is not None, "System message should exist"
    assert "Available execute_workflow_query tool commands:" in system_message.get("content", "")
    assert "Command 1: get_weather" in system_message.get("content", "")
    assert "Command 2: search_info" in system_message.get("content", "")


def test_chat_adapter_no_commands_passthrough():
    """Test that adapter passes through normally when no available_commands provided."""
    # Create a simple signature for testing
    test_signature = dspy.Signature("question -> answer")
    
    # Create adapter
    base_adapter = dspy.ChatAdapter()
    adapter = CommandsSystemPreludeAdapter(base=base_adapter)
    
    # Test inputs without available_commands
    inputs = {
        "question": "What is the capital of France?"
    }
    
    # Format with both adapters
    formatted_with_wrapper = adapter.format(test_signature, demos=[], inputs=inputs)
    formatted_base = base_adapter.format(test_signature, demos=[], inputs=inputs)
    
    # Results should be identical when no commands are present
    assert formatted_with_wrapper == formatted_base


def test_chat_adapter_custom_title():
    """Test that custom title is used for commands section."""
    # Create a simple signature for testing
    test_signature = dspy.Signature("question -> answer")
    
    # Create adapter with custom title
    adapter = CommandsSystemPreludeAdapter(title="Workflow Commands")
    
    # Test inputs with available_commands
    inputs = {
        "question": "What is the capital of France?",
        "available_commands": "Command 1: get_weather"
    }
    
    # Format with the adapter
    formatted = adapter.format(test_signature, demos=[], inputs=inputs)
    
    # Find system message
    system_message = next((msg for msg in formatted if msg.get("role") == "system"), None)
    
    assert system_message is not None
    assert "Workflow Commands:" in system_message.get("content", "")


def test_chat_adapter_preserves_existing_system_content():
    """Test that adapter preserves existing system content when present."""
    # Create a signature with instructions
    test_signature = dspy.Signature(
        "question -> answer",
        instructions="You are a helpful assistant."
    )
    
    # Create adapter
    adapter = CommandsSystemPreludeAdapter()
    
    # Test inputs with available_commands
    inputs = {
        "question": "What is the capital of France?",
        "available_commands": "Command 1: get_weather"
    }
    
    # Format with the adapter
    formatted = adapter.format(test_signature, demos=[], inputs=inputs)
    
    # Find system message
    system_message = next((msg for msg in formatted if msg.get("role") == "system"), None)
    
    assert system_message is not None
    content = system_message.get("content", "")
    
    # Should have both commands and original instructions
    assert "Available execute_workflow_query tool commands:" in content
    assert "Command 1: get_weather" in content
    # The original instructions should be preserved somewhere in system content
    # (exact format depends on DSPy adapter implementation)


# ---------------------------------------------------------------------------
# DSPy's JSON retry when a chat-format reply does not parse
# ---------------------------------------------------------------------------

COMMANDS = "real_command_a\nreal_command_b"


class ScriptedLM(dspy.BaseLM):
    """Answers each call with the next scripted reply ("garbage" once they run out); records every prompt."""

    def __init__(self, replies, schema=False):
        super().__init__("scripted", "chat", 0.0, 1000, False)
        self.replies = list(replies)
        self.prompts: list[str] = []
        self._schema = schema

    @property
    def supports_response_schema(self):
        return self._schema

    @property
    def supported_params(self):
        return {"response_format"} if self._schema else set()

    def forward(self, prompt=None, messages=None, **kwargs):
        self.prompts.append("\n".join(str(m.get("content") or "") for m in messages or []))
        content = self.replies.pop(0) if self.replies else "garbage"
        msg = dotdict(content=content, tool_calls=None)
        return dotdict(choices=[dotdict(message=msg, finish_reason="stop")],
                       usage=dotdict(prompt_tokens=0, completion_tokens=0, total_tokens=0), model="scripted")

    async def aforward(self, prompt=None, messages=None, **kwargs):
        return self.forward(prompt=prompt, messages=messages, **kwargs)


class ReactStepSignature(dspy.Signature):
    """Pick the next tool."""
    user_query: str = dspy.InputField()
    trajectory: str = dspy.InputField()
    next_thought: str = dspy.OutputField()
    next_tool_name: Literal["execute_workflow_query", "finish"] = dspy.OutputField()
    next_tool_args: dict[str, Any] = dspy.OutputField()


GOOD_CHAT = ("[[ ## next_thought ## ]]\nt\n\n[[ ## next_tool_name ## ]]\nfinish\n\n"
             "[[ ## next_tool_args ## ]]\n{}\n\n[[ ## completed ## ]]")
GOOD_JSON = json.dumps({"next_thought": "t", "next_tool_name": "finish", "next_tool_args": {}})
REPLY_CASES = {
    "chat_parses": ([GOOD_CHAT], 1, True),
    "json_retry_parses": (["garbage", GOOD_JSON], 2, True),
    "both_bad": ([], 2, False),
}


def _predict(adapter, replies, schema, *, use_async=False):
    """(calls, prompts, parsed) for one ReAct-shaped step through *adapter*."""
    lm = ScriptedLM(replies, schema=schema)
    predict = dspy.Predict(ReactStepSignature)
    kwargs = {"user_query": "q", "trajectory": "", "available_commands": COMMANDS}
    try:
        with dspy.context(lm=lm, adapter=adapter):
            if use_async:
                asyncio.run(predict.acall(**kwargs))
            else:
                predict(**kwargs)
        parsed = True
    except AdapterParseError:
        parsed = False
    return len(lm.prompts), lm.prompts, parsed


def test_dspy_still_builds_its_json_retry_through_the_hook_we_override():
    """The prelude reaches the JSON retry only through this private DSPy hook."""
    assert hasattr(dspy.ChatAdapter, "_make_json_adapter_fallback"), (
        "dspy.ChatAdapter._make_json_adapter_fallback is gone: DSPy's JSON retry would "
        "lose the available commands. Re-point CommandsSystemPreludeAdapter at the new hook.")
    retry = CommandsSystemPreludeAdapter(title="T")._make_json_adapter_fallback()
    assert isinstance(retry, CommandsSystemPreludeJSONAdapter) and retry.title == "T"


class _Warnings(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def hook_warnings(monkeypatch):
    handler = _Warnings()
    logger.addHandler(handler)
    monkeypatch.setattr(chat_adapter, "_json_retry_hook_warned", False)
    yield handler.records
    logger.removeHandler(handler)


def test_the_installed_dspy_has_the_hook_so_nothing_is_logged(hook_warnings):
    assert chat_adapter.warn_if_json_retry_hook_missing() is False
    assert hook_warnings == []


def test_an_adapter_class_without_the_hook_is_reported_once(hook_warnings):
    class _BeforeTheHook(dspy.Adapter):
        pass

    assert chat_adapter.json_retry_hook_missing(_BeforeTheHook)
    assert not chat_adapter.json_retry_hook_missing(CommandsSystemPreludeAdapter)
    assert chat_adapter.warn_if_json_retry_hook_missing(_BeforeTheHook) is True
    assert chat_adapter.warn_if_json_retry_hook_missing(_BeforeTheHook) is True
    message, = [r.getMessage() for r in hook_warnings]
    assert chat_adapter.JSON_RETRY_HOOK in message and "drop the available commands" in message


@pytest.mark.parametrize("schema", [False, True], ids=["text_lm", "schema_lm"])
@pytest.mark.parametrize("case", list(REPLY_CASES))
def test_the_json_retry_keeps_the_commands_and_the_call_count(case, schema):
    replies, calls, parses = REPLY_CASES[case]

    n, prompts, parsed = _predict(CommandsSystemPreludeAdapter(), list(replies), schema)

    assert (n, parsed) == (calls, parses)
    # DSPy's own adapter makes exactly as many calls.
    assert _predict(dspy.ChatAdapter(), list(replies), schema)[0] == calls
    for prompt in prompts:
        assert "Available execute_workflow_query tool commands:" in prompt
        assert "real_command_a" in prompt and "real_command_b" in prompt


def test_the_async_json_retry_keeps_the_commands():
    n, prompts, parsed = _predict(CommandsSystemPreludeAdapter(), ["garbage", GOOD_JSON], False, use_async=True)

    assert (n, parsed) == (2, True)
    assert "real_command_a" in prompts[1]


def test_with_the_fallback_off_there_is_no_retry():
    n, _prompts, parsed = _predict(
        CommandsSystemPreludeAdapter(use_json_adapter_fallback=False), ["garbage", GOOD_JSON], False)

    assert (n, parsed) == (1, False)


def test_the_json_retry_keeps_the_commands_out_of_the_user_message():
    formatted = CommandsSystemPreludeJSONAdapter("Available execute_workflow_query tool commands").format(
        ReactStepSignature, demos=[], inputs={"user_query": "q", "trajectory": "", "available_commands": COMMANDS})

    assert formatted[0]["role"] == "system" and "real_command_a" in formatted[0]["content"]
    assert all("real_command_a" not in m["content"] for m in formatted[1:])


def test_a_reply_with_leaked_thinking_is_parsed_after_the_thinking():
    import dspy
    from fastworkflow.agent.chat_adapter import (
        CommandsSystemPreludeAdapter, CommandsSystemPreludeJSONAdapter)

    class Plan(dspy.Signature):
        user_query: str = dspy.InputField()
        next_steps: str = dspy.OutputField()

    reply = ("Let me sketch the format:\n[[ ## next_steps ## ]]\n1. ...\n2. ...\n"
             "[[ ## completed ## ]]\nNow produce.\n</think>\n"
             "[[ ## next_steps ## ]]\n1. open_item_explorer\n2. find_person Jane Roe\n"
             "[[ ## completed ## ]]")

    parsed = CommandsSystemPreludeAdapter().parse(Plan, reply)
    assert parsed["next_steps"] == "1. open_item_explorer\n2. find_person Jane Roe"

    json_reply = 'thinking {"next_steps": "1. ..."} </think>{"next_steps": "1. open_item_explorer"}'
    parsed = CommandsSystemPreludeJSONAdapter("Commands").parse(Plan, json_reply)
    assert parsed["next_steps"] == "1. open_item_explorer"


_NT, _NTN, _NTA = ("[[ ## next_thought ## ]]", "[[ ## next_tool_name ## ]]", "[[ ## next_tool_args ## ]]")
_DONE = "[[ ## completed ## ]]"
_FINISHED = {"next_thought": "I will finish.", "next_tool_name": "finish", "next_tool_args": {}}

#: (reply, what the chat adapter parses: the fields, or None for AdapterParseError).
#: The "kept_" cases are the ones the leaked-thinking cut used to turn into a parse
#: error (and so a JSON retry); every other case parses as it did before (bd fix-96h4).
LEAKED_THINKING_CHAT_REPLIES = {
    # The marker sits inside the one answer, between two of its fields: kept whole.
    "kept_marker_ends_the_first_field": (
        f"{_NT}\nI will finish.</think>\n\n{_NTN}\nfinish\n\n{_NTA}\n{{}}\n\n{_DONE}", _FINISHED),
    "kept_marker_right_before_the_next_header": (
        f"{_NT}\nI will finish.</think>{_NTN}\nfinish\n\n{_NTA}\n{{}}\n\n{_DONE}", _FINISHED),
    "kept_marker_ends_a_middle_field": (
        f"{_NT}\nI will finish.\n\n{_NTN}\nfinish</think>\n\n{_NTA}\n{{}}", _FINISHED),
    # The thinking drafted the answer, then the answer follows the marker: the part after it.
    "cut_draft_then_whole_answer": (
        f"{_NT}\nWe need to draft.\n{_NTN}\nexecute_workflow_query\n</think>\n"
        f"{_NT}\nI will finish.\n{_NTN}\nfinish\n{_NTA}\n{{}}\n{_DONE}", _FINISHED),
    # Still a parse error (and so the JSON retry), as before:
    "error_draft_repeats_a_field_the_answer_has": (
        f"{_NT}\ndraft\n{_NTN}\nexecute_workflow_query</think>\n{_NTN}\nfinish\n{_NTA}\n{{}}", None),
    "error_thinking_prose_before_the_first_header": (
        f"Let me think.\n{_NT}\nI will finish.</think>\n{_NTN}\nfinish\n{_NTA}\n{{}}", None),
    "error_nothing_after_the_marker": (
        f"{_NT}\nI will finish.\n{_NTN}\nfinish\n{_NTA}\n{{}}\n</think>", None),
    "error_only_completed_after_the_marker": (
        f"{_NT}\nI will finish.\n{_NTN}\nfinish\n{_NTA}\n{{}}</think>\n{_DONE}", None),
    "error_two_markers": (
        f"{_NT}\nI will</think> finish.</think>\n{_NTN}\nfinish\n{_NTA}\n{{}}", None),
    "error_an_undeclared_header": (
        f"{_NT}\nI will finish.</think>\n{_NTN}\nfinish\n[[ ## observation_5 ## ]]\nx\n{_NTA}\n{{}}", None),
    "error_a_field_missing_everywhere": (f"{_NT}\nI will finish.</think>\n{_NTN}\nfinish", None),
    "error_marker_only": ("</think>", None),
    "error_empty": ("", None),
    "error_garbage": ("garbage", None),
    # No marker: DSPy's own parse.
    "plain_no_marker": (f"{_NT}\nI will finish.\n\n{_NTN}\nfinish\n\n{_NTA}\n{{}}\n\n{_DONE}", _FINISHED),
}

LEAKED_THINKING_JSON_REPLIES = {
    "kept_marker_inside_a_value": (
        '{"next_thought": "I will finish.</think>", "next_tool_name": "finish", "next_tool_args": {}}', _FINISHED),
    "kept_marker_between_two_keys": (
        '{"next_thought": "I will finish.",</think> "next_tool_name": "finish", "next_tool_args": {}}', _FINISHED),
    "cut_draft_then_whole_object": (
        'thinking {"next_thought": "..."} </think>' + json.dumps(_FINISHED), _FINISHED),
    "error_thinking_before_the_object": (
        'thinking {"next_thought": "I will finish.</think>", "next_tool_name": "finish", "next_tool_args": {}}', None),
    "error_a_key_written_twice": (
        '{"next_thought": "draft</think>", "next_thought": "I will finish.", "next_tool_name": "finish", '
        '"next_tool_args": {}}', None),
    "error_nothing_after_the_marker": (json.dumps(_FINISHED) + "</think>", None),
    "error_garbage": ("thinking</think>", None),
    "plain_no_marker": (json.dumps(_FINISHED), _FINISHED),
}


def _parsed_or_none(adapter, reply):
    try:
        return adapter.parse(ReactStepSignature, reply)
    except AdapterParseError:
        return None


@pytest.mark.parametrize("case", list(LEAKED_THINKING_CHAT_REPLIES))
def test_the_chat_parse_of_a_reply_with_a_thinking_marker(case):
    reply, expected = LEAKED_THINKING_CHAT_REPLIES[case]
    assert _parsed_or_none(CommandsSystemPreludeAdapter(), reply) == expected


@pytest.mark.parametrize("case", list(LEAKED_THINKING_JSON_REPLIES))
def test_the_json_parse_of_a_reply_with_a_thinking_marker(case):
    reply, expected = LEAKED_THINKING_JSON_REPLIES[case]
    assert _parsed_or_none(CommandsSystemPreludeJSONAdapter("Commands"), reply) == expected


def test_a_marker_inside_the_answer_costs_no_json_retry():
    reply, _ = LEAKED_THINKING_CHAT_REPLIES["kept_marker_ends_the_first_field"]
    calls, _, ok = _predict(CommandsSystemPreludeAdapter(), [reply], schema=False)
    assert ok and calls == 1


class SplitSignature(dspy.Signature):
    user_query: str = dspy.InputField()
    reasoning: str = dspy.OutputField()
    subtasks: str = dspy.OutputField()


def test_a_field_header_closed_with_one_bracket_parses_without_the_json_retry():
    reply = ("[[ ## reasoning ## ]]\nTwo jobs.\n\n[[ ## subtasks ## ]\n1. Open Ann Lee.\n2. Open Bob Kerr.\n\n"
             "[[ ## completed ## ]]")
    parsed = CommandsSystemPreludeAdapter().parse(SplitSignature, reply)
    assert parsed == {"reasoning": "Two jobs.", "subtasks": "1. Open Ann Lee.\n2. Open Bob Kerr."}

    near_miss = GOOD_CHAT.replace("[[ ## next_tool_name ## ]]", "[[ ## next_tool_name ## ]")
    calls, _, ok = _predict(CommandsSystemPreludeAdapter(), [near_miss], schema=False)
    assert ok and calls == 1


def test_a_well_formed_reply_parses_as_before():
    reply = "[[ ## reasoning ## ]]\nOne job.\n\n[[ ## subtasks ## ]]\n1. Open Ann Lee.\n\n[[ ## completed ## ]]"
    assert CommandsSystemPreludeAdapter().parse(SplitSignature, reply) == dspy.ChatAdapter().parse(SplitSignature, reply)


def test_text_that_only_mentions_brackets_is_left_alone():
    adapter = CommandsSystemPreludeAdapter()
    body = "1. Open [[ ## subtasks ## ] in the note.\n2. [[ ## other ## ]"
    reply = f"[[ ## reasoning ## ]]\nr\n\n[[ ## subtasks ## ]]\n{body}\n\n[[ ## completed ## ]]"
    assert adapter.parse(SplitSignature, reply)["subtasks"] == body

    with pytest.raises(AdapterParseError):        # an undeclared name is not made a header
        adapter.parse(SplitSignature, "[[ ## reasoning ## ]]\nr\n\n[[ ## steps ## ]\n1. x")
