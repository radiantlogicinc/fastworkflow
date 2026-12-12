"""
ChatAdapter wrapper for injecting context-specific available commands into system messages.

Design Overview:
---------------
This module implements a ChatAdapter wrapper that dynamically injects workflow command information
into the system message at runtime, avoiding the need to rebuild ReAct agent modules per context.

Key Benefits:
- Single shared agent: No per-context module caching required
- Dynamic updates: Commands refresh per call based on current workflow context
- Token efficiency: Commands appear in system (not repeated in trajectory/history)
- Zero rebuild cost: Signature and modules remain stable across context changes

Usage:
------
The adapter is used specifically for workflow agent calls via dspy.context():

    from fastworkflow.agent.chat_adapter import CommandsSystemPreludeAdapter
    
    agent_adapter = CommandsSystemPreludeAdapter()
    available_commands = _what_can_i_do(chat_session)
    
    with dspy.context(lm=lm, adapter=agent_adapter):
        agent_result = agent(
            user_query="...",
            available_commands=available_commands
        )

The adapter intercepts the format call and prepends commands to the system message,
keeping them out of the trajectory to prevent token bloat across iterations.
This scoped approach ensures the adapter only affects workflow agent calls, not other
DSPy operations in the system.
"""
import json
import re

import litellm  # noqa: F401  (must precede dspy; see fastworkflow/utils/dspy_utils.py)
import dspy
from dspy.adapters.chat_adapter import field_header_pattern
from dspy.adapters.json_adapter import JSONAdapter
from dspy.utils.exceptions import AdapterParseError

from fastworkflow.utils.logging import logger

#: DSPy's private ChatAdapter hook that builds the JSON retry adapter
#: (checked on DSPy 3.3.0; the pin allows ``^3.0.1``).
JSON_RETRY_HOOK = "_make_json_adapter_fallback"

_json_retry_hook_warned = False


def json_retry_hook_missing(adapter_class: type = dspy.ChatAdapter) -> bool:
    """Whether *adapter_class* lacks the hook ``CommandsSystemPreludeAdapter`` overrides."""
    return not callable(getattr(adapter_class, JSON_RETRY_HOOK, None))


def warn_if_json_retry_hook_missing(adapter_class: type = dspy.ChatAdapter) -> bool:
    """Log once per process if the installed DSPy lacks the hook; True if it does."""
    global _json_retry_hook_warned
    missing = json_retry_hook_missing(adapter_class)
    if missing and not _json_retry_hook_warned:
        _json_retry_hook_warned = True
        logger.warning(
            f"dspy {getattr(dspy, '__version__', '?')} has no ChatAdapter.{JSON_RETRY_HOOK}: "
            "when a workflow agent reply does not parse, DSPy's JSON retry will drop the "
            "available commands list from the prompt"
        )
    return missing


def _split_commands(inputs):
    """``available_commands`` and the inputs without it, which the signature does not declare."""
    return inputs.get("available_commands"), {k: v for k, v in inputs.items() if k != "available_commands"}


def _inject_commands_prelude(formatted, title, cmds):
    """Prepend the commands section to the system message of ``formatted``."""
    if not cmds:
        return formatted
    
    # Inject commands into the system message
    prelude = f"{title}:\n{cmds}".strip()
    
    # Formatted output is a list of messages, first may be system
    # Find and modify the system message, or prepend one
    if formatted and formatted[0].get("role") == "system":
        # Prepend to existing system message
        existing_content = formatted[0].get("content", "")
        formatted[0]["content"] = f"{prelude}\n\n{existing_content}".strip()
    else:
        # No system message exists, prepend one
        formatted.insert(0, {"role": "system", "content": prelude})
    
    return formatted


#: The marker a model's leaked thinking ends with.
THINKING_END = "</think>"


def _without_leaked_thinking(completion: str) -> str:
    """The reply after the model's thinking, when the thinking leaked into it.

    Some models (seen with nemotron on Bedrock) put their thinking in the
    reply text, ending it with ``</think>``. Drafting, they sketch the output
    format - ``[[ ## next_steps ## ]]`` then ``1. ...`` - and the parser,
    which keeps the first occurrence of each field, took that sketch for the
    answer: a planner reply of ``...`` / ``1. ...`` / ``2. ...``.

    The adapters parse this cut first; only when it does not parse is the reply
    kept whole, and then only when the marker sits inside one answer
    (``_chat_answer_around_marker``, ``_json_answer_around_marker``; bd fix-96h4).
    """
    head, marker, answer = completion.rpartition(THINKING_END)
    return answer if marker else completion


def _chat_answer_around_marker(signature, completion: str) -> str | None:
    """The reply without its marker, when the marker sits inside ONE chat-format answer.

    Only for a reply whose part after the marker does not parse (bd fix-96h4): the
    model ended a field with ``</think>`` and wrote the rest of its answer after it,
    so the cut lost the fields before the marker. The reply counts as one answer when
    it has exactly one marker, nothing but blank text before its first header, every
    header is a declared output field or ``completed`` and none is written twice, and
    output-field headers stand both before and after the marker. Otherwise None: a
    draft of the answer (a header written twice, prose before the first header, a
    field only before the marker) is thinking, never parsed.
    """
    if completion.count(THINKING_END) != 1:
        return None
    head, _, tail = completion.partition(THINKING_END)
    candidate = f"{head}\n{tail}"
    headers, before_first = [], []
    for line in candidate.splitlines():
        match = field_header_pattern.match(line.strip())
        if match:
            headers.append(match.group(1))
        elif not headers:
            before_first.append(line)
    allowed = set(signature.output_fields) | {"completed"}
    if "".join(before_first).strip() or len(headers) != len(set(headers)) or not set(headers) <= allowed:
        return None

    def names_a_field(text):
        return any((m := field_header_pattern.match(line.strip())) and m.group(1) in signature.output_fields
                   for line in text.splitlines())

    return candidate if names_a_field(head) and names_a_field(tail) else None


def _json_answer_around_marker(completion: str) -> str | None:
    """The reply without its marker, when the marker sits inside ONE JSON object.

    The JSON counterpart of ``_chat_answer_around_marker``: exactly one marker, text
    on both sides of it, and the reply without it is, whole, one JSON object with no
    key written twice (strict ``json.loads``, no repair). Otherwise None.
    """
    if completion.count(THINKING_END) != 1:
        return None
    head, _, tail = completion.partition(THINKING_END)
    if not head.strip() or not tail.strip():
        return None
    candidate = head + tail

    def no_repeated_key(pairs):
        keys = [k for k, _ in pairs]
        if len(keys) != len(set(keys)):
            raise ValueError("a key written twice")
        return dict(pairs)

    try:
        whole = json.loads(candidate, object_pairs_hook=no_repeated_key)
    except ValueError:
        return None
    return candidate if isinstance(whole, dict) else None


def _parsed_or_raise(parse, whole, cut_error):
    """``parse()`` of the reply kept whole; the cut reply's own error when there is none or it fails."""
    if whole is None:
        raise cut_error
    try:
        return parse()
    except AdapterParseError:
        raise cut_error from None


def _with_field_headers_repaired(signature, completion: str) -> str:
    """The reply with near-miss headers of the signature's output fields written in full.

    Models sometimes close a field header with one bracket (``[[ ## subtasks ## ]``);
    DSPy's parser then misses the field and retries with a fresh JSON-format sample,
    which can give a different answer. Only a line that is nothing but such a header,
    for a field the signature declares, is rewritten.
    """
    names = "|".join(re.escape(name) for name in signature.output_fields)
    if not names:
        return completion
    return re.sub(rf"^[ \t]*\[\[ ## ({names}) ## \]?[ \t]*$", r"[[ ## \1 ## ]]", completion, flags=re.M)


class CommandsSystemPreludeJSONAdapter(JSONAdapter):
    """The JSONAdapter DSPy retries with when a chat-format reply does not parse,
    carrying the same available-commands prelude as the chat attempt."""

    def parse(self, signature, completion):
        try:
            return super().parse(signature, _without_leaked_thinking(completion))
        except AdapterParseError as cut_error:
            whole = _json_answer_around_marker(completion)
            return _parsed_or_raise(lambda: super(CommandsSystemPreludeJSONAdapter, self).parse(signature, whole),
                                    whole, cut_error)

    def __init__(self, title: str, **kwargs):
        super().__init__(**kwargs)
        self.title = title

    def format(self, signature, demos, inputs):
        cmds, inputs_for_base = _split_commands(inputs)
        return _inject_commands_prelude(super().format(signature, demos, inputs_for_base), self.title, cmds)


class CommandsSystemPreludeAdapter(dspy.ChatAdapter):
    """
    Wraps a base DSPy ChatAdapter to inject available commands into the system message.
    
    This adapter intercepts the render process and prepends a "Available commands" section
    to the system message when `available_commands` is present in inputs. This ensures
    commands are visible to the model at each step without being added to the trajectory
    or conversation history.
    
    Args:
        base: The underlying ChatAdapter to wrap. Defaults to dspy.ChatAdapter() if None.
        title: The header text for the commands section. Defaults to "Available commands".
        use_json_adapter_fallback: DSPy's retry with a JSONAdapter when a reply
            does not parse. The retry adapter (``CommandsSystemPreludeJSONAdapter``)
            carries the same available commands. Defaults to DSPy's own default (True).
    
    Example:
        >>> import dspy
        >>> from fastworkflow.agent.chat_adapter import CommandsSystemPreludeAdapter
        >>> dspy.settings.adapter = CommandsSystemPreludeAdapter()
    """
    
    def __init__(self, base: dspy.ChatAdapter | None = None, title: str = "Available execute_workflow_query tool commands",
                 use_json_adapter_fallback: bool = True):
        super().__init__(use_json_adapter_fallback=use_json_adapter_fallback)
        self.base = base or dspy.ChatAdapter()
        self.title = title
    
    def format(self, signature, demos, inputs):
        """
        Format the inputs for the model, injecting available_commands into system message.
        
        This method wraps the base adapter's format method and modifies the result
        to include available commands in the system message if present in inputs.
        
        Args:
            signature: The DSPy signature defining the task
            demos: List of demonstration examples
            inputs: Dictionary of input values, may include 'available_commands'
            
        Returns:
            Formatted messages with commands injected into system message
        """
        # Extract available_commands before passing to base adapter, and
        # create a copy of inputs without available_commands to avoid including it in user message
        cmds, inputs_for_base = _split_commands(inputs)

        # Call the base adapter's format method with filtered inputs
        formatted = self.base.format(signature, demos, inputs_for_base)

        return _inject_commands_prelude(formatted, self.title, cmds)

    def parse(self, signature, completion):
        try:
            return super().parse(
                signature, _with_field_headers_repaired(signature, _without_leaked_thinking(completion)))
        except AdapterParseError as cut_error:
            whole = _chat_answer_around_marker(signature, _with_field_headers_repaired(signature, completion))
            return _parsed_or_raise(lambda: super(CommandsSystemPreludeAdapter, self).parse(signature, whole),
                                    whole, cut_error)

    def _make_json_adapter_fallback(self):
        # DSPy's private hook (ChatAdapter.__call__/acall build the retry
        # adapter through it); tests/test_chat_adapter_commands.py fails if it
        # is renamed. Same arguments as DSPy's own JSONAdapter fallback.
        return CommandsSystemPreludeJSONAdapter(
            self.title,
            use_native_function_calling=self.use_native_function_calling,
            parallel_tool_calls=self.parallel_tool_calls,
        )


warn_if_json_retry_hook_missing()
