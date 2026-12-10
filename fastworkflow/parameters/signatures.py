import sys
import ast
import html
import inspect
import litellm  # noqa: F401  (must precede dspy; see fastworkflow/utils/dspy_utils.py)
import dspy
from dspy.experimental import Choice
import os
from contextlib import suppress
from dataclasses import dataclass, field as dataclass_field, replace as dataclass_replace
from typing import Literal, NamedTuple, Optional, Tuple, Union, Dict, Any, Type, List, get_args, get_origin
from enum import Enum
from datetime import date
import re
from difflib import get_close_matches
from concurrent.futures import ThreadPoolExecutor
import json

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_core import PydanticUndefined

import fastworkflow
from fastworkflow import ModuleType
from fastworkflow.observability import tracing
from fastworkflow.utils.logging import logger
from fastworkflow.intent.router import get_route_layer_filepath_model
from fastworkflow.utils.fuzzy_match import (
    best_window_distance, find_best_matches, normalize_text, normalized_levenshtein_distance,
)
from fastworkflow.utils import dspy_utils
from fastworkflow.parameters.extraction_attempts import FirstAttemptGreedy
from fastworkflow.parameters.input_validation import bound_fields, is_pydantic_model, set_field_unvalidated
from fastworkflow.utils.dspy_logger import DSPyForward
from fastworkflow.core.command_directory import CommandDirectory
from fastworkflow.parameters import command_arguments
from fastworkflow.parameters import ask, rules
from fastworkflow.parameters.rules import allowed_member, enum_member, literal_values, pattern_refusal
from fastworkflow.utils.python_utils import is_union
from fastworkflow.parameters.workflow_vocabulary import (
    KIND_WORD_WHY, WorkflowVocabulary, is_kind_word, is_pronoun_phrase, load_workflow_vocabulary)

# Framework sentinels, fixed in code (not env settings). ``NOT_FOUND`` is what the
# extractor answers for a value it could not find, and what a required field holds
# until the user supplies it. ``INVALID`` is the marker for a value that failed a check.
NOT_FOUND = "NOT_FOUND"
INVALID = "INVALID"
MISSING_INFORMATION_ERRMSG = ask.MISSING_INFORMATION
INVALID_INFORMATION_ERRMSG = ask.INVALID_INFORMATION
PARAMETER_EXTRACTION_ERROR_MSG = "Error in parameter extraction: {error}"


INVALID_INT_VALUE = -sys.maxsize
INVALID_FLOAT_VALUE = -sys.float_info.max


def not_given_value(field_info: Any) -> Any:
    """What a field of a parameters model holds when nothing gives it a value.

    A declared default wins (a factory is called). Otherwise a required field holds the
    framework's marker for its type, which is what the user is then asked for: ``NOT_FOUND``
    for a str, ``INVALID_INT_VALUE`` / ``INVALID_FLOAT_VALUE`` for a number, ``[]`` for a list.
    The developer writes none of this: a plain required field (no default) gets it here.
    An Optional field, or any other type, holds None.
    """
    if field_info.default is not PydanticUndefined:
        return field_info.default
    if field_info.default_factory is not None:
        return field_info.default_factory()
    annotation = field_info.annotation
    if is_union(annotation):
        return None
    origin = get_origin(annotation)
    if origin is list or annotation is list:
        return []
    if annotation is str:
        return NOT_FOUND
    if annotation is int:
        return INVALID_INT_VALUE
    if annotation is float:
        return INVALID_FLOAT_VALUE
    return None


def is_required_argument(field_info: Any) -> bool:
    """Whether a caller must give the field: no declared default, and not Optional."""
    if not field_info.is_required():
        return False
    return not is_union(field_info.annotation)


def parameters_with_unfilled(model_class: Type[BaseModel], values: Dict[str, Any]) -> BaseModel:
    """The parameters model for *values*, with each required field *values* leaves out set to
    its ``not_given_value``, so validation reports it as missing (and the user is asked for it)
    instead of pydantic raising on the construction.

    The given values are checked field by field (``bound_fields``: type, constraints and the field's
    own validators), with no model validators: an ``Input``'s validators need the validation context, and ``validate_parameters``
    runs them with it, once. A value that does not check raises ValidationError when every field was
    given, as the constructor did; with a field unfilled, the model is built unvalidated, and
    ``validate_parameters`` is the one check that runs, as on the NLU path.
    """
    unfilled = {
        name: not_given_value(info)
        for name, info in getattr(model_class, "model_fields", {}).items()
        if name not in values and info.is_required()
    }
    if not is_pydantic_model(model_class):
        # Not a pydantic model: nothing to check or mark, so it is built from the values as given.
        return model_class(**values)
    data = {**values, **unfilled}
    try:
        checked = bound_fields(model_class, data)
    except ValidationError:
        if not unfilled:
            raise
        return model_class.model_construct(**data)
    return model_class.model_construct(**checked)


# --- Angle-bracketed parameter values ------------------------------------------
#
# A command's usage text writes arguments as ``<field_name>``, and an agent copies
# that shape: sometimes around a real value it read from an earlier output
# (``<9a1b2c3d...>``), sometimes with no value at all (``<item_uid>``). The first
# is the right value in the wrong wrapper and is unwrapped; the second is a
# placeholder the agent never filled in, and running the command with it would
# only produce a not-found or an empty result that reads like an answer.

# How many rounds of HTML entity decoding a value gets before it is matched. A model that answers
# through a forced tool call sometimes writes the brackets escaped (``&lt;UNKNOWN&gt;``), and once
# more for a doubly escaped reply (``&amp;lt;UNKNOWN&amp;gt;``) (fix-3koe).
_ENTITY_DECODE_ROUNDS = 3


def decode_entities(text: str) -> str:
    """*text* with HTML entities decoded, repeated until it no longer changes (at most
    ``_ENTITY_DECODE_ROUNDS`` rounds). Used only to match the bracket shapes below: a value with
    no bracketed shape keeps its own text (``AT&amp;T`` is not rewritten)."""
    for _ in range(_ENTITY_DECODE_ROUNDS):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    return text


def classify_bracketed_value(value: Any) -> Tuple[str, Any]:
    """Classify one parameter value by THE template-token verdict (``rules.placeholder_like``), which every path
    reaches through here or through ``screen_parameter_values`` (bd fix-ftdl.6.1).

    Returns ``("unchanged", value)``, ``("unwrapped", inner_value)`` for a real value inside angle brackets
    (``<Dune>``, ``<9a1b2c3d>``), or ``("placeholder", value)`` for a value that is entirely one template token: a
    variable name in angle brackets or braces (``<item_uid>``, ``<ID>``, ``{name}``; the shape alone,
    ``rules.placeholder_inner``). Braces are never unwrapped: ``{"a": 1}`` is a value as written. Only strings are inspected; a list is checked item by item and is a placeholder if
    any item is. There is no list of stand-in words and the field is not read.
    """
    if isinstance(value, list):
        changed = False
        items = []
        for item in value:
            kind, new_item = classify_bracketed_value(item)
            if kind == "placeholder":
                return "placeholder", value
            changed = changed or kind == "unwrapped"
            items.append(new_item)
        return ("unwrapped", items) if changed else ("unchanged", value)
    if not isinstance(value, str) or isinstance(value, Enum):
        return "unchanged", value
    # Escaped brackets (``&lt;item_uid&gt;``) are brackets: matched on the decoded text (fix-3koe).
    decoded = decode_entities(value)
    inner = rules.bracketed_inner(decoded)
    if inner is None:
        return ("placeholder", value) if rules.placeholder_like(rules.clean_str(decoded)) else ("unchanged", value)
    if rules.placeholder_inner(inner) or rules.placeholder_like(inner):   # ``<{name}>`` is a token too
        return "placeholder", value
    return "unwrapped", inner


def placeholder_value_message(field_name: str, field_value: Any) -> str:
    """What the caller is told when *field_name* was given a placeholder."""
    return (
        f"{field_name} {field_value!r} is a placeholder, not a value: pass the real "
        f"{field_name} copied from an earlier command's output (run the command "
        f"that lists it first if no output has shown it yet)."
    )


# --- Quoted parameter values -----------------------------------------------------
#
# A request often sets a value off in quotes (filter by "Ann Lee"), and an
# extractor sometimes keeps them: the command then searches for the nine
# characters ``"Ann Lee"`` and finds nothing, which reads like an answer. A value
# that is wholly one matching quote pair is unwrapped to the text inside it. It
# is kept when the request itself writes the quotes as part of a quoted value
# (the quoted text appears in the request right next to another quote mark,
# as in ``'"Ann Lee"'``), or when the inner text holds the same quote mark,
# where the outer pair may not be a pair at all (``"a" or "b"``).

_QUOTE_PAIRS = (
    ('"', '"'), ("'", "'"), ("`", "`"),
    ("“", "”"), ("‘", "’"), ("„", "“"),
    ("«", "»"),
)
_QUOTE_CHARS = frozenset(ch for pair in _QUOTE_PAIRS for ch in pair)


def _request_writes_quotes(quoted: str, request_text: Optional[str]) -> bool:
    """Whether *request_text* writes *quoted* (quotes included) inside quotes."""
    if not request_text:
        return False
    start = request_text.find(quoted)
    while start != -1:
        end = start + len(quoted)
        before = request_text[start - 1] if start > 0 else ""
        after = request_text[end] if end < len(request_text) else ""
        if before in _QUOTE_CHARS or after in _QUOTE_CHARS:
            return True
        start = request_text.find(quoted, start + 1)
    return False


def unwrap_quoted_value(value: Any, request_text: Optional[str] = None) -> Tuple[bool, Any]:
    """Strip quote pairs wrapped around a whole str value.

    Returns ``(changed, value)``. Straight, typographic, guillemet and backtick
    pairs are recognised, nested pairs are removed one layer at a time, and
    surrounding whitespace goes with them. A list is unwrapped item by item.
    Non-str values come back unchanged. *request_text*, when given, is the text
    the value was taken from; a layer the request itself writes inside quotes is
    kept (see the comment above).
    """
    if isinstance(value, list):
        changed = False
        items = []
        for item in value:
            item_changed, new_item = unwrap_quoted_value(item, request_text)
            changed = changed or item_changed
            items.append(new_item)
        return (True, items) if changed else (False, value)
    if not isinstance(value, str) or isinstance(value, Enum):
        return False, value
    current = value.strip()
    unwrapped = False
    while len(current) >= 2:
        pair = next(
            ((left, right) for left, right in _QUOTE_PAIRS
             if current[0] == left and current[-1] == right),
            None,
        )
        if pair is None:
            break
        inner = current[1:-1]
        if not inner.strip() or pair[0] in inner or pair[1] in inner:
            break
        if _request_writes_quotes(current, request_text):
            break
        current = inner.strip()
        unwrapped = True
    return (True, current) if unwrapped else (False, value)


# --- A value that only echoes the field's own name -----------------------------------
#
# Without brackets a placeholder still has a recognisable shape: the field's own
# name, whole or in part (``uid`` or ``item_uid`` for an ``item_uid`` field), or
# one word before the field's whole name (``your_item_uid``, ``desired-tag`` for
# ``tag``). Such a value is a placeholder only if the request does not write it:
# a request that says "add the tag desired-tag" means it. There is no list of
# stand-in words: a generic stand-in that does not echo the field's name
# (``value``, ``your_name``) is the remote "was this value given" check's
# business, and a marked field's strict check refuses it (bd fix-ftdl.6.1).

def _is_declared_choice(annotation: Any, value: Any) -> bool:
    """Whether str *value* is one of the choices *annotation* declares: a member of a ``Literal``,
    or the value of an ``Enum``, alone or inside an ``Optional``. A declared choice is a value
    whatever word it is: ``code`` for ``Literal["code", "name"]`` is never a placeholder."""
    if not isinstance(value, str):
        return False
    options = get_args(annotation) if is_union(annotation) else (annotation,)
    for option in options:
        if get_origin(option) is Literal and value in get_args(option):
            return True
        if isinstance(option, type) and issubclass(option, Enum) and value in {m.value for m in option}:
            return True
    return False


def is_ungrounded_placeholder(value: Any, field_name: str,
                              request_text: Optional[str]) -> bool:
    """Whether str *value* only echoes *field_name* and *request_text* never writes it.

    Echo: lowercase words joined by ``-`` or ``_`` (no digits, no spaces), either all of them words of the field's
    own name (``uid`` or ``item_uid`` for ``item_uid``) or one word before the field's whole name
    (``your_item_uid`` for ``item_uid``, ``desired-tag`` for ``tag``). The request is searched case-insensitively
    for the value as written. With no request text there is nothing to ground against and the value is left alone.
    A list is a placeholder if any item is.
    """
    if isinstance(value, list):
        return any(is_ungrounded_placeholder(v, field_name, request_text) for v in value)
    if not isinstance(value, str) or isinstance(value, Enum) or not request_text:
        return False
    text = value.strip()
    if not text or not rules.IDENTIFIER_SHAPE.fullmatch(text):
        return False
    if text.lower() in request_text.lower():
        return False
    words = re.split(r"[_\-]", text)
    own = field_name.lower().split("_")
    return set(words) <= set(own) or words[1:] == own


# --- A command's name written as a value -----------------------------------------------
#
# An extractor sometimes copies a command's name into a parameter: the command's own name as
# its ``application``, or another command's name as the ``query`` of a lookup, because it
# has just been reading that name. No real value is a command name, so such a value is
# treated as not given. Only the identifier form counts (``orphan_login_review``,
# ``Directory/find_group``, in any case); a name written with spaces is a value, so an
# entity called "Tag Record" is never refused. A declared Literal or enum choice is never
# refused, whatever word it is.

def command_name_index(app_workflow, subject_command_name: str) -> Dict[str, str]:
    """Identifier form (lowercase) of each command name of *app_workflow* -> the name as written.

    Names come from the workflow's command directory: each qualified key (``Directory/find_group``)
    and its bare name (``find_group``). Empty when the workflow has no folder path.
    """
    names = set()
    folderpath = getattr(app_workflow, "folderpath", None)
    if folderpath:
        directory = fastworkflow.RoutingRegistry.get_definition(folderpath).command_directory
        for key in directory.map_command_2_metadata:
            names.add(key)
            if "/" in key:
                names.add(key.split("/", 1)[1])
    index: Dict[str, str] = {}
    for name in sorted(names):
        index.setdefault(name.lower(), name)
    return index


def _is_declared_choice_of(annotation: Any, value: Any) -> bool:
    """``_is_declared_choice`` for a field, and for the items of a list field."""
    if _is_declared_choice(annotation, value):
        return True
    options = get_args(annotation) if is_union(annotation) else (annotation,)
    return any(
        get_origin(option) in (list, List) and get_args(option)
        and _is_declared_choice(get_args(option)[0], value)
        for option in options
    )


def command_name_refusals(cmd_parameters: BaseModel, subject_command_name: str,
                          index: Dict[str, str], skip: Any) -> Dict[str, Tuple[Any, str]]:
    """Fields whose str value (or one str item of a list) is a command name.

    Returns ``{field: (value, wording)}``. The name is the called command's own (its
    qualified or bare name) or any other command's name in *index*. Fields in *skip* were
    already refused by ``screen_parameter_values`` and are left alone.
    """
    own_forms = {name.strip().lower() for name in
                 (subject_command_name or "", (subject_command_name or "").split("/")[-1]) if name}
    refused: Dict[str, Tuple[Any, str]] = {}
    for field_name, field_info in type(cmd_parameters).model_fields.items():
        if field_name in skip:
            continue
        value = getattr(cmd_parameters, field_name, None)
        for item in (value if isinstance(value, list) else [value]):
            if not isinstance(item, str) or isinstance(item, Enum):
                continue
            if _is_declared_choice_of(field_info.annotation, item):
                continue
            form = item.strip().lower()
            if form in own_forms:
                wording = (f"{field_name} {item!r} is the name of this command, not a value: "
                           f"pass the real {field_name} the request names.")
            elif form in index:
                wording = (f"{field_name} {item!r} is the name of the command {index[form]!r}, "
                           f"not a value: pass the real {field_name} the request names.")
            else:
                continue
            refused[field_name] = (item, wording)
            break
    return refused


# --- A free-text value that is only a word of the workflow ---------------------------
#
# A planner that fills a free-text (``str``) input can write a word that names the kind of
# record or a field name rather than a record (``query='right_name'``, ``query='department'``),
# or a pronoun (``query='Her'``). The workflow's own vocabulary
# (``fastworkflow.parameters.workflow_vocabulary``) and the closed pronoun list decide. Only a value
# that is exactly such a word is refused; a value that merely contains one passes. A declared
# choice (a Literal or an Enum field) is never screened, whatever word it is. A kind-selector
# field (its labeled examples give the kinds it takes, ``kind_options``; a description exempts nothing) is exempt
# from the kind-word refusal for those values; the pronoun refusal still applies to it.
# The text ``None`` is the missing-value marker and is never a kind word (``default_unfilled_optional_strs``).

PRONOUN_WHY = "is a pronoun, not a value"


def _workflow_vocabulary(app_workflow) -> Optional[WorkflowVocabulary]:
    """The workflow's vocabulary (the stored file when fresh, else derived in memory); None when
    the workflow has no folder path or the derivation fails. The pronoun screen still runs then."""
    folderpath = getattr(app_workflow, "folderpath", None)
    if not folderpath:
        return None
    try:
        return load_workflow_vocabulary(folderpath)
    except Exception:  # noqa: BLE001 - the workflow's own code: the screens are skipped, not the call
        logger.warning(f"could not derive the vocabulary of {folderpath}", exc_info=True)
        return None


def word_screen_refusals(cmd_parameters: BaseModel, vocabulary: Optional[WorkflowVocabulary],
                         skip: Any, command_name: Optional[str]) -> Dict[str, Tuple[Any, str]]:
    """``{field: (value, wording)}`` of the free-text values ``word_screen_whys`` finds (see there), each with the
    sentence the `/` question says it in."""
    return {field_name: (value, f"{field_name} {value!r} {why}: pass the real {field_name} the request names.")
            for field_name, (value, why) in word_screen_whys(cmd_parameters, vocabulary, skip, command_name).items()}


def word_screen_reasons(cmd_parameters: BaseModel, vocabulary: Optional[WorkflowVocabulary],
                        command_name: Optional[str]) -> Tuple[Tuple[str, str], ...]:
    """``((field, "'it' is a pronoun, not a value"), ...)``: the free-text values of *cmd_parameters* (as extracted, before
    the screens cleared them) that are only a pronoun or a word of the workflow's vocabulary, each with why: what the
    question of a plan says about a value it could not take (``Extraction.screened``)."""
    return tuple((name, f"{value!r} {why}")
                 for name, (value, why) in word_screen_whys(cmd_parameters, vocabulary, (), command_name).items())


def word_screen_whys(cmd_parameters: BaseModel, vocabulary: Optional[WorkflowVocabulary],
                     skip: Any, command_name: Optional[str]) -> Dict[str, Tuple[Any, str]]:
    """Free-text ``str`` fields whose value is only a pronoun or only a kind word or field name.

    Returns ``{field: (value, why)}``. A ``str`` or ``Optional[str]`` field only; the
    fields in *skip* were already refused by an earlier screen and are left alone. A kind-selector
    field (``WorkflowVocabulary.kind_options``) is exempt from the kind-word refusal only: a value
    it lists is a kind it takes. The pronoun refusal still applies.
    """
    refused: Dict[str, Tuple[Any, str]] = {}
    for field_name, field_info in type(cmd_parameters).model_fields.items():
        if field_name in skip:
            continue
        if field_info.annotation is not str and not is_optional_str_field(field_info):
            continue
        value = getattr(cmd_parameters, field_name, None)
        if not isinstance(value, str) or isinstance(value, Enum):
            continue
        text = value.strip()
        if not text:
            continue
        options = vocabulary.kind_options(command_name, field_name) if vocabulary is not None else frozenset()
        if is_pronoun_phrase(text):
            why = PRONOUN_WHY
        elif is_kind_word(text, field_name, vocabulary, options):
            why = KIND_WORD_WHY
        else:
            continue
        refused[field_name] = (value, why)
    return refused


# --- Numbers out of any sane range ---------------------------------------------------
#
# The extractor's own "not given" marker for an int is ``INVALID_INT_VALUE``
# (``-sys.maxsize``), and the signature tells the model to return it for an
# optional int the request does not mention. For a field that has a default (or
# is Optional) that marker used to reach the command as the value; it is now
# replaced by the field's default. A value of the same kind the model makes up
# (int32/int64 limits, anything beyond 2**53, a non-finite float) is treated the
# same way: absent when the field can be absent, a parameter error otherwise.
#
# Declared bounds (``Field(ge=..., gt=..., le=..., lt=...)``) are enforced, since
# the parameters are built with ``model_construct`` and pydantic never checks
# them. A field with no declared lower bound whose name says it is a position,
# a count or a size (``start``, ``offset``, ``limit``, ``page_size``...) may not
# be negative; a field that does take negative values declares ``ge=``.

_SENTINEL_INT_MAGNITUDES = frozenset({2**31 - 1, 2**31, 2**32 - 1, 2**63 - 1, 2**63, 2**64 - 1})
_SAFE_INT_MAGNITUDE = 2**53
_NON_NEGATIVE_NAME_WORDS = frozenset({
    "start", "skip", "offset", "limit", "count", "page", "size",
})
_INT_TEXT = re.compile(r"^\s*[+-]?\d+\s*$")


def _numeric_kind(annotation: Any) -> Optional[Type[Any]]:
    """``int`` or ``float`` when the field is a plain (optional) number, else None."""
    candidates = [annotation]
    if is_union(annotation):
        candidates = [t for t in get_args(annotation) if t is not type(None)]
    if int in candidates and bool not in candidates:
        return int
    if float in candidates:
        return float
    return None


def _numeric_view(value: Any, kind: Type[Any]) -> Optional[Union[int, float]]:
    """*value* as a number of *kind*, or None if it is not one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        text = value.strip()
        if kind is int and _INT_TEXT.match(text):
            return int(text)
        if kind is float:
            with suppress(ValueError):
                return float(text)
    return None


def is_sentinel_number(value: Union[int, float]) -> bool:
    """Whether *value* is a marker or a made-up extreme rather than a real number."""
    if isinstance(value, float):
        return value != value or value in (float("inf"), float("-inf")) or value == INVALID_FLOAT_VALUE
    return abs(value) in _SENTINEL_INT_MAGNITUDES or abs(value) > _SAFE_INT_MAGNITUDE


def _declared_bounds(field_info: Any) -> Dict[str, Any]:
    bounds: Dict[str, Any] = {}
    for meta in getattr(field_info, "metadata", []) or []:
        for name in ("ge", "gt", "le", "lt"):
            bound = getattr(meta, name, None)
            if bound is not None:
                bounds[name] = bound
    return bounds


def numeric_range_problem(field_name: str, field_info: Any,
                          value: Union[int, float]) -> Optional[str]:
    """Why *value* is out of range for the field, or None if it is in range."""
    bounds = _declared_bounds(field_info)
    if "ge" in bounds and value < bounds["ge"]:
        return f"must be at least {bounds['ge']}"
    if "gt" in bounds and value <= bounds["gt"]:
        return f"must be greater than {bounds['gt']}"
    if "le" in bounds and value > bounds["le"]:
        return f"must be at most {bounds['le']}"
    if "lt" in bounds and value >= bounds["lt"]:
        return f"must be less than {bounds['lt']}"
    if (
        value < 0
        and "ge" not in bounds and "gt" not in bounds
        and set(field_name.lower().split("_")) & _NON_NEGATIVE_NAME_WORDS
    ):
        return "must not be negative"
    return None


def out_of_range_value_message(field_name: str, field_value: Any, problem: str) -> str:
    """What the caller is told when *field_name* was given an out-of-range number."""
    return (
        f"{field_name} {field_value} is out of range ({problem}): pass the number "
        f"the request asks for, or leave {field_name} out if it does not give one."
    )


# --- "Not given" text in an Optional str ---------------------------------------------
#
# The extraction signature tells the model to answer ``NOT_FOUND`` (or ``None``, the
# displayed default of an Optional field) for a value the request does not give.
# For a required field ``NOT_FOUND`` means "ask the user", and that stays. For an
# ``Optional[str]`` field the text used to reach the command as the value, while
# the key=value and XML paths give the field's default; it is now replaced by the
# default, as the "not given" int marker is (fix-3t6p, the str analogue of fix-7t0q).

def is_optional_str_field(field_info: Any) -> bool:
    """Whether the field is ``Optional[str]`` (``str`` and ``None`` only)."""
    args = get_args(field_info.annotation)
    return type(None) in args and [t for t in args if t is not type(None)] == [str]


def default_unfilled_optional_strs(cmd_parameters: BaseModel, not_found: Optional[str]) -> List[str]:
    """Give each ``Optional[str]`` field, and each ``str`` field that declares a default, holding
    ``not_found`` or ``"None"`` its default.

    Returns the names of the fields changed. The default is the field's declared one
    (a factory is called), or None when it declares none. A required ``str`` field holding
    ``"None"`` is set to None, the missing value: the literal text ``None`` is the extractor's
    "not given" marker, not a value, so the missing check reports the field as missing. A
    required field holding ``not_found`` is left alone (that check already counts it missing).
    """
    markers = {"None"} | ({not_found} if not_found else set())
    changed: List[str] = []
    for field_name, field_info in type(cmd_parameters).model_fields.items():
        value = getattr(cmd_parameters, field_name, None)
        if not isinstance(value, str) or isinstance(value, Enum) or value.strip() not in markers:
            continue
        if is_optional_str_field(field_info):
            default = field_info.get_default(call_default_factory=True)
            set_field_unvalidated(cmd_parameters, field_name, None if default is PydanticUndefined else default)
        elif not field_info.is_required():
            # A plain ``str`` field that declares a default (``reason: str = "ordered by mistake"``) is
            # optional too: not given, it takes that default instead of reaching the missing check,
            # which counts only ``Optional[...]`` fields as optional and would ask the user for it.
            set_field_unvalidated(cmd_parameters, field_name, field_info.get_default(call_default_factory=True))
        elif value.strip() == "None":
            set_field_unvalidated(cmd_parameters, field_name, None)
        else:
            continue
        changed.append(field_name)
    return changed


# --- One pass over a call's values, shared by commands and stated command calls -------------------


@dataclass
class ParameterScreen:
    """What ``screen_parameter_values`` found and changed, per field name.

    ``invalid_fields`` lists ``"<field> '<value>'"`` for each refused field, in field
    order; a refused field is a placeholder or an out-of-range number. The other dicts map
    a field to the value it had before the change (``defaulted_fields``: a made-up number
    replaced by the field's default; the framework's own "not given" marker is replaced
    without being recorded).
    """

    placeholder_fields: Dict[str, Any] = dataclass_field(default_factory=dict)
    unwrapped_fields: Dict[str, Any] = dataclass_field(default_factory=dict)
    quoted_fields: Dict[str, Any] = dataclass_field(default_factory=dict)
    defaulted_fields: Dict[str, Any] = dataclass_field(default_factory=dict)
    out_of_range_fields: Dict[str, Any] = dataclass_field(default_factory=dict)
    out_of_range_problems: Dict[str, str] = dataclass_field(default_factory=dict)
    invalid_fields: List[str] = dataclass_field(default_factory=list)

    @property
    def refused_fields(self) -> Dict[str, Any]:
        return {**self.placeholder_fields, **self.out_of_range_fields}


def screen_parameter_values(cmd_parameters: BaseModel, quote_texts: Optional[str],
                            grounding_text: Optional[str],
                            field_names: Optional[Any] = None) -> ParameterScreen:
    """Check each value of *cmd_parameters* for wrappers, placeholders and made-up numbers.

    Writes the corrected values back onto *cmd_parameters*: a quote pair around a whole
    str value is removed (``unwrap_quoted_value``; *quote_texts* is the text the value was
    taken from), a real value inside angle brackets is unwrapped, and a sentinel or made-up
    number (``is_sentinel_number``) becomes the field's default when it has one. A
    bracketed placeholder, a placeholder-shaped value *grounding_text* does not write
    (``is_ungrounded_placeholder``) and a number out of its declared or implied range are
    refused (left in place, listed in ``invalid_fields``). A required number holding the
    "not given" marker is left as it is, for the caller to report as missing.

    *field_names*, when given, limits the pass to those fields. ``validate_parameters``
    runs this before any other check of a command's parameters; a stated command's check runs it on its
    ``str`` and ``int`` arguments (``fastworkflow.parameters.command_arguments.check_arguments``).
    """
    screen = ParameterScreen()
    placeholder_fields = screen.placeholder_fields
    unwrapped_fields = screen.unwrapped_fields
    quoted_fields = screen.quoted_fields
    defaulted_fields = screen.defaulted_fields
    out_of_range_fields = screen.out_of_range_fields
    out_of_range_problems = screen.out_of_range_problems
    invalid_fields = screen.invalid_fields
    for field_name, field_info in type(cmd_parameters).model_fields.items():
        if field_names is not None and field_name not in field_names:
            continue
        field_value = getattr(cmd_parameters, field_name, None)
        original_value = field_value

        quoted, field_value = unwrap_quoted_value(field_value, quote_texts)
        kind, new_value = classify_bracketed_value(field_value)
        if kind == "unwrapped":
            inner_quoted, new_value = unwrap_quoted_value(new_value, quote_texts)
            quoted = quoted or inner_quoted
            field_value = new_value
        # HEAD wrote a screened value with a plain assignment, which validated it only on an Input with
        # validate_assignment=True (there it raised, uncaught). On such an Input the value is checked
        # against its own field (type, constraints, field validators; no model validator): a value that
        # passes is stored as validated (coerced), one that does not is refused like the other invalid
        # values (reported, not written; the field keeps the value as given). Any other Input gets the
        # unwrapped value stored unvalidated, as HEAD did.
        if field_value is not original_value and type(cmd_parameters).model_config.get("validate_assignment"):
            try:
                field_value = bound_fields(type(cmd_parameters), {field_name: field_value})[field_name]
            except ValidationError:
                invalid_fields.append(f"{field_name} '{field_value}'")
                continue
        if kind == "unwrapped":
            unwrapped_fields[field_name] = original_value
        if quoted:
            quoted_fields[field_name] = original_value
        if field_value is not original_value:
            set_field_unvalidated(cmd_parameters, field_name, field_value)
        # A declared Literal or Enum choice is never ungrounded: it is the field's own vocabulary,
        # and a choice that echoes the field's name (``code`` for a ``code`` field) is not a placeholder.
        # A bracketed placeholder (``<code>``) is still refused: it is not the choice itself.
        if kind == "placeholder" or (
            kind == "unchanged"
            and not _is_declared_choice(field_info.annotation, field_value)
            and is_ungrounded_placeholder(field_value, field_name, grounding_text)
        ):
            placeholder_fields[field_name] = field_value
            invalid_fields.append(f"{field_name} '{field_value}'")
            continue

        numeric_kind = _numeric_kind(field_info.annotation)
        number = _numeric_view(field_value, numeric_kind) if numeric_kind else None
        if number is None:
            continue
        if is_sentinel_number(number):
            is_optional_field = type(None) in get_args(field_info.annotation)
            default = field_info.get_default(call_default_factory=True)
            if default is PydanticUndefined and is_optional_field:
                default = None
            if default is not PydanticUndefined:
                set_field_unvalidated(cmd_parameters, field_name, default)
                # The framework's own "not given" marker is routine; only a
                # number the model made up is worth recording.
                if number not in (INVALID_INT_VALUE, INVALID_FLOAT_VALUE):
                    defaulted_fields[field_name] = original_value
                continue
            if number in (INVALID_INT_VALUE, INVALID_FLOAT_VALUE):
                continue  # a required field not given: the caller reports it missing
            problem = "not a real value"
        else:
            problem = numeric_range_problem(field_name, field_info, number)
            if problem is None:
                continue
        out_of_range_fields[field_name] = field_value
        out_of_range_problems[field_name] = problem
        invalid_fields.append(f"{field_name} '{field_value}'")
    return screen


def get_trainset(subject_command_name,workflow_folderpath) -> List[Dict[str, Any]]:
        """Load labeled trainset from the command specific JSON file for LabeledFewShot"""

        trainset = []

        if not subject_command_name:
            return trainset
        
        try:
            trainset_file = f"{subject_command_name}_param_labeled.json"
            trainset_path=get_route_layer_filepath_model(workflow_folderpath,trainset_file)
            
            if os.path.exists(trainset_path):
                with open(trainset_path, "r") as f:
                    trainset_data = json.load(f)

                if 'valid_examples' in trainset_data:
                    for example_dict in trainset_data['valid_examples']:
                        try:
                            example = dspy.Example(**example_dict["fields"])
                            example = example.with_inputs(*example_dict["inputs"])
                            trainset.append(example)
                        except Exception as e:
                            logger.warning(f"Failed to parse example {example_dict}: {e}")                    
            
        except Exception as e:
            logger.warning(f"Error loading trainset for {subject_command_name}: {e}")
            
        return trainset


#: A unique fuzzy match is applied only when no other candidate scores within this margin of it (edits /
#: length, the scale of auto_apply_threshold). Within the margin the value is ambiguous: 'Sarah Coen' is one
#: edit from both 'Sarah Chen' (1/9) and 'Sarah Cohen' (1/10), and the longer name wins on ratio alone
#: (fix-jd9o.10). 0.08 was picked on the fix-jd9o.10 dev sets, which scored window distance only; the score
#: here is the smaller of window and whole-string distance, so re-measure before quoting a rate.
NEAR_TIE_MARGIN = 0.08
_NEAR_TIE_EPSILON = 1e-9   # float slack so a runner-up exactly at the margin still counts as within it


def _near_tied_candidates(value: str, key_values: list[str], cutoff: float, margin: float) -> list[tuple[float, str]]:
    """Each distinct candidate within ``cutoff`` with its score, nearest first, when it is within ``margin``
    of the nearest candidate's score. A candidate's score is the smaller of its best-window distance (the
    find_best_matches scale, which lets a containing name score 0.0) and its whole-string distance over the
    longer of the two, so 'Sarah Cohen' (1/10 for 'Sarah Coen') is not penalised for its extra letter."""
    normalized_value = normalize_text(value)
    scored: dict[str, float] = {}
    for candidate in key_values:
        if candidate in scored:
            continue
        normalized_candidate = normalize_text(candidate)
        window = best_window_distance(normalized_value, normalized_candidate, max_normalized=cutoff)
        whole = normalized_levenshtein_distance(normalized_value, normalized_candidate, max_normalized=cutoff)
        score = min(window, whole)
        if score <= cutoff:
            scored[candidate] = score
    if not scored:
        return []
    nearest = min(scored.values())
    ranked = sorted(scored.items(), key=lambda item: item[1])   # stable: ties keep list order
    return [(score, candidate) for candidate, score in ranked
            if score - nearest <= margin + _NEAR_TIE_EPSILON]


class DatabaseValidator:
    """Generic validator for database lookups with fuzzy matching"""

    @staticmethod
    def fuzzy_match(value: str, key_values: list[str], threshold: float = 0.6,
                    suggest_threshold: float = 0.7,
                    auto_apply_threshold: float = 0.2,
                    near_tie_margin: float = NEAR_TIE_MARGIN) -> Tuple[bool, Optional[str], List[str]]:
        """Find the closest matching value in the specified database.

        Three stages run in order, and each one short-circuits: a
        case-insensitive exact match, then Levenshtein, then ``difflib``.

        Parameters
        ----------
        threshold
            ``difflib`` cutoff for the final suggestion-only stage. Only values
            that no candidate came within ``suggest_threshold`` of reach it, so
            a loose cutoff here yields unrelated suggestions rather than useful
            ones — and because any non-empty suggestion list fails validation,
            those unrelated suggestions reject values that are merely absent
            from this particular candidate list.
        suggest_threshold
            Maximum Levenshtein distance at which a candidate is considered at
            all. Beyond this the value falls through to ``difflib``.
        auto_apply_threshold
            Maximum Levenshtein distance at which a *unique* match is reported
            as matched, which makes the framework overwrite the user's value.
            Kept strict deliberately: the distance at which a real typo lands
            and the distance at which an unrelated value lands are separable,
            and being generous here silently substitutes non-members (``Batman``
            scores 0.333 against a customer list). Note the metric is
            edits/length, so a one-edit typo on a value shorter than about five
            characters exceeds this and is offered as a suggestion instead.
            Raise it per command if an extra clarification turn costs more than
            a wrong substitution.
        near_tie_margin
            A candidate's score is the smaller of its best-window distance and its whole-string distance
            (edits / the longer length), so an extra letter does not hide a near tie. A match is applied only
            when the window-best candidate is the only one within this margin of the best score. Otherwise
            nothing is applied: the result is ``(False, None, suggestions)``, the window-best matches and every
            candidate within the margin, nearest first, so the caller asks the user to choose. A tie is always
            ambiguous; 0.0 asks only on exact ties (and when the two scores disagree on the best candidate).
        """
        if not value or value in [None, NOT_FOUND]:
            return False, None, []

        if not key_values:
            return False, None, []     

        match = next((v for v in key_values if value.lower() == v.lower()), None)
        if match is not None:
            return True, match, []

        best_matches, best_distance = find_best_matches(
            value, key_values, threshold = suggest_threshold, best_window = True)
        if best_matches:
            near = [candidate for _, candidate in _near_tied_candidates(
                value, key_values, suggest_threshold, near_tie_margin)]
            # The window-best matches always stay in the suggestions (every tie at the best distance).
            near = list(dict.fromkeys(near + best_matches))
            if near == [best_matches[0]] and len(best_matches) == 1 and best_distance <= auto_apply_threshold:
                return True, best_matches[0], []
            # Ambiguous (a tie, or a runner-up within the margin), or close enough to offer but too far
            # to apply unannounced.
            return False, None, near

        lowercase_matches = get_close_matches(
            value.lower(), 
            [val.lower() for val in key_values], 
            n = 3, 
            cutoff = threshold
        )

        original_matches = [
            value 
            for match in lowercase_matches 
            for value in key_values 
            if value.lower() == match
        ]

        if original_matches:
            return False, None, original_matches

        return False, None, []


_REMOVED_VALIDATE_HOOK = (
    'validate_extracted_parameters is removed: write @model_validator(mode="after") on Input '
    '(read info.context["command_text"], ["workflow"], ["command"])'
)


def removed_validate_hook_message(signature_class, where: str) -> Optional[str]:
    """The load error for a Signature that still defines ``validate_extracted_parameters`` (spec 3.1), or None."""
    if signature_class is not None and "validate_extracted_parameters" in vars(signature_class):
        return f"{where}: {_REMOVED_VALIDATE_HOOK}"
    return None


class _InputRules(NamedTuple):
    """The outcome of the Input's validators (``_check_input_rules``)."""
    ran: bool                 # the Input declares a validator
    message: Optional[str]    # the refusal's or the call error's text; None when accepted
    fields: tuple             # the fields a fastworkflow.Refused named
    raised: Optional[str]     # the exception type of a validator that raised (not a refusal)
    changed: tuple            # the fields the validators wrote back


def _declares_input_validators(model) -> bool:
    """Whether an Input declares a model or field validator (spec 3.1)."""
    decorators = getattr(model, "__pydantic_decorators__", None)
    return bool(decorators and (decorators.model_validators or decorators.field_validators))


_RETIRED_DB_LOOKUP = (
    "db_lookup is retired: do the lookup in a model validator on Input, write the corrected value "
    "to self, or raise fastworkflow.Refused('... Did you mean ...?', field='<name>')"
)


def reject_retired_db_lookup(signature_class, input_model, where: str) -> None:
    """A load error for the retired ``db_lookup``: the field key or the Signature method (fix-3rsq.one-hook)."""
    if signature_class is not None and "db_lookup" in vars(signature_class):
        raise ValueError(f"{where}: Signature.db_lookup: {_RETIRED_DB_LOOKUP}")
    if input_model is None:
        return
    for name, info in input_model.model_fields.items():
        extra = getattr(info, "json_schema_extra", None)
        if isinstance(extra, dict) and "db_lookup" in extra:
            raise ValueError(f"{where}: field {name!r} has json_schema_extra 'db_lookup': {_RETIRED_DB_LOOKUP}")


# Jev's check of the fields an LLM extraction filled (fields_not_given). A filled field is reset
# to its not-given value when Jev is at least FIELD_GIVEN_THRESHOLD sure the statement does not
# give it a value. Measured (bd fix-jd9o.3), two samples: on 778 agent-written statements 775 agreed
# with a reference model, and at probability >= 0.7 it never blanked a correct value; on 1,471 archived
# extractions a reset at >= 0.9 was right 266 of 267 times. 0.9 is the conservative bar.
FIELD_GIVEN_THRESHOLD = 0.9
FIELD_GIVEN_ENV_VAR = "FW_JEV_FIELD_GIVEN"
_FIELD_GIVEN_OFF = ("off", "0", "false")
_FIELD_GIVEN_OPTIONS = (
    ("given", "The statement states a value for this argument, in any form."),
    ("not_given", "The statement does not state a value for this argument; it would have to be guessed."),
)


def _field_given_enabled() -> bool:
    value = str(fastworkflow.get_env_var(FIELD_GIVEN_ENV_VAR, default="on")).strip().lower()
    return value not in _FIELD_GIVEN_OFF


def _declared_default(field_info: Any) -> Any:
    """The field's declared default (a factory is called), or PydanticUndefined when it has none."""
    if field_info.default is not PydanticUndefined:
        return field_info.default
    if field_info.default_factory is not None:
        return field_info.default_factory()
    return PydanticUndefined


def _is_filled(field_info: Any, value: Any) -> bool:
    """True when an extracted value is a real value: not None, NOT_FOUND, empty, the not-given value
    or the declared default. Only a filled value is checked against the statement."""
    if value is None or value == NOT_FOUND:
        return False
    if isinstance(value, (str, list)) and len(value) == 0:
        return False
    # The extraction prompt asks for a marker number when an int/float is not mentioned (an Optional
    # field's not_given_value is None, so the comparison below would miss it): a marker is not a value.
    if isinstance(value, (int, float)) and not isinstance(value, bool) and is_sentinel_number(value):
        return False
    if value == not_given_value(field_info):
        return False
    default = _declared_default(field_info)
    if default is not PydanticUndefined and value == default:
        return False
    return True


def _check_field_given(lm, statement: str, name: str, field_info: Any) -> tuple[str, float]:
    """``(verdict, probability)`` of one Jev check: does *statement* give a value for this field?"""
    argument = f"{name}: {field_info.description or ''}"
    signature = dspy.make_signature({
        "statement": (str, dspy.InputField(desc="the command statement sent to the workflow")),
        "argument": (str, dspy.InputField(desc="the argument's name and description")),
        "verdict": (Choice[_FIELD_GIVEN_OPTIONS],
                    dspy.OutputField(desc="Does the statement give a value for this argument?")),
    }, "Decide whether a command statement gives a value for one argument.")
    with dspy_utils.role_context("JEV", lm):
        choice = dspy.Predict(signature)(statement=statement, argument=argument).verdict
    value = str(choice.value)
    probability = float((choice.probabilities or {}).get(value, choice.confidence))
    return value, probability


def fields_not_given(statement: str, model_class: Type[BaseModel], values: dict) -> dict[str, float]:
    """``{field_name: probability}`` for the filled fields of *values* that Jev is at least
    FIELD_GIVEN_THRESHOLD sure the *statement* does not give a value for. One Jev call per filled
    UNMARKED field, in parallel: a field marked ``copied_from_command_text`` or ``record_named_in_command_text`` is
    decided by the strict check, so it is not asked about (bd fix-ftdl.6.2), and neither is a value the statement
    writes at word boundaries (``_written_in``: the text gives it, a model call cannot overrule it), unless the field
    opts in with ``classifier_confirms_given`` (bd fix-jn70: a word of the request can land in a field whose right
    answer is "not given"). Empty without a Jev LM or when FW_JEV_FIELD_GIVEN is off. A failed check leaves the
    extracted value standing; never raises."""
    try:
        if not _field_given_enabled():
            return {}
        from fastworkflow.agent.workflow_agent import _jev_lm   # read at call time (workflow_agent imports this module)
        lm = _jev_lm()
        if lm is None:
            return {}
        from fastworkflow.parameters.check import confirms_given, is_marked

        checks = [(name, info) for name, info in model_class.model_fields.items()
                  if _is_filled(info, values.get(name)) and not is_marked(info)
                  and (confirms_given(info) or not _written_in(values.get(name), statement, info))]
        if not checks:
            return {}

        def one(item):
            name, info = item
            try:
                verdict, probability = _check_field_given(lm, statement, name, info)
                return name, verdict, probability
            except Exception:  # noqa: BLE001 - a check is an extra; the extracted value stands
                logger.warning(f"could not check whether the statement gives {name}", exc_info=True)
                return None

        with ThreadPoolExecutor(len(checks)) as pool:
            # Each check runs under a copy of this thread's context, so its model call is traced under the turn.
            futures = [pool.submit(tracing.traced_call(one, check)) for check in checks]
            results = [r for r in (f.result() for f in futures) if r is not None]
        return {name: probability for name, verdict, probability in results
                if verdict == "not_given" and probability >= FIELD_GIVEN_THRESHOLD}
    except Exception:  # noqa: BLE001
        logger.warning("could not check which fields the statement gives", exc_info=True)
        return {}


def _written_in(value: Any, statement: str, field_info: Any = None) -> bool:
    """Whether *statement* writes *value* at word boundaries (``rules.written_at``, the strict check's own rule): a
    scalar's text, an ``Enum``'s value, each item of a list. A declared choice (an ``Enum`` member, or a member of the
    ``Literal`` of *field_info*) is matched by its key (``rules.member_written``: "first time" writes ``first_time``;
    bd fix-gl1b). Such a value is given by the text itself, so no model is asked whether it is (``fields_not_given``)."""
    from fastworkflow.parameters.rules import fold, member_written, written_at

    choices = literal_values(getattr(field_info, "annotation", None)) if field_info is not None else ()
    items = value if isinstance(value, (list, tuple)) else [value]
    folded = fold(statement or "").lower()

    def written(item) -> bool:
        if isinstance(item, Enum):
            return member_written(item.value, statement or "")
        text = str(item).strip()
        if not text:
            return False
        if text in choices:
            return member_written(text, statement or "")
        return written_at(text, folded) >= 0

    kept = [item for item in items if not isinstance(item, bool) and item is not None]
    return bool(kept) and len(kept) == len(items) and all(written(item) for item in kept)


def reset_to_not_given(model_class: Type[BaseModel], values: dict, fields) -> None:
    """Set each of *fields* in *values* to its not-given value (``not_given_value``)."""
    for name in fields:
        values[name] = not_given_value(model_class.model_fields[name])


# The not-given marker some models write in angle brackets for an argument the request does not give
# (``<UNKNOWN>``, or HTML-escaped ``&lt;UNKNOWN&gt;`` through a forced tool call). It is never a value:
# at the extraction boundary it becomes the field's not-given value.
_UNKNOWN_MARKER = re.compile(r"^\s*<+\s*unknown\s*>+\s*$", re.IGNORECASE)


def is_unknown_marker(value: Any) -> bool:
    """Whether *value* is the bracketed ``<UNKNOWN>`` marker (a string, not a value), also written
    with its brackets HTML-escaped once or more (``&lt;UNKNOWN&gt;``, ``&amp;lt;UNKNOWN&amp;gt;``:
    fix-3koe)."""
    return isinstance(value, str) and _UNKNOWN_MARKER.match(decode_entities(value)) is not None


def drop_unknown_markers(value: Any, not_given: Any) -> Any:
    """*value* with the ``<UNKNOWN>`` marker removed: a marker string gives *not_given*, and a list
    loses its marker items."""
    if is_unknown_marker(value):
        return not_given
    if isinstance(value, list):
        return [item for item in value if not is_unknown_marker(item)]
    return value


class _TextLiteralsAsText(dspy.JSONAdapter):
    """The extractor's adapter: the model is shown every field's own type (a ``Literal`` lists its allowed values), but
    an answer is parsed with each ``Literal`` of text read as the text it is, even outside the allowed values. One
    field's bad value then no longer fails the whole answer and loses every other field: the guard
    (``parameters.check``) refuses THAT field by name, and takes a member written in another case or spacing in its
    declared spelling. A wrong TYPE in some other field (text for an int) still fails the answer, as before."""

    def parse(self, signature, completion):
        for name, field in signature.output_fields.items():
            if literal_values(field.annotation):
                optional = type(None) in get_args(field.annotation)
                signature = signature.with_updated_fields(name, type_=Optional[str] if optional else str)
        return super().parse(signature, completion)


class InputForParamExtraction(BaseModel):
    """Extract parameters from a user query using step-by-step reasoning.
Today's date is {today}.
"""  
    command: str
    #: The request without a retry's note, set by ``fill.fill`` while the extractor reads ``command`` with the note
    #: after it: what the "was this value given" check reads (``fields_not_given``; the note is the extractor's only,
    #: bd fix-jwzj). None: ``command`` holds no note.
    request_text: Optional[str] = Field(default=None, exclude=True)
    input_for_param_extraction_class: Optional[Type[Any]] = None
    input_for_param_extraction: Optional[Any] = None
    # Set by extract_parameters: the fields Jev judged not given, {name: probability} (fields_not_given).
    fields_reset_not_given: Dict[str, float] = Field(default_factory=dict, exclude=True)
    #: True when every extraction attempt failed to parse into the fields' types (a value outside a Literal or enum).
    unparsed: bool = Field(default=False, exclude=True)
    #: Set by validate_parameters: a marked value the Input's validators rewrote, as the checks accepted it before
    #: (name -> value), when the validators passed.
    unvalidated: Dict[str, Any] = Field(default_factory=dict, exclude=True)
    #: Set by validate_parameters: the optional fields the duplicate rule left not given, with its note (name -> line).
    left_empty: Dict[str, str] = Field(default_factory=dict, exclude=True)
    #: Set by validate_parameters: the values the validators' refusal offers, by field
    #: (``fastworkflow.Refused(suggestions=...)``, bd fix-bu7d): data for the question's ``parameter_request``, never
    #: part of the question's text or of ``all_suggestions`` (the validator's own message already says them).
    offered: Dict[str, Any] = Field(default_factory=dict, exclude=True)
    #: The values the last validation refused, as data: ``{field: {"value": the refused text, "why": the reason as a
    #: person reads it}}`` (``_note_refused``). The question's data carries them (``Extraction.refused``).
    refused: Dict[str, Any] = Field(default_factory=dict, exclude=True)
    #: The classifier check's choices the last validation withheld, ``{field: value}`` (``withheld_checks``, bd fix-9a84).
    check_withheld: Dict[str, Any] = Field(default_factory=dict, exclude=True)
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    @classmethod
    def create(cls, app_workflow: fastworkflow.Workflow, subject_command_name: str, subject_command: str):
        """
        Create an instance of InputForParamExtraction with a command string.
        
        Arguments:
            command: The user's request
        
        Returns:
            An instance of InputForParamExtraction   
        """
        subject_workflow_folderpath = app_workflow.folderpath
        subject_command_routing_definition = fastworkflow.RoutingRegistry.get_definition(subject_workflow_folderpath)
        
        input_for_param_extraction_class = subject_command_routing_definition.get_command_class(
            subject_command_name, ModuleType.INPUT_FOR_PARAM_EXTRACTION_CLASS)
        
        input_for_param_extraction = None
        if input_for_param_extraction_class and input_for_param_extraction_class is not cls and hasattr(input_for_param_extraction_class, 'create'):
            try:
                input_for_param_extraction = input_for_param_extraction_class.create(
                    app_workflow, subject_command_name, subject_command)
            except Exception as e:
                logger.warning(f"Failed to create input_for_param_extraction: {e}")
        
        today=date.today()
        cls.__doc__ = cls.__doc__.format(today=today)
        
        return cls(
            command=subject_command,
            input_for_param_extraction_class=input_for_param_extraction_class,
            input_for_param_extraction=input_for_param_extraction
        )
    
    @staticmethod
    def create_signature_from_pydantic_model(
        pydantic_model: Type[BaseModel],
        sentences: Optional[Dict[str, Tuple[str, ...]]] = None,
        skip: frozenset = frozenset(),
    ) -> Type[dspy.Signature]:
        """
        Create a DSPy Signature class from a Pydantic model with type annotations.

        Args:
            pydantic_model: The Pydantic model class to convert
            sentences: ``{field: sentences}`` appended after that field's description; None means the field's own
                declarations' sentences (``command_arguments.option_sentences``, the one builder of both kinds)
            skip: fields the extractor is not asked for (``verify: "alone"``, which the classifier
                decides: ``command_arguments.classifier_alone_fields``)

        Returns:
            A DSPy Signature class
        """
        if sentences is None:
            sentences = command_arguments.option_sentences(pydantic_model)
        signature_components = {
            "statement": (str, dspy.InputField(desc="Statement according to Dhar"))
        }

        steps = []
        field_num = 1

        for attribute_name, attribute_metadata in pydantic_model.model_fields.items():
            if attribute_name in skip:
                continue
            is_optional = False
            attribute_type = attribute_metadata.annotation

            if is_union(attribute_type):
                union_elements = get_args(attribute_type)
                if type(None) in union_elements:
                    is_optional = True
                    attribute_type = next((elem for elem in union_elements if elem is not type(None)), str)

            if attribute_type is str:            
                default_value = NOT_FOUND
            elif attribute_type is int:
                default_value = INVALID_INT_VALUE
            elif attribute_type is float:
                default_value = -sys.float_info.max
            else:
                default_value = None

            if (
                attribute_metadata.default is not PydanticUndefined and 
                attribute_metadata.default is not None and 
                attribute_metadata.default != Ellipsis
            ):
                default_value = attribute_metadata.default

            info_text = attribute_metadata.description or f"The {attribute_name}"
            if rule_sentences := sentences.get(attribute_name):
                # the sentences of the field's declarations (its marks, its type, its pattern), after its description;
                # the ". This field is ..." below ends the last one
                info_text = ". ".join([info_text.rstrip(". "), *(s.rstrip(".") for s in rule_sentences)])

            if attribute_name != "query": 
                steps.append(f"Step {field_num}: Identify the {attribute_name} ({info_text}).")
                field_num += 1

            if isinstance(attribute_type, type) and issubclass(attribute_type, Enum):
                possible_values = [f"'{option.value}'" for option in attribute_type]
                info_text += f". Valid values: {', '.join(possible_values)}"

            # The field's ``examples`` are NOT shown to the model (a model copies them as values): they feed the
            # generated few-shot examples and the hint in a question. A declared pattern is one of its sentences.

            requirement_status = "Optional" if is_optional else "Required"
            info_text += f". This field is {requirement_status}."

            if is_optional:
                default_display = default_value if default_value is not None else 'None'
                info_text += f" If not mentioned in the query, use: '{default_display}'."
            elif default_value is not None:
                info_text += f" Default value: '{default_value}'."

            field_definition = dspy.OutputField(desc=info_text, default=default_value)
            signature_components[attribute_name] = (attribute_metadata.annotation, field_definition)

            steps.extend((
                f"Step {field_num}: ",
                "For missing parameter values - return the default if it is specified otherwise return None",
            ))
            
        generated_docstring = (
            f"Extract parameter values from the statement according to Dhar. Today's date is {date.today()}.\n"
            f"{chr(10).join(steps)}"
        )

        return dspy.Signature(signature_components, generated_docstring)
    
    def extract_parameters(self, CommandParameters: Type[BaseModel] = None, subject_command_name: str = None, workflow_folderpath: str = None) -> BaseModel:
        """
        Extract parameters from the command using DSPy.
        
        Returns:
            The extracted parameters
        """
        self.fields_reset_not_given = {}
        self.unparsed = False
        lm = dspy_utils.get_lm("LLM_PARAM_EXTRACTION")
        
        model_class = CommandParameters 
        if model_class is None:
            raise ValueError("No model class provided")
        
        params_signature = extraction_signature(model_class)

        class ParamExtractor(dspy.Module):
            def __init__(self, signature):
                super().__init__()
                self.predictor = dspy.ChainOfThought(signature)

            @DSPyForward.intercept
            def forward(self, command=None):
                return self.predictor(statement=command)
        
        param_extractor = ParamExtractor(params_signature)
        
        trainset = get_trainset(subject_command_name,workflow_folderpath)
        length = len(trainset)

        param_dict = {}
        field_names = list(model_class.model_fields.keys())
        with dspy_utils.role_context("LLM_PARAM_EXTRACTION", lm, adapter=_TextLiteralsAsText()):
            optimizer = dspy.LabeledFewShot(k=length)
            compiled_model = optimizer.compile(
                student=param_extractor,
                trainset=trainset
            )

            def basic_checks(args, pred):
                # No criterion: a value equal to one of a field's ``examples`` is a value like any other (the
                # examples are not shown to the model). BestOfN still retries an attempt that raised.
                return 1.0

            # Up to 3 attempts: the first at temperature 0, the retries (reward 0)
            # at temperature 1.0 with distinct rollout ids.
            best_of_3 = FirstAttemptGreedy(
                module=compiled_model,
                N=3,
                reward_fn=basic_checks,
                threshold=1.0)

            try:
                dspy_result = best_of_3(command=self.command)
                for field_name in field_names:
                    default = not_given_value(model_class.model_fields[field_name])
                    # By key: a field named like a member of the prediction (``items``, ``keys``, ...) would read
                    # as the bound method (bd fix-sem2).
                    value = dspy_utils.output_field(dspy_result, field_name, default)
                    param_dict[field_name] = drop_unknown_markers(value, default)
            except Exception as exc:
                logger.warning(PARAMETER_EXTRACTION_ERROR_MSG.format(error=exc))
            finally:
                self.unparsed = bool(getattr(best_of_3, "unparsed", False))

        # A filled field the statement does not give (Jev, fields_not_given) is not a value: reset it
        # to its not-given value, so an optional field takes its default and a required one is asked for. The check
        # reads the request alone: a retry's note after it ("A first extraction ... was refused: missing required
        # argument ...") is for the extractor, and would read to the check as a statement that gives nothing.
        statement = self.command if self.request_text is None else self.request_text
        self.fields_reset_not_given = fields_not_given(statement, model_class, param_dict)
        reset_to_not_given(model_class, param_dict, self.fields_reset_not_given)

        # IMPORTANT: Do *not* instantiate the original model via the regular
        # constructor – that would invoke full validation including regex
        # pattern checks.  Instead use `model_construct`, which builds the
        # object in-place without any validation.
        return model_class.model_construct(**param_dict)  # type: ignore[arg-type]
    
    def _option_command(self, app_workflow, subject_command_name: str, cmd_parameters: BaseModel):
        """The checks of the command's ``Input`` options as a ``StatedCommand`` (2.46): its fields
        that carry an option."""
        from fastworkflow.agent.workflow_agent import identifier_patterns

        folderpath = getattr(app_workflow, "folderpath", None)
        identifiers = identifier_patterns(folderpath) if folderpath else ()
        params_class = cmd_parameters if isinstance(cmd_parameters, type) else type(cmd_parameters)
        return command_arguments.option_command(params_class, subject_command_name, identifiers)

    def checked_command(self, app_workflow, subject_command_name: str, params_class: type):
        """The command whose options validation checks: the command's ``Input`` options. Known from the
        parameters class alone, so before the values are extracted."""
        return self._option_command(app_workflow, subject_command_name, params_class)

    def _check_option_arguments(self, command, cmd_parameters: BaseModel,
                                diagnostics: Optional[Dict[str, Any]],
                                verdicts=None, app_workflow=None) -> "Optional[command_arguments.CommandCallError]":
        """The arguments of the command *command*'s check options, checked against the request (self.command),
        for a command of either kind (2.46, 3.4).

        ``check_verdicts`` (one classifier call per ``verify`` field, when a Jev LM is set) and then
        ``check_arguments``' guards; the guarded values are written back onto *cmd_parameters*, also when a guard
        refuses one: the others' corrections are kept (``command_arguments.checked_around_gaps``).
        Returns the refusal (an exception: its ``gap`` names the argument the guard refused), or None when every
        guard passes.

        *verdicts* (a dict, or a Future of one) are the verdicts a caller started early for this request
        (``extract_arguments``); None runs ``check_verdicts`` here.
        """
        # workflow_agent imports this module (through command_executor), so it is read at call time.
        from fastworkflow.agent.workflow_agent import _jev_lm

        # the request as the user wrote it: the command word an agent's text starts with is not part of it
        # (``fill.without_own_command_word``, the text the extraction's check stage reads too)
        from fastworkflow.parameters.fill import without_own_command_word

        raw = {param.name: getattr(cmd_parameters, param.name, None) for param in command.params}
        request = without_own_command_word(self.command, command.name)
        withheld: dict = {}
        try:
            if verdicts is None:
                verdicts = command_arguments.check_verdicts(_jev_lm(), command, self.command)
            elif hasattr(verdicts, "result"):
                verdicts = verdicts.result()
            # bd fix-9a84: a choice of the check that would repeat a call this turn refused is withheld
            withheld = self._withheld_choices(command, cmd_parameters, raw, request, verdicts, app_workflow)
            if withheld:
                verdicts = {name: verdict for name, verdict in verdicts.items() if name not in withheld}
            args, notes = command_arguments.check_arguments(command, raw, request, verdicts)
        except command_arguments.CommandCallError as refusal:
            # what the guards correct in the arguments they do not refuse is kept, as when they all pass: a refusal
            # of one argument does not drop a sure verdict or a respelling of another
            args, notes = command_arguments.checked_around_gaps(
                command, raw, request, None if hasattr(verdicts, "result") else verdicts)
            self._write_guarded(command, cmd_parameters, args, notes, diagnostics, withheld)
            self._note_checked(app_workflow, command, cmd_parameters)
            return refusal
        self._write_guarded(command, cmd_parameters, args, notes, diagnostics, withheld)
        self._note_checked(app_workflow, command, cmd_parameters)
        return None

    @staticmethod
    def _withheld_choices(command, cmd_parameters: BaseModel, raw: dict, request: str, verdicts,
                          app_workflow) -> dict:
        """``{field: value}``: the values the classifier check would set in this call that it may not set, because the
        command refused them, or a call with exactly these values, earlier in the logical turn (``withheld_checks``,
        bd fix-9a84). Worked out with the guards alone, with and without the check's verdicts: no model call."""
        from fastworkflow.parameters import withheld_checks

        if app_workflow is None or not verdicts or not isinstance(verdicts, dict):
            return {}
        if not getattr(app_workflow, "_refused_check_calls", None):
            return {}

        def guarded(with_verdicts):
            try:
                return command_arguments.check_arguments(command, raw, request, with_verdicts)[0]
            except command_arguments.CommandCallError:
                return command_arguments.checked_around_gaps(command, raw, request, with_verdicts)[0]

        try:
            checked, plain = guarded(verdicts), guarded(None)
        except Exception:  # noqa: BLE001 - the rule is an extra; the check's choices stand
            return {}
        chosen = {p.name: checked.get(p.name) for p in command.params
                  if p.verify and p.name in verdicts and checked.get(p.name) != plain.get(p.name)}
        if not chosen:
            return {}
        values = {name: getattr(cmd_parameters, name, None) for name in type(cmd_parameters).model_fields}
        values.update(command_arguments._absent_as_none(command, checked))
        return withheld_checks.withheld(app_workflow, command.name, values, chosen)

    @staticmethod
    def _note_checked(app_workflow, command, cmd_parameters: BaseModel) -> None:
        """The values this call was checked with, for the turn's memory of refused calls (``withheld_checks``)."""
        from fastworkflow.parameters import withheld_checks

        if app_workflow is not None:
            withheld_checks.note_checked(app_workflow, command.name, {
                name: getattr(cmd_parameters, name, None) for name in type(cmd_parameters).model_fields})

    def _write_guarded(self, command, cmd_parameters: BaseModel, args: dict, notes: list,
                       diagnostics: Optional[Dict[str, Any]], withheld: Optional[dict] = None) -> None:
        """Write the guarded *args* onto *cmd_parameters*, and their *notes* into *diagnostics*. The duplicate rule's
        notes of the optional fields it left not given are kept as ``left_empty`` (the lines a question and the review
        item show; ``validate_parameters`` names them on the span). An absent argument is written as the field's own
        default, as the planning path reads it (``command_arguments._absent_as_none``: ``""`` of an ``Optional[str] =
        None`` field is None)."""
        self.left_empty = ask.left_empty_lines(notes)
        if withheld:
            notes = [*notes, *(f"{name}: the check's {value!r} withheld, it was refused earlier in this turn"
                               for name, value in withheld.items())]
        # the check's choices withheld (bd fix-9a84): ``validate_parameters`` writes them into its diagnostics
        self.check_withheld = dict(withheld or {})
        if diagnostics is not None and notes:
            diagnostics["argument_notes"] = list(notes)
        for name, value in command_arguments._absent_as_none(command, args).items():
            set_field_unvalidated(cmd_parameters, name, value)

    def _note_refused(self, name: str, value: Any, why: str) -> None:
        """Keep the refused value of field *name* and why, as data (``self.refused``); a value not given is no entry."""
        if value is None or value == NOT_FOUND or value == "" or isinstance(value, (list, dict, set, tuple)):
            return
        self.refused[name] = {"value": str(value), "why": str(why or "")}

    @staticmethod
    def _name_refused_argument(refusal, cmd_parameters: BaseModel, missing_fields: list, invalid_fields: list,
                               refusal_messages: list, audience: Optional[str] = None) -> bool:
        """Put the argument a guard's refusal names (its ``gap``) among the missing or invalid fields, with the
        refusal's text, so it is asked for like any other; False when the refusal names no argument (then it is not
        a question)."""
        gap = getattr(refusal, "gap", None)
        if gap is None or gap.name not in type(cmd_parameters).model_fields:
            return False
        if gap.state == "missing":
            missing_fields.append(gap.name)
        else:
            invalid_fields.append(f"{gap.name} '{getattr(cmd_parameters, gap.name, None)}'")
            # a person reads the plan path's words for the refused value (``ask.refused_clause``); an agent the guard's
            refusal_messages.append(str(refusal) if audience == ask.AGENT else ask.refused_clause(gap))
        return True

    def _check_input_rules(self, command, cmd_parameters: BaseModel, app_workflow,
                           command_text: Optional[str] = None) -> "_InputRules":
        """The outcome of the ``Input``'s own model validators, for a command of either kind (spec 3.1-3.4).

        The validators read the command text (self.command), the workflow and the command's name from the
        validation context (``command_arguments.check_input``). A value a validator changes is written back
        onto the command's parameters. ``message`` is None when they accept.
        """
        from fastworkflow.parameters import validate as one_driver

        ran = _declares_input_validators(type(cmd_parameters))
        args = {name: getattr(cmd_parameters, name, None) for name in type(cmd_parameters).model_fields}
        # The one driver (parameters.validate); its outcome is worded here as the hook's words on this path.
        # `command_text` is the request with the user's replies after it (``ParameterLoop.text``), the same text a
        # plan part's validators get; the caller passes it, and a first round has only the request.
        try:
            outcome = one_driver.validate(command.input_model, command_arguments._absent_as_none(command, args),
                                          command_text=self.command if command_text is None else command_text,
                                          workflow=app_workflow,
                                          command_name=command.name)
        except one_driver.ValidatorReturnError as failure:
            return _InputRules(ran, str(failure), (), None, ())
        # The writes the validators made are kept when they pass; a refusal drops them (``validate``: one rule).
        changed = tuple(outcome.written)
        for name, value in outcome.written.items():
            set_field_unvalidated(cmd_parameters, name, value)
        # A marked value as the checks accepted it, before a validator rewrote it: what a later check of these values
        # reads (the strict check reads the request's value, never one a validator wrote; the run's validators write it
        # again). Only when the validators pass, as their writes are only kept then.
        from fastworkflow.parameters.check import is_marked

        fields = type(cmd_parameters).model_fields
        self.unvalidated = {name: args[name] for name in changed
                            if outcome.refusal is None and name in fields and is_marked(fields[name])}
        refusal = outcome.refusal
        if refusal is None:
            return _InputRules(ran, None, (), None, changed)
        # A validator's Refused (a plain ValueError is the same, with no field) is its bare message; a validator
        # that raised is "Exception in X's validators: e".
        if refusal.kind == one_driver.REFUSED:
            self.offered = {name: tuple(values) for name, values in (refusal.suggestions or {}).items()}
            return _InputRules(ran, refusal.message, tuple(refusal.fields), None, changed)
        if refusal.kind == one_driver.RAISED:
            message = f"Exception in {command.name}'s validators: {refusal.message}"
            return _InputRules(ran, message, (), refusal.raised, changed)
        return _InputRules(ran, refusal.message, (), None, changed)

    def validate_parameters(self,
                            app_workflow: fastworkflow.Workflow,
                            subject_command_name: str,
                            cmd_parameters: BaseModel,
                            diagnostics: Optional[Dict[str, Any]] = None,
                            verdicts=None,
                            command_text: Optional[str] = None,
                            audience: Optional[str] = None
                            ) -> Tuple[bool, str, Dict[str, List[str]], List[str]]:
        """
        Check if the parameters are valid in the current context, including database lookups.

        ``diagnostics`` (optional, additive): a caller-owned dict this method
        fills with STRUCTURED validation outcomes — the corrections and refusals of the
        Input's validators (field, input value, correction applied / suggestions offered), and the missing/invalid
        field lists. The observability layer attaches it to the
        fw.nlu.param_extraction span so debugging agents read fields instead
        of parsing the prose error message. Passing None changes nothing.

        ``command_text``: what the ``Input``'s model validators see as ``info.context["command_text"]``: the request
        with the user's replies after it. None means this round's text alone (``self.command``).

        ``audience``: who reads the question (``ask.AGENT`` or ``ask.HUMAN``); None means the session's (``ask.audience_of``
        of the app context). The CME passes the round's, so a person's "/" message in an agent session gets a person's wording.
        """
        is_valid = True
        missing_fields = []
        invalid_fields = []
        all_suggestions = {}
        refusal_messages: List[str] = []
        self.unvalidated = {}
        self.left_empty = {}
        self.offered = {}
        # The values this validation refused, as data: ``{field: {"value": the refused text, "why": the reason as a
        # person reads it}}`` (a guard's through ``ask.refused_clause``, a validator's own message, a declared
        # pattern's refusal). Read by the question's data (``Extraction.refused``), never by its words.
        self.refused = {}
        #: the classifier check's choices withheld in this validation (``withheld_checks``, bd fix-9a84)
        self.check_withheld = {}
        # the values of an earlier call's check are not this call's (``withheld_checks``, bd fix-9a84)
        from fastworkflow.parameters import withheld_checks
        withheld_checks.forget_checked(app_workflow)

        # Wrappers and placeholders first, before type coercion, patterns,
        # db_lookup and the workflow's hook see the value: every extraction
        # method (stored merge, XML regex, LLM) and the direct-action path reach
        # the command through here, so this is where a copied usage-text
        # wrapper, kept quotes, a placeholder or a made-up number is caught.
        context = getattr(app_workflow, "context", None) or {}
        user_request = context.get("raw_user_message") if isinstance(context, dict) else None
        # A value the agent wrote is always in its own command text, so in agent
        # mode a placeholder is grounded against the user's request instead.
        grounding_text = (
            user_request
            if user_request and isinstance(context, dict) and context.get("run_as_agent")
            else self.command
        )
        quote_texts = " \n ".join(t for t in (self.command, user_request) if t)

        default_unfilled_optional_strs(cmd_parameters, NOT_FOUND)
        screen = screen_parameter_values(cmd_parameters, quote_texts, grounding_text)
        placeholder_fields = screen.placeholder_fields
        unwrapped_fields = screen.unwrapped_fields
        quoted_fields = screen.quoted_fields
        defaulted_fields = screen.defaulted_fields
        out_of_range_fields = screen.out_of_range_fields
        out_of_range_problems = screen.out_of_range_problems
        if screen.invalid_fields:
            invalid_fields.extend(screen.invalid_fields)
            is_valid = False

        refused_fields = screen.refused_fields
        # A command's name written as a value is treated as not given: the field is cleared
        # (to its default when it has one), so the missing check reports a required one.
        command_name_fields = command_name_refusals(
            cmd_parameters, subject_command_name, command_name_index(app_workflow, subject_command_name),
            refused_fields)
        # A free-text value that is only a pronoun, or only a word of the workflow's vocabulary, is
        # treated the same way (see word_screen_refusals).
        word_fields = word_screen_refusals(
            cmd_parameters, _workflow_vocabulary(app_workflow), {**refused_fields, **command_name_fields},
            subject_command_name)
        for field_name in {**command_name_fields, **word_fields}:
            field_info = type(cmd_parameters).model_fields[field_name]
            default = field_info.get_default(call_default_factory=True)
            set_field_unvalidated(cmd_parameters, field_name, None if default is PydanticUndefined else default)
        if diagnostics is not None:
            def _as_text(fields: Dict[str, Any]) -> Dict[str, str]:
                return {name: str(value) for name, value in fields.items()}
            if unwrapped_fields:
                diagnostics["unwrapped_bracketed_values"] = _as_text(unwrapped_fields)
            if quoted_fields:
                diagnostics["unwrapped_quoted_values"] = _as_text(quoted_fields)
            if placeholder_fields:
                diagnostics["placeholder_values"] = _as_text(placeholder_fields)
            if defaulted_fields:
                diagnostics["defaulted_sentinel_values"] = _as_text(defaulted_fields)
            if out_of_range_fields:
                diagnostics["out_of_range_values"] = _as_text(out_of_range_fields)
            if command_name_fields:
                diagnostics["command_name_values"] = {
                    name: str(value) for name, (value, _) in command_name_fields.items()}
            if word_fields:
                diagnostics["word_screen_values"] = {
                    name: str(value) for name, (value, _) in word_fields.items()}

        for field_name, field_info in type(cmd_parameters).model_fields.items():
                if field_name in refused_fields:
                    continue
                field_value = getattr(cmd_parameters, field_name, None)

                if field_value not in [NOT_FOUND, None, INVALID_INT_VALUE, INVALID_FLOAT_VALUE]:
                        annotation = field_info.annotation

                        # Build list of candidate concrete types (exclude NoneType from Union)
                        candidate_types: List[Type[Any]] = []
                        if is_union(annotation):
                            for t in get_args(annotation):
                                if t is not type(None):  # noqa: E721
                                    candidate_types.append(t)  # type: ignore[arg-type]
                        else:
                            candidate_types = [annotation]  # type: ignore[list-item]

                        def build_type_suggestion() -> List[str]:
                            examples = getattr(field_info, "examples", []) or []
                            example = examples[0] if examples else None
                            # Enum and Literal suggestions list valid values
                            enum_types = [t for t in candidate_types if isinstance(t, type) and issubclass(t, Enum)]
                            literal_values = [v for t in candidate_types if get_origin(t) is Literal for v in get_args(t)]
                            if enum_types or literal_values:
                                opts = [f"'{opt.value}'" for t in enum_types for opt in t] + [f"'{v}'" for v in literal_values]
                                return [f"Please provide a value matching the expected type/format. Valid values: {', '.join(opts)}"]
                            # List suggestions
                            def _is_list_type(tt):
                                try:
                                    return hasattr(tt, "__origin__") and tt.__origin__ in (list, List)
                                except Exception:
                                    return False
                            list_types = [t for t in candidate_types if _is_list_type(t)]
                            if list_types:
                                inner_args = get_args(list_types[0])
                                inner = inner_args[0] if inner_args else str
                                inner_name = inner.__name__ if isinstance(inner, type) else str(inner)
                                hint = (
                                    f"Please provide a list of {inner_name} values. Accepted formats: "
                                    f"JSON list (e.g., [\"a\", \"b\"]), Python list (e.g., ['a', 'b']), "
                                    f"or comma-separated (e.g., a,b)."
                                )
                                return [hint]
                            # Fallback: show expected type names (handles unions)
                            name_list: List[str] = []
                            for t in candidate_types:
                                if isinstance(t, type):
                                    name_list.append(t.__name__)
                                else:
                                    name_list.append(str(t))
                            base = f"Please provide a value matching the expected type/format: {' or '.join(name_list)}"
                            if example is not None:
                                base = f"{base} (e.g., {example})"
                            return [base]

                        valid_by_type = False
                        corrected_value: Optional[Any] = None
                        def _is_list_type(tt):
                            try:
                                return hasattr(tt, "__origin__") and tt.__origin__ in (list, List)
                            except Exception:
                                return False

                        def _parse_list_like_string(s: str) -> Optional[list]:
                                if not isinstance(s, str):
                                    return None
                                text = s.strip()
                                if text.startswith("[") and text.endswith("]"):
                                        with suppress(Exception):
                                                parsed = json.loads(text)
                                                if isinstance(parsed, list):
                                                    return parsed
                                # Try Python literal list
                                with suppress(Exception):
                                        parsed = ast.literal_eval(text)
                                        if isinstance(parsed, list):
                                            return parsed
                                # Comma-separated values
                                if "," in text:
                                    parts = [p.strip() for p in text.split(",")]
                                    cleaned = [
                                        (p[1:-1] if len(p) >= 2 and ((p[0] == p[-1] == '"') or (p[0] == p[-1] == "'")) else p)
                                        for p in parts
                                    ]
                                    return cleaned
                                # Single value - treat as a list with one element
                                if text:
                                    # Remove quotes if present
                                    if len(text) >= 2 and ((text[0] == text[-1] == '"') or (text[0] == text[-1] == "'")):
                                        return [text[1:-1]]
                                    return [text]
                                return None

                        def _coerce_scalar(expected_type: Type[Any], val: Any) -> Tuple[bool, Optional[Any]]:
                                # str
                                if expected_type is str:
                                    return True, str(val)
                                # bool
                                if expected_type is bool:
                                    if isinstance(val, bool):
                                        return True, val
                                    elif isinstance(val, str):
                                        lower_val = val.lower().strip()
                                        if lower_val in ('true', 'false'):
                                            return True, lower_val == 'true'
                                        # Also handle string representations of integers
                                        elif lower_val in ('0', '1'):
                                            return True, lower_val == '1'
                                    elif isinstance(val, int):
                                        return True, bool(val)
                                    return False, None
                                # int
                                if expected_type is int:
                                    if isinstance(val, bool):
                                        return False, None
                                    if isinstance(val, int):
                                        return True, val
                                    if isinstance(val, str):
                                        with suppress(Exception):
                                            return True, int(val.strip())
                                    return False, None
                                # float
                                if expected_type is float:
                                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                                        return True, float(val)
                                    if isinstance(val, str):
                                        with suppress(Exception):
                                            return True, float(val.strip())
                                    return False, None
                                # Enum
                                if isinstance(expected_type, type) and issubclass(expected_type, Enum):
                                    ok, enum_val = _try_coerce_enum(expected_type, val)
                                    return (ok, enum_val if ok else None)
                                # Pydantic BaseModel: construct from dict
                                if isinstance(expected_type, type) and issubclass(expected_type, BaseModel):
                                    if isinstance(val, expected_type):
                                        return True, val
                                    if isinstance(val, dict):
                                        with suppress(Exception):
                                            return True, expected_type(**val)
                                    return False, None
                                # list[T] inner types like dict[str, Any] (not valid for isinstance)
                                if get_origin(expected_type) is dict:
                                    if isinstance(val, dict):
                                        return True, val
                                    return False, None
                                # Unknown: accept if already instance
                                return (True, val) if isinstance(val, expected_type) else (False, None)

                        def _try_coerce_list(list_type: Any, value: Any) -> Tuple[bool, Optional[list]]:
                            inner_args = get_args(list_type)
                            inner_type = inner_args[0] if inner_args else str
                            raw_list: Optional[list] = None
                            if isinstance(value, list):
                                raw_list = value
                            elif isinstance(value, str):
                                raw_list = _parse_list_like_string(value)
                            if raw_list is None:
                                return False, None
                            coerced_list = []
                            for item in raw_list:
                                ok, coerced = _coerce_scalar(inner_type, item)
                                if not ok:
                                    return False, None
                                coerced_list.append(coerced)
                            return True, coerced_list

                        def _try_coerce_enum(enum_cls: Type[Enum], val: Any) -> Tuple[bool, Optional[Enum]]:
                            # the shared rule (``rules.enum_member``): a member's value or name by its key
                            member = enum_member(enum_cls, val)
                            return (True, member) if member is not None else (False, None)

                        def _try_coerce_literal(literal_type: Any, val: Any) -> Tuple[bool, Optional[str]]:
                            # A member as written, else the member the shared rule finds (case and whitespace ignored)
                            members = get_args(literal_type)
                            if val in members:
                                return True, val
                            if isinstance(val, str) and (allowed := literal_values(literal_type)):
                                if member := allowed_member(allowed, val):
                                    return True, member
                            return False, None

                        for t in candidate_types:
                            # list[...] and typing.List[...] support
                            if _is_list_type(t):
                                ok, coerced_list = _try_coerce_list(t, field_value)
                                if ok:
                                    corrected_value = coerced_list
                                    valid_by_type = True
                                    break
                            # str, bool, int, float - use _coerce_scalar for consistency
                            if t in (str, bool, int, float):
                                ok, coerced = _coerce_scalar(t, field_value)
                                if ok:
                                    corrected_value = coerced
                                    valid_by_type = True
                                    break                            # Enum
                            if isinstance(t, type) and issubclass(t, Enum):
                                ok, enum_val = _try_coerce_enum(t, field_value)
                                if ok:
                                    corrected_value = enum_val
                                    valid_by_type = True
                                    break
                            # Literal (a choice of text values): a member, as an enum's value
                            if get_origin(t) is Literal:
                                ok, literal_val = _try_coerce_literal(t, field_value)
                                if ok:
                                    corrected_value = literal_val
                                    valid_by_type = True
                                    break

                        # A declared ``Field(pattern=...)`` is checked once, by the one driver of the Input's checks
                        # (``parameters.validate``), after the guard has widened a marked id (bd fix-ftdl.6.4).
                        if valid_by_type:
                            if corrected_value is not None:
                                set_field_unvalidated(cmd_parameters, field_name, corrected_value)
                        else:
                            invalid_fields.append(f"{field_name} '{field_value}'")
                            all_suggestions[field_name] = build_type_suggestion()
                            is_valid = False

                is_optional = False
                attribute_type = field_info.annotation
                if is_union(attribute_type):
                    union_elements = get_args(attribute_type)
                    if type(None) in union_elements:
                        is_optional = True

                is_required=True
                if is_optional:
                        is_required=False

                # Check if this is a list field
                is_list_field = False
                check_type = field_info.annotation
                check_origin = get_origin(check_type)
                if is_union(check_type):
                    check_args = get_args(check_type)
                    non_none = [t for t in check_args if t is not type(None)]
                    if non_none:
                        check_type = non_none[0]
                        check_origin = get_origin(check_type)
                if check_origin in (list, List):
                    is_list_field = True

                # Only add to missing fields if it's required AND has no value
                # For list fields, empty list [] is considered missing
                if is_required:
                    is_missing = False
                    if is_list_field:
                        # For list fields, treat empty list as missing
                        if field_value in [NOT_FOUND, None] or (isinstance(field_value, list) and len(field_value) == 0):
                            is_missing = True
                    else:
                        # For non-list fields, use standard sentinel values
                        if field_value in [NOT_FOUND, None, INVALID_INT_VALUE, INVALID_FLOAT_VALUE]:
                            is_missing = True

                    if is_missing:
                        missing_fields.append(field_name)
                        is_valid = False

        # One validation step for every command (3.4, The argument path): the options' checks (the one strict check of
        # the marked fields, the duplicate rule among them), then the Input's field checks (its declared patterns) and
        # validators. A command's checks are its option fields (2.46).
        command = self.checked_command(app_workflow, subject_command_name, type(cmd_parameters))
        # The guard runs on every value given, also when another one is missing or refused, so one question names
        # every missing or refused argument (the ones already open are left out of it).
        open_now = set(missing_fields) | {field.split(" '")[0].strip() for field in invalid_fields}
        guarded = command if not open_now else dataclass_replace(
            command, params=tuple(p for p in command.params if p.name not in open_now))
        if isinstance(context, dict) and context.get("by_code"):
            # Values code wrote into the step (``by_code``: a part bound to an execution command, whose values were
            # settled at the gate, drafted and checked there or given by the user)
            # are not judged again by a model: no classifier verdict (``classifier_confirms``, ``classifier_decides``:
            # no ``check_verdicts`` call) and a ``classifier_decides`` value is not reset to its default. The guards
            # that read the values themselves, the type and pattern checks and the validators (with their rewrites)
            # run as on any typed call.
            guarded = dataclass_replace(guarded, params=tuple(
                dataclass_replace(p, verify=False, alone=False) for p in guarded.params))
        rules = None
        if guarded.params:
            guard_refusal = self._check_option_arguments(guarded, cmd_parameters, diagnostics, verdicts,
                                                          app_workflow)
            from fastworkflow.parameters.check import validators_first

            if guard_refusal is not None and not open_now and validators_first(getattr(guard_refusal, "gap", None)):
                # validators first on a tie (bd fix-qjne.38): the duplicate rule refused; when the validators refuse the
                # same values too, theirs is the refusal reported (below, as any validator refusal); else the guard's
                tied = self._check_input_rules(command, cmd_parameters, app_workflow, command_text)
                if tied.message is not None and not tied.raised:
                    rules, guard_refusal = tied, None
            if diagnostics is not None:
                # the classifier check's choices withheld because this turn refused them (bd fix-9a84)
                diagnostics.pop("fields_check_withheld", None)
                if self.check_withheld:
                    diagnostics["fields_check_withheld"] = dict(self.check_withheld)
                # the guard's own text (the retry's note reads it); a refusal of an earlier attempt is not this one's
                diagnostics.pop("argument_refusal", None)
                # the optional fields the duplicate rule left not given (names only; the notes say why)
                diagnostics.pop("argument_left_empty", None)
                if self.left_empty:
                    diagnostics["argument_left_empty"] = sorted(self.left_empty)
                if guard_refusal is not None:
                    diagnostics["argument_refusal"] = str(guard_refusal)
            if guard_refusal is not None:
                if not self._name_refused_argument(guard_refusal, cmd_parameters, missing_fields, invalid_fields,
                                                   refusal_messages, audience or ask.audience_of(context)):
                    return (False, str(guard_refusal), {}, [])   # names no input: not a question (``argument_refusal``)
                is_valid = False
                gap = guard_refusal.gap
                if gap.state != "missing":
                    self._note_refused(gap.name, getattr(cmd_parameters, gap.name, None), ask.refused_clause(gap))
        # A declared pattern, after the guard has widened a marked id: the one rule (``rules.pattern_refusal``, which
        # the validators' driver applies too), here for every value not already open, so one question names them all.
        open_now = (set(missing_fields) | {field.split(" '")[0].strip() for field in invalid_fields}
                    | set(rules.fields if rules is not None else ()))
        for name, info in type(cmd_parameters).model_fields.items():
            value = getattr(cmd_parameters, name, None)
            if name not in open_now and value != NOT_FOUND and (mismatch := pattern_refusal(name, info, value)):
                invalid_fields.append(f"{name} '{value}'")
                refusal_messages.append(mismatch)
                self._note_refused(name, value, mismatch)
                is_valid = False
        # The Input's validators (the former hook: after the option checks). A refusal with a field asks for that
        # field again with its message; one without, or a call error, answers the call.
        if is_valid or rules is not None:
            if rules is None:
                rules = self._check_input_rules(command, cmd_parameters, app_workflow, command_text)
            if diagnostics is not None:
                # `ran` says whether the Input declares a validator (False is the honest fact for a command with none).
                # `changed_fields`: the fields the validators wrote back (the slot-binding record reads it as the
                # `validation_hook` binding, fix-3rsq.one-hook); `refused_fields`: the fields a Refused named.
                diagnostics["validation_hook"] = {
                    "ran": rules.ran,
                    "is_valid": rules.message is None,
                    "message": rules.message,
                    "changed_fields": list(rules.changed),
                    "refused_fields": list(rules.fields),
                }
                if rules.raised:
                    diagnostics["validation_hook"]["raised"] = rules.raised
            if rules.message is not None:
                if rules.raised:
                    logger.critical(rules.message)
                if not rules.fields or rules.raised:
                    return (False, rules.message, {}, [])
                is_valid = False
                for name in rules.fields:
                    if name not in type(cmd_parameters).model_fields:
                        raise ValueError(
                            f"{subject_command_name}: fastworkflow.Refused names {name!r}, which is not a field "
                            f"of its Input (fields: {', '.join(type(cmd_parameters).model_fields)})")
                    invalid_fields.append(f"{name} '{getattr(cmd_parameters, name, None)}'")
                    self._note_refused(name, getattr(cmd_parameters, name, None), rules.message)
                refusal_messages.append(rules.message)

        if is_valid:
            return (True, "All required parameters are valid.", {}, [])

        if diagnostics is not None:
            diagnostics["missing_fields"] = list(missing_fields)
            diagnostics["invalid_fields"] = [
                field.split(" '")[0].strip() for field in invalid_fields
            ]

        available_from = {}
        for missing_field in missing_fields:
            is_available_from = None
            if hasattr(type(cmd_parameters).model_fields.get(missing_field), "json_schema_extra") and type(cmd_parameters).model_fields.get(missing_field).json_schema_extra:
                is_available_from = type(cmd_parameters).model_fields.get(missing_field).json_schema_extra.get("available_from")
            if is_available_from:
                available_from[missing_field] = is_available_from

        message = ask.word(
            form=ask.FORM_VALIDATION, command_name=subject_command_name,
            audience=audience or ask.audience_of(getattr(app_workflow, "context", None)),
            parts=ask.Parts(
                missing=missing_fields, invalid=invalid_fields, available_from=available_from,
                notes=[
                    *self.left_empty.values(),
                    *(placeholder_value_message(field, value) for field, value in placeholder_fields.items()),
                    *(wording for _, wording in command_name_fields.values()),
                    *(wording for _, wording in word_fields.values())],
                refusals=refusal_messages,
                range_notes=[out_of_range_value_message(field, value, out_of_range_problems[field])
                             for field, value in out_of_range_fields.items()],
                suggestions=all_suggestions)).text
        combined_fields = ask.open_names(missing_fields, invalid_fields)
        return (False, message, all_suggestions, combined_fields)


def extraction_signature(model_class: Type[BaseModel]) -> Type[dspy.Signature]:
    """The parameter extractor's signature for *model_class*, as ``extract_parameters`` builds it: each field's
    declaration sentences (``command_arguments.option_sentences``), and no field the classifier alone decides
    (``command_arguments.classifier_alone_fields``). It has no chain-of-thought field: the extractor's
    ``dspy.ChainOfThought`` adds it."""
    return InputForParamExtraction.create_signature_from_pydantic_model(
        model_class, command_arguments.option_sentences(model_class),
        command_arguments.classifier_alone_fields(model_class))
