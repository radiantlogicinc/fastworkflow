"""The parameter checks shared by both kinds of command: a command ``Input`` stated as ``Param`` records
(``StatedCommand``, built for an execution command by ``option_command`` and ``stated_input``), the load
checks of its fields' ``json_schema_extra`` keys and options, the guards and the validators run on extracted values
(``check_arguments``, ``check_input``, ``checked_arguments``), the gaps a refusal leaves (``argument_gaps``,
``refusal_gaps``), the classifier verdicts (``check_verdicts``) and the extraction model's field sentences
(``option_sentences``).

The rules of the options are documented on ``check_arguments``.
"""
from __future__ import annotations

import decimal
import difflib
import enum
import functools
import inspect
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import UnionType
from typing import Literal, Mapping, Union, get_args, get_origin

from fastworkflow.observability import tracing
from fastworkflow.parameters.field_options import (
    CLASSIFIER_CONFIRMS, CLASSIFIER_CONFIRMS_GIVEN, CLASSIFIER_DECIDES, COMMAND_TEXT_AFTER_COMMAND_NAME,
    COPIED_FROM_COMMAND_TEXT, EXAMPLES_BY, FROM_COMMAND_OUTPUT, OPTION_KEYS, RECORD_NAMED_IN_COMMAND_TEXT, UI)
from fastworkflow.parameters.parameter_clarification import Extraction
from fastworkflow.parameters.json_schema_internal import (
    JSON_SCHEMA_EXTRA_INTERNAL_KEYS as _JSON_SCHEMA_EXTRA_INTERNAL_KEYS,
)
from fastworkflow.parameters.workflow_vocabulary import (
    WorkflowVocabulary, load_workflow_vocabulary)
from fastworkflow.utils import python_utils
from fastworkflow.utils.logging import logger
from fastworkflow.parameters import check as one_guard  # the one guard module (bd fix-qoyz step 3)
from fastworkflow.parameters import ask  # the one question builder (bd fix-qoyz step 4)
from fastworkflow.parameters import rules  # the shared text helpers (bd fix-qoyz step 1)
from fastworkflow.utils.python_utils import is_union  # the one union test


#: A ``classifier_confirms`` check replaces the extracted argument only at or above this probability.
VERIFY_THRESHOLD = 0.65


#: The value a ``classifier_confirms`` check of a ``record_named_in_command_text`` parameter gives when the request names none.
NO_SUBJECT = "none"


#: A ``classifier_confirms`` check of a record-naming parameter chooses among at most this many of the request's subjects.
MAX_SUBJECT_OPTIONS = 8


#: Names a checked parameter may not take: ``reasoning`` is the field ``dspy.ChainOfThought`` adds to the extractor.
RESERVED_NAMES = frozenset({"reasoning"})


_NAME = r"[A-Za-z_][A-Za-z0-9_]*"


class CommandFormatError(ValueError):
    """A malformed command file or workflow settings file: its ``Signature``, an ``Input`` or ``Output`` field, or a
    setting."""


class CommandCallError(ValueError):
    """A command call whose arguments cannot be used (bad argument, failed guard, a validator that raised)."""


class CommandInputError(CommandCallError):
    """The arguments are refused: a field of the command's ``Input`` breaks its type or a field
    validator, a model validator of the ``Input`` raised ``fastworkflow.Refused``
    (its message), or a guard of
    ``check_arguments`` refused one of the arguments (missing, not a valid value, not
    written in the request). The message says what to fix; the review's check and the gate's value question
    read it.
    ``fields`` names the arguments a ``Refused(field=...)`` named: the question put to the user then asks for
    those arguments."""

    def __init__(self, message: str = "", fields=(), gap: "one_guard.Gap | None" = None):
        super().__init__(message)
        self.fields: tuple[str, ...] = tuple(fields)
        #: The refusal of ONE argument as data (``parameters.check.Gap``: name, state, code, why, value), when a guard
        #: or a rule of the roles refused it. Everything that needs the argument's name or the reason reads it from
        #: here, never from the message text.
        self.gap: "one_guard.Gap | None" = gap
        #: Every argument the call is missing or has refused (``Extraction``), when the raiser worked them out;
        #: ``check_arguments`` itself stops at the first one.
        self.gaps: "Extraction | None" = None
        #: The rule that refused (``parameters.check.Gap.code``) when a guard raised it, else empty. ``missing``
        #: says a required argument is simply not there: nothing the model produced was refused.
        self.code: str = ""
        #: The arguments as the guards held them when they refused (``check_arguments``), else empty.
        self.values: dict = {}
        #: The arguments a validator of the ``Input`` refused (``check_input``), by name: empty for a guard's refusal.
        #: The pipeline's one second fill reads it (``pipeline.Verdict.by_validator``).
        self.by_validator: tuple[str, ...] = ()
        #: The values that validator offers for an argument (``fastworkflow.Refused(suggestions=...)``):
        #: ``{name: (value, ...)}``, empty when none.
        self.suggestions: dict = {}
        #: The text that validator refused for each argument it named (``check_input``): ``{name: value}``, data for
        #: the question (``Extraction.refused``); empty when the raiser does not hold it.
        self.refused: dict = {}


#: The refusals of a free-text value that ``refusal_question`` asks for without quoting the value:
#: a template token or an invented name, a pronoun the request does not tie to one subject, a
#: word of the workflow's own vocabulary (a kind of record, a field name, a declared choice).
PLACEHOLDER_WHY = one_guard.PLACEHOLDER_WHY


PRONOUN_WHY = "is a pronoun the request does not tie to a single subject"


def _role_fits(request: str, value: str, p: "Param") -> bool:
    """Whether the request writes *p*'s role just before *value*: the input's name, as words, among
    the four words before the value's first occurrence in the request."""
    folded = rules.fold(request).lower()
    at = folded.find(rules.fold(value).lower())
    if at < 0:
        return False
    words = re.findall(r"[a-z0-9_]+", folded[:at].replace("_", " "))[-4:]
    role = p.name.lower().replace("_", " ")
    return re.search(rf"\b{re.escape(role)}s?\b", " ".join(words)) is not None


def _commands_workflow_root(path: str) -> str | None:
    """The workflow folder of a command file: the parent of the ``_commands`` folder it sits in."""
    for parent in Path(path).parents:
        if parent.name == "_commands":
            return str(parent.parent)
    return None


def _vocabulary_for(command: "StatedCommand") -> WorkflowVocabulary | None:
    """The vocabulary of the workflow the command belongs to (the stored file when fresh, else
    derived in memory); None when the command has no workflow folder or the derivation fails."""
    root = _commands_workflow_root(command.path) if command.path else None
    if root is None:
        return None
    try:
        return load_workflow_vocabulary(root)
    except Exception:  # noqa: BLE001 - the workflow's own code; the screens are skipped, not the call
        logger.warning(f"could not derive the vocabulary of {root}", exc_info=True)
        return None


def argument_gaps(command: StatedCommand, raw: dict, request: str, verdicts: dict | None = None,
                  workflow=None) -> Extraction:
    """Every required argument *raw* leaves missing or refused (``check_arguments`` stops at the first): the guards run
    again with each gap's parameter left out, until they pass or refuse something that names no argument. The values
    of the other arguments, as the guards checked them, are kept in ``values`` (the ones the request gave, not defaults).
    No model call.

    On a tie (``one_guard.validators_first``: the duplicate rule's refusal is the ONLY gap, every other value present)
    the ``Input``'s validators run on the same values (``check_input``, *workflow* in their context), and when they
    refuse, their refusal is the gap (``_validators_on_tie``). With any other gap they are not run: validators on
    incomplete values are not reliable, and the framework's wording stands."""
    return _gaps_and_checked(command, raw, request, verdicts, workflow)[0]


def checked_around_gaps(command: StatedCommand, raw: dict, request: str,
                        verdicts: dict | None = None) -> tuple[dict, list[str]]:
    """``(args, notes)`` of the guards run with every gap's parameter left out (``argument_gaps``' last run): what the
    guards correct in the arguments they do not refuse (a sure verdict, a widened id, the request's spelling, a
    member's declared spelling), so a refusal of one argument does not drop the corrections of the others. Empty
    when a refusal names no argument. No model call."""
    checked = _gaps_and_checked(command, raw, request, verdicts)[1]
    return (dict(checked.values), list(checked.notes)) if checked is not None else ({}, [])


def _gaps_and_checked(command: StatedCommand, raw: dict, request: str, verdicts: dict | None,
                      workflow=None):
    """``(Extraction, Checked)``: the gaps of ``argument_gaps``, and the guards' result once they pass with the gaps
    left out (None when they stop at a refusal that names no argument)."""
    missing: list[str] = []
    invalid: list[tuple[str, str]] = []
    screened: list[tuple[str, str]] = []
    refused: dict = {}      # the text each refused argument held (the guard's ``Gap.value``)
    work = command
    args: dict = {}
    passed = None
    tie = None        # the values the duplicate rule refused, when its refusal was the first gap
    while True:
        checked = one_guard.check_stated(work, raw, request, verdicts)
        stop = checked.stop
        if stop is None:
            args = checked.values
            passed = checked
            break
        if stop.call:     # the check finds no such argument in the request at all: it names no argument to ask for
            break
        if not missing and not invalid and one_guard.validators_first(stop):
            tie = dict(checked.values)
        (missing.append(stop.name) if stop.state == one_guard.MISSING else invalid.append((stop.name, stop.why)))
        if stop.screened:
            screened.append((stop.name, stop.screened))
        if stop.state != one_guard.MISSING and stop.value not in (None, ""):
            refused[stop.name] = stop.value
        work = replace(work, params=tuple(p for p in work.params if p.name != stop.name))
    # the duplicate rule's notes: a field it left not given is not a value the checks stand behind
    left_empty = ask.left_empty_lines(checked.notes)
    kept = {name: value for name, value in args.items() if not _empty(raw.get(name)) and name not in missing
            and name not in {n for n, _ in invalid} and name not in left_empty}
    # every refusal here is a guard's: the refused text is data, and the reason is also given in a person's words
    gaps = Extraction(missing=tuple(missing), invalid=tuple(invalid), values=kept, screened=tuple(screened),
                      left_empty=tuple(left_empty.values()), refused=refused,
                      in_words=ask.guard_reasons(command, refused, dict(invalid)))
    if tie is not None and passed is not None and len(gaps.names) == 1:
        gaps = _validators_on_tie(command, gaps, tie, raw, request, workflow, left_empty)
    return gaps, passed


def _validators_on_tie(command: StatedCommand, gaps: Extraction, tie: dict, raw: dict, request: str,
                       workflow, left_empty: dict) -> Extraction:
    """*gaps* (the duplicate rule's refusal alone) on a tie: the ``Input``'s validators run on *tie* (the values the
    rule refused, the duplicated value still in both fields), as ``checked_arguments`` runs them (bd fix-qjne.38). A
    refusal that names arguments is the gap: those arguments are refused with the validator's message (``invalid``,
    with the message as ``reason``, which the question and the review line show) and the other values are kept as the
    guards held them; the validators' rewrites are never kept. A refusal that names no argument is what a call-level
    refusal is here (``stop.call``): nothing to ask and no value kept, and the run reports it. When they pass, or a
    validator raises, *gaps* stands."""
    if command.input_model is None:
        return gaps
    try:
        check_input(command, tie, request, workflow)
    except CommandInputError as theirs:
        params = {p.name for p in command.params}
        fields = tuple(name for name in dict.fromkeys(theirs.fields) if name in params)
        if not fields:
            return Extraction(left_empty=gaps.left_empty)
        message = getattr(theirs, "refusal", None) or str(theirs)
        values = {name: value for name, value in tie.items() if not _empty(raw.get(name)) and name not in fields
                  and name not in left_empty}
        return Extraction(invalid=tuple((name, message) for name in fields), values=values, reason=message,
                          left_empty=gaps.left_empty,
                          suggestions={name: tuple(theirs.suggestions[name]) for name in fields
                                       if theirs.suggestions.get(name)},
                          refused={name: tie[name] for name in fields if not _empty(tie.get(name))})
    except CommandCallError:   # a validator that raised is no refusal: the duplicate rule's stands
        pass
    return gaps


def refusal_gaps(command: StatedCommand, refusal: CommandInputError) -> Extraction:
    """The gaps a refusal stands for: its own ``gaps`` when the raiser worked them out, else the one argument it names
    (a hook's ``Refused(field=...)`` names invalid ones)."""
    if refusal.gaps is not None:
        return refusal.gaps
    if refusal.fields:
        why = getattr(refusal, "refusal", None) or str(refusal)
        return Extraction(invalid=tuple((name, why) for name in dict.fromkeys(refusal.fields)), reason=why,
                          suggestions={name: tuple(values) for name, values in refusal.suggestions.items()
                                       if name in refusal.fields and values},
                          refused={name: text for name, text in refusal.refused.items() if name in refusal.fields})
    gap = refusal.gap
    if gap is None or gap.name not in {p.name for p in command.params}:
        return Extraction()
    if gap.state == one_guard.MISSING:
        return Extraction(missing=(gap.name,), screened=((gap.name, gap.screened),) if gap.screened else ())
    refused = {gap.name: gap.value} if gap.value not in (None, "") else {}
    return Extraction(invalid=((gap.name, gap.why),), refused=refused,
                      in_words=ask.guard_reasons(command, refused, {gap.name: gap.why}))


@dataclass(frozen=True)
class Param:
    name: str
    type: str  # "str" | "bool" | "int" | "float" | "list[str]" | "enum"
    values: tuple[str, ...] = ()
    #: A list[str] default is a tuple (a Param is hashable); the others are the value.
    default: object = None
    required: bool = False
    desc: str = ""
    verify: bool = False
    #: ``classifier_decides`` (a bool): the classifier alone decides the field from the request; the typed
    #: call and the parameter extractor never fill it, and it keeps its default when the classifier is
    #: not sure or there is no JEV_API_KEY (also sets ``verify``, internally).
    alone: bool = False
    #: A classifier_confirms check's {value: meaning} (an enum), in the order of ``values``.
    means: tuple[tuple[str, str], ...] = ()
    #: ``copied_from_command_text`` (True) or ``record_named_in_command_text`` (which also sets ``subject``).
    in_request: bool = False
    subject: bool = False
    #: ``ignore`` words of the check option (a str): words removed from either end of the value before the check.
    ignore: tuple[str, ...] = ()

    def type_text(self) -> str:
        return "|".join(self.values) if self.type == "enum" else self.type


@dataclass(frozen=True)
class StatedCommand:
    """A command ``Input`` stated as ``Param`` records, for the shared checks (``check_arguments``,
    ``check_verdicts``) and the parameter clarification loop (``option_command``, ``stated_input``)."""

    name: str
    description: str
    params: tuple[Param, ...]
    path: str = field(default="", compare=False)
    #: The workflow's identifier patterns (``workflow_agent.identifier_patterns``), set at load.
    identifiers: tuple = field(default=(), compare=False)
    #: The command's pydantic ``Input``: the values are screened through it.
    input_model: type | None = field(default=None, compare=False)

    def param(self, name: str) -> Param | None:
        return next((p for p in self.params if p.name == name), None)

    def signature_text(self) -> str:
        """``name(p: type = default, ...)`` with the description and parameter docs."""
        parts = []
        for p in self.params:
            s = f"{p.name}: {p.type_text()}"
            if not p.required:
                s += f" = {json.dumps(_json_value(p))}"
            parts.append(s)
        lines = [f"{self.name}({', '.join(parts)})", f"  {self.description}"]
        lines += [f"  - {p.name}: {p.desc}" for p in self.params]
        return "\n".join(lines)


def _check_keys(block: dict, allowed: set[str], what: str, where: str) -> None:
    unknown = sorted(set(block) - allowed)
    if unknown:
        raise CommandFormatError(f"{where}: {what} has unknown key(s) {', '.join(unknown)}")


#: The keys a command's ``Input`` field may set in ``json_schema_extra``: the author options
#: (``field_options.OPTION_KEYS``), and ``available_from``, which the resolver writes (a hand-written one is a
#: load error there, ``resolve_field_sources``).
INPUT_FIELD_KEYS = frozenset(OPTION_KEYS) | {"available_from"}


#: The retired spellings (spec 2.0): using one is a load error that names the option replacing it.
RETIRED_OPTIONS = ("in_request", "verify", "positional", "from", "subject", "means", "strip")


#: Keys of ``json_schema_extra`` removed from every ``Input`` and ``Output`` field of either kind of command (bd fix-qjne.3):
#: the allowed values are the type (``Literal``), nothing read ``used_by``, and a pattern is ``Field(pattern=...)``.
REMOVED_FIELD_KEYS = ("enum", "used_by", "pattern")


#: The options a ``Param`` carries (the check options of spec 2.1 to 2.4), read by ``option_params``.
CHECK_OPTIONS = (CLASSIFIER_CONFIRMS, CLASSIFIER_DECIDES, COPIED_FROM_COMMAND_TEXT, RECORD_NAMED_IN_COMMAND_TEXT)


_CHECK_KEYS_INTERNAL = frozenset(_JSON_SCHEMA_EXTRA_INTERNAL_KEYS)


def _shown(value) -> str:
    """A value as an author writes it: True or False, JSON for text, lists and dicts."""
    if isinstance(value, bool):
        return "True" if value else "False"
    return json.dumps(value)


def _option_text(key: str, arg) -> str:
    """``"key": arg`` as an author writes it in ``json_schema_extra``."""
    return f'"{key}": {_shown(arg)}'


def _retired_replacement(key: str, value) -> str:
    """The option that replaces a retired spelling, as an author writes it (spec 2.0)."""
    if key == "in_request":
        if value == "subject":
            return _option_text(RECORD_NAMED_IN_COMMAND_TEXT, True)
        if isinstance(value, dict):
            name = RECORD_NAMED_IN_COMMAND_TEXT if value.get("subject") is True else COPIED_FROM_COMMAND_TEXT
            return _option_text(name, {"ignore": value["ignore"]} if "ignore" in value else True)
        if value is True:
            return _option_text(COPIED_FROM_COMMAND_TEXT, True)
        return "leave the key out"
    if key == "verify":
        if value == "alone":
            return _option_text(CLASSIFIER_DECIDES, True)
        if isinstance(value, dict):
            return _option_text(CLASSIFIER_CONFIRMS, {"meanings": value})
        if value is True:
            return _option_text(CLASSIFIER_CONFIRMS, True)
        return "leave the key out"
    if key == "positional":
        return _option_text(COMMAND_TEXT_AFTER_COMMAND_NAME, True)
    if key == "from":
        return _option_text(FROM_COMMAND_OUTPUT, value)
    if key == "subject":
        return _option_text(RECORD_NAMED_IN_COMMAND_TEXT, True)
    if key == "means":
        return _option_text(CLASSIFIER_CONFIRMS, {"meanings": value})
    return _option_text(COPIED_FROM_COMMAND_TEXT, {"ignore": value})   # strip


def _removed_key_advice(key: str, value) -> str:
    """What to write instead of a removed field key of ``REMOVED_FIELD_KEYS``."""
    if key == "used_by":
        return "delete it (nothing reads it)"
    if key == "pattern":
        return f"write Field(pattern={_shown(value)})"
    if isinstance(value, (list, tuple)) and value and all(isinstance(v, str) for v in value):
        return f"write the field's type as Literal[{', '.join(_shown(v) for v in value)}]"
    return "write the field's type as Literal[...]"


def check_removed_field_keys(where: str, name: str, extra) -> None:
    """The load error of a key of ``REMOVED_FIELD_KEYS`` among a field's ``json_schema_extra`` *extra*."""
    for key in REMOVED_FIELD_KEYS:
        if key in extra:
            raise _field_error(where, name, f"{key}: {_shown(extra[key])} is removed: {_removed_key_advice(key, extra[key])}")


def _retired_option_error(where: str, name: str, extra) -> None:
    """The load error of a retired spelling among a field's ``json_schema_extra`` *extra*, naming its replacement."""
    check_removed_field_keys(where, name, extra)
    if "db_lookup" in extra:
        from fastworkflow.parameters.signatures import _RETIRED_DB_LOOKUP

        raise _field_error(where, name, _RETIRED_DB_LOOKUP)
    for key in RETIRED_OPTIONS:
        if key in extra:
            value = extra[key]
            replacement = _retired_replacement(key, value)
            advice = replacement if replacement == "leave the key out" else f"write {replacement}"
            raise CommandFormatError(f"{where}: field {name!r}: {key}: {_shown(value)} is removed: {advice}")


def _field_error(where: str, name: str, message: str) -> CommandFormatError:
    return CommandFormatError(f"{where}: field {name!r}: {message}")


def _closest(word: str, options) -> str | None:
    """The option *word* most resembles, or None (difflib)."""
    matches = difflib.get_close_matches(str(word), list(options), n=1, cutoff=0.6)
    return matches[0] if matches else None


#: JSON Schema annotation keywords an execution command's ``Input`` field, any ``Output`` field and a facts field may
#: carry in ``json_schema_extra`` (``check_field_keys``).
#: Never read as the misspelling of an option key (``examples`` resembles ``examples_by``).
_SCHEMA_ANNOTATION_KEYS = frozenset({"title", "description", "default", "examples", "deprecated", "readOnly",
                                     "writeOnly", "format"})


#: The option key an ``Output`` field of either kind of command may set (display hints for a client). The resolver's
#: own keys (``from_command_output``, ``available_from``) have their own load errors there (``resolve_signature_field_sources``).
OUTPUT_FIELD_OPTION_KEYS = (UI,)


def _valid_keys_text(options, *, annotations: bool) -> str:
    text = ", ".join(options)
    return f"{text}, and the JSON Schema annotations {', '.join(sorted(_SCHEMA_ANNOTATION_KEYS))}" if annotations else text


def check_field_keys(name: str, extra, where: str) -> None:
    """The keys of one ``Input`` field's ``json_schema_extra`` (spec 2.0), one rule stated here (bd fix-ftdl.8.22,
    fix-ftdl.9.4): a retired spelling and an unknown key fail the load. Besides the option keys, an ``Input`` takes
    the JSON Schema annotation keywords (``_SCHEMA_ANNOTATION_KEYS``), because the parameter-example generator reads
    ``description`` and ``examples`` there (``utils/generate_param_examples.py``, a fallback to
    ``Field(examples=...)``). The message names the key, the closest option when one is close, and the valid keys."""
    _retired_option_error(where, name, extra)
    for key in extra:
        if key in INPUT_FIELD_KEYS or key in _CHECK_KEYS_INTERNAL:
            continue
        if key in _SCHEMA_ANNOTATION_KEYS:
            continue
        close = _closest(key, OPTION_KEYS)
        valid = f"its options are {_valid_keys_text(OPTION_KEYS, annotations=True)}"
        hint = f"did you mean {close!r}? ({valid})" if close else valid
        raise _field_error(where, name, f"unknown option {key!r}; {hint}")


def _not_a_dict(where: str, name: str) -> CommandFormatError:
    """The load error of a field whose ``json_schema_extra`` is not a dict (a function is never read by the checks)."""
    return _field_error(where, name, "json_schema_extra must be a dict of the field's options; a function or another "
                                     "value is not read, so none of its keys would be checked")


def check_output_field_keys(name: str, extra, where: str) -> None:
    """The keys of one ``Output`` field's ``json_schema_extra``, on either kind of command (bd fix-ftdl.8.22): a removed
    or retired spelling names its replacement, an ``Input`` option says it is one, and any other key that is not ``ui``
    or a JSON Schema annotation fails the load. ``from_command_output`` and ``available_from`` are left to their own
    messages (``resolve_signature_field_sources``)."""
    _retired_option_error(where, name, extra)
    for key in extra:
        if key in (*OUTPUT_FIELD_OPTION_KEYS, FROM_COMMAND_OUTPUT, "available_from") or key in _SCHEMA_ANNOTATION_KEYS:
            continue
        valid = f"an Output field takes {_valid_keys_text(OUTPUT_FIELD_OPTION_KEYS, annotations=True)}"
        if key in OPTION_KEYS:
            raise _field_error(where, name, f"{key} is an option of an Input field; {valid}")
        close = _closest(key, OUTPUT_FIELD_OPTION_KEYS)
        hint = f"did you mean {close!r}? ({valid})" if close else valid
        raise _field_error(where, name, f"unknown option {key!r}; {hint}")


def _parse_param(name: str, spec, where: str) -> Param:
    if name in RESERVED_NAMES:
        raise CommandFormatError(
            f"{where}: field {name!r} is reserved for the framework's extraction model "
            f"({', '.join(sorted(RESERVED_NAMES))}); rename the field")
    if not re.fullmatch(_NAME, name):
        raise CommandFormatError(f"{where}: bad parameter name {name!r}")
    if not isinstance(spec, dict):
        raise CommandFormatError(f"{where}: parameter {name!r} must be a block with a type")
    _check_keys(spec, {"type", "default", "desc", "verify", "in_request", "ignore", "optional"},
                f"parameter {name!r}", where)
    type_text = spec.get("type")
    if not isinstance(type_text, str):
        raise CommandFormatError(f"{where}: parameter {name!r} needs a type")
    values: tuple[str, ...] = ()
    m = re.fullmatch(r"enum\[(.*)\]", type_text.strip())
    if m:
        values = tuple(v.strip() for v in m.group(1).split(","))
        if not values or any(not re.fullmatch(r"[\w-]+", v) for v in values) or len(set(values)) != len(values):
            raise CommandFormatError(f"{where}: parameter {name!r} has a bad enum {type_text!r}")
        kind = "enum"
    elif type_text.strip() in ("str", "bool", "int", "float", "list[str]"):
        kind = type_text.strip()
    else:
        raise CommandFormatError(f"{where}: parameter {name!r} has unknown type {type_text!r} "
                               "(str, bool, int, float, list[str] or enum[...])")
    desc = spec.get("desc", "")
    if not isinstance(desc, str):
        raise CommandFormatError(f"{where}: parameter {name!r} desc must be text")
    raw_default = spec.get("default")
    if isinstance(raw_default, dict):
        raise CommandFormatError(f"{where}: parameter {name!r} default must be a value")
    required = raw_default is None and kind != "bool" and spec.get("optional") is not True
    default: object = None
    if kind == "bool":
        if raw_default not in (None, "true", "false"):
            raise CommandFormatError(f"{where}: bool parameter {name!r} default must be true or false")
        default = raw_default == "true"
    elif raw_default is not None:
        if kind == "int":
            if not re.fullmatch(r"-?\d+", raw_default):
                raise CommandFormatError(f"{where}: parameter {name!r} default {raw_default!r} is not an int")
            default = int(raw_default)
        elif kind == "float":
            default = _float_text(raw_default)
            if default is None:
                raise CommandFormatError(f"{where}: parameter {name!r} default {raw_default!r} is not a number")
        elif kind == "list[str]":
            default = _list_text(raw_default)
            if default is None:
                raise CommandFormatError(f"{where}: parameter {name!r} default {raw_default!r} is not a list of text")
        elif kind == "enum":
            if raw_default not in values:
                raise CommandFormatError(f"{where}: parameter {name!r} default {raw_default!r} is not one of its values")
            default = raw_default
        else:
            default = raw_default
    # copied_from_command_text (a str, an int or a list[str]) or record_named_in_command_text (a str): the spec's in_request
    in_request_text = spec.get("in_request", "false")
    subject = in_request_text == "subject"
    copy_option = RECORD_NAMED_IN_COMMAND_TEXT if subject else COPIED_FROM_COMMAND_TEXT
    if subject:
        if kind != "str":
            raise option_error(where, RECORD_NAMED_IN_COMMAND_TEXT, name, kind, "a str")
    elif in_request_text not in ("true", "false"):
        raise CommandFormatError(f"{where}: parameter {name!r} has a bad copy option")
    in_request = subject or in_request_text == "true"
    ignore: tuple[str, ...] = ()
    if "ignore" in spec:
        if kind != "str":
            raise option_error(where, f"{copy_option} ignore", name, kind, "a str")
        ignore = tuple(spec["ignore"])
    if in_request and not subject and kind not in ("str", "int", "list[str]"):
        raise option_error(where, COPIED_FROM_COMMAND_TEXT, name, kind, "a str, an int or a list[str]")
    # classifier_confirms: True (a bool, an enum, or a record-named str) or a {value: meaning} dict on an enum;
    # classifier_decides (a bool)
    verify_spec = spec.get("verify", "false")
    means: tuple[tuple[str, str], ...] = ()
    alone = False
    if isinstance(verify_spec, dict):
        block = verify_spec
        if kind != "enum":
            raise option_error(where, f"{CLASSIFIER_CONFIRMS} (a dict of meanings)", name, kind, "an enum")
        if not block:
            raise CommandFormatError(f"{where}: field {name!r}: {CLASSIFIER_CONFIRMS} meanings must be a "
                                             "dict of its enum values' meanings")
        for key, text in block.items():
            if key not in values or not isinstance(text, str):
                raise CommandFormatError(f"{where}: field {name!r}: {CLASSIFIER_CONFIRMS} meanings: {key!r} is "
                                                 "not a value of it, or not text")
        means = tuple((v, block[v]) for v in values if v in block)
        verify = True
    elif verify_spec == "alone":
        if kind != "bool":
            raise option_error(where, CLASSIFIER_DECIDES, name, kind, "a bool")
        verify = alone = True
    else:
        verify = _flag({"verify": verify_spec}, "verify", name, where)
        if verify and kind not in ("bool", "enum") and not subject:
            raise option_error(where, CLASSIFIER_CONFIRMS, name, kind,
                               f"a bool, an enum or a str with {RECORD_NAMED_IN_COMMAND_TEXT}")
    return Param(name=name, type=kind, values=values, default=default, required=required,
                 desc=desc, verify=verify, alone=alone, means=means, in_request=in_request,
                 subject=subject, ignore=ignore)


def option_error(where: str, option: str, name: str, kind: str, takes: str) -> CommandFormatError:
    """The load error of a check option on a field of a type it does not apply to (design 2.46)."""
    return CommandFormatError(f"{where}: option {option} does not apply to field {name!r} of type "
                                      f"{kind} (it takes {takes})")


def _float_text(text) -> float | None:
    """*text* as a finite float, or None."""
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _list_text(value) -> tuple[str, ...] | None:
    """A list[str] default: a list, or the list written as JSON text; a tuple of its text, or None."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        return None
    return tuple(value)


def _flag(spec: dict, key: str, name: str, where: str) -> bool:
    value = spec.get(key, "false")
    if value not in ("true", "false"):
        raise CommandFormatError(f"{where}: parameter {name!r} {key} must be true or false")
    return value == "true"


def _option_kind(annotation) -> str:
    """The coarse type of a field's annotation for an option check: str, int, bool, float, list[str], enum or other."""
    if is_union(annotation) and type(None) in get_args(annotation):
        inner = [a for a in get_args(annotation) if a is not type(None)]
        annotation = inner[0] if len(inner) == 1 else annotation
    if annotation in (str, int, bool, float):
        return annotation.__name__
    if annotation == list[str]:
        return "list[str]"
    if get_origin(annotation) is Literal:
        return "enum"
    return "other"


def _spec_from_field(name: str, info, where: str) -> dict:
    """The spec of one ``Input`` field (its type, default, description and check options, as text), for
    ``_parse_param``."""
    from pydantic_core import PydanticUndefined

    annotation = info.annotation
    optional = is_union(annotation) and type(None) in get_args(annotation)
    optional_number = False
    if optional:
        inner = [a for a in get_args(annotation) if a is not type(None)]
        if len(inner) != 1 or info.default is not None or inner[0] not in (str, int):
            raise CommandFormatError(f"{where}: field {name!r}: Optional is for an argument the command text "
                                   "may leave out, Optional[str] = None (or Optional[int] = None on an execution "
                                   "command); give another type a default")
        if inner[0] is int:
            optional_number = True
        annotation = inner[0]
    if annotation in (str, bool, int, float):
        type_text = annotation.__name__
    elif annotation == list[str]:
        type_text = "list[str]"
    elif get_origin(annotation) is Literal:
        values = get_args(annotation)
        if not values or not all(isinstance(v, str) for v in values):
            raise CommandFormatError(f"{where}: field {name!r}: a Literal of text values only")
        type_text = f"enum[{', '.join(values)}]"
    else:
        raise CommandFormatError(f"{where}: field {name!r} has type {python_utils.type_text(annotation)}; a field the checks state is "
                               "str, bool, int, float, list[str] or Literal[...] of text values")
    spec: dict = {"type": type_text}
    if info.description:
        spec["desc"] = info.description
    default: object = PydanticUndefined
    if info.default_factory is not None:
        if type_text != "list[str]" or info.default_factory is not list:
            raise CommandFormatError(f"{where}: field {name!r}: give a plain default, not a default_factory")
        default = []
    elif info.default is not PydanticUndefined:
        default = info.default
    if optional_number:
        spec["optional"] = True
    elif optional:
        spec["default"] = ""
    elif default is not PydanticUndefined:
        if default is None or isinstance(default, dict) or (isinstance(default, (list, tuple)) and type_text != "list[str]"):
            raise CommandFormatError(f"{where}: field {name!r} default must be a value of its type "
                                   "(leave the default out for a required parameter)")
        if type_text == "list[str]":
            if _list_text(default) is None:
                raise CommandFormatError(f"{where}: field {name!r} default must be a list of text")
            spec["default"] = json.dumps(list(default))
        else:
            spec["default"] = ("true" if default else "false") if isinstance(default, bool) else str(default)
    extra = info.json_schema_extra
    if extra is None:
        return spec
    if not isinstance(extra, dict):
        raise CommandFormatError(f"{where}: field {name!r} json_schema_extra must be a dict")
    if "requires" in extra:
        raise CommandFormatError(f"{where}: field {name!r}: requires is not an option; reset the "
                               "argument (or refuse the call) in a model validator on Input")
    check_field_keys(name, extra, where)
    spec.update(check_option_spec(name, extra, where, kind=_option_kind(annotation), annotation=annotation))
    return spec


def _option_value(name: str, where: str, options: dict, key: str, dict_options: tuple[str, ...] = ()):
    """The value of one option key: None when the key is absent, True, or the dict its options take (spec 2.0:
    False, another value, or an option the key does not take fails the load)."""
    if key not in options:
        return None
    value = options[key]
    if value is True:
        return True
    if value is False:
        raise _field_error(where, name, f"{key}: False is not a value; leave the key out to turn it off")
    if not dict_options or not isinstance(value, dict):
        takes = " or a dict of " + ", ".join(dict_options) if dict_options else ""
        raise _field_error(where, name, f"{key} must be True{takes}; got {_shown(value)}")
    if not value:
        raise _field_error(where, name, f"{key} is empty; give {' or '.join(dict_options)}, or leave the key out")
    for option in value:
        if option not in dict_options:
            close = _closest(option, dict_options)
            hint = f"did you mean {close!r}?" if close else f"its options are {', '.join(dict_options)}"
            raise _field_error(where, name, f"{key} has unknown option {option!r}; {hint}")
    return value


def _ignore_words(name: str, where: str, key: str, value) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, (list, tuple)) or not all(isinstance(w, str) for w in value):
        raise _field_error(where, name, f"{key} ignore must be a list of words")
    return tuple(value)


#: The options of ``ui`` (``field_options.UiOptions``), and the values ``format`` and ``widget`` take.
UI_OPTIONS = ("hidden", "hero", "format", "widget", "table", "tones", "currency")


UI_FORMATS = ("currency", "percent", "code", "badge")


#: ``ui.tones`` values: the meaning of a badge's colour, which a client may draw as it likes (good, warning, bad, neutral).
UI_TONES = ("good", "warning", "bad", "neutral")


#: ``ui.currency``: the shape of an ISO 4217 code. No list of currencies is kept here; a client that does not know
#: a well-formed code falls back to a plain number.
UI_CURRENCY_CODE = re.compile(r"[A-Za-z]{3}")


UI_WIDGETS = ("textarea", "radio")


#: ``ui.table`` names a group of ``Signature.Output`` list fields drawn as the columns of one table.
UI_TABLE_GROUP = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _table_column_item(annotation) -> bool:
    """Whether *annotation* is a list of scalars (``list[str|int|float|bool|Literal[...]]``, or ``Optional`` of
    it) a ``ui.table`` column may be."""
    if get_origin(annotation) in (Union, UnionType) and type(None) in get_args(annotation):
        inner = [a for a in get_args(annotation) if a is not type(None)]
        if len(inner) != 1:
            return False
        annotation = inner[0]
    if get_origin(annotation) is not list:
        return False
    args = get_args(annotation)
    return len(args) == 1 and (args[0] in (str, int, float, bool) or get_origin(args[0]) is Literal)


def check_table_groups(output_cls, where: str = "Signature.Output") -> list[str]:
    """The load problems of the ``ui.table`` declarations of one ``Signature.Output``, as messages.

    A column field is a list of scalars (``list[str]``, ``list[int]``, ``list[float]``, ``list[bool]`` or
    ``list[Literal[...]]``, optionally ``Optional``); a list of objects is refused. A group has at least two
    member fields, and at least two that are not ``hidden`` (a hidden member is still a column for
    alignment but is not shown). The syntax of each ``ui.table`` value is checked by ``check_ui_option``."""
    problems: list[str] = []
    members: dict[str, list[tuple[str, bool]]] = {}
    refused: set[str] = set()    # a group with a refused column is reported once, for that column
    for field_name, info in output_cls.model_fields.items():
        extra = info.json_schema_extra if isinstance(info.json_schema_extra, Mapping) else {}
        hint = extra.get(UI)
        if not isinstance(hint, dict) or "table" not in hint:
            continue
        group = hint["table"]
        if not isinstance(group, str) or not UI_TABLE_GROUP.fullmatch(group):
            continue    # reported by check_ui_option
        if not _table_column_item(info.annotation):
            problems.append(str(_field_error(where, field_name, f"{UI}.table is for a list of str, int, float, bool or "
                                             f"Literal values; {python_utils.type_text(info.annotation)} is not one")))
            refused.add(group)
            continue
        members.setdefault(group, []).append((field_name, hint.get("hidden") is True))
    for group, fields in members.items():
        if group in refused:
            continue
        names = ", ".join(repr(n) for n, _ in fields)
        if len(fields) < 2:
            problems.append(f"{where}: {UI}.table group {group!r} has one field ({names}); a table needs at least "
                            "two list fields with the same group name, so give the other column the same name or "
                            "leave the key out")
        elif sum(1 for _, hidden in fields if not hidden) < 2:
            problems.append(f"{where}: {UI}.table group {group!r} ({names}) has fewer than two visible fields; "
                            f"a hidden field is a column for alignment only, so leave {UI}.hidden off one more field "
                            "or leave the key out")
    return problems


def ungrouped_list_notices(output_cls, command: str) -> list[str]:
    """Notices (never errors) for one ``Signature.Output``: two or more visible list-of-scalar fields that belong
    to no ``ui.table`` group. Nothing about a field's name is read; the type and the declared hints decide.

    A page draws such lists as separate lists. The author who means them as the columns of one table declares
    ``json_schema_extra={"ui": {"table": "<group>"}}`` on each of them (the same group name)."""
    loose: list[str] = []
    for field_name, info in output_cls.model_fields.items():
        extra = info.json_schema_extra if isinstance(info.json_schema_extra, Mapping) else {}
        hint = extra.get(UI)
        hint = hint if isinstance(hint, dict) else {}
        if "table" in hint or hint.get("hidden") is True or not _table_column_item(info.annotation):
            continue
        loose.append(field_name)
    if len(loose) < 2:
        return []
    names = ", ".join(repr(n) for n in loose)
    return [f"notice: {command} output fields {names} are lists drawn as separate lists; if they are the "
            "parallel columns of one table (item i of each list describes the same row), declare it on each of "
            f"them with json_schema_extra={{\"{UI}\": {{\"table\": \"<group name>\"}}}}, the same group name on every "
            "column; otherwise nothing needs to change"]


def _ui_value_annotation(annotation):
    """*annotation* without ``Optional`` and one ``list`` level: what a ``ui.tones`` or ``ui.currency`` value is."""
    for _ in range(2):
        if get_origin(annotation) in (Union, UnionType):
            inner = [a for a in get_args(annotation) if a is not type(None)]
            if len(inner) != 1:
                return annotation
            annotation = inner[0]
        if get_origin(annotation) is list and len(get_args(annotation)) == 1:
            annotation = get_args(annotation)[0]
    return annotation


def check_ui_value_options(output_cls, where: str = "Signature.Output") -> list[str]:
    """The load problems of the ``ui`` hints against the field types of one ``Signature.Output``: ``hero`` is for a
    scalar (never a list), ``format`` ``"percent"`` and ``"currency"`` for a number (``"code"`` draws any scalar and
    ``"badge"`` text or a number), and ``tones`` and ``currency`` as below. A field whose hint fails its own syntax check
    (``check_ui_option``) is reported for that alone.

    ``tones`` is for a ``str``, a ``Literal`` or an ``Enum`` (or a list of one; a ``bool`` is drawn as yes/no, never a
    badge), and on a ``Literal`` or ``Enum`` every key must be one of the declared values (compared as text,
    case-insensitively after trimming). ``currency`` is for an ``int`` or a ``float`` (or a list of one). The syntax of
    each option is checked by ``check_ui_option``."""
    problems: list[str] = []
    for field_name, info in output_cls.model_fields.items():
        extra = info.json_schema_extra if isinstance(info.json_schema_extra, Mapping) else {}
        hint = extra.get(UI)
        if not isinstance(hint, dict):
            continue
        try:
            check_ui_option(field_name, extra, where, on_output=True)
        except CommandFormatError:
            continue    # the hint's own syntax is the field's one problem
        inner = _ui_value_annotation(info.annotation)
        shown = python_utils.type_text(info.annotation)
        tones = hint.get("tones")
        if isinstance(tones, dict) and hint.get("format") == "badge":
            declared = None
            if get_origin(inner) is Literal:
                declared = list(get_args(inner))
            elif inspect.isclass(inner) and issubclass(inner, enum.Enum):
                declared = [member.value for member in inner]
            if declared is not None and declared and all(isinstance(v, bool) for v in declared):
                declared = False
            if declared is False or not (inner is str or declared is not None):
                problems.append(str(_field_error(where, field_name, f"{UI}.tones is for a str, Literal or Enum value "
                                                 f"(or a list of one); {shown} is not one")))
                continue
            if declared is not None:
                known = {str(v).strip().lower() for v in declared}
                for text in tones:
                    if isinstance(text, str) and text.strip().lower() not in known:
                        problems.append(str(_field_error(
                            where, field_name, f"{UI}.tones key {text!r} is not one of the declared values "
                            f"{', '.join(repr(str(v)) for v in declared)}")))
        code = hint.get("currency")
        number = inner in (int, float, decimal.Decimal)
        if code is not None and hint.get("format") == "currency" and not number:
            problems.append(str(_field_error(where, field_name, f"{UI}.currency is for an int or float value (or a list "
                                             f"of one); {shown} is not one")))
        elif hint.get("format") in ("currency", "percent") and not number:
            problems.append(str(_field_error(where, field_name, f"{UI}.format \"{hint['format']}\" is for an int or "
                                             f"float value (or a list of one); {shown} is not one")))
        if hint.get("hero") is True and _ui_value_annotation(info.annotation) is not _without_optional(info.annotation):
            problems.append(str(_field_error(where, field_name, f"{UI}.hero marks the one scalar to show first; "
                                             f"{shown} is a list: leave the key out, or draw it with {UI}.table")))
    return problems


def _without_optional(annotation):
    """*annotation* without ``Optional`` (the one-list-level step of ``_ui_value_annotation`` left out)."""
    if get_origin(annotation) in (Union, UnionType):
        inner = [a for a in get_args(annotation) if a is not type(None)]
        if len(inner) == 1:
            return inner[0]
    return annotation


def check_ui_option(name: str, extra, where: str, *, kind: str = "other", on_output: bool = False) -> None:
    """The load check of a field's ``ui`` hint (``field_options.UiOptions``); a no-op when *extra* has no ``ui`` key.

    ``ui`` is a presentation hint for any client that renders results or collects input: no check, extraction or plan reads it. It must be a non-empty dict of
    ``hidden``, ``hero``, ``format`` (a ``Signature.Output`` field) or ``widget`` (a ``Signature.Input`` field,
    *on_output* False; ``"textarea"`` needs *kind* ``str``, ``"radio"`` needs ``enum``, from ``_option_kind``)."""
    if UI not in extra:
        return
    value = extra[UI]
    takes = "hidden, hero, format, table, tones or currency on a Signature.Output field, widget on a Signature.Input field"
    if value is False:
        raise _field_error(where, name, f"{UI}: False is not a value; leave the key out to turn it off")
    if not isinstance(value, dict):
        raise _field_error(where, name, f"{UI} must be a dict of {takes}; got {_shown(value)}")
    if not value:
        raise _field_error(where, name, f"{UI} is empty; give {takes}, or leave the key out")
    for key in value:
        if key not in UI_OPTIONS:
            close = _closest(key, UI_OPTIONS)
            hint = f"did you mean {close!r}?" if close else f"its options are {', '.join(UI_OPTIONS)}"
            raise _field_error(where, name, f"{UI} has unknown option {key!r}; {hint}")
    if on_output:
        if "widget" in value:
            raise _field_error(where, name, f"{UI}.widget is for a Signature.Input field; on a Signature.Output "
                               "field use hidden, hero, format, table, tones or currency, or leave the key out")
        for key in ("hidden", "hero"):
            if key in value and value[key] is not True:
                if value[key] is False:
                    raise _field_error(where, name, f"{UI}.{key}: False is not a value; leave the key out to turn it off")
                raise _field_error(where, name, f"{UI}.{key} must be True; got {_shown(value[key])}")
        if "format" in value and value["format"] not in UI_FORMATS:
            raise _field_error(where, name, f"{UI}.format must be one of {', '.join(map(repr, UI_FORMATS))}; "
                               f"got {_shown(value['format'])}")
        if "tones" in value:
            tones = value["tones"]
            if value.get("format") != "badge":
                raise _field_error(where, name, f"{UI}.tones needs {UI}.format \"badge\" on the same field")
            if not isinstance(tones, dict) or not tones:
                raise _field_error(where, name, f"{UI}.tones must be a non-empty dict of value -> tone, such as "
                                   f"{{\"delivered\": \"good\"}}; got {_shown(tones)}")
            seen: dict[str, str] = {}
            for text, tone in tones.items():
                if not isinstance(text, str) or not text.strip():
                    raise _field_error(where, name, f"{UI}.tones keys must be non-empty text; got {_shown(text)}")
                if tone not in UI_TONES:
                    raise _field_error(where, name, f"{UI}.tones tone for {text!r} must be one of "
                                       f"{', '.join(map(repr, UI_TONES))}; got {_shown(tone)}")
                folded = text.strip().lower()
                if folded in seen:
                    raise _field_error(where, name, f"{UI}.tones keys {seen[folded]!r} and {text!r} are the same "
                                       "value (keys match case-insensitively after trimming); write it once")
                seen[folded] = text
        if "currency" in value:
            code = value["currency"]
            if value.get("format") != "currency":
                raise _field_error(where, name, f"{UI}.currency needs {UI}.format \"currency\" on the same field")
            if not isinstance(code, str) or not UI_CURRENCY_CODE.fullmatch(code):
                raise _field_error(where, name, f"{UI}.currency must be a three-letter ISO 4217 code such as "
                                   f"\"USD\"; got {_shown(code)}")
        if "table" in value:
            group = value["table"]
            if not isinstance(group, str) or not UI_TABLE_GROUP.fullmatch(group):
                raise _field_error(where, name, f"{UI}.table must be a group name, a simple identifier such as "
                                   f"\"rows\" (letters, digits and underscores, not starting with a digit); got {_shown(group)}")
            if "hero" in value:
                raise _field_error(where, name, f"{UI}.hero marks a scalar as the one to show first and {UI}.table makes "
                                   "a list a column of a table; one field cannot be both, so write one")
        return
    for key in ("hidden", "hero", "format", "table", "tones", "currency"):
        if key in value:
            raise _field_error(where, name, f"{UI}.{key} is for a Signature.Output field; on a Signature.Input "
                               "field use widget, or leave the key out")
    widget = value["widget"]
    if widget not in UI_WIDGETS:
        raise _field_error(where, name, f"{UI}.widget must be \"textarea\" or \"radio\"; got {_shown(widget)}")
    if widget == "textarea" and kind != "str":
        raise option_error(where, f'{UI}.widget "textarea"', name, kind, "a str")
    if widget == "radio" and kind != "enum":
        raise option_error(where, f'{UI}.widget "radio"', name, kind, "a Literal of text values")


def _literal_values(annotation) -> tuple:
    """The declared values of a ``Literal`` annotation (or ``Optional`` of one), else ()."""
    if is_union(annotation) and type(None) in get_args(annotation):
        inner = [a for a in get_args(annotation) if a is not type(None)]
        annotation = inner[0] if len(inner) == 1 else annotation
    return get_args(annotation) if get_origin(annotation) is Literal else ()


def check_confirms_words(name: str, words, where: str, values: tuple) -> None:
    """The load check of ``classifier_confirms`` ``words`` (``field_options.ConfirmsOptions.words``; training data
    only, declared for the synthetic utterance generator, which does not read it yet): a non-empty dict from a declared value (*values*) to a non-empty
    list of non-empty words, a word once per value (ignoring case) and under one value only."""
    what = f"{CLASSIFIER_CONFIRMS} words"
    if not isinstance(words, dict) or not words:
        raise _field_error(where, name, f"{what} must be a dict from a value to the words users write for it, such "
                           f"as {{\"<value>\": [\"<word>\", ...]}}; got {_shown(words)}")
    owner: dict[str, tuple[str, str]] = {}
    for key, listed in words.items():
        if key not in values:
            raise _field_error(where, name, f"{what}: {key!r} is not a value of it")
        if isinstance(listed, str) or not isinstance(listed, (list, tuple)) or not listed:
            raise _field_error(where, name, f"{what} for {key!r} must be a non-empty list of words; "
                               f"got {_shown(listed)}")
        seen: dict[str, str] = {}
        for word in listed:
            if not isinstance(word, str) or not word.strip():
                raise _field_error(where, name, f"{what} for {key!r}: {_shown(word)} is not a word (non-empty text)")
            folded = word.strip().casefold()
            if folded in seen:
                raise _field_error(where, name, f"{what} for {key!r} list {seen[folded]!r} and {word!r}, the same "
                                   "word (compared ignoring case); write it once")
            seen[folded] = word
            if folded in owner and owner[folded][0] != key:
                raise _field_error(where, name, f"{what}: {word!r} is listed for both {owner[folded][0]!r} and "
                                   f"{key!r}; a word stands for one value only")
            owner[folded] = (key, word)


def check_option_spec(name: str, options: dict, where: str, *, kind: str = "other", annotation=None) -> dict:
    """The ``_parse_param`` spec of a field's option keys (spec 2.1 to 2.6), read from its ``json_schema_extra``.

    The author's keys (``field_options``) translate to the spec's internal options: ``copied_from_command_text``
    is the internal ``in_request`` true (with its ``ignore`` words), ``record_named_in_command_text`` is
    ``in_request`` "subject", ``classifier_confirms`` is ``verify`` (true, or the meanings dict) and
    ``classifier_decides`` is ``verify`` "alone" (the internal names; authors never write them). The keys of the same field must fit together, and the types they apply to are checked
    here (*kind*: the coarse type from ``_option_kind``). ``from_command_output``
    and ``command_text_after_command_name`` are read where they are used; their shape is checked here.

    ``classifier_confirms`` ``words`` is training data only: checked here against the ``Literal`` values of
    *annotation*, and never written into the spec, so a dict with ``words`` and no ``meanings`` is the check
    ``True`` gives. ``examples_by`` is checked on the whole ``Input`` (``check_examples_by``)."""
    spec: dict = {}
    check_ui_option(name, options, where, kind=kind)
    copied = _option_value(name, where, options, COPIED_FROM_COMMAND_TEXT, ("ignore",))
    record = _option_value(name, where, options, RECORD_NAMED_IN_COMMAND_TEXT, ("ignore",))
    confirms = _option_value(name, where, options, CLASSIFIER_CONFIRMS, ("meanings", "words"))
    if isinstance(confirms, dict) and "words" in confirms:
        if kind != "enum":
            raise option_error(where, f"{CLASSIFIER_CONFIRMS} words", name, kind, "a Literal")
        check_confirms_words(name, confirms["words"], where, _literal_values(annotation))
    decides = _option_value(name, where, options, CLASSIFIER_DECIDES)
    positional = _option_value(name, where, options, COMMAND_TEXT_AFTER_COMMAND_NAME)
    if FROM_COMMAND_OUTPUT in options:
        source = options[FROM_COMMAND_OUTPUT]
        if not (isinstance(source, str) or (isinstance(source, (list, tuple)) and all(isinstance(s, str) for s in source))):
            raise _field_error(where, name, f"{FROM_COMMAND_OUTPUT} must be \"[Context/]command.field\" text or a list of it; "
                               f"got {_shown(source)}")
    if copied and record:
        raise _field_error(where, name, f"{COPIED_FROM_COMMAND_TEXT} and {RECORD_NAMED_IN_COMMAND_TEXT} cannot both be "
                           f"on a field: {RECORD_NAMED_IN_COMMAND_TEXT} already copies the command text, so write one")
    if confirms and decides:
        raise _field_error(where, name, f"{CLASSIFIER_CONFIRMS} and {CLASSIFIER_DECIDES} cannot both be on a field: "
                           "the classifier confirms a value the extractor fills, or decides a bool alone")
    if _option_value(name, where, options, CLASSIFIER_CONFIRMS_GIVEN):
        if copied or record:
            marked = COPIED_FROM_COMMAND_TEXT if copied else RECORD_NAMED_IN_COMMAND_TEXT
            raise _field_error(where, name, f"{CLASSIFIER_CONFIRMS_GIVEN} cannot be on a field marked {marked}: the "
                               "strict check decides whether the request gives a marked value, so leave one of them out")
        if kind == "bool":
            raise _field_error(where, name, f"{CLASSIFIER_CONFIRMS_GIVEN} is not for a bool: a bool's value is never "
                               "written in the request, so the check asks about it already; leave the key out")
    if positional and kind != "str":
        raise option_error(where, COMMAND_TEXT_AFTER_COMMAND_NAME, name, kind, "a str")
    if record:
        spec["in_request"] = "subject"
        if isinstance(record, dict) and "ignore" in record:
            spec["ignore"] = _ignore_words(name, where, RECORD_NAMED_IN_COMMAND_TEXT, record["ignore"])
    elif copied:
        spec["in_request"] = "true"
        if isinstance(copied, dict) and "ignore" in copied:
            spec["ignore"] = _ignore_words(name, where, COPIED_FROM_COMMAND_TEXT, copied["ignore"])
    if confirms:
        if isinstance(confirms, dict) and "meanings" in confirms:
            meanings = confirms["meanings"]
            if not isinstance(meanings, dict) or not meanings:
                raise _field_error(where, name, f"{CLASSIFIER_CONFIRMS} meanings must be a dict of each value's meaning")
            spec["verify"] = meanings
        else:
            spec["verify"] = "true"
    elif decides:
        spec["verify"] = "alone"
    return spec


def _absent_as_none(command: StatedCommand, args: dict) -> dict:
    """*args* as the command's code reads them: an ``Optional[str] = None`` field's
    absent argument (``""``) is None."""
    fields = command.input_model.model_fields
    return {n: None if v == "" and n in fields and fields[n].default is None else v
            for n, v in args.items()}


def _validate_arguments(command: StatedCommand, args: dict, request: str, workflow=None,
                        notes: list[str] | None = None) -> dict:
    """The validation step after the options' checks (spec 3.5) of a stated command's arguments: the ``Input``'s field
    checks and model validators, with the request, workflow and
    command as context (``check_input``, which writes their changes back). Raises CommandInputError when a
    validator or a rule refuses the call, CommandCallError when a validator raises."""
    written = check_input(command, args, request, workflow)
    if written and notes is not None:
        notes += [f"{n}={args[n]!r} -> {v!r} (validator)" for n, v in written.items()]
    return {**args, **written}


def check_input(command: StatedCommand, args: dict, request: str, workflow=None) -> dict:
    """Validate ``args`` against the command's ``Input``: its field types and its model validators, which
    get the validation context ``{"command_text": request, "workflow": workflow, "command": command.name}``
    (``parameters.validate.validate``, the one driver; this function words its outcome as the errors below).

    Raises CommandInputError, whose message says which field breaks which rule (a field's type or
    field validator). A ``fastworkflow.Refused`` a model validator raised is the refusal: its message, with its
    ``fields`` (``refusal`` holds the same message). A plain ``ValueError`` or ``AssertionError`` is exactly a
    ``Refused`` that names no field. Any other exception a model validator raises is a CommandCallError
    ``a validator raised <Type>: <text>`` (``raised`` names its type, ``detail`` its text).
    A refusal carries no writes: what a validator rewrote before it stopped is dropped (one rule, both kinds).

    Returns the fields the validators changed, ``{name: value}``, which the caller writes back onto the
    arguments (a validator writes its correction to ``self`` and returns it, spec 3.4). Empty when none changed.
    """
    from fastworkflow.parameters import validate as one_driver

    passed = _absent_as_none(command, args)
    try:
        outcome = one_driver.validate(command.input_model, passed, command_text=request, workflow=workflow,
                                      command_name=command.name)
    except one_driver.ValidatorReturnError as exc:
        raise CommandCallError(str(exc)) from None
    refusal = outcome.refusal
    if refusal is None:
        return outcome.written
    if refusal.kind == one_driver.RULE:
        error = CommandInputError(refusal.message)
        error.refusal = refusal.detail or refusal.message
        raise error from None
    if refusal.kind == one_driver.REFUSED:
        error = CommandInputError(refusal.message, fields=refusal.fields)
        error.refusal = refusal.message
        error.by_validator = () if refusal.guard else tuple(refusal.fields)
        error.suggestions = {name: tuple(values) for name, values in refusal.suggestions.items()}
        error.refused = {name: args[name] for name in refusal.fields if not _empty(args.get(name))}
        raise error from None
    failure = CommandCallError(f"a validator raised {refusal.raised}: {refusal.message}")
    failure.raised = refusal.raised
    failure.detail = refusal.message
    raise failure from None


def strip_words(text: str, words) -> str:
    """``text`` without the *words* at either end (case-insensitive; the words are whole words of ``text``).

    The value cleanup for a field with no check, as ordinary code: call it from an Input's field
    validator (whose returned value is written back) or from a model validator on ``Input``.
    A field with a check takes ``copied_from_command_text: {"ignore": [words]}`` instead, which runs before the match.
    A possessive ``'s`` left on a name stripped from its end goes with it ("Ann's group" -> "Ann").
    Text of one word is kept whole.
    """
    words = tuple(words)
    if not words:
        return text
    lowered = {w.lower() for w in words}
    tokens = text.split()
    changed = True
    while changed and len(tokens) > 1:
        changed = False
        if tokens[0].lower() in lowered:
            tokens, changed = tokens[1:], True
        elif tokens[-1].lower() in lowered:
            tokens, changed = tokens[:-1], True
            if tokens and re.search(r"['’]s$", tokens[-1]):
                tokens[-1] = tokens[-1][:-2]
    return " ".join(tokens).strip()


def _single(value):
    """``value``, or the element of a one-element list given for it (a list, or the list
    written as JSON text: ``'["Payroll"]'``)."""
    if isinstance(value, str) and value.strip().startswith("[") and value.strip().endswith("]"):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    if isinstance(value, (list, tuple)) and len(value) == 1 and not isinstance(value[0], (list, tuple, dict)):
        return value[0]
    return value


def _list_items(value) -> list[str]:
    """The elements a list[str] argument holds: a list or tuple, the list written as JSON text, or
    comma-separated text. None elements are left out here; empty ones are left to the caller."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if v is not None]
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        if isinstance(parsed, list):
            return [str(v) for v in parsed if v is not None]
    return text.split(",") if text else []


def _empty(value) -> bool:
    return value is None or str(value).strip().strip("\"'`").lower() in ("", "none", "null")


def _confident(verdicts: dict | None, name: str):
    """The ``(value, probability)`` check of ``name`` when it is sure enough, else None."""
    verdict = (verdicts or {}).get(name)
    return verdict if verdict is not None and verdict[1] >= VERIFY_THRESHOLD else None


def _request_numbers(request: str, args: dict, command: StatedCommand) -> set[int]:
    """The numbers ``request`` writes (digits, with a thousands separator or a minus sign, or number words)
    outside the str arguments' text. The execution side's reader (``argument_checks.written_numbers``), so
    "1,000" is 1000 and "-5" is -5 on both sides."""
    from fastworkflow.parameters.rules import written_numbers

    texts = [str(args.get(p.name) or "") for p in command.params if p.type == "str"]
    return written_numbers(request, [text for text in texts if text])


def _spans(request: str, text: str) -> list[tuple[int, int]]:
    """Where ``text`` occurs in ``request`` (case-insensitive; any run of spaces, either apostrophe)."""
    if not text:
        return []
    pattern = re.escape(rules.fold(text)).replace(r"\ ", r"\s+").replace("'", "['’]")
    return [(m.start(), m.end()) for m in re.finditer(pattern, rules.fold(request), re.I)]


def _whole_identifier(request: str, text: str, identifiers: tuple) -> tuple[str | None, bool]:
    """``(match, cut)`` of a str argument against the workflow's identifier matches in ``request``.

    ``cut`` is true when every occurrence of ``text`` lies inside an identifier match without
    being all of it ("4421" of "acct_4421"); ``match`` is then the whole match when exactly one
    match holds it, else None.
    """
    matches = [(m.start(), m.end()) for p in identifiers for m in p.finditer(request) if m.group(0)]
    occurrences = _spans(request, text)
    if not matches or not occurrences:
        return None, False
    holders = set()
    for a, b in occurrences:
        inside = [(s, e) for s, e in matches if s <= a and b <= e and (s, e) != (a, b)]
        if not inside:
            return None, False
        holders |= {request[s:e] for s, e in inside}
    return (holders.pop() if len(holders) == 1 else None), True


def _name_like_word(word: str) -> bool:
    """A capitalised word that is not a common one ("I", "Before"), or one holding a digit or ``_``."""
    from fastworkflow.agent.split_merge import _COMMON
    w = word.strip(".,;:!?()'\"`")
    return bool(w) and (any(c.isdigit() for c in w) or "_" in w
                        or (w[:1].isupper() and w != "I" and w.lower() not in _COMMON))


def _plain_name(request: str, a: int, b: int, kinds: frozenset[str] = frozenset()) -> bool:
    """``request[a:b]`` is a name written in lower case ("ann lee" of "is ann lee in Payroll"):
    two or more words, none a common one, with no such word right before or after it in its
    clause, so that it cuts no longer name ("ann lee" of "ann lee smith"), and not one name of
    a chain joined by "and" that ends on a company word ("henderson ramirez" of "henderson
    ramirez and lewis and sons", as ``split_merge`` reads a capitalised chain). A single
    lower-case word ("roster", "user") reads as a common noun, not a name.

    A neighbour that is a clause word, a verb of ``split_merge._FINITE`` or a preposition of
    ``split_merge._PLACING`` ("does barbara sanchez hold ...", "is alan cooper among ..."), is no
    part of the name; nor is one of the command's ``kinds`` (its enum values, or their plural)
    right before it when a clause word follows it ("every right brent randolph holds")."""
    from fastworkflow.agent.split_merge import _COMPANY_SUFFIX, _FINITE, _NOT_NAMES, _PLACING, _STOP

    def bare(word: str) -> str:
        return word.strip(".,;:!?()'\"`").lower()

    def plain(word: str) -> bool:
        return bool(bare(word)) and bare(word) not in _NOT_NAMES | _STOP

    def company(ws: list[str]) -> bool:
        return any(bare(w) in _COMPANY_SUFFIX for w in ws)

    def clause_word(word: str) -> bool:
        return _FINITE.fullmatch(bare(word)) is not None or re.fullmatch(_PLACING, bare(word)) is not None

    def kind(word: str) -> bool:
        return bare(word) in kinds or (bare(word).endswith("s") and bare(word)[:-1] in kinds)

    words = request[a:b].split()
    clause = r"[.,;:!?()\"]"
    before = re.split(clause, request[:a])[-1].split()
    # a possessive ends the name ("ann lee's login")
    after = [] if re.match(r"['’]s\b", request[b:]) else re.split(clause, request[b:])[0].split()
    verb_after = bool(after) and clause_word(after[0])
    return (len(words) > 1 and all(plain(w) for w in words)
            and not (before and plain(before[-1]) and not clause_word(before[-1])
                     and not (verb_after and kind(before[-1])))
            and not (after and plain(after[0]) and not verb_after)
            and not (bare(after[0] if after else "") in ("and", "&") and company(after))
            and not (bare(before[-1] if before else "") in ("and", "&") and company(words)))


def _opening_tails(request: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The tails of the subject ``spans`` of ``request`` that open a sentence: such a subject
    may hold the word that opens the sentence ("Treat Ledger" of "Treat Ledger as ..."), and its
    tail ("Ledger") stands for it."""
    tails = []
    for s, e in spans:
        first = re.match(r"\S+\s+", request[s:e])
        if first and (s == 0 or re.search(r"[.?!:;]\s*$", request[:s])):
            tails.append((s + first.end(), e))
    return tails


def _check_subjects(command: StatedCommand, request: str) -> list[str]:
    """The request's subjects as a check offers them: a sentence-opening one with its tail
    after it (``_opening_tails``), so that a check never has to choose between "Treat Ledger"
    and no record at all."""
    out: list[str] = []
    for subject in _request_subjects(command, request):
        tails = [request[s:e] for s, e in _opening_tails(request, _spans(request, subject))]
        out += [n for n in [subject, *tails] if n.lower() not in {o.lower() for o in out}]
    return out


def _subject_without_extra_words(request: str, a: int, b: int, spans: list[tuple[int, int]]) -> str | None:
    """The subject *request[a:b]* holds when the value is that subject with extra words run on: the first subject it
    holds whole, when only lower-case words come before it ("snapshot of IT Support", "access to Confluence") or
    several lower-case words or punctuation follow it ("IT Operations end to end", "X: what it exposes, ..."), else
    None. One extra lower-case word after it stays ("Bamboo HR admins": a word that is part of a name)."""
    held = sorted((s, e) for s, e in set(spans) if a <= s and e <= b and (s, e) != (a, b))
    if not held:
        return None
    s, e = held[0]
    if (e < len(request) and (request[e].isalnum() or request[e] == "_")) or \
            (s > 0 and (request[s - 1].isalnum() or request[s - 1] == "_")):
        return None                      # the subject is part of a longer identifier ("GitLab" of "GitLab_Admin")
    before, after = request[a:s].split(), request[e:b]
    if any(_name_like_word(w) for w in before):
        return None
    value = request[a:b]
    if any(f"{q}{value}{q}" in request for q in ("'", '"', "\u2018", "\u201c", "`")) or \
            (request[a - 1:a] in ("'", '"', "\u2018", "\u201c", "`")):
        return None                      # the request quotes the whole value: it is one name as written
    tail = after.split()
    punctuated = bool(after) and not after[0].isspace() and after[0] in ":,;.-\u2014"
    if s == a and len(request[s:e].split()) == 1 and not punctuated:
        return None                      # one capitalized word opening a sentence-case title ("Active identities who ...")
    if before or len(tail) >= 2 or punctuated:
        return request[s:e]
    return None


def _as_subject(request: str, text: str, subjects: list[str],
                kinds: frozenset[str] = frozenset()) -> tuple[str | None, str]:
    """``(argument, why)`` of a ``subject`` argument: ``text`` when it names a record of the
    request, the whole subject when it is one cut short, else None with ``why``.

    An occurrence of the argument (on word boundaries) names a record when it is a subject, or
    the tail of a sentence-opening one ("Ledger" of "Treat Ledger as ..."), or when it cuts no subject (each subject it overlaps it holds whole) and
    holds a subject or a name-like word (``_name_like_word``), or is a name written in lower case
    (``_plain_name``: "ann lee"): "I" of "Before I approve" names nothing. Otherwise an occurrence inside exactly one subject, at its start or end and cut
    there mid-word or at a space ("Payroll_Admin" of "Payroll_Administrator", "Ann" of "Ann
    Lee"), is that subject cut short; one cut at ``_`` or ``-`` ("Payroll" of "Payroll_Approver")
    may be a record of its own and is refused.
    """
    spans = [(s, e) for subject in subjects for s, e in _spans(request, subject)]
    parts = set(_opening_tails(request, spans))

    def joined(i: int) -> bool:   # request[i - 1] and request[i] are letters or digits of one word
        return 0 < i < len(request) and request[i - 1].isalnum() and request[i].isalnum()

    occurrences = _spans(request, text)
    whole_words = [(a, b) for a, b in occurrences if not joined(a) and not joined(b)]
    for a, b in whole_words:
        if (a, b) in parts:
            return text, ""
        trimmed = _subject_without_extra_words(request, a, b, spans)
        if trimmed is not None:
            return trimmed, ""
        cut = [(s, e) for s, e in spans if s < b and a < e and not (a <= s and e <= b)]
        if not cut and (any(a <= s and e <= b for s, e in spans) or any(_name_like_word(w) for w in text.split())
                        or _plain_name(request, a, b, kinds)):
            return text, ""
    snaps = set()
    for a, b in occurrences:
        for s, e in spans:
            if s <= a and b <= e and (s, e) != (a, b) and (s == a or e == b):
                # the subject is cut between request[edge - 1] and request[edge]
                edge, beyond = (b, request[b]) if s == a else (a, request[a - 1])
                if joined(edge) or beyond.isspace():
                    snaps.add(request[s:e])
    if len(snaps) == 1:
        return snaps.pop(), ""
    return None, "names no record of the request (none of its subjects, whole)"


def _request_subjects(command: StatedCommand, request: str) -> list[str]:
    from fastworkflow.agent.split_merge import request_subjects
    return request_subjects(request, command.identifiers)


def _screen(command: StatedCommand, raw: dict, request: str) -> tuple[dict, dict[str, str]]:
    """``(values, refused)``: the ``str`` and ``int`` arguments through the command parameter
    screen (``utils.signatures.screen_parameter_values``): quotes and angle brackets around a
    value removed, a made-up number replaced by the default; ``refused`` says why a placeholder
    or an out-of-range number is refused."""
    from fastworkflow.parameters.signatures import screen_parameter_values

    names = [p.name for p in command.params if p.type in ("str", "int") and raw.get(p.name) is not None]
    if not names or command.input_model is None:
        return {}, {}
    values = command.input_model.model_construct(**{n: raw[n] for n in names})
    screen = screen_parameter_values(values, request, request, names)
    refused = {n: "is a placeholder, not a value" for n in screen.placeholder_fields}
    refused.update({n: f"is out of range ({why})" for n, why in screen.out_of_range_problems.items()})
    return {n: getattr(values, n) for n in names}, refused


# The sentences the extraction model reads about a field after its description (bd fix-ftdl.6.5): each comes from
# one of the field's own declarations (``option_sentences``, the one builder, which the parameter extractor reads).
IN_REQUEST_STR_SENTENCE = "Copy it exactly as the request writes it."   # copied_from_command_text on a str


IN_REQUEST_INT_SENTENCE = "A number the request writes."                # copied_from_command_text on an int


IN_REQUEST_LIST_SENTENCE = "Copy each item exactly as the request writes it."  # copied_from_command_text on a list[str]


SUBJECT_SENTENCE = "Copy it exactly as the request writes it. It must name a record the request names."  # record_named


BOOL_SENTENCE = "True only when the request asks for it."              # the bool type (default false)


BOOL_TRUE_SENTENCE = "False only when the request asks against it."    # the bool type, default true


def extraction_sentences(p: Param) -> tuple[str, ...]:
    """The sentences of the marks *p* carries, as ``check_arguments`` enforces them. A subject field's sentence already
    says what ``in_request`` says, so it stands alone: the extractor reads each rule once."""
    if p.subject:
        return (SUBJECT_SENTENCE,)
    if p.in_request:
        return ({"str": IN_REQUEST_STR_SENTENCE, "int": IN_REQUEST_INT_SENTENCE}.get(p.type, IN_REQUEST_LIST_SENTENCE),)
    return ()


def type_sentences(info) -> tuple[str, ...]:
    """The sentences of a field's type and format: a ``bool`` (``Optional[bool]`` too) is true only when the request asks
    for it (false only when the request asks against it, for a bool that defaults to true), a rule of the type on both
    kinds of command; a declared ``Field(pattern=...)`` is its format (``rules.pattern_sentence``)."""
    members = [a for a in get_args(info.annotation) if a is not type(None)] if is_union(info.annotation) \
        else [info.annotation]
    sentences = []
    if members == [bool]:
        sentences.append(BOOL_TRUE_SENTENCE if info.default is True else BOOL_SENTENCE)
    if pattern := rules.pattern_sentence(info):
        sentences.append(pattern)
    return tuple(sentences)


def check_examples_by(input_model, where: str) -> None:
    """The load check of every ``examples_by`` of *input_model* (``field_options.ExamplesBy``; training data only, declared
    for the synthetic utterance generator, which does not read it yet; never read by a check, the extractor, a planner
    or a client). A
    CommandFormatError naming the field and the rule broken; cached per ``Input`` and *where*."""
    if (problem := _examples_by_problem(input_model, where)) is not None:
        raise CommandFormatError(problem)


@functools.lru_cache(maxsize=None)
def _examples_by_problem(input_model, where: str) -> str | None:
    from pydantic import TypeAdapter, ValidationError
    from typing import Annotated

    fields = input_model.model_fields
    for name, info in fields.items():
        extra = info.json_schema_extra
        if not isinstance(extra, dict) or EXAMPLES_BY not in extra:
            continue

        def problem(message: str) -> str:
            return str(_field_error(where, name, f"{EXAMPLES_BY} {message}"))

        value = extra[EXAMPLES_BY]
        if not isinstance(value, dict) or not value:
            return problem("must be a dict from the name of a choice (Literal) field of this Input to "
                           "{\"<value>\": [<example>, ...]}, such as {\"kind\": {\"group\": [\"Payroll Approvers\"]}}; "
                           f"got {_shown(value)}")
        if len(value) > 1:
            return problem(f"names {len(value)} choice fields ({', '.join(map(repr, value))}); name one: examples "
                           "that depend on several choices are not supported")
        [(choice, by_value)] = value.items()
        if choice == name:
            return problem(f"names this field itself ({choice!r}); name the choice field its examples depend on")
        if choice not in fields:
            return problem(f"names {choice!r}, which is not a field of this Input; its fields are "
                           f"{', '.join(map(repr, fields))}")
        values = _literal_values(fields[choice].annotation)
        if not values:
            return problem(f"names {choice!r}, which is not a choice field (its type is "
                           f"{python_utils.type_text(fields[choice].annotation)}, not a Literal)")
        if not isinstance(by_value, dict) or not by_value:
            return problem(f"for {choice!r} must be a non-empty dict from a value of {choice!r} to a list of "
                           f"examples; got {_shown(by_value)}")
        adapter = TypeAdapter(Annotated[(info.annotation, *info.metadata)] if info.metadata else info.annotation)
        for key, examples in by_value.items():
            if key not in values:
                return problem(f"{choice}: {key!r} is not a value of {choice!r}")
            if isinstance(examples, (str, bytes)) or not isinstance(examples, (list, tuple)) or not examples:
                return problem(f"{choice}: the examples for {key!r} must be a non-empty list; got {_shown(examples)}")
            for example in examples:
                if example is None:
                    return problem(f"{choice}: an example for {key!r} is None; an example is a value of this field")
                try:
                    adapter.validate_python(example, strict=True)
                except ValidationError as error:
                    reason = error.errors()[0].get("msg", str(error)) if error.errors() else str(error)
                    return problem(f"{choice}: the example {example!r} for {key!r} is not a valid value of this "
                                   f"field ({python_utils.type_text(info.annotation)}): {reason}")
    return None


def option_params(input_model, where: str) -> tuple[Param, ...]:
    """A ``Param`` for each field of *input_model* (a command's ``Input``) that carries a check option (2.46). Other
    fields are not checked. A load error (CommandFormatError) when a field's option keys are retired, unknown,
    or do not fit its type (spec 2.0 to 2.6)."""
    from types import SimpleNamespace

    out = []
    positional: list[str] = []
    for name, info in input_model.model_fields.items():
        extra = info.json_schema_extra
        if not isinstance(extra, dict):
            continue
        check_field_keys(name, extra, where)
        if any(key in extra for key in OPTION_KEYS):
            # the shape, the combinations and the type of every option the field carries (2.0)
            check_option_spec(name, extra, where, kind=_option_kind(info.annotation), annotation=info.annotation)
        if extra.get(COMMAND_TEXT_AFTER_COMMAND_NAME) is True:
            positional.append(name)
        if not any(key in extra for key in CHECK_OPTIONS):
            continue
        shadow = SimpleNamespace(annotation=info.annotation, description=info.description, default=info.default,
                                 default_factory=info.default_factory, json_schema_extra=extra)
        out.append(_parse_param(name, _spec_from_field(name, shadow, where), where))
    if len(positional) > 1:
        raise CommandFormatError(f"{where}: {COMMAND_TEXT_AFTER_COMMAND_NAME} is on {' and '.join(positional)}; "
                                         "one field per Input takes the command text after the command name")
    check_examples_by(input_model, where)
    return tuple(out)


@functools.lru_cache(maxsize=None)
def option_command(input_model, name: str, identifiers: tuple = ()) -> StatedCommand:
    """The checks of an execution command's ``Input`` as a ``StatedCommand`` holding only the fields
    that carry an option, so ``check_arguments`` and ``check_verdicts`` run on them unchanged (2.46)."""
    return StatedCommand(name=name, description="", params=option_params(input_model, name),
                                  identifiers=identifiers, input_model=input_model)


def stated_input(workflow_folderpath: str, qualified_name: str) -> StatedCommand | None:
    """An execution command's ``Input`` as a ``StatedCommand`` with a ``Param`` for EVERY field the checks can
    state (str, bool, int, float, list[str], a text ``Literal``), so the one parameter clarification loop
    (``parameter_clarification``) asks for its values. A field of another type is
    left out (the loop does not ask for it: the command's own extraction stage does, as before). None when the command
    has no ``Input`` or none of its fields can be stated."""
    from fastworkflow import ModuleType, RoutingRegistry

    try:
        model = RoutingRegistry.get_definition(workflow_folderpath).get_command_class(
            qualified_name, ModuleType.COMMAND_PARAMETERS_CLASS)
    except Exception:  # noqa: BLE001 - a command with no readable Input has no values to ask for
        return None
    return _stated_input(model, qualified_name) if model is not None else None


@functools.lru_cache(maxsize=None)
def _stated_input(input_model, name: str) -> StatedCommand | None:
    params = []
    for field_name, info in input_model.model_fields.items():
        try:
            params.append(_parse_param(field_name, _spec_from_field(field_name, info, name), name))
        except CommandFormatError:
            continue
    if not params:
        return None
    return StatedCommand(name=name, description="", params=tuple(params), input_model=input_model)


def classifier_alone_fields(input_model) -> frozenset[str]:
    """The fields of an ``Input`` (of either kind of command) marked ``classifier_decides``: the parameter
    extractor does not ask for them; the classifier decides them."""
    if input_model is None:
        return frozenset()
    return frozenset(p.name for p in option_params(input_model, getattr(input_model, "__name__", "Input"))
                     if p.alone)


def option_sentences(input_model) -> dict[str, tuple[str, ...]]:
    """THE prompt builder of a field (bd fix-ftdl.6.5): ``{field: sentences}`` the extraction model reads after the
    description of each field of an ``Input`` that has any, from the field's own declarations only: its marks
    (``extraction_sentences``), then its type and format (``type_sentences``). The parameter extractor
    (``InputForParamExtraction.create_signature_from_pydantic_model``) reads it."""
    if input_model is None:
        return {}
    marks = {p.name: extraction_sentences(p)
             for p in option_params(input_model, getattr(input_model, "__name__", "Input"))}
    out = {}
    for name, info in input_model.model_fields.items():
        if sentences := (*marks.get(name, ()), *type_sentences(info)):
            out[name] = sentences
    return out


def check_arguments(command: StatedCommand, raw: dict, request: str,
                    verdicts: dict | None = None,
                    vocabulary: WorkflowVocabulary | None = None) -> tuple[dict, list[str]]:
    """The guarded, complete arguments of a call of *command* (a stated command); ``(args, notes)``.

    - a one-element list given for an argument (``["Payroll"]``, or that list written as JSON
      text) stands for its element;
    - a ``str`` or ``int`` argument first goes through the command parameter screen
      (``utils.signatures.screen_parameter_values``, as a command's parameters do): quotes
      or angle brackets around the whole value are removed, a bracketed placeholder (``<name>``) or an
      out-of-range number (a negative ``count``, a declared ``ge``/``le`` bound) is refused (an optional
      argument takes its default, a required one fails the call), and the extractor's "not given" number or a
      made-up extreme counts as missing;
    - a missing or empty argument takes its default; a required one fails the call;
    - an enum must be one of its values, an int an integer, a float a number (the extractor's
      "not given" marker counts as missing), a bool true/false; a list[str] is its elements
      (cleaned), a list written as JSON text or comma-separated text;
    - a str argument loses surrounding quotes; a value that is entirely one template token, only punctuation, only a
      pronoun or only a word of the workflow's vocabulary is refused (a pronoun the request ties to one subject
      becomes that subject); otherwise the value stands as the extractor gave it;
    - a MARKED argument (``copied_from_command_text`` or ``record_named_in_command_text``, ``Param.in_request``) is the
      one strict check: a ``str`` must be written in ``request`` at word boundaries (case-insensitive; any Unicode
      dash matches "-") and takes the request's own spelling; one the model cut short inside an identifier match of the
      request (``command.identifiers``) becomes the whole match; a ``record_named`` one must name a record of the
      request (``_as_subject``); an ``int`` must be a number the request writes; a list[str] keeps the items the
      request writes. A marked value given and not written fails the call, required or optional; a marked value not
      given is not checked. Two marked str arguments may hold one value only when the user writes it as often (an
      optional one beyond that count takes its default with a note, ``ask.left_empty_line``; a required one fails);
    - ``verdicts`` (``{param: (value, probability)}``, from ``check_verdicts``): a sure
      verdict on a ``classifier_confirms`` parameter replaces its argument, and stands in for a missing
      or invalid enum (for a subject, ``NO_SUBJECT`` resets it, or fails a required one);
      a ``classifier_decides`` bool ignores any argument given for it: a sure verdict decides it,
      and it keeps its default otherwise.

    An argument that only applies when others take some value is reset afterwards, by the
    ``Input``'s model validators (``_validate_arguments``).

    ``notes`` says what a guard changed. A required argument the guards refuse raises
    CommandInputError (``checked_arguments`` validates; the review's check reads the refusal); a sure check
    that the request names no such argument raises CommandCallError.
    """
    checked = one_guard.check_stated(command, raw, request, verdicts, vocabulary)
    if (stop := checked.stop) is not None:
        error = (CommandCallError if stop.call else CommandInputError)(stop.message)
        error.code = stop.code
        error.gap = stop
        error.values = dict(checked.values)   # the arguments as the guards held them when they refused
        raise error
    return checked.values, checked.notes


def _json_value(p: Param):
    """``p.default`` as JSON reads it (a list[str] default is a tuple)."""
    return list(p.default) if p.type == "list[str]" else p.default


def _check_options(p: Param, subjects: list[str] = ()) -> tuple[tuple[str, str], ...]:
    if p.type == "str":
        named = [s for s in subjects if s.lower() != NO_SUBJECT][:MAX_SUBJECT_OPTIONS]
        return tuple((s, f"the request names {s} as the {p.name}") for s in named) + (
            (NO_SUBJECT, f"the request names no {p.name}; each name it writes is something else"),)
    if p.type == "bool":
        if p.default is True:
            # fix-jd9o.9: the value form, not "asks against" (a double negative Jev read near coin-flip:
            # 0.47 on mark_as_complete.is_complete; 0.70 -> 0.97 across default-true bools).
            return (("true", f"true: the request does not mention {p.name}, or says or implies it"),
                    ("false", f"false: the request says not to, or says the opposite of {p.name}"))
        return (("true", f"yes: {p.desc or p.name}"),
                ("false", "no: the request does not ask for this, or says not to"))
    means = dict(p.means)
    return tuple((v, means.get(v, v)) for v in p.values)


def _distinct_labels(options: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
    """The options with one per label (fix-variance): ``Choice[...]`` refuses two options whose values have the
    same string label, so the first occurrence of each label is kept and the later ones are dropped."""
    kept: dict[str, tuple[str, str]] = {}
    for value, description in options:
        kept.setdefault(str(value), (value, description))
    return tuple(kept.values())


def _check_one(lm, command: StatedCommand, p: Param, request: str) -> tuple[object, float]:
    import dspy
    from fastworkflow.utils import dspy_utils
    from dspy.experimental import Choice

    if p.type == "bool":
        question = (f"Which value should the argument '{p.name}' take? It means: {p.desc or p.name}."
                    if p.default is True
                    else f"Does the request ask for this: {p.desc or p.name}?")
    elif p.type == "str":
        question = f"Which record named in the request is the {p.name}? {p.desc}".strip()
    else:
        question = f"Which {p.name} does the request mean? {p.desc}".strip()
    options = _distinct_labels(_check_options(p, _check_subjects(command, request) if p.type == "str" else ()))
    signature = dspy.make_signature({
        "request": (str, dspy.InputField(desc="the user's request")),
        "job": (str, dspy.InputField(desc="the job the request is planned as")),
        "value": (Choice[options], dspy.OutputField(desc=question)),
    }, "Decide one argument of the job from what the request says.")
    with dspy_utils.role_context("JEV", lm):
        choice = dspy.Predict(signature)(request=request, job=command.description).value
    value = str(choice.value)
    probability = float((choice.probabilities or {}).get(value, choice.confidence))
    return (value == "true" if p.type == "bool" else value), probability


def check_verdicts(lm, command: StatedCommand, request: str) -> dict[str, tuple[object, float]]:
    """``{param: (value, probability)}``: ``lm`` (a classifier) decides each classifier-checked
    parameter from the request alone, the parameters in parallel. A failed check is left out
    (the extracted argument then stands); never raises."""
    from fastworkflow.utils.logging import logger

    params = [p for p in command.params if p.verify]
    if any(p.type == "str" for p in params) and not _request_subjects(command, request):
        params = [p for p in params if p.type != "str"]   # nothing to choose from
    if lm is None or not params:
        return {}

    def one(p):
        try:
            return p.name, _check_one(lm, command, p, request)
        except Exception as error:  # noqa: BLE001 - a check is an extra; the extracted argument stands
            logger.info(f"command argument {command.name}.{p.name} not checked, the extracted value stands: "
                        f"{type(error).__name__}: {error}")
            return None
    # Each check runs under a copy of this thread's context: the observability host (dspy_logger)
    # and the module frames are ContextVars, unset in a bare worker, so the classifier calls would
    # leave no fw.llm.call span under the turn. One copy per submission: a Context can be entered
    # by one thread at a time.
    with ThreadPoolExecutor(len(params)) as pool:
        futures = [pool.submit(tracing.traced_call(one, p)) for p in params]
        return dict(r for r in (f.result() for f in futures) if r is not None)


def extracted_arguments(command: StatedCommand, query: str, workflow=None, *, note: str = "",
                        resets: dict | None = None, unparsed: list | None = None) -> dict:
    """The command's arguments as the shared parameter extractor gives them for *query*, unchecked
    (fix-48np): ``InputForParamExtraction.extract_parameters`` on the command's ``Input``, on
    LLM_PARAM_EXTRACTION, the extractor an execution command's parameters get (``parameters.fill.fill``, the one call of
    it; a *note* is read after *query*). ``checked_arguments`` checks them. With *resets* (a dict) the fields the
    extractor's own "is this field given" check reset to not given are written into it (name -> probability). With
    *unparsed* (a list) True is appended when the extractor's answers could not be parsed into the fields' types
    (``Filled.unparsed``)."""
    from fastworkflow.parameters import fill

    if command.input_model is None:
        raise CommandCallError(f"{command.name} has no Input to extract its arguments into")
    folder = getattr(workflow, "folderpath", None)
    filled = fill.fill(None, command.input_model, command.name, folder, text=query, note=note)
    params = filled.params
    if resets is not None and filled.reset_not_given:
        resets.update(filled.reset_not_given)
    if unparsed is not None and filled.unparsed:
        unparsed.append(True)
    return {p.name: _given_or_none(getattr(params, p.name, None)) for p in command.params}


def _given_or_none(value):
    """*value*, or None for the extractor's "not given" text (``NOT_FOUND``, ``<UNKNOWN>``): no value, so the
    guards take the default or refuse a required argument."""
    from fastworkflow.parameters.signatures import NOT_FOUND, is_unknown_marker

    if isinstance(value, str) and (value.strip() == NOT_FOUND or is_unknown_marker(value)):
        return None
    return value


def checked_arguments(command: StatedCommand, raw: dict, request: str, workflow=None,
                      verdicts: dict | None = None, *, user_text: str | None = None) -> tuple[dict, list[str]]:
    """``(args, notes)``: *raw* through every check of a stated command's arguments, in order:
    ``check_arguments`` (the guards, with ``verdicts`` when the call has them), then ``_validate_arguments``
    (the ``Input``'s model validators, the roles).

    *request* is what the guards read. *user_text* is the validators' ``command_text`` when the two differ: a caller
    whose *request* also holds text the framework wrote (the answers of the turn's earlier parts, so that a value an
    earlier part found counts as written) passes the user's own words here, because a validator reads its
    ``command_text`` as what the user said (bd fix-ftdl.10). Not given, the validators read *request*.
    Raises CommandInputError when a check refuses them. When the duplicate rule refuses and the validators,
    run on the same arguments, refuse too, the validators' refusal is raised (``one_guard.validators_first``)."""
    text = request if user_text is None else user_text
    try:
        args, notes = check_arguments(command, raw, request, verdicts)
    except CommandInputError as refused:
        if one_guard.validators_first(refused.gap) and command.input_model is not None:
            try:
                check_input(command, refused.values, text, workflow)
            except CommandInputError as theirs:
                raise theirs from None
            except CommandCallError:   # a validator that raised is no refusal: the duplicate rule's stands
                pass
        raise refused
    return _validate_arguments(command, args, text, workflow, notes), notes
