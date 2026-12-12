"""Field-source resolution and the per-file load checks of a workflow's commands (``resolve_field_sources``): every
command file is imported once, its classes and ``Signature`` members are checked (``_command_class_problems``), and
each ``from_command_output`` declaration is resolved into ``available_from`` (``resolve_signature_field_sources``).
``FieldSourceResolution.errors_for`` says why one command does not load.
"""
from __future__ import annotations

import difflib
import functools
import inspect
import os
import re
from dataclasses import dataclass, replace
from types import UnionType
from typing import Any, Literal, Mapping, Sequence, Union, get_args, get_origin

from pydantic import BaseModel

from fastworkflow.core.command_context_model import CommandContextModel
from fastworkflow.core.command_directory import CommandDirectory, compute_commands_source_fingerprint, raised_in_helper
from fastworkflow.core.workflow_inheritance_model import (
    WorkflowInheritanceModel,
    WorkflowInheritanceModelError,
)
from fastworkflow.parameters.field_options import FROM_COMMAND_OUTPUT
from fastworkflow.parameters.json_schema_internal import (
    HAND_WRITTEN_AVAILABLE_FROM_KEY as _HAND_WRITTEN_AVAILABLE_FROM_KEY,
)
from fastworkflow.parameters.command_arguments import (
    CommandFormatError,
    _not_a_dict,
    check_field_keys,
    check_output_field_keys,
    check_table_groups,
    check_ui_option,
    check_ui_value_options,
)
from fastworkflow.utils import python_utils


_PRODUCER_REF_RE = re.compile(
    r"^(?:([A-Za-z_][A-Za-z0-9_]*)/)?([A-Za-z_][A-Za-z0-9_]*)(?:\.([A-Za-z_][A-Za-z0-9_]*))?$"
)


class _ResolvedAvailableFrom(list):
    """List written into ``json_schema_extra["available_from"]`` by :func:`resolve_signature_field_sources`,
    distinct from a hand-written ``available_from`` list so re-running resolution stays idempotent
    while a hand-written ``available_from`` (even alongside ``from_command_output``) is still flagged as an error."""


def _hand_written_available_from_value(extra: Mapping) -> Any | None:
    """The hand-written ``available_from`` value for *extra*, if any (not resolver-written)."""
    if _HAND_WRITTEN_AVAILABLE_FROM_KEY in extra:
        return extra[_HAND_WRITTEN_AVAILABLE_FROM_KEY]
    af = extra.get("available_from")
    if af is not None and not isinstance(af, _ResolvedAvailableFrom):
        return af
    return None


def _spelled_from_text(spelled: Any) -> str:
    """Format a ``from_command_output`` source value for error messages."""
    if isinstance(spelled, list) and len(spelled) == 1:
        return f"{str(spelled[0])!r}"
    if isinstance(spelled, list):
        return f"{[str(s) for s in spelled]!r}"
    return f"{str(spelled)!r}"


@dataclass(frozen=True)
class FieldSourceProblem:
    """One problem reported by :func:`resolve_field_sources`."""

    file: str
    message: str
    severity: Literal["error"] = "error"
    #: The command whose file has the problem: the problem is that command's load error, so it does not load
    #: (``FieldSourceResolution.errors_for``). Empty for a problem of a file the workflow shares.
    command: str = ""

    def format(self) -> str:
        return f"{self.file}: {self.message}" if self.file else self.message

    def __str__(self) -> str:
        return self.format()


@dataclass(frozen=True)
class FieldSourceResolution:
    """Result of :func:`resolve_field_sources` for one workflow."""

    workflow_folderpath: str
    problems: tuple[FieldSourceProblem, ...]
    #: Command names that have a load error (``errors_for``): none of them loads.
    skipped_commands: frozenset[str]
    model_to_command: Mapping[type, str]
    signatures: Mapping[str, Any]
    command_files: Mapping[str, str]
    import_errors: Mapping[str, str]
    base_contexts: Mapping[str, tuple[str, ...]]

    @property
    def errors(self) -> tuple[FieldSourceProblem, ...]:
        return tuple(p for p in self.problems if p.severity == "error")

    def errors_for(self, command_name: str) -> list[str]:
        """Why *command_name* does not load: every problem found in its file, one rule for every kind of problem
        and both kinds of command. Empty when it loads."""
        return list(dict.fromkeys(p.format() for p in self.problems
                                  if p.severity == "error" and p.command == command_name))


def _annotation_text(annotation: Any) -> str:
    return python_utils.type_text(annotation)


def _strip_optional(annotation: Any) -> Any:
    origin = get_origin(annotation)
    if origin in (Union, UnionType):
        non_none = [a for a in get_args(annotation) if a is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
        if len(non_none) < len(get_args(annotation)):
            return Union[tuple(non_none)]
    return annotation


def _producer_types_match(declaring_annotation: Any, target_annotation: Any) -> bool:
    """True when *target_annotation* equals *declaring_annotation*, equals it modulo
    ``Optional``, or is ``list[T]`` / ``Optional[list[T]]`` of it."""
    if declaring_annotation == target_annotation:
        return True
    decl_inner = _strip_optional(declaring_annotation)
    targ_inner = _strip_optional(target_annotation)
    if decl_inner == targ_inner:
        return True
    if get_origin(targ_inner) is list:
        args = get_args(targ_inner)
        if len(args) == 1:
            elem = args[0]
            if elem == declaring_annotation or _strip_optional(elem) == decl_inner:
                return True
    return False


def _read_base_contexts(
    workflow_folderpath: str,
) -> tuple[dict[str, tuple[str, ...]], list[FieldSourceProblem]]:
    """``({context: (base, ...)}, problems)`` in depth-first declared order for each context
    of the workflow, using :meth:`CommandContextModel.load_base_contexts`.

    Reads and validates each context's ``inherits`` (literals of its ``class Context``) without
    importing any command or creating ``___command_info``. If validation fails, the error (which
    names the file) is recorded as a :class:`FieldSourceProblem` on the ``_commands`` folder.
    """
    commands_dir = os.path.join(workflow_folderpath, "_commands")
    model_path = commands_dir
    if not os.path.isdir(commands_dir):
        return {}, []
    try:
        bases = CommandContextModel.load_base_contexts(workflow_folderpath)
    except WorkflowInheritanceModelError as exc:
        inh_path = os.path.join(workflow_folderpath, "workflow_inheritance_model.json")
        return {}, [
            FieldSourceProblem(
                file=inh_path,
                message=f"{type(exc).__name__}: {exc}",
                severity="error",
            )
        ]
    except Exception as exc:  # noqa: BLE001
        return {}, [
            FieldSourceProblem(
                file=model_path,
                message=f"{type(exc).__name__}: {exc}",
                severity="error",
            )
        ]
    return bases, []


def _static_lookup_scopes(context: str, base_contexts: Mapping[str, tuple[str, ...]]) -> tuple[str, ...]:
    """The static lookup path of *context* (``""`` for root): own context, its bases in order,
    then ``""`` (global)."""
    if not context or context == "*":
        return ("",)
    scopes: list[str] = [context]
    for base in base_contexts.get(context, ()):
        if base and base != "*" and base not in scopes:
            scopes.append(base)
    scopes.append("")
    return tuple(scopes)


def _resolve_producer_target(
    ref_context: str | None,
    ref_cmd: str,
    declaring_context: str,
    known_names: set[str],
    base_contexts: Mapping[str, tuple[str, ...]],
) -> tuple[str | None, list[str]]:
    """Resolve ``[ref_context/]ref_cmd`` from *declaring_context*.

    Returns ``(resolved_qualified_name, all_matching_qualified_names)``. When unambiguous,
    *resolved_qualified_name* is the target's qualified name; when 0 or 2+ match on the
    static lookup path, *resolved_qualified_name* is None and *all_matching_qualified_names*
    lists the candidates (on the static path if 2+, else anywhere in the workflow).
    """
    if ref_context:
        qualified = f"{ref_context}/{ref_cmd}"
        if qualified in known_names:
            return qualified, [qualified]
        return None, []

    scopes = _static_lookup_scopes(declaring_context, base_contexts)
    on_path: list[str] = []
    for scope in scopes:
        candidate = f"{scope}/{ref_cmd}" if scope else ref_cmd
        if candidate in known_names and candidate not in on_path:
            on_path.append(candidate)
    if len(on_path) == 1:
        return on_path[0], on_path
    if len(on_path) > 1:
        return None, on_path
    anywhere = sorted(
        q for q in known_names
        if q == ref_cmd or q.rsplit("/", 1)[-1] == ref_cmd
    )
    return None, anywhere


def resolve_signature_field_sources(
    command_name: str,
    signature_cls: type,
    file_path: str,
    resolution: FieldSourceResolution,
) -> list[FieldSourceProblem]:
    """Resolve ``from_command_output`` declarations on *signature_cls* (its ``Input`` and ``Output``) against
    *resolution*, mutating ``Input`` fields'
    ``json_schema_extra["available_from"]`` in place when valid.

    Can be called per-command (e.g. from ``CommandDirectory.ensure_command_hydrated``) on a
    freshly imported ``Signature`` class. Idempotent if ``available_from`` was already written
    by :func:`resolve_field_sources`.
    """
    problems: list[FieldSourceProblem] = []
    declaring_context = command_name.rpartition("/")[0]
    known_names = set(resolution.signatures) | set(resolution.import_errors)

    # 1. Check Signature.Output fields for illegal from_command_output
    output_cls = getattr(signature_cls, "Output", None)
    if inspect.isclass(output_cls) and issubclass(output_cls, BaseModel):
        for field_name, info in output_cls.model_fields.items():
            extra = info.json_schema_extra if isinstance(info.json_schema_extra, Mapping) else {}
            if FROM_COMMAND_OUTPUT in extra:
                problems.append(FieldSourceProblem(
                    file=file_path,
                    message=(f"Signature.Output.{field_name}: an Output field cannot declare "
                             f"{FROM_COMMAND_OUTPUT}; build the value in the command's own code"),
                    severity="error",
                    command=command_name,
                ))
            if "available_from" in extra:
                problems.append(FieldSourceProblem(
                    file=file_path,
                    message=(f"Signature.Output.{field_name}: available_from is written by the framework from an "
                             f"Input field's {FROM_COMMAND_OUTPUT}, and an Output field declares neither; remove it"),
                    command=command_name,
                ))
            try:
                if info.json_schema_extra is not None and not isinstance(info.json_schema_extra, Mapping):
                    raise _not_a_dict("Signature.Output", field_name)
                check_output_field_keys(field_name, extra, "Signature.Output")
                check_ui_option(field_name, extra, "Signature.Output", on_output=True)
            except CommandFormatError as error:
                problems.append(FieldSourceProblem(file=file_path, message=str(error), severity="error",
                                                   command=command_name))
        problems.extend(FieldSourceProblem(file=file_path, message=message, severity="error", command=command_name)
                        for message in (*check_table_groups(output_cls), *check_ui_value_options(output_cls)))

    # 2. Check Signature.Input fields for hand-written available_from and resolve from_command_output
    input_cls = getattr(signature_cls, "Input", None)
    if not (inspect.isclass(input_cls) and issubclass(input_cls, BaseModel)):
        return problems

    for field_name, info in input_cls.model_fields.items():
        extra = info.json_schema_extra
        if not isinstance(extra, Mapping):
            continue
        has_from = FROM_COMMAND_OUTPUT in extra
        hw_af = _hand_written_available_from_value(extra)
        if hw_af is not None:
            af_val = hw_af
            first_cmd = (
                af_val[0] if isinstance(af_val, (list, tuple)) and af_val and isinstance(af_val[0], str)
                else af_val if isinstance(af_val, str) and af_val
                else "<command>"
            )
            if "." not in first_cmd:
                first_cmd += ".<field>"
            problems.append(FieldSourceProblem(
                file=file_path,
                message=(f"Input.{field_name}: available_from is written by {FROM_COMMAND_OUTPUT}; "
                         f'write "{FROM_COMMAND_OUTPUT}": "{first_cmd}"'),
                severity="error",
                command=command_name,
            ))
            # Drop a hand-written edge so consumers do not keep reading it after the error;
            # preserve the value under ``_HAND_WRITTEN_AVAILABLE_FROM_KEY`` for later passes.
            if "available_from" in extra and not isinstance(extra["available_from"], _ResolvedAvailableFrom):
                new_extra = dict(extra)
                new_extra[_HAND_WRITTEN_AVAILABLE_FROM_KEY] = extra["available_from"]
                new_extra.pop("available_from", None)
                info.json_schema_extra = new_extra
            continue

        if not has_from:
            continue

        raw_source = extra[FROM_COMMAND_OUTPUT]
        if isinstance(raw_source, str):
            sources = [str(raw_source)]
        elif isinstance(raw_source, Sequence) and not isinstance(raw_source, (bytes, bytearray)):
            sources = [s for s in raw_source]
        else:
            sources = []

        if not sources or not all(isinstance(s, str) and s.strip() for s in sources):
            problems.append(FieldSourceProblem(
                file=file_path,
                message=(f"Input.{field_name}: {FROM_COMMAND_OUTPUT} must be '[<Context>/]<command>.<field>' "
                         f"or a non-empty list of them, got {raw_source!r}"),
                severity="error",
                command=command_name,
            ))
            continue

        resolved_entries: list[str] = []
        field_ok = True
        for raw_entry in sources:
            entry = str(raw_entry).strip()
            match = _PRODUCER_REF_RE.match(entry)
            if match is None:
                problems.append(FieldSourceProblem(
                    file=file_path,
                    message=(f"Input.{field_name} (from {entry!r}): malformed reference; "
                             "expected '[<Context>/]<command>.<field>'"),
                    severity="error",
                    command=command_name,
                ))
                field_ok = False
                continue

            ref_ctx, ref_cmd, ref_field = match.group(1), match.group(2), match.group(3)
            target_qname, candidates = _resolve_producer_target(
                ref_ctx, ref_cmd, declaring_context, known_names, resolution.base_contexts
            )
            if target_qname is None:
                field_ok = False
                if ref_ctx:
                    problems.append(FieldSourceProblem(
                        file=file_path,
                        message=(f"Input.{field_name} (from {entry!r}): no command "
                                 f"{f'{ref_ctx}/{ref_cmd}'!r}"),
                        severity="error",
                        command=command_name,
                    ))
                elif len(candidates) > 1 and all(
                    c.rpartition("/")[0] in _static_lookup_scopes(declaring_context, resolution.base_contexts)
                    for c in candidates
                ):
                    problems.append(FieldSourceProblem(
                        file=file_path,
                        message=(f"Input.{field_name} (from {entry!r}): ambiguous command "
                                 f"{ref_cmd!r} matches {', '.join(candidates)}; qualify it "
                                 "as <Context>/<command>"),
                        severity="error",
                        command=command_name,
                    ))
                elif candidates:
                    scope_label = (
                        f"in {declaring_context}, its bases or the global commands"
                        if declaring_context else "in the global commands"
                    )
                    problems.append(FieldSourceProblem(
                        file=file_path,
                        message=(f"Input.{field_name} (from {entry!r}): no command {ref_cmd} "
                                 f"{scope_label}; {', '.join(candidates)} "
                                 f"{'is' if len(candidates) == 1 else 'are'} in another context. Write "
                                 f"the qualified name only when a user can be in that context before running "
                                 f"this command; a qualified name is not checked for that, so otherwise name a "
                                 f"producer on this command's own path, or leave the declaration out"),
                        severity="error",
                        command=command_name,
                    ))
                else:
                    problems.append(FieldSourceProblem(
                        file=file_path,
                        message=f"Input.{field_name} (from {entry!r}): no command named {ref_cmd!r}",
                        severity="error",
                        command=command_name,
                    ))
                continue

            if target_qname in resolution.import_errors:
                field_ok = False
                problems.append(FieldSourceProblem(
                    file=file_path,
                    message=(f"Input.{field_name} (from {entry!r}): target command "
                             f"{target_qname!r} could not be imported: "
                             f"{resolution.import_errors[target_qname]}"),
                    severity="error",
                    command=command_name,
                ))
                continue

            target_sig = resolution.signatures.get(target_qname)
            target_out = getattr(target_sig, "Output", None)
            target_in = getattr(target_sig, "Input", None)
            out_fields = (
                target_out.model_fields
                if inspect.isclass(target_out) and issubclass(target_out, BaseModel)
                else {}
            )
            in_fields = (
                target_in.model_fields
                if inspect.isclass(target_in) and issubclass(target_in, BaseModel)
                else {}
            )

            if ref_field is None:
                field_ok = False
                fitting = [f"{entry}.{name}" for name, finfo in out_fields.items()
                           if _producer_types_match(info.annotation, finfo.annotation)]
                advice = (f"an Output field of {entry} that fits {_annotation_text(info.annotation)}: "
                          f"{', '.join(fitting)}" if fitting else
                          f"{entry} has no Output field of a type that fits "
                          f"{_annotation_text(info.annotation)}; give it one")
                problems.append(FieldSourceProblem(
                    file=file_path,
                    message=(f"Input.{field_name} (from {entry!r}): a bare command name is not accepted; "
                             f'write "<command>.<field>", {advice}'),
                    severity="error",
                    command=command_name,
                ))
                continue

            spelled_target = f"{ref_ctx}/{ref_cmd}" if ref_ctx else ref_cmd
            if ref_field in out_fields:
                target_finfo = out_fields[ref_field]
                if not _producer_types_match(info.annotation, target_finfo.annotation):
                    field_ok = False
                    problems.append(FieldSourceProblem(
                        file=file_path,
                        message=(f"Input.{field_name} (from {entry!r}): "
                                 f"{_annotation_text(info.annotation)} does not match "
                                 f"{spelled_target}'s Output.{ref_field}: "
                                 f"{_annotation_text(target_finfo.annotation)}"),
                        severity="error",
                        command=command_name,
                    ))
                    continue
                resolved_entries.append(f"{target_qname}.{ref_field}")
            elif ref_field in in_fields:
                field_ok = False
                problems.append(FieldSourceProblem(
                    file=file_path,
                    message=(f"Input.{field_name} (from {entry!r}): {spelled_target}'s "
                             f"{ref_field} is an Input field; {FROM_COMMAND_OUTPUT} names the Output field a "
                             "value comes from. To describe the value, write "
                             "Field(description=...) on this field"),
                    severity="error",
                    command=command_name,
                ))
            else:
                field_ok = False
                problems.append(FieldSourceProblem(
                    file=file_path,
                    message=(f"Input.{field_name} (from {entry!r}): {target_qname} has no "
                             f"Output field {ref_field!r}"),
                    severity="error",
                    command=command_name,
                ))

        if field_ok and resolved_entries:
            new_extra = dict(extra)
            new_extra["available_from"] = _ResolvedAvailableFrom(resolved_entries)
            info.json_schema_extra = new_extra

    return problems


def _workflow_contexts(folder: str, files: Mapping[str, Any]) -> frozenset[str]:
    """The workflow's context names: each context folder that holds a command, and each context an
    ``inherits`` declares (a base included). What a ``@descends_to`` target must name."""
    contexts = {name.split("/", 1)[0] for name in files if "/" in name}
    try:
        declared = CommandContextModel.declared_bases(folder)
    except Exception:  # noqa: BLE001 - the file's own error is reported where it is read
        declared = {}
    for context, bases in declared.items():
        contexts.add(context)
        contexts.update(bases)
    return frozenset(contexts - {"*", ""})


def input_validator_mode_problems(input_model: Any) -> list[str]:
    """An Input's model validators that are not ``mode="after"``, one problem each. ``validate_input`` checks the
    fields one by one and then runs the model validators on the built Input, so a ``before`` or ``wrap`` validator
    would switch the whole Input to one pydantic call with other refusal wording."""
    decorators = getattr(input_model, "__pydantic_decorators__", None) if inspect.isclass(input_model) else None
    if decorators is None:
        return []
    return [f"Signature.Input: model validator {name!r} is mode=\"{decorator.info.mode}\"; an Input's model "
            "validators must be mode=\"after\" (def check(self) -> Self, reading the built Input)"
            for name, decorator in decorators.model_validators.items() if decorator.info.mode != "after"]


def not_given_default_problems(input_model: Any) -> list[str]:
    """An Input field whose declared default is the framework's not-given marker (``NOT_FOUND`` for a str,
    ``INVALID_INT_VALUE`` / ``INVALID_FLOAT_VALUE`` for a number), one problem each. The marker is how the framework
    holds a value nobody gave, so such a default could never be told from a missing value."""
    from fastworkflow.parameters.signatures import INVALID_FLOAT_VALUE, INVALID_INT_VALUE, NOT_FOUND

    fields = getattr(input_model, "model_fields", None) if inspect.isclass(input_model) else None
    problems = []
    for name, info in (fields or {}).items():
        default = info.default
        if isinstance(default, str):
            marker = default == NOT_FOUND
        elif isinstance(default, (int, float)) and not isinstance(default, bool):
            marker = default in (INVALID_INT_VALUE, INVALID_FLOAT_VALUE)
        else:
            marker = False
        if marker:
            kind = getattr(info.annotation, "__name__", None) or str(info.annotation)
            problems.append(f"Signature.Input.{name}: default {default!r} is the framework's not-given marker, so a "
                            "value could never be told from a missing one. Declare a required field with no default "
                            f"(`{name}: {kind} = Field(description=...)`, asked for when missing), or "
                            f"`{name}: {kind} | None = None` for an optional one")
    return problems


def _closed_contexts(cmd_dir: Any) -> frozenset[str]:
    """The contexts whose callback class declares ``occupiable = False`` (a base other contexts inherit commands
    from, never a place the workflow stands on). Read from the classes directly; a class that does not load is
    reported where it is read (``workflow_checks.load_problems``)."""
    closed = set()
    for name, metadata in cmd_dir.map_context_2_metadata.items():
        try:
            module = python_utils.get_module(metadata.context_module_path, metadata.workflow_folderpath)
        except Exception:  # noqa: BLE001 - its own load problem
            continue
        if getattr(getattr(module, metadata.context_class, None), "occupiable", None) is False:
            closed.add(name)
    return frozenset(closed)


#: The members a command's ``Signature`` may have, read through its class hierarchy: the only names the framework reads
#: from it. ``SlotInput`` is read in the framework's own workflows only (the plan review's slot question). Any other public member fails that command's load; a helper's name starts with ``_``.
SIGNATURE_MEMBERS = ("Input", "Output", "plain_utterances", "generate_utterances", "template_utterances")


FRAMEWORK_SIGNATURE_MEMBERS = ("SlotInput",)


#: Members with a message of their own, reported where the Signature is read (``utils.signatures``).
_SIGNATURE_MEMBERS_REPORTED_ELSEWHERE = ("validate_extracted_parameters", "db_lookup")


#: The declaration decorators of a generator class, by the attribute each sets.
_DECLARATION_DECORATORS = {"__fw_writes__": "@writes", "__fw_approval__": "@user_approval_for_execution",
                           "__fw_descends_to__": "@descends_to"}


def is_framework_command_folder(workflow_folderpath: str) -> bool:
    """Whether *workflow_folderpath* is one of the framework's own workflows (command metadata extraction, plan
    metadata extraction), compared by resolved path. The light form of
    ``train.intent_model_layout.is_framework_workflow``, which imports the training stack."""
    import fastworkflow

    real = os.path.realpath(workflow_folderpath)
    return any(real == os.path.realpath(fastworkflow.get_internal_workflow_path(name))
               for name in ("command_metadata_extraction", "plan_metadata_extraction"))


def signature_member_problems(signature: Any, *, framework: bool) -> list[str]:
    """The load errors of a command's ``Signature`` members, read through its class hierarchy (``object`` left
    out): a public member not in ``SIGNATURE_MEMBERS`` (``SlotInput`` allowed in a framework workflow), and a declaration decorator put on ``Signature`` instead of the generator class."""
    if not inspect.isclass(signature):
        return []
    names = {name for klass in signature.__mro__ if klass is not object for name in vars(klass)}
    problems = []
    if misplaced := [decorator for attribute, decorator in _DECLARATION_DECORATORS.items() if attribute in names]:
        problems.append(f"{', '.join(misplaced)} {'is' if len(misplaced) == 1 else 'are'} on Signature: a declaration "
                        "goes on the ResponseGenerator class")
    allowed = SIGNATURE_MEMBERS + (FRAMEWORK_SIGNATURE_MEMBERS if framework else ())
    for name in sorted(names):
        if name.startswith("_") or name in allowed or name in _SIGNATURE_MEMBERS_REPORTED_ELSEWHERE:
            continue
        close = difflib.get_close_matches(name, allowed, n=1)
        problems.append(
            f"Signature.{name} is not a Signature member{f'; did you mean {close[0]!r}?' if close else '.'} The "
            f"members are {', '.join(SIGNATURE_MEMBERS)}; a helper's name starts with an underscore")
    return problems


def _command_class_problems(module: Any, fpath: str, signature: Any,
                            contexts: frozenset[str], closed: frozenset[str] = frozenset(),
                            framework: bool = False, context: str | None = None,
                            containment: tuple[Mapping[str, list[str]], Mapping[str, tuple[str, ...]]] | None = None
                            ) -> list[str]:
    """The load errors of a command file's classes, beside its Signature's: a Signature with no generator class
    (``command_directory.missing_generator_problem``), a ``ResponseGenerator.__call__`` that does not take three
    arguments (``command_routing.response_call_arity_problem``) and the declarations on the generator
    (``command_declarations.declaration_problems``), and the Signature's members (``signature_member_problems``). One
    list, read as every other problem of the file."""
    from fastworkflow.core.command_declarations import declaration_problems, declared_descend
    from fastworkflow.core.command_directory import missing_generator_problem
    from fastworkflow.core.command_routing import response_call_arity_problem

    problems = []
    if problem := missing_generator_problem(fpath):
        problems.append(problem[len(fpath):].lstrip(": ") if problem.startswith(fpath) else problem)
    problems += signature_member_problems(signature, framework=framework)
    problems += input_validator_mode_problems(getattr(signature, "Input", None))
    problems += not_given_default_problems(getattr(signature, "Input", None))
    generator = getattr(module, "ResponseGenerator", None)
    if not inspect.isclass(generator):
        return problems
    if problem := response_call_arity_problem(generator):
        problems.append(problem)
    input_model = getattr(signature, "Input", None)
    fields = frozenset(getattr(input_model, "model_fields", {}) or {}) if inspect.isclass(input_model) else frozenset()
    if fields:
        # the Input field keys (``command_arguments.check_field_keys``)
        for name, info in input_model.model_fields.items():
            if info.json_schema_extra is not None and not isinstance(info.json_schema_extra, dict):
                problems.append(str(_not_a_dict("Signature.Input", name)))
            elif isinstance(info.json_schema_extra, dict):
                try:
                    check_field_keys(name, info.json_schema_extra, "Signature.Input")
                except CommandFormatError as error:
                    problems.append(str(error))
    problems += declaration_problems(generator, contexts=contexts, input_fields=fields)
    if (target := declared_descend(generator)) in closed:
        problems.append(f"@descends_to(\"{target}\") names a context declared occupiable = False: a base other "
                        "contexts inherit commands from, never a place the workflow stands on. Name the context the "
                        "command enters")
    elif target and context and containment and target in contexts:
        problems += descends_to_containment_problems(context, target, *containment)
    return problems


def _containment(folder: str) -> tuple[dict[str, list[str]], dict[str, tuple[str, ...]]] | None:
    """``(declared parents, base contexts)`` of the workflow for the ``@descends_to`` containment check, or None when
    the declarations do not read (their own load problem is reported where the context model loads)."""
    try:
        return CommandContextModel.declared_parents(folder), CommandContextModel.load_base_contexts(folder)
    except Exception:  # noqa: BLE001 - reported by the context model's load
        return None


def descends_to_containment_problems(context: str, target: str, parents: Mapping[str, list[str]],
                                     bases: Mapping[str, tuple[str, ...]]) -> list[str]:
    """The load error of a command of *context* that declares ``@descends_to(target)`` when a *target* record cannot
    sit in a record the command runs on: one of *target*'s declared ``parents`` must be *context*, a context
    *context* inherits (a TodoList command entering a child whose parents name TodoItem), or a context that inherits
    *context* (a command of a base context runs on the records of the contexts that inherit it). A global command
    runs on the root, whatever its context, and is not checked."""
    declared = parents.get(target)
    if declared and any(parent == context or parent in bases.get(context, ()) or context in bases.get(parent, ())
                        for parent in declared):
        return []
    told = (f"declares parents = {list(declared)!r}" if declared
            else "declares no parents (a top-level context, enclosed only by the global commands)")
    return [f"@descends_to(\"{target}\") enters a context whose records do not sit in a {context}: {target} {told} "
            f"in _commands/{target}/_{target}.py, which names neither {context} nor a context it inherits. Add "
            f"\"{context}\" to the parents of {target}, or name the context the command enters"]


def resolve_field_sources(workflow_folderpath: str) -> FieldSourceResolution:
    """Resolve every ``from_command_output`` declaration across the commands of *workflow_folderpath*.

    Runs once per workflow (cached by normalized folder path and command-source fingerprint):
    - reads command files from :class:`CommandDirectory` (``_commands/``),
      recording any import failure rather than dropping the command;
    - builds the ``{Signature.Output | Signature.Input -> qualified_name}`` map (3.12);
    - checks every ``from_command_output`` placement and reference grammar, runs the type checks, flags
      hand-written ``available_from`` declarations, and writes ``available_from`` into
      valid ``Input`` fields' ``json_schema_extra``.
    """
    folder = os.path.abspath(workflow_folderpath)
    fingerprint = compute_commands_source_fingerprint(workflow_folderpath)
    return _resolve_field_sources_cached(folder, fingerprint)


@functools.lru_cache(maxsize=None)
def _resolve_field_sources_cached(folder: str, _source_fingerprint: str) -> FieldSourceResolution:
    problems: list[FieldSourceProblem] = []
    skipped: set[str] = set()
    inh_path = os.path.join(folder, "workflow_inheritance_model.json")
    try:
        inh = WorkflowInheritanceModel.load(folder)
        inh.resolve_base_paths(folder)
    except Exception as exc:  # noqa: BLE001
        problems.append(FieldSourceProblem(
            file=inh_path,
            message=f"{type(exc).__name__}: {exc}",
            severity="error",
        ))
    cmd_dir = CommandDirectory.scan(folder)
    core_names = set(cmd_dir.core_command_names)
    all_files: dict[str, tuple[str, str]] = {}
    for qname, metadata in cmd_dir.map_command_2_metadata.items():
        if qname in core_names:
            continue
        owner = metadata.workflow_folderpath or folder
        all_files[qname] = (metadata.response_generation_module_path, owner)

    signatures: dict[str, Any] = {}
    import_errors: dict[str, str] = {}
    model_to_command: dict[type, str] = {}
    contexts = _workflow_contexts(folder, all_files)
    closed = _closed_contexts(cmd_dir)
    containment = _containment(folder)

    for qname in sorted(all_files):
        fpath, owner = all_files[qname]
        try:
            module = python_utils.get_module(fpath, owner)
        except Exception as exc:  # noqa: BLE001
            import_errors[qname] = f"{type(exc).__name__}: {exc}{raised_in_helper(exc, fpath, owner)}"
            continue
        if module is None:
            import_errors[qname] = f"could not import {fpath}"
            continue
        sig = getattr(module, "Signature", None)
        problems.extend(FieldSourceProblem(file=fpath, message=message, command=qname)
                        for message in _command_class_problems(module, fpath, sig, contexts, closed,
                                                               framework=is_framework_command_folder(owner),
                                                               context=qname.split("/", 1)[0] if "/" in qname
                                                               else None, containment=containment))
        if not inspect.isclass(sig):
            continue
        signatures[qname] = sig
        for attr in ("Input", "Output"):
            model_cls = getattr(sig, attr, None)
            if inspect.isclass(model_cls) and issubclass(model_cls, BaseModel):
                model_to_command[model_cls] = qname

    base_contexts, ctx_problems = _read_base_contexts(folder)
    for cp in ctx_problems:
        if cp not in problems:
            problems.append(cp)
    resolution = FieldSourceResolution(
        workflow_folderpath=folder,
        problems=(),
        skipped_commands=frozenset(),
        model_to_command=model_to_command,
        signatures=signatures,
        command_files={q: f for q, (f, _) in all_files.items()},
        import_errors=import_errors,
        base_contexts=base_contexts,
    )

    for qname in sorted(signatures):
        fpath = all_files[qname][0]
        cmd_problems = resolve_signature_field_sources(
            qname,
            signatures[qname],
            fpath,
            resolution,
        )
        for p in cmd_problems:
            if p not in problems:
                problems.append(p)
            if p.severity == "error":
                skipped.add(qname)

    return replace(
        resolution,
        problems=tuple(problems),
        skipped_commands=frozenset(skipped),
    )


def _clear_field_sources_cache() -> None:
    _resolve_field_sources_cached.cache_clear()
    from fastworkflow.core import command_directory  # circular import: command_context_model -> command_directory

    command_directory.clear_resolved_command_signatures_cache()


resolve_field_sources.cache_clear = _clear_field_sources_cache  # type: ignore[attr-defined]


resolve_field_sources.cache_info = _resolve_field_sources_cached.cache_info  # type: ignore[attr-defined]


resolve_field_sources.cache_parameters = _resolve_field_sources_cached.cache_parameters  # type: ignore[attr-defined]
