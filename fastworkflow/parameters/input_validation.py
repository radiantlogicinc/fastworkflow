"""How the framework validates and writes a command's ``Input`` without running its model validators
out of context (spec 3.2).

An ``Input`` declares its cross-field rules as ``@model_validator(mode="after")``. Those validators read
the validation context (``command_text``, ``workflow``, ``command``), and only ``check_input`` (planning
side) and ``_check_input_rules`` (execution side) supply it. Any other path that builds or writes an
``Input`` must therefore either run no model validators, or run them with the context. The helpers here
are the paths that run none:

- ``set_field_unvalidated`` writes a field without pydantic's assignment validation. An ``Input`` with
  ``validate_assignment=True`` re-runs its model validators on every assignment, and pydantic does not
  carry the validation context into that re-run, so the framework's own writes (defaults, screened values,
  values a check already validated) go through here.
- ``field_checked_class`` is the model with its model validators removed and its field validators kept.
  ``bound_fields`` uses it to check name=value bindings: a field's own validators run there, as in a full
  validation, but no model validator can refuse a binding (those run later, with the context).
- ``fields_validated`` builds a model from data already checked where it was produced (an archived run's
  output), with each field checked and no model validator run.
- ``stored_value`` rebuilds stored data (a phase's output, a nested call's Output) as its declared type,
  validating models as usual but each command ``Input`` inside with ``fields_validated``.
- ``validation_class`` is the model with ``validate_assignment`` off. ``validate_input`` (used by ``check_input``)
  builds its instance from it, so an assignment a validator makes to ``self`` does not re-run the validators
  without their context. ``validate_input`` runs the model validators itself, one by one, each called with the context.

This module imports nothing from the framework, so every layer can use it.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import types
import typing
from types import SimpleNamespace
from typing import Any, Type

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model, field_validator


def set_field_unvalidated(obj: BaseModel, name: str, value: Any) -> None:
    """Write *value* to field *name* of *obj* with no assignment validation (see the module docstring).

    Pydantic stores field values in the instance ``__dict__``, and marks an assigned field as set.
    """
    obj.__dict__[name] = value
    obj.__pydantic_fields_set__.add(name)


@functools.lru_cache(maxsize=None)
def validation_class(model_class: Type[BaseModel]) -> Type[BaseModel]:
    """*model_class* with ``validate_assignment`` off: a subclass that inherits the Input's fields and its
    validators, used only to validate. Cached per class."""
    return type(model_class.__name__, (model_class,),
                {"__module__": model_class.__module__,
                 "__qualname__": model_class.__qualname__,
                 "model_config": ConfigDict(validate_assignment=False)})



@functools.lru_cache(maxsize=None)
def field_checked_class(model_class: Type[BaseModel]) -> Type[BaseModel]:
    """A copy of *model_class* with the same fields and field validators and no model validators.
    Cached per class (see the module docstring)."""
    field_validators = {}
    for attr, decorator in model_class.__pydantic_decorators__.field_validators.items():
        info = decorator.info
        field_validators[attr] = field_validator(*info.fields, mode=info.mode,
                                                 check_fields=info.check_fields)(decorator.func)
    fields = {name: (info.annotation, info) for name, info in model_class.model_fields.items()}
    return create_model(model_class.__name__, __module__=model_class.__module__,
                        __config__=ConfigDict(**model_class.model_config),
                        __validators__=field_validators, **fields)


def is_pydantic_model(model_class: Any) -> bool:
    """True when *model_class* is a pydantic ``BaseModel`` subclass. A parameters class that is not one
    (a plain class, a test stub) has no fields or validators to check against."""
    return isinstance(model_class, type) and issubclass(model_class, BaseModel)


def _unfilled_missing(error: dict, given: dict[str, Any]) -> bool:
    """A "field required" error for a field that was not given: the caller fills it, so it is not a failure."""
    loc = error.get("loc") or ()
    return error.get("type") == "missing" and bool(loc) and loc[0] not in given


def bound_fields(model_class: Type[BaseModel], values: dict[str, Any]) -> dict[str, Any]:
    """The given *values* checked as the model checks its fields: each value through its type, the ``Field``
    constraints and the field's ``field_validator``s, with every field of the model present (the given
    values, and the defaults of the others) so a field validator that reads ``info.data`` sees what it sees
    in a full construction. Model validators do not run.

    Only names that are fields are kept. Every failing value is reported in one ``pydantic.ValidationError``,
    as the full constructor reports them. A field that was not given and is required is not a failure here
    (the caller fills it), so its "missing" error is ignored. A class that is not a pydantic model has no
    fields to check, so the values are returned as given.
    """
    if not is_pydantic_model(model_class):
        return dict(values)
    given = {name: value for name, value in values.items() if name in model_class.model_fields}
    if not given:
        return {}
    checker = field_checked_class(model_class)
    try:
        checked = checker.model_validate(given)
    except ValidationError as exc:
        errors = exc.errors()
        kept = [error for error in errors if not _unfilled_missing(error, given)]
        if len(kept) == len(errors):
            raise
        if kept:
            raise ValidationError.from_exception_data(
                model_class.__name__,
                [{key: error[key] for key in ("type", "loc", "input", "ctx") if key in error} for error in kept],
            ) from None
        # Only fields that were not given are missing, so every given value checked. Their values are
        # rebuilt in field order, each validated with the fields before it in place (as a construction does).
        shell = checker.model_construct()
        for name in model_class.model_fields:
            if name in given:
                checker.__pydantic_validator__.validate_assignment(shell, name, given[name])
        return {name: getattr(shell, name) for name in given}
    return {name: getattr(checked, name) for name in given}


def fields_validated(model_class: Type[BaseModel], data: Any) -> BaseModel:
    """A *model_class* instance built from *data* with each field checked as ``bound_fields`` checks it
    (type, constraints, the field's own validators) and no model validator run. For data whose
    model validators already ran where it was produced, such as an archived run's output (the typed
    fill). Raises ``pydantic.ValidationError`` as the plain constructor does."""
    checked = field_checked_class(model_class).model_validate(data)
    return model_class.model_construct(**{name: getattr(checked, name) for name in model_class.model_fields})


def is_command_input(model_class: Any) -> bool:
    """True for a command's ``Signature.Input`` class (its model validators need the command context)."""
    return is_pydantic_model(model_class) and model_class.__qualname__.endswith("Signature.Input")


def _holds_model(annotation: Any) -> bool:
    if is_pydantic_model(annotation):
        return True
    return any(_holds_model(arg) for arg in typing.get_args(annotation))


def _holds_command_input(annotation: Any, _seen: frozenset = frozenset()) -> bool:
    if is_command_input(annotation):
        return True
    if is_pydantic_model(annotation):
        if annotation in _seen:
            return False
        seen = _seen | {annotation}
        return any(_holds_command_input(info.annotation, seen) for info in annotation.model_fields.values())
    return any(_holds_command_input(arg, _seen) for arg in typing.get_args(annotation))


@functools.lru_cache(maxsize=None)
def _outer_checked_class(model_class: Type[BaseModel], input_fields: frozenset) -> Type[BaseModel]:
    """A subclass of *model_class* whose *input_fields* (the fields holding a command ``Input``) take any value, so
    validating through it runs everything *model_class* declares, its own model validators included (bd
    fix-ftdl.8.11), and no validator of the ``Input`` inside: those values arrive already rebuilt
    (``fields_validated``), and a field typed ``Any`` passes them through unvalidated."""
    fields = {}
    for name in input_fields:
        info = model_class.model_fields[name]
        if info.is_required():
            replacement = Field(alias=info.alias)
        elif info.default_factory is not None:
            replacement = Field(default_factory=info.default_factory, alias=info.alias)
        else:
            replacement = Field(default=info.default, alias=info.alias)
        fields[name] = (Any, replacement)
    return create_model(model_class.__name__, __base__=model_class, __module__=model_class.__module__, **fields)


#: The key under which a union phase's saved facts name the member that filled them.
MEMBER_KEY = "__member__"


def member_tag(member: type) -> str:
    """The text that names a union member in saved facts."""
    return f"{member.__module__}.{member.__qualname__}"


def tagged_facts(annotation: Any, filled: BaseModel) -> dict[str, Any]:
    """*filled* as the plain values a phase saves; for a union annotation they also name the member that
    filled them (``MEMBER_KEY``), so reading them back never guesses the member by trying each in order."""
    facts = filled.model_dump(mode="json")
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        facts[MEMBER_KEY] = member_tag(type(filled))
    return facts


def plain_facts(value: Any) -> Any:
    """*value* (saved facts, a list of them, or a mapping of phase name to either) without ``MEMBER_KEY``:
    the tag lives in the saved state only, never in what a person or a client reads."""
    if isinstance(value, dict):
        return {k: plain_facts(v) for k, v in value.items() if k != MEMBER_KEY}
    if isinstance(value, list):
        return [plain_facts(v) for v in value]
    return value


def stored_value(annotation: Any, value: Any) -> Any:
    """*value*, data already validated where it was produced (a phase's stored output, a nested call's
    Output), rebuilt as *annotation*'s types. Models are validated as usual, except that a command
    ``Input`` anywhere inside gets only its fields checked (``fields_validated``): its model validators
    read the command context, which stored data does not have, and they ran when the command ran.
    Raises ``pydantic.ValidationError`` as a plain validation does."""
    if value is None or not _holds_model(annotation):
        return value
    if is_pydantic_model(annotation):
        if isinstance(value, annotation):
            return value
        if isinstance(value, BaseModel):
            value = value.model_dump()
        if not isinstance(value, dict):
            return annotation.model_validate(value)
        data = dict(value)
        for name, info in annotation.model_fields.items():
            key = name if name in data else info.alias if info.alias in data else None
            if key is not None:
                data[key] = stored_value(info.annotation, data[key])
        if is_command_input(annotation):
            return fields_validated(annotation, data)
        if not _holds_command_input(annotation):
            return annotation.model_validate(data)
        # Pydantic runs a nested model's after-validators even on an instance, so a model holding a command
        # Input is validated through a subclass that passes the (already rebuilt) Input values through: its other
        # fields and its own model validators run, the Input's do not; then the real class is built from the result.
        input_fields = frozenset(name for name, info in annotation.model_fields.items()
                                 if _holds_command_input(info.annotation))
        checked = _outer_checked_class(annotation, input_fields).model_validate(data)
        return annotation.model_construct(_fields_set=checked.model_fields_set,
                                          **{name: getattr(checked, name) for name in annotation.model_fields})
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        members = [arg for arg in args if arg is not type(None)]
        if any(is_pydantic_model(m) and isinstance(value, m) for m in members):
            return value
        if isinstance(value, dict) and MEMBER_KEY in value:
            # Saved by tagged_facts: the member that filled the facts is recorded, never guessed.
            tag, data = value[MEMBER_KEY], {k: v for k, v in value.items() if k != MEMBER_KEY}
            for member in members:
                if is_pydantic_model(member) and member_tag(member) == tag:
                    return stored_value(member, data)
            raise ValueError(f"the saved facts name {tag!r}, which is not a member of the phase's output type")
        last_error = None
        for member in members:
            if not _holds_model(member):
                continue
            try:
                return stored_value(member, value)
            except ValidationError as error:
                last_error = error
        if last_error is not None:
            raise last_error
        return value
    if origin in (list, tuple, set, frozenset) and isinstance(value, (list, tuple, set, frozenset)):
        inner = args[0] if args else Any
        return [stored_value(inner, item) for item in value]
    if origin is dict and isinstance(value, dict) and len(args) == 2:
        return {key: stored_value(args[1], item) for key, item in value.items()}
    return value


def validate_input(model_class: Type[BaseModel], data: Any, context: Any) -> BaseModel:
    """Validate *data* as an ``Input``: its fields as ``field_checked_class`` checks them, then its model
    validators in declaration order, each called with *context* as ``info.context``. Each validator
    gets the instance the previous one returned.

    Raises ``pydantic.ValidationError`` for a field's check, and whatever a model validator raises, unchanged
    (a ``fastworkflow.Refused`` is not wrapped). An Input with a model validator that is not ``mode="after"``
    is validated by pydantic in one call instead.
    """
    validators = list(model_class.__pydantic_decorators__.model_validators.values())
    if any(dec.info.mode != "after" for dec in validators):
        return validation_class(model_class).model_validate(data, context=context)
    checked = field_checked_class(model_class).model_validate(data, context=context)
    instance = validation_class(model_class).model_construct()
    for name in model_class.model_fields:
        set_field_unvalidated(instance, name, getattr(checked, name))
    info = SimpleNamespace(context=context, data={}, field_name=None, config=None)
    for dec in validators:
        if len(inspect.signature(dec.func).parameters) >= 2:
            instance = dec.func(instance, info)
        else:
            instance = dec.func(instance)
    return instance


_REQUEST_REMOVED = ("'request' is removed from the validation context: read info.context['command_text']")


class ValidationContext(dict):
    """The validation context ``check_input`` passes to an ``Input``'s model validators: a dict with
    ``command_text``, ``workflow`` and ``command``. Its behaviour is a dict's, except for the removed key
    ``"request"`` (renamed ``"command_text"``, fix-o8j3): reading it raises a KeyError that names the
    replacement, instead of the bare ``KeyError: 'request'``.

    ``get`` is overridden too, because ``dict.get`` returns None for a missing key and would hide the
    removal from a validator written as ``info.context.get("request")``: that validator would then
    quietly see no command text.
    """

    def __missing__(self, key):
        if key == "request":
            raise KeyError(_REQUEST_REMOVED)
        raise KeyError(key)

    def get(self, key, default=None):
        if key == "request":
            raise KeyError(_REQUEST_REMOVED)
        return super().get(key, default)


_CONTEXT_GUARD = "__fw_validation_context_guard__"


def _needs_context_message(inner, model_name: str, validator_name: str, where: str):
    """Wrap one ``mode="after"`` model validator (see ``guard_input_validators``)."""

    @functools.wraps(inner)
    def guarded(self, info):
        try:
            return inner(self, info)
        except (TypeError, AttributeError) as exc:
            if info.context is not None:
                raise
            raise ValueError(
                f"{where}: {model_name}.{validator_name} needs the validation context "
                "(command_text, workflow, command): validate through the framework, or build the Input "
                "with Signature.Input.model_construct(...) in tests "
                f"(it raised {type(exc).__name__}: {exc})") from exc

    setattr(guarded, _CONTEXT_GUARD, True)
    return guarded


def guard_input_validators(model_class: Type[BaseModel], where: str) -> None:
    """Load time, for a command's ``Input``: an ``after`` model validator that reads ``info.context`` and
    runs with no validation context (direct ``Signature.Input(...)`` in author or test code) raises a
    ValueError that names the validator and the fix, instead of ``'NoneType' object is not subscriptable``.

    With a context the validator runs unchanged and any exception is re-raised as it was. Applied once per
    class: a guarded validator is marked and skipped. A validator with no ``info`` parameter is left alone.
    """
    decorators = getattr(model_class, "__pydantic_decorators__", None)
    if decorators is None:
        return
    originals = dict(decorators.model_validators)
    replaced = False
    for name, dec in originals.items():
        if dec.info.mode != "after" or getattr(dec.func, _CONTEXT_GUARD, False):
            continue
        if len(inspect.signature(dec.func).parameters) < 2:
            continue
        decorators.model_validators[name] = dataclasses.replace(
            dec, func=_needs_context_message(dec.func, model_class.__name__, name, where))
        replaced = True
    if not replaced:
        return
    try:
        model_class.model_rebuild(force=True)
    except Exception:  # noqa: BLE001 - leave the Input as it was; the guard is an aid, not a gate
        decorators.model_validators.clear()
        decorators.model_validators.update(originals)
        model_class.model_rebuild(force=True)
