"""The stages in order, with the ONE retry: fill -> check -> validate -> (one more fill) -> result (bd fix-qoyz step 5).

The sequence "fill the values, guard them, validate them, maybe read the request once more with a note, check again"
was written in four places (``ParameterExtraction._llm_extract``, ``parameter_extraction.extract_arguments``,
``planning_commands.typed_planning_call`` and ``planning_commands.reextracted_arguments``). It is written here once,
and each of those calls ``extract`` with its own stages and its own values for the few things on which they differ.

``extract`` is a driver. It owns the order of the stages, the decision whether to retry, the second fill and what
becomes of an error in it; the stages themselves are callables the caller supplies, and they are the one fill
(``fastworkflow.parameters.fill.fill``) and the existing guards and validators (``check.py`` and ``validate.py``
through ``argument_checks.check_extracted_values``, ``InputForParamExtraction.validate_parameters`` and
``planning_commands.checked_arguments``). Nothing here changes what a stage says; it decides only what happens
after a stage refuses.

The one rule for the retry, the same for every caller: ONE second fill, only when a guard or a validator refused a
value the model produced and named the field it refused (``Verdict.open``), or every answer failed to parse into the
fields' types (``unparsed``: a value outside a ``Enum`` or ``int`` ``Literal`` was produced and refused); never when a
required value is simply missing (``KIND_MISSING``: nothing was refused), and never for a refusal that names no field
(``open`` None: a rule of the call as a whole; the first answer and its refusal stand, and the caller ends the command
or hands the call on: nobody asked for different values, so the model is not asked to rewrite them, bd fix-ftdl.9).
The second fill reads the request with the refusal after it (``retry_note``) and answers that refusal and nothing else:
only the fields the first verdict left open (refused, reset or missing) are taken from it, every other field keeps the
first fill's value (``answered``); a first answer that could not be parsed takes the second answer whole. The merged
values go through the stages again (guard, ``settle``, validators), so what a guard corrects (a sure verdict, a widened
id, the request's spelling) is corrected again. A refusal by the command's own validator is never turned into a
missing value by taking the value away (bd fix-bu7d): when the first verdict names a field a validator of the ``Input``
refused (``Verdict.by_validator``, set by the caller from structured information: a value the user wrote, such as a
misspelt name, which the model can only repeat or withdraw), the second fill leaves that field not given
(``withdrawn``) and the stages then leave it open (it is required, so the verdict would read "missing"), the field
takes its first value back (``restored``) and the stages judge once more, so the validator refuses it again in its own
words and the final verdict, the caller's diagnostics and the question name the field refused with the reason. A
withdrawn value the stages accept (an optional field) stays withdrawn, and so does a value a GUARD refused (not written
in the request, a pattern, a placeholder, the duplicate rule, the allowed values, the not-given check): the model made
that value up, taking it away is the model agreeing, and "missing" is the true statement. When the second fill raises, or its values are refused again, the first answer stands (no raise) and the
refusal is handled as any refusal: the caller reads ``final`` and, for the guard, the values that are still refused are
treated as not given. A caller classes a verdict "missing" from
structured information (a plan's guard code, the execution validator's diagnostics, ``Filled.unparsed``), never
from message text.

What still differs between the callers is only which stages they run: ``check`` (the guard, execution commands),
``validate`` (the validators; both kinds), ``first_note`` (``reextracted_arguments`` puts the phase's note on the
first fill) and ``retry_note`` None (no second fill: ``reextracted_arguments``).

This module imports no model stack at import time.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
from typing import Any, Callable, Optional, Tuple

from fastworkflow.utils.logging import logger

KIND_OK = "ok"
#: A guard or a validator refused a value the model produced (or a rule of the command refused the whole call).
KIND_REFUSED = "refused"
#: Nothing was refused: a required value is simply not there.
KIND_MISSING = "missing"

#: The refusal a retry's note carries when the extractor's answers could not be read into the fields' types.
UNPARSED_REFUSAL = "the answer did not fit the allowed values or types of the fields"


def unparsed_refusal(model: Any) -> str:
    """``UNPARSED_REFUSAL`` for the ``Input`` *model*, with each ``Enum`` or non-text ``Literal`` field and its allowed
    values named, so the note of the second fill says which field's answer was outside them. A ``Literal`` of text is
    not named: its answer always parses (``signatures._TextLiteralsAsText``) and the guard refuses that one value by
    name, with its allowed values; only the types the parse still enforces can fail a whole answer."""
    import enum
    from typing import Literal, get_args, get_origin

    from fastworkflow.parameters.rules import literal_values

    named = []
    for name, info in model.model_fields.items():
        annotation = info.annotation
        if literal_values(annotation):
            continue
        if get_origin(annotation) is not Literal:
            members = [a for a in get_args(annotation) if a is not type(None)]
            annotation = members[0] if len(members) == 1 and get_origin(annotation) is not None else annotation
        if get_origin(annotation) is Literal:
            values = get_args(annotation)
        elif isinstance(annotation, type) and issubclass(annotation, enum.Enum):
            values = tuple(member.value for member in annotation)
        else:
            continue
        named.append(f"{name} must be one of {', '.join(str(v) for v in values)}")
    return f"{UNPARSED_REFUSAL}: {'; '.join(named)}" if named else UNPARSED_REFUSAL


@dataclass(frozen=True)
class Verdict:
    """What a stage found. ``refusal`` is the text a retry's note carries; ``detail`` is whatever the stage's own
    result is (the guard's ``ExtractionCheck``, the validated arguments, the exception) for the caller to read."""

    kind: str = KIND_OK
    refusal: str = ""
    detail: Any = None
    #: The fields this verdict leaves open (refused, reset or missing): the only fields the one second fill may change.
    #: None when the verdict names no field (a refusal of the call as a whole): there is then no second fill.
    open: Optional[Tuple[str, ...]] = None
    #: The fields among them that a validator of the command's ``Input`` refused (never a guard's refusal): a value the
    #: second fill takes away from one of these is put back (module doc). Empty when the caller does not say.
    by_validator: Tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.kind == KIND_OK


@dataclass(frozen=True)
class Extracted:
    """What ``extract`` found. ``params`` is what the last fill returned that the stages judged; ``first`` is the
    verdict of the first fill (of the stage that refused it, else the last stage run); ``final`` is the last
    verdict; ``retried_at`` names the stage whose refusal made the second fill run ("check" or "validate") when it ran
    and its answer was judged, else it is empty. It is named also when a value a validator refused, which the second
    fill took away, was put back (module doc): the second fill ran, and ``final`` is the stages' verdict of the values
    that stand."""

    params: Any
    first: Verdict
    final: Verdict
    retried_at: str = ""
    checked: Verdict = Verdict()

    @property
    def retried(self) -> bool:
        return bool(self.retried_at)


def _snapshot(values: Any) -> Any:
    """A copy of a fill's values that the stages (which may write on them in place) leave as the model gave them."""
    if hasattr(values, "model_copy"):
        return values.model_copy(deep=True)
    return copy.deepcopy(values)


def _not_given(value: Any) -> bool:
    """Whether *value* is the extractor's way of saying "not given": nothing, empty text or an empty list, the
    ``NOT_FOUND`` text, the ``<UNKNOWN>`` marker, its "not given" number. A field's default is a value here."""
    from fastworkflow.parameters.signatures import NOT_FOUND, is_sentinel_number, is_unknown_marker

    if value is None or (isinstance(value, (list, tuple)) and not value):
        return True
    if isinstance(value, str):
        return value.strip() in ("", NOT_FOUND) or is_unknown_marker(value)
    return isinstance(value, (int, float)) and not isinstance(value, bool) and is_sentinel_number(value)


def answered(first: Any, again: Any, names: Optional[Tuple[str, ...]]) -> Any:
    """The values the stages judge after the one second fill: the first fill's *first*, with only the fields *names*
    (the ones the first verdict left open) taken from the second fill's *again*. The second fill answers the refusal and
    nothing else, so a field nobody refused keeps its first value. *names* None (a first answer that could not be
    parsed) takes *again* whole; so do values that are neither a mapping nor a model."""
    if names is None:
        return again
    if isinstance(first, dict) and isinstance(again, dict):
        merged = {key: (again[key] if key in names else value) for key, value in first.items()
                  if key not in names or key in again}
        merged.update({key: again[key] for key in names if key in again and key not in merged})
        return merged
    fields = getattr(type(first), "model_fields", None)
    if fields is not None and type(again) is type(first):
        return first.model_copy(update={name: getattr(again, name, None) for name in names if name in fields})
    return again


def _value(values: Any, name: str) -> Any:
    return values.get(name) if isinstance(values, dict) else getattr(values, name, None)


def withdrawn(first: Any, merged: Any, names: Optional[Tuple[str, ...]]) -> Tuple[str, ...]:
    """The fields of *names* the first fill gave a value (*first*) and the answer after the second fill (*merged*, of
    ``answered``) leaves not given (``_not_given``): the second fill answered their refusal by taking the value away."""
    if not names or type(first) is not type(merged):
        return ()
    return tuple(name for name in names if _not_given(_value(merged, name)) and not _not_given(_value(first, name)))


def restored(first: Any, merged: Any, names: Tuple[str, ...]) -> Any:
    """*merged* with the fields *names* holding the values of *first* again."""
    back = {name: _value(_snapshot(first), name) for name in names}
    return {**merged, **back} if isinstance(merged, dict) else merged.model_copy(update=back)


def _unparsed_as_refusal(verdict: Verdict, refusal: str) -> Verdict:
    """*verdict* of a fill whose answers could not be parsed: a refusal (a value was produced and its own types
    refused it), unless a stage already refused something."""
    return verdict if verdict.kind == KIND_REFUSED else Verdict(KIND_REFUSED, refusal, verdict.detail)


def extract(fill: Callable[[str, int], Any], *, check: Optional[Callable[[Any, int], Verdict]] = None,
            settle: Optional[Callable[[Any, Verdict], None]] = None,
            validate: Optional[Callable[[Any, int], Verdict]] = None, retry_note: Optional[str] = None,
            first_note: str = "", unparsed: Optional[Callable[[], bool]] = None,
            unparsed_refusal: str = UNPARSED_REFUSAL) -> Extracted:
    """Fill, check, validate, and at most one more fill.

    ``fill(note, attempt)`` returns the values (attempt 1 gets *first_note*, attempt 2 the retry's note);
    ``check(values, attempt)`` and ``validate(values, attempt)`` return a ``Verdict`` (a stage that is None is
    skipped); ``settle(values, verdict)`` runs after the check stage is resolved, before validation (the CME writes
    the respellings and gives each refused value its not-given value there). *retry_note* (a template with
    ``{refusal}``; None: no second fill) is the one retry rule of the module doc: the first refusal of the check
    stage or, when it passed, of the validate stage, is read once more; a missing value never is, and nor is a refusal
    that names no field (``Verdict.open`` None).

    ``unparsed()`` says whether the fill just run gave nothing because its answers could not be parsed into the
    fields' types: the first verdict is then a refusal, not "missing", so it gets the one second pass like any other
    produced value that was refused; *unparsed_refusal* is the refusal's text (``unparsed_refusal(model)``)."""
    params = fill(first_note, 1)
    unread = bool(unparsed and unparsed())
    # the first answer as the model gave it: the stages may write on *params* (respellings, cleared values, a
    # validator's rewrites), and the second fill's answer is merged into the first answer, not into what they wrote
    as_filled = _snapshot(params)
    state = {"used": False, "retried_at": ""}

    def second_pass(stage: str, refused: Verdict, judge: Callable[[Any, int], Verdict], current: Any):
        """``(params, verdict)`` after the one more fill; the first answer and verdict when it raises."""
        state["used"] = True
        try:
            again = fill(retry_note.format(refusal=refused.refusal), 2)
        except Exception as exc:  # noqa: BLE001 - the second fill is an extra: the first answer stands
            logger.warning(f"parameter extraction retry failed: {exc!r}")
            return current, refused
        state["retried_at"] = stage
        again = answered(as_filled, again, None if unread else refused.open)
        verdict = judge(again, 2)
        if not verdict.ok and not unread:
            # a value a validator refused, which the second fill took away and the stages now leave open: its refusal
            # stands (module doc)
            back = tuple(name for name in withdrawn(as_filled, again, refused.by_validator)
                         if name in (refused.open or ()) and name in (verdict.open or ()))
            if back:
                again = restored(as_filled, again, back)
                verdict = judge(again, 2)
        return again, verdict

    def may_retry(verdict: Verdict) -> bool:
        return (retry_note is not None and not state["used"] and not verdict.ok and verdict.kind != KIND_MISSING
                and (unread or verdict.open is not None))

    first = verdict = Verdict()
    checked = Verdict()
    if check is not None:
        verdict = first = check(params, 1)
        if unread and retry_note is not None:
            verdict = first = _unparsed_as_refusal(verdict, unparsed_refusal)
        if may_retry(verdict):
            params, verdict = second_pass("check", verdict, check, params)
        checked = verdict
        if settle is not None:
            settle(params, verdict)
    if validate is not None:
        verdict = validate(params, 1)
        if unread and retry_note is not None and not state["used"]:
            verdict = _unparsed_as_refusal(verdict, unparsed_refusal)
        if check is None or first.ok:
            first = verdict
        if may_retry(verdict):
            def judge(again: Any, attempt: int) -> Verdict:
                # the new values pass the guard and its settling before the validators see them
                if check is not None:
                    state["checked"] = recheck = check(again, attempt)
                    if settle is not None:
                        settle(again, recheck)
                return validate(again, attempt)
            params, verdict = second_pass("validate", verdict, judge, params)
            checked = state.get("checked", checked)
    return Extracted(params=params, first=first, final=verdict, retried_at=state["retried_at"], checked=checked)
